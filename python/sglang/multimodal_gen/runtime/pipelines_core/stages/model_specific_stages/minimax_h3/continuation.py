# SPDX-License-Identifier: Apache-2.0
"""MiniMax H3 continuation: a clip that picks up where an earlier one ended.

A finished clip can save its latents (``save_latents``). A later request names
that file and how many of its last frames to repeat (``continuation``), and its
window starts that many frames before the source ends, on the same timeline:

- the source's clean latent tail rides as the last condition block, at the
  window's own first positions, so motion and sound carry on instead of
  restarting;
- every temporal media position is shifted by the window's start frame, so the
  model sees a point inside the source's timeline, not the start of a clip;
- the window's audio spans its frames on the global 40 Hz grid, so the windows
  of a chain add up to the whole timeline with no rounding drift;
- the clean tail replaces the sampled overlap before decode, so the output
  begins with the source's last ``overlap_frames`` frames, decoded again with
  the new clip as context. Whoever joins the clips drops them.

The algorithm is vLLM-Omni's ``continue_from`` (after
ComfyUI-Minimax-H3-Continuation). Latents live in safetensors files rather
than process memory, so a chain survives an engine restart.

A chain carries each window's generated latents into the next, so its look
drifts. ``continuation.anchor`` names a clean earlier clip, normally the
chain's first window, and re-anchors the window to it (Geiru's Keystone and
Capstone, adapted to the latent guide): the anchor's first plane stands in for
the tail's first plane, and the first plane of its last 17-frame group sits
one plane past the window's end. Both only condition the window; neither is
decoded. ``continuation.capstone: false`` keeps the keystone alone, so the
window is not drawn toward the anchor's last frame.
"""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar

import torch

from sglang.multimodal_gen.runtime.models.dits.minimax_h3_keystone_balance import (
    MINIMAX_H3_KEYSTONE_BLOCKS,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
    MINIMAX_H3_SUPPORTED_FPS,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.time_request import (
    minimax_h3_align_frame_count,
    minimax_h3_audio_latent_span,
    minimax_h3_video_latent_t,
)

MINIMAX_H3_LATENTS_FORMAT = "minimax_h3.latents/v1"
# vLLM-Omni's chain limit, 300 s on the 17n+5 grid. RoPE positions grow with
# the window start, so this also bounds how far past the trained clip lengths
# the positions reach.
MINIMAX_H3_MAX_TIMELINE_FRAMES = minimax_h3_align_frame_count(
    300 * MINIMAX_H3_SUPPORTED_FPS
)
_VIDEO_CHANNELS = 24
_AUDIO_CHANNELS = 2
_AUDIO_LATENT_DIM = 32
_T = TypeVar("_T")


def minimax_h3_on_replica_rank0(what: str, fn: Callable[[], _T]) -> _T:
    """Run ``fn`` on replica rank 0 alone and give every rank its result.

    Latents files belong to replica rank 0, which writes the outputs; the other
    ranks may not see its filesystem, so they never open them. A failure on
    rank 0 fails every rank, so none is left waiting for it in a collective.
    """
    from sglang.multimodal_gen.runtime.distributed import (
        get_replica_group,
        model_parallel_is_initialized,
    )

    group = get_replica_group() if model_parallel_is_initialized() else None
    result, error, exception = None, None, None
    if group is None or group.rank_in_group == 0:
        try:
            result = fn()
        except Exception as exc:
            exception, error = exc, f"{type(exc).__name__}: {exc}"
    if group is not None:
        error, result = group.broadcast_object((error, result), src=0)
    if exception is not None:
        raise exception
    if error is not None:
        raise RuntimeError(f"MiniMax H3 {what} failed on replica rank 0: {error}")
    return result


def minimax_h3_validate_latents_path(value: Any, path: str) -> str:
    if not isinstance(value, str) or not os.path.isabs(value):
        raise ValueError(f"{path} must be an absolute path")
    if not value.endswith(".safetensors"):
        raise ValueError(f"{path} must name a .safetensors file")
    return value


def minimax_h3_validate_continuation(value: Any) -> dict[str, Any]:
    """Normalize the request's ``continuation`` object."""
    path = "continuation"
    if not isinstance(value, Mapping):
        raise ValueError(f"{path} must be an object")
    unknown = set(value) - {
        "latents",
        "overlap_frames",
        "anchor",
        "capstone",
        "keystone_balance",
        "keystone_blocks",
    }
    if unknown:
        raise ValueError(f"{path} has unknown fields: {sorted(unknown)}")
    latents = minimax_h3_validate_latents_path(value.get("latents"), f"{path}.latents")
    anchor = value.get("anchor")
    if anchor is not None:
        anchor = minimax_h3_validate_latents_path(anchor, f"{path}.anchor")
    capstone = value.get("capstone", True)
    if not isinstance(capstone, bool):
        raise ValueError(f"{path}.capstone must be a boolean")
    if "capstone" in value and anchor is None:
        raise ValueError(f"{path}.capstone requires {path}.anchor")
    balance = value.get("keystone_balance")
    if balance is not None:
        if (
            isinstance(balance, bool)
            or not isinstance(balance, (int, float))
            or not math.isfinite(balance)
            or balance <= 0
        ):
            raise ValueError(f"{path}.keystone_balance must be a positive number")
        if anchor is None:
            raise ValueError(f"{path}.keystone_balance requires {path}.anchor")
    blocks = value.get("keystone_blocks")
    if blocks is not None:
        if balance is None:
            raise ValueError(f"{path}.keystone_blocks requires {path}.keystone_balance")
        if (
            not isinstance(blocks, list)
            or not blocks
            or any(
                isinstance(b, bool) or not isinstance(b, int) or b < 0 for b in blocks
            )
        ):
            raise ValueError(
                f"{path}.keystone_blocks must be a non-empty list of block indices"
            )
    overlap = value.get("overlap_frames")
    if (
        isinstance(overlap, bool)
        or not isinstance(overlap, int)
        or overlap < 5
        or (overlap - 5) % 17
    ):
        raise ValueError(
            f"{path}.overlap_frames must be an integer on the 17n+5 frame grid, "
            f"got {overlap!r}"
        )
    validated = {"latents": latents, "overlap_frames": overlap}
    if anchor is not None:
        validated["anchor"] = anchor
        validated["capstone"] = capstone
    if balance is not None:
        validated["keystone_balance"] = float(balance)
        validated["keystone_blocks"] = (
            sorted(set(blocks))
            if blocks is not None
            else list(MINIMAX_H3_KEYSTONE_BLOCKS)
        )
    return validated


@dataclass(frozen=True)
class _Clip:
    start_frame: int
    frame_count: int
    latent_h: int
    latent_w: int


def _check_clip(
    *,
    video_shape: tuple[int, ...],
    audio_shape: tuple[int, ...],
    start_frame: int,
    frame_count: int,
) -> _Clip:
    """The one rule a latents file obeys, checked on save and on load."""
    if start_frame < 0 or frame_count < 5 or (frame_count - 5) % 17:
        raise ValueError(
            "MiniMax H3 latents must start at a frame >= 0 and hold 17n+5 frames, "
            f"got start_frame={start_frame}, frame_count={frame_count}"
        )
    if start_frame + frame_count > MINIMAX_H3_MAX_TIMELINE_FRAMES:
        raise ValueError(
            "MiniMax H3 latents run past the timeline limit of "
            f"{MINIMAX_H3_MAX_TIMELINE_FRAMES} frames"
        )
    latent_t = minimax_h3_video_latent_t(frame_count)
    if (
        len(video_shape) != 5
        or tuple(video_shape[:3]) != (1, _VIDEO_CHANNELS, latent_t)
        or video_shape[3] <= 0
        or video_shape[4] <= 0
        or video_shape[3] % 2
        or video_shape[4] % 2
    ):
        raise ValueError(
            f"MiniMax H3 video latents must be [1, {_VIDEO_CHANNELS}, {latent_t}, H, W] "
            f"with even H and W for {frame_count} frames, got {list(video_shape)}"
        )
    audio_t = minimax_h3_audio_latent_span(start_frame, frame_count)
    if tuple(audio_shape) != (_AUDIO_CHANNELS, _AUDIO_LATENT_DIM, audio_t):
        raise ValueError(
            f"MiniMax H3 audio latents must be "
            f"[{_AUDIO_CHANNELS}, {_AUDIO_LATENT_DIM}, {audio_t}] for frames "
            f"[{start_frame}, {start_frame + frame_count}), got {list(audio_shape)}"
        )
    return _Clip(start_frame, frame_count, int(video_shape[3]), int(video_shape[4]))


def _metadata_int(metadata: Mapping[str, str], key: str, path: str) -> int:
    value = metadata.get(key)
    if not isinstance(value, str) or not value.isdigit():
        raise ValueError(f"{path}: metadata {key!r} must be a non-negative integer")
    return int(value)


def _read_clip(path: str) -> _Clip:
    from safetensors import safe_open

    if not os.path.isfile(path):
        raise FileNotFoundError(f"MiniMax H3 latents file does not exist: {path}")
    with safe_open(path, framework="pt") as source:
        metadata = source.metadata() or {}
        if metadata.get("format") != MINIMAX_H3_LATENTS_FORMAT:
            raise ValueError(f"{path} is not a {MINIMAX_H3_LATENTS_FORMAT} file")
        if set(source.keys()) != {"video", "audio"}:
            raise ValueError(f"{path} must hold exactly 'video' and 'audio' tensors")
        for name in ("video", "audio"):
            if source.get_slice(name).get_dtype() != "F32":
                raise ValueError(f"{path}: {name} latents must be float32")
        return _check_clip(
            video_shape=tuple(source.get_slice("video").get_shape()),
            audio_shape=tuple(source.get_slice("audio").get_shape()),
            start_frame=_metadata_int(metadata, "start_frame", path),
            frame_count=_metadata_int(metadata, "frame_count", path),
        )


def minimax_h3_resolve_continuation(
    continuation: Mapping[str, Any],
    *,
    frame_count: int,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Place a ``frame_count`` window behind its source's last frames.

    Returns the request's continuation plus where the window starts on the
    timeline and which source it was checked against.
    """
    clip = _read_clip(continuation["latents"])
    overlap = int(continuation["overlap_frames"])
    if (clip.latent_h * 16, clip.latent_w * 16) != (height, width):
        raise ValueError(
            "continuation requires the source clip's canvas: source "
            f"{clip.latent_w * 16}x{clip.latent_h * 16}, request {width}x{height}"
        )
    if overlap > clip.frame_count:
        raise ValueError(
            f"continuation.overlap_frames ({overlap}) exceeds the source clip "
            f"({clip.frame_count} frames)"
        )
    if overlap >= frame_count:
        raise ValueError(
            f"the requested {frame_count} frames must exceed "
            f"continuation.overlap_frames ({overlap})"
        )
    start_frame = clip.start_frame + clip.frame_count - overlap
    if start_frame + frame_count > MINIMAX_H3_MAX_TIMELINE_FRAMES:
        raise ValueError(
            "continuation chains are limited to "
            f"{MINIMAX_H3_MAX_TIMELINE_FRAMES // MINIMAX_H3_SUPPORTED_FPS} seconds"
        )
    if "anchor" in continuation:
        anchor = _read_clip(continuation["anchor"])
        if (anchor.latent_h, anchor.latent_w) != (clip.latent_h, clip.latent_w):
            raise ValueError("continuation.anchor must be on the source clip's canvas")
    return {
        **continuation,
        "start_frame": start_frame,
        "source_start_frame": clip.start_frame,
        "source_frame_count": clip.frame_count,
    }


def minimax_h3_load_continuation_tail(
    continuation: Mapping[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    """The source's clean latents over the window's first ``overlap_frames``.

    Returns video ``[1, 24, T, H, W]`` and audio ``[2, 32, A]``, float32 on CPU.
    """
    from safetensors import safe_open

    path = continuation["latents"]
    clip = _read_clip(path)
    if (clip.start_frame, clip.frame_count) != (
        continuation["source_start_frame"],
        continuation["source_frame_count"],
    ):
        raise ValueError(f"{path} changed after the request was admitted")
    overlap = int(continuation["overlap_frames"])
    tail_t = minimax_h3_video_latent_t(overlap)
    tail_audio_t = minimax_h3_audio_latent_span(continuation["start_frame"], overlap)
    latent_t = minimax_h3_video_latent_t(clip.frame_count)
    audio_t = minimax_h3_audio_latent_span(clip.start_frame, clip.frame_count)
    with safe_open(path, framework="pt") as source:
        video = source.get_slice("video")[:, :, latent_t - tail_t :]
        audio = source.get_slice("audio")[:, :, audio_t - tail_audio_t :]
    for name, tensor in (("video", video), ("audio", audio)):
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{path}: {name} latents are not finite")
    return video.contiguous(), audio.contiguous()


def minimax_h3_load_anchor(path: str, capstone: bool = True) -> torch.Tensor:
    """The anchor clip's keystone and capstone planes, ``[1, 24, 2, H, W]``, or
    the keystone alone, ``[1, 24, 1, H, W]``, without ``capstone``.

    The keystone is the clip's first plane. The capstone is the first plane of
    its last 17-frame group, which on the 17n+5 grid is two planes from the end.
    Each holds a single frame.
    """
    from safetensors import safe_open

    clip = _read_clip(path)
    last = minimax_h3_video_latent_t(clip.frame_count) - 2
    with safe_open(path, framework="pt") as source:
        video = source.get_slice("video")
        planes = (
            torch.cat([video[:, :, :1], video[:, :, last : last + 1]], dim=2)
            if capstone
            else video[:, :, :1]
        )
    if not torch.isfinite(planes).all():
        raise ValueError(f"{path}: video latents are not finite")
    return planes.contiguous()


def minimax_h3_check_latents_output(path: str) -> None:
    """Fail at admission, not after the denoise, if the file cannot be written.

    Latents never replace a file: a request names any path the server can
    write, and the same suffix names model weights.
    """
    directory = os.path.dirname(path)
    if not os.path.isdir(directory):
        raise ValueError(f"save_latents directory does not exist: {directory}")
    if os.path.lexists(path):
        raise ValueError(f"save_latents names an existing file: {path}")


def minimax_h3_save_latents(
    path: str,
    *,
    video: torch.Tensor,
    audio: torch.Tensor,
    start_frame: int,
    frame_count: int,
) -> None:
    """Write a clip's latents for later continuations.

    ``path`` appears whole or not at all, and never replaces a file.
    """
    from safetensors.torch import save_file

    _check_clip(
        video_shape=tuple(video.shape),
        audio_shape=tuple(audio.shape),
        start_frame=start_frame,
        frame_count=frame_count,
    )
    tensors = {
        "video": video.detach().to("cpu", torch.float32).contiguous(),
        "audio": audio.detach().to("cpu", torch.float32).contiguous(),
    }
    for name, tensor in tensors.items():
        if not torch.isfinite(tensor).all():
            raise ValueError(f"MiniMax H3 {name} latents are not finite")
    metadata = {
        "format": MINIMAX_H3_LATENTS_FORMAT,
        "start_frame": str(int(start_frame)),
        "frame_count": str(int(frame_count)),
    }
    fd, partial = tempfile.mkstemp(
        dir=os.path.dirname(path), prefix=".", suffix=".partial"
    )
    os.close(fd)
    try:
        save_file(tensors, partial, metadata=metadata)
        os.link(partial, path)  # FileExistsError rather than a replaced file
    finally:
        os.unlink(partial)


__all__ = [
    "MINIMAX_H3_LATENTS_FORMAT",
    "MINIMAX_H3_MAX_TIMELINE_FRAMES",
    "minimax_h3_check_latents_output",
    "minimax_h3_load_anchor",
    "minimax_h3_load_continuation_tail",
    "minimax_h3_resolve_continuation",
    "minimax_h3_save_latents",
    "minimax_h3_validate_continuation",
    "minimax_h3_validate_latents_path",
]
