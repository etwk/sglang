# SPDX-License-Identifier: Apache-2.0
"""Contracts of MiniMax H3 continuation: one timeline across chained clips."""

from fractions import Fraction
from types import SimpleNamespace

import msgspec
import pytest
import torch

from sglang.multimodal_gen.configs.sample.minimax_h3 import MiniMaxH3SamplingParams
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
    MINIMAX_H3_DENOISE_STATE_EXTRA_KEY,
    MINIMAX_H3_SIGMAS_EXTRA_KEY,
    MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.continuation import (
    MINIMAX_H3_MAX_TIMELINE_FRAMES,
    minimax_h3_check_latents_output,
    minimax_h3_load_anchor,
    minimax_h3_load_continuation_tail,
    minimax_h3_on_replica_rank0,
    minimax_h3_resolve_continuation,
    minimax_h3_save_latents,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
    MiniMaxH3DenoiseBranch,
    minimax_h3_denoise_loop,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_sequence import (
    minimax_h3_packed_sequence,
    minimax_h3_packed_sequence_ref2va_blocks,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_tokens import (
    minimax_h3_pack_audio_latent,
    minimax_h3_patchify_video_latent,
    minimax_h3_unpack_audio_tokens,
    minimax_h3_unpatchify_video_tokens,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.request_validation import (
    minimax_h3_validate_canonical_request,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.resolved_plan import (
    MINIMAX_H3_RESOLVED_PLAN_EXTRA_KEY,
    minimax_h3_resolve_plan,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages import (
    denoising,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.time_request import (
    minimax_h3_audio_latent_boundary,
    minimax_h3_audio_latent_span,
    minimax_h3_audio_latent_t,
    minimax_h3_time_shift_sigmas,
    minimax_h3_video_latent_t,
)

T2VA_TARGET = {"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 10}


# ---- one timeline ------------------------------------------------------------


def test_audio_boundary_is_the_nearest_latent_to_each_frame():
    for frame in range(MINIMAX_H3_MAX_TIMELINE_FRAMES + 1):
        assert minimax_h3_audio_latent_boundary(frame) == round(Fraction(5 * frame, 3))


def test_a_plain_clip_already_spans_its_frames_on_the_timeline():
    """A chain's first window is an ordinary request: its audio must be the span."""
    for frames in range(5, 18 * 24, 17):
        assert minimax_h3_audio_latent_span(0, frames) == minimax_h3_audio_latent_t(
            frames / 24
        )


def test_windows_tile_the_timeline_audio_without_drift():
    window, overlap, end = 141, 22, 243
    total = minimax_h3_audio_latent_span(0, end)
    while end < MINIMAX_H3_MAX_TIMELINE_FRAMES - window:
        start = end - overlap
        whole = minimax_h3_audio_latent_span(start, window)
        hidden = minimax_h3_audio_latent_span(start, overlap)
        total += whole - hidden
        end = start + window
    assert total == minimax_h3_audio_latent_boundary(end)


# ---- the packed layout -------------------------------------------------------


def _guide(latent_t: int, audio_t: int, h: int = 4, w: int = 6) -> dict:
    return {
        "kind": "latent_guide",
        "ref_audio_t": audio_t,
        "latent_t": latent_t,
        "latent_h": h,
        "latent_w": w,
    }


def test_latent_guide_sits_on_the_first_positions_of_the_target():
    text_len, latent_t, audio_t, guide_t, guide_audio_t = 5, 12, 65, 7, 36
    frame_rows = 2 * 3
    plain = minimax_h3_packed_sequence(
        text_len=text_len,
        latent_t=latent_t,
        latent_h=4,
        latent_w=6,
        audio_t=audio_t,
        include_keyframe_cond=False,
    )
    guided = minimax_h3_packed_sequence_ref2va_blocks(
        text_len=text_len,
        latent_t=latent_t,
        latent_h=4,
        latent_w=6,
        audio_t=audio_t,
        ref_blocks=[_guide(guide_t, guide_audio_t)],
    )
    g_plain = plain["img_position_ids"]
    g = guided["img_position_ids"]
    target = guided["img_pos"][guided["update_mask"]]
    guide = guided["img_pos"][~guided["update_mask"]]
    target_audio = guided["audio_pos"][guided["audio_update_mask"]]
    guide_audio = guided["audio_pos"][~guided["audio_update_mask"]]
    assert guide.numel() == guide_t * frame_rows
    assert guide_audio.numel() == 2 * guide_audio_t

    # the target keeps a plain clip's positions
    assert torch.equal(g[target], g_plain[plain["img_pos"]])
    assert torch.equal(g[target_audio], g_plain[plain["audio_pos"]])
    # the guide repeats the target's first frames: video, and each channel of
    # the channel-major audio rows
    assert torch.equal(g[guide], g[target[: guide.numel()]])
    for channel in range(2):
        guide_rows = guide_audio[
            channel * guide_audio_t : (channel + 1) * guide_audio_t
        ]
        target_rows = target_audio[
            channel * audio_t : channel * audio_t + guide_audio_t
        ]
        assert torch.equal(g[guide_rows], g[target_rows])


def test_timeline_start_moves_every_temporal_media_position_and_nothing_else():
    common = dict(
        text_len=5,
        latent_t=12,
        latent_h=4,
        latent_w=6,
        audio_t=65,
        ref_blocks=[
            {"kind": "image", "latent_h": 4, "latent_w": 4},
            {"kind": "audio", "ref_audio_t": 9},
            {
                "kind": "video_audio",
                "ref_audio_t": 11,
                "latent_t": 2,
                "latent_h": 4,
                "latent_w": 4,
            },
            _guide(7, 36),
        ],
    )
    at_zero = minimax_h3_packed_sequence_ref2va_blocks(**common)
    later = minimax_h3_packed_sequence_ref2va_blocks(**common, timeline_start_frame=221)
    g0, g1 = at_zero["img_position_ids"], later["img_position_ids"]
    # every row but the image reference's 4 is audio or video on the timeline
    temporal = torch.cat([at_zero["audio_pos"], at_zero["img_pos"][4:]])
    still = torch.ones(g0.shape[0], dtype=torch.bool)
    still[temporal] = False

    torch.testing.assert_close(
        g1[temporal, 0] - g0[temporal, 0],
        torch.full_like(g0[temporal, 0], 221 * 5 / 3),
        rtol=0,
        atol=1e-9,
    )
    assert torch.equal(g1[still], g0[still])  # text, the image reference, padding
    assert torch.equal(g1[:, 1:], g0[:, 1:])


@pytest.mark.parametrize(
    ("blocks", "audio_t"),
    [
        ([_guide(7, 36), {"kind": "audio", "ref_audio_t": 9}], 65),  # not last
        ([_guide(7, 36, h=6)], 65),  # another canvas
        ([_guide(13, 36)], 65),  # longer than the target video
        ([_guide(7, 66)], 65),  # longer than the target audio
        ([_guide(7, 0)], 65),  # no audio
    ],
)
def test_latent_guide_rejects_what_it_cannot_repeat(blocks, audio_t):
    with pytest.raises(ValueError):
        minimax_h3_packed_sequence_ref2va_blocks(
            text_len=5,
            latent_t=12,
            latent_h=4,
            latent_w=6,
            audio_t=audio_t,
            ref_blocks=blocks,
        )


def _anchor(h: int = 4, w: int = 6) -> dict:
    return {
        "kind": "latent_anchor",
        "ref_audio_t": 0,
        "latent_t": 1,
        "latent_h": h,
        "latent_w": w,
    }


def test_the_capstone_sits_one_plane_past_the_target_on_the_timeline():
    def pack(latent_t, blocks):
        return minimax_h3_packed_sequence_ref2va_blocks(
            text_len=5,
            latent_t=latent_t,
            latent_h=4,
            latent_w=6,
            audio_t=65,
            ref_blocks=blocks,
            timeline_start_frame=221,
        )

    frame_rows = 2 * 3
    guided = pack(12, [_guide(7, 36)])
    anchored = pack(12, [_guide(7, 36), _anchor()])
    one_plane_longer = pack(13, [_guide(7, 36)])
    g = anchored["img_position_ids"]
    cond = anchored["img_pos"][~anchored["update_mask"]]
    assert cond.numel() == (7 + 1) * frame_rows

    # the guide, the target and all audio keep their positions
    g_guided = guided["img_position_ids"]
    target = anchored["img_pos"][anchored["update_mask"]]
    assert torch.equal(g[target], g_guided[guided["img_pos"][guided["update_mask"]]])
    assert torch.equal(
        g[cond[:-frame_rows]], g_guided[guided["img_pos"][~guided["update_mask"]]]
    )
    assert torch.equal(g[anchored["audio_pos"]], g_guided[guided["audio_pos"]])
    # the capstone is where a thirteenth target plane would be
    next_plane = one_plane_longer["img_pos"][one_plane_longer["update_mask"]][
        -frame_rows:
    ]
    torch.testing.assert_close(
        g[cond[-frame_rows:]],
        one_plane_longer["img_position_ids"][next_plane],
        rtol=0,
        atol=1e-9,
    )
    # one plane, so dense: the cube mask refuses a one-plane independent cube
    layout = anchored["stream_layout"]
    assert layout["cond_image_shapes"][-1] == (1, 2, 3)
    assert layout["cond_image_roles"][-1] == "dense_prefix"
    guide_span, target_span = guided["video_spans"]
    assert anchored["video_spans"] == [
        guide_span,
        {**target_span, "start": target_span["start"] + frame_rows},
    ]


@pytest.mark.parametrize(
    "blocks",
    [
        [_anchor()],  # no guide to anchor
        [_anchor(), _guide(7, 36)],  # before the guide
        [_guide(7, 36), _anchor(), {"kind": "audio", "ref_audio_t": 9}],  # not last
        [_guide(7, 36), _anchor(h=6)],  # another canvas
        [_guide(7, 36), {**_anchor(), "latent_t": 2}],  # more than one plane
        [_guide(7, 36), {**_anchor(), "ref_audio_t": 3}],  # audio
    ],
)
def test_latent_anchor_is_one_plane_right_after_the_guide(blocks):
    with pytest.raises(ValueError, match="latent_anchor"):
        minimax_h3_packed_sequence_ref2va_blocks(
            text_len=5,
            latent_t=12,
            latent_h=4,
            latent_w=6,
            audio_t=65,
            ref_blocks=blocks,
        )


def test_audio_latents_pack_into_the_rows_the_dit_unpacks():
    audio = torch.randn(2, 32, 36)
    rows = minimax_h3_pack_audio_latent(audio)
    assert torch.equal(rows[:36], audio[0].T) and torch.equal(rows[36:], audio[1].T)
    assert torch.equal(
        minimax_h3_unpack_audio_tokens(rows, audio_t=72, audio_channel=2), audio
    )


# ---- latents files -------------------------------------------------------------


def _clip(start: int, frames: int, h: int = 4, w: int = 6, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    video = torch.randn(1, 24, minimax_h3_video_latent_t(frames), h, w, generator=gen)
    audio = torch.randn(
        2, 32, minimax_h3_audio_latent_span(start, frames), generator=gen
    )
    return video, audio


def _save(path, start, frames, **kwargs):
    video, audio = _clip(start, frames, **kwargs)
    minimax_h3_save_latents(
        str(path), video=video, audio=audio, start_frame=start, frame_count=frames
    )
    return video, audio


def test_a_chain_continues_each_clip_from_its_own_tail(tmp_path):
    first = tmp_path / "first.safetensors"
    video, audio = _save(first, 0, 243)
    request = {"latents": str(first), "overlap_frames": 22}
    resolved = minimax_h3_resolve_continuation(
        request, frame_count=141, width=96, height=64
    )
    assert resolved["start_frame"] == 221
    tail_video, tail_audio = minimax_h3_load_continuation_tail(resolved)
    assert torch.equal(tail_video, video[:, :, -7:])
    assert torch.equal(tail_audio, audio[..., -minimax_h3_audio_latent_span(221, 22) :])
    # the tail ends where the source ends, on the timeline
    assert minimax_h3_audio_latent_span(0, 243) - tail_audio.shape[-1] == (
        minimax_h3_audio_latent_boundary(221)
    )

    second = tmp_path / "second.safetensors"
    _save(second, 221, 141, seed=1)
    resolved = minimax_h3_resolve_continuation(
        {"latents": str(second), "overlap_frames": 22},
        frame_count=141,
        width=96,
        height=64,
    )
    assert resolved["start_frame"] == 221 + 141 - 22


@pytest.mark.parametrize(
    ("overlap", "frames", "size", "message"),
    [
        (22, 141, (128, 64), "canvas"),
        (260, 277, (96, 64), "exceeds the source"),
        (22, 22, (96, 64), "must exceed"),
    ],
)
def test_continuation_rejects_a_window_its_source_cannot_lead(
    tmp_path, overlap, frames, size, message
):
    path = tmp_path / "clip.safetensors"
    _save(path, 0, 243)
    with pytest.raises(ValueError, match=message):
        minimax_h3_resolve_continuation(
            {"latents": str(path), "overlap_frames": overlap},
            frame_count=frames,
            width=size[0],
            height=size[1],
        )


def test_continuation_stops_at_the_timeline_limit(tmp_path):
    path = tmp_path / "clip.safetensors"
    start = MINIMAX_H3_MAX_TIMELINE_FRAMES - 243
    _save(path, start, 243)
    with pytest.raises(ValueError, match="limited to 300 seconds"):
        minimax_h3_resolve_continuation(
            {"latents": str(path), "overlap_frames": 22},
            frame_count=141,
            width=96,
            height=64,
        )


def test_a_source_replaced_after_admission_is_refused(tmp_path):
    path = tmp_path / "clip.safetensors"
    _save(path, 0, 243)
    resolved = minimax_h3_resolve_continuation(
        {"latents": str(path), "overlap_frames": 22},
        frame_count=141,
        width=96,
        height=64,
    )
    path.unlink()
    _save(path, 221, 243)
    with pytest.raises(ValueError, match="changed after the request was admitted"):
        minimax_h3_load_continuation_tail(resolved)


def test_the_anchor_is_its_clips_first_and_last_single_frame_planes(tmp_path):
    first = tmp_path / "0.safetensors"
    video, _ = _save(first, 0, 277)
    planes = minimax_h3_load_anchor(str(first))
    # 277 frames are 82 planes; plane 80 holds frame 272 alone
    assert torch.equal(planes, video[:, :, [0, 80]])
    assert torch.equal(
        minimax_h3_load_anchor(str(first), capstone=False), video[:, :, :1]
    )

    source = tmp_path / "1.safetensors"
    _save(source, 255, 277)
    request = {"latents": str(source), "overlap_frames": 22, "anchor": str(first)}
    resolved = minimax_h3_resolve_continuation(
        request, frame_count=277, width=96, height=64
    )
    assert resolved["anchor"] == str(first)
    other_canvas = tmp_path / "wide.safetensors"
    _save(other_canvas, 0, 277, w=8)
    with pytest.raises(ValueError, match="anchor must be on the source clip's canvas"):
        minimax_h3_resolve_continuation(
            {**request, "anchor": str(other_canvas)},
            frame_count=277,
            width=96,
            height=64,
        )


def test_latents_never_replace_a_file(tmp_path):
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"weights")
    with pytest.raises(ValueError, match="existing file"):
        minimax_h3_check_latents_output(str(path))
    # a file that appears between admission and the save survives it too
    with pytest.raises(FileExistsError):
        _save(path, 0, 243)
    assert path.read_bytes() == b"weights"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model.safetensors"]


def test_latents_are_saved_only_in_the_shape_a_continuation_reads(tmp_path):
    video, audio = _clip(221, 141)
    with pytest.raises(ValueError, match="audio latents"):
        minimax_h3_save_latents(
            str(tmp_path / "clip.safetensors"),
            video=video,
            audio=audio[..., 1:],
            start_frame=221,
            frame_count=141,
        )
    assert list(tmp_path.iterdir()) == []


def test_a_file_without_the_format_tag_is_not_read(tmp_path):
    from safetensors.torch import save_file

    video, audio = _clip(0, 243)
    path = tmp_path / "other.safetensors"
    save_file(
        {"video": video, "audio": audio},
        str(path),
        metadata={"start_frame": "0", "frame_count": "243"},
    )
    with pytest.raises(ValueError, match="is not a minimax_h3.latents/v1 file"):
        minimax_h3_resolve_continuation(
            {"latents": str(path), "overlap_frames": 22},
            frame_count=141,
            width=96,
            height=64,
        )


class _Replica:
    """A replica group as one rank sees it: rank 0's broadcast reaches every rank."""

    def __init__(self, rank: int, from_rank0=(None, None)):
        self.rank_in_group, self.from_rank0, self.sent = rank, from_rank0, []

    def broadcast_object(self, obj, src):
        assert src == 0
        self.sent.append(obj)
        return obj if self.rank_in_group == 0 else self.from_rank0


def _on_replica(monkeypatch, group: _Replica) -> None:
    from sglang.multimodal_gen.runtime import distributed

    monkeypatch.setattr(distributed, "model_parallel_is_initialized", lambda: True)
    monkeypatch.setattr(distributed, "get_replica_group", lambda: group)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("rank0_fails", [False, True])
def test_only_replica_rank0_touches_the_file_and_every_rank_shares_the_outcome(
    monkeypatch, rank, rank0_fails
):
    """The other ranks may not see rank 0's filesystem, and a failure on rank 0
    must reach them rather than leave them waiting in a collective."""
    calls = []

    def touch():
        calls.append(rank)
        if rank0_fails:
            raise FileExistsError("taken")
        return "tail"

    from_rank0 = ("FileExistsError: taken", None) if rank0_fails else (None, "tail")
    group = _Replica(rank, from_rank0)
    _on_replica(monkeypatch, group)
    if rank0_fails:
        with pytest.raises(
            FileExistsError if rank == 0 else RuntimeError, match="taken"
        ):
            minimax_h3_on_replica_rank0("latents save", touch)
    else:
        assert minimax_h3_on_replica_rank0("latents save", touch) == "tail"
    assert calls == ([0] if rank == 0 else [])
    assert group.sent == [from_rank0 if rank == 0 else (None, None)]


def test_replica_rank0_saves_the_latents_a_continuation_reads(tmp_path, monkeypatch):
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.decoding import (
        MiniMaxH3DecodingStage,
    )

    path = tmp_path / "clip.safetensors"
    plan = minimax_h3_resolve_plan(
        minimax_h3_validate_canonical_request(
            task="t2va", prompt="p", conditions=[], target=T2VA_TARGET
        )
    )
    batch = SimpleNamespace(
        sampling_params=SimpleNamespace(save_latents=str(path)),
        extra={MINIMAX_H3_RESOLVED_PLAN_EXTRA_KEY: plan},
    )
    video, audio = _clip(0, plan.shape["frame_count"])
    for rank in (1, 0):
        _on_replica(monkeypatch, _Replica(rank))
        MiniMaxH3DecodingStage._save_latents(batch, video, audio)
        assert path.exists() == (rank == 0)
    tail = minimax_h3_load_continuation_tail(
        minimax_h3_resolve_continuation(
            {"latents": str(path), "overlap_frames": 22},
            frame_count=141,
            width=96,
            height=64,
        )
    )
    assert torch.equal(tail[0], video[:, :, -7:])


def test_a_peer_rank_takes_the_tail_and_anchor_from_replica_rank0(monkeypatch):
    """Latent preparation on rank 1 never opens the files: here they do not exist."""
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.latent_preparation import (
        MiniMaxH3LatentPreparationStage,
    )

    plan = minimax_h3_resolve_plan(
        minimax_h3_validate_canonical_request(
            task="t2va", prompt="p", conditions=[], target=T2VA_TARGET
        )
    )
    plan = msgspec.structs.replace(
        plan,
        continuation={
            "latents": "/nonexistent/a.safetensors",
            "overlap_frames": 22,
            "anchor": "/nonexistent/0.safetensors",
            "start_frame": 221,
            "source_start_frame": 0,
            "source_frame_count": 243,
        },
    )
    h, w = plan.shape["height"] // 16, plan.shape["width"] // 16
    tail = _clip(221, 22, h=h, w=w)
    anchor = torch.randn(1, 24, 2, h, w)
    _on_replica(monkeypatch, _Replica(1, (None, (tail, anchor))))
    batch = SimpleNamespace(extra={})
    stage = MiniMaxH3LatentPreparationStage.__new__(MiniMaxH3LatentPreparationStage)
    stage._prepare_denoise_state_from_plan(batch, plan, None)
    state = batch.extra[MINIMAX_H3_DENOISE_STATE_EXTRA_KEY]
    assert state["guide_video"] is tail[0] and state["guide_audio"] is tail[1]
    assert state["anchor_video"] is anchor


# ---- the request -----------------------------------------------------------------


def test_continuation_reaches_the_plan():
    canonical = minimax_h3_validate_canonical_request(
        task="t2va",
        prompt="p",
        conditions=[],
        target=T2VA_TARGET,
        continuation={
            "latents": "/clips/a.safetensors",
            "overlap_frames": 22,
            "anchor": "/clips/0.safetensors",
        },
    )
    plan = minimax_h3_resolve_plan(canonical)
    assert plan.continuation == {
        "latents": "/clips/a.safetensors",
        "overlap_frames": 22,
        "anchor": "/clips/0.safetensors",
        "capstone": True,
    }


@pytest.mark.parametrize(
    ("task", "conditions", "continuation", "message"),
    [
        (
            "fl2va",
            [{"type": "image", "uri": "/a.png", "role": "keyframe", "frame_index": 0}],
            {"latents": "/a.safetensors", "overlap_frames": 22},
            "keyframes",
        ),
        ("t2va", [], {"latents": "/a.safetensors", "overlap_frames": 23}, "17n\\+5"),
        ("t2va", [], {"latents": "a.safetensors", "overlap_frames": 22}, "absolute"),
        ("t2va", [], {"latents": "/a.pt", "overlap_frames": 22}, ".safetensors"),
        (
            "t2va",
            [],
            {
                "latents": "/a.safetensors",
                "overlap_frames": 22,
                "anchor": "0.safetensors",
            },
            "continuation.anchor must be an absolute path",
        ),
        (
            "t2va",
            [],
            {"latents": "/a.safetensors", "overlap_frames": 22, "start_frame": 0},
            "unknown fields",
        ),
        (
            "t2va",
            [],
            {"latents": "/a.safetensors", "overlap_frames": 22, "capstone": False},
            "continuation.capstone requires continuation.anchor",
        ),
        (
            "t2va",
            [],
            {
                "latents": "/a.safetensors",
                "overlap_frames": 22,
                "anchor": "/0.safetensors",
                "capstone": 0,
            },
            "continuation.capstone must be a boolean",
        ),
    ],
)
def test_continuation_requests_are_checked_at_entry(
    task, conditions, continuation, message
):
    with pytest.raises(ValueError, match=message):
        minimax_h3_validate_canonical_request(
            task=task,
            prompt="p",
            conditions=conditions,
            target=T2VA_TARGET,
            continuation=continuation,
        )


def test_an_anchor_keeps_its_capstone_unless_asked_not_to():
    def capstone(**fields):
        return minimax_h3_validate_canonical_request(
            task="t2va",
            prompt="p",
            conditions=[],
            target=T2VA_TARGET,
            continuation={
                "latents": "/a.safetensors",
                "overlap_frames": 22,
                "anchor": "/0.safetensors",
                **fields,
            },
        )["continuation"]["capstone"]

    assert (capstone(), capstone(capstone=False)) == (True, False)


def test_the_video_api_forwards_both_fields():
    """JSON bodies and multipart forms both reach the sampling params."""
    import json

    from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
        VideoGenerationsRequest,
    )
    from sglang.multimodal_gen.runtime.entrypoints.openai.utils import (
        form_model_kwargs,
        request_model_kwargs,
    )

    continuation = {"latents": "/clips/a.safetensors", "overlap_frames": 22}
    fields = {"continuation": continuation, "save_latents": "/clips/b.safetensors"}
    request = VideoGenerationsRequest(
        prompt="p", task="t2va", target=T2VA_TARGET, **fields
    )
    lowered = MiniMaxH3SamplingParams.lower_video_request_kwargs(
        request, request_model_kwargs(request, MiniMaxH3SamplingParams, "video")
    )
    assert {key: lowered[key] for key in fields} == fields
    form = {
        "continuation": json.dumps(continuation),
        "save_latents": fields["save_latents"],
    }
    assert form_model_kwargs(form, MiniMaxH3SamplingParams, "video") == fields


def test_save_latents_names_one_file():
    with pytest.raises(ValueError, match="one output"):
        MiniMaxH3SamplingParams(
            task="t2va",
            save_latents="/clips/a.safetensors",
            num_outputs_per_prompt=2,
        )
    with pytest.raises(ValueError, match="absolute"):
        MiniMaxH3SamplingParams(task="t2va", save_latents="a.safetensors")


# ---- the denoise -----------------------------------------------------------------


def _run_window(anchor: torch.Tensor | None = None) -> SimpleNamespace:
    """A continuation window at frame 221 through the denoise stage's own
    phases, with a stub DiT: what each step's DiT call saw, and what the stage
    published for the decode."""
    latent_t, latent_h, latent_w, start = 12, 4, 6, 221
    audio_t = minimax_h3_audio_latent_span(start, 39)
    guide_video, guide_audio = _clip(start, 22, seed=5)
    continuation = {
        "latents": "/clips/a.safetensors",
        "overlap_frames": 22,
        "start_frame": start,
        "source_start_frame": 0,
        "source_frame_count": 243,
    }
    state = {
        "initial_video_rows": torch.randn(latent_t * 6, 96),
        "initial_audio_rows": torch.randn(2 * audio_t, 32),
        "latent_t": latent_t,
        "latent_h": latent_h,
        "latent_w": latent_w,
        "audio_t": audio_t,
        "guide_video": guide_video,
        "guide_audio": guide_audio,
    }
    if anchor is not None:
        continuation["anchor"] = "/clips/0.safetensors"
        state["anchor_video"] = anchor
    plan = msgspec.structs.replace(
        minimax_h3_resolve_plan(
            minimax_h3_validate_canonical_request(
                task="t2va", prompt="p", conditions=[], target=T2VA_TARGET, seed=3
            )
        ),
        continuation=continuation,
    )
    batch = SimpleNamespace(
        extra={
            MINIMAX_H3_RESOLVED_PLAN_EXTRA_KEY: plan,
            MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY: {
                "positive": {"hidden_states": torch.zeros(3, 5120), "text_len": 3}
            },
            MINIMAX_H3_SIGMAS_EXTRA_KEY: {
                "video": minimax_h3_time_shift_sigmas(num_steps=3),
                "audio": minimax_h3_time_shift_sigmas(num_steps=3),
            },
            MINIMAX_H3_DENOISE_STATE_EXTRA_KEY: state,
        }
    )

    ctx = denoising._resolve_full_loop_context(batch)
    denoising._assemble_condition_rows(ctx)
    packed = denoising._build_packed_layout(ctx, ctx.embeddings["positive"])
    denoising._apply_condition_noise_aug(
        ctx, sampling=SimpleNamespace(), imgvid_noise_aug=0.999, audio_noise_aug=1.0
    )
    positive = MiniMaxH3DenoiseBranch(
        packed=packed,
        text_embeddings=torch.zeros(3, 5120),
        token_tags=packed["token_tags"],
        device=torch.device("cpu"),
    )
    initial_video, initial_audio = denoising._expand_initial_rows(ctx, positive)
    seen = []

    def model_forward(_model, kwargs, step):
        x, audio_x = kwargs["x"][0], kwargs["audio_x"][0]
        seen.append(
            (
                x[positive.img_cond_seq_idx].clone(),
                audio_x[positive.audio_ref_seq_idx].clone(),
            )
        )
        gen = torch.Generator().manual_seed(step)
        return (
            torch.randn(latent_t * 6, 96, generator=gen),
            torch.randn(positive.audio_pos.numel(), 32, generator=gen),
        )

    video_rows, audio_rows = minimax_h3_denoise_loop(
        model=SimpleNamespace(prepare_adaln_plans=lambda _: None),
        model_forward=model_forward,
        positive=positive,
        initial_video_rows=initial_video,
        initial_audio_rows=initial_audio,
        keyframe_cond_rows=ctx.cond_rows,
        audio_ref_rows=ctx.audio_ref_rows,
        sigmas_video=ctx.sigmas["video"],
        sigmas_audio=ctx.sigmas["audio"],
        device=torch.device("cpu"),
    )
    denoising._publish_full_loop_outputs(
        ctx,
        batch=batch,
        positive=positive,
        video_rows=video_rows,
        audio_rows=audio_rows,
    )
    sampled = minimax_h3_unpatchify_video_tokens(
        video_rows[positive.video_target_slice],
        latent_shape=[latent_t, latent_h // 2, latent_w // 2, 24],
        patch_size=[1, 2, 2],
    )
    return SimpleNamespace(
        start=start,
        guide_video=guide_video,
        guide_audio=guide_audio,
        positions=packed["img_position_ids"],
        positive=positive,
        seen=seen,
        sampled=sampled,
        batch=batch,
    )


def _assert_each_step_saw(run, video: torch.Tensor) -> None:
    """Every step's DiT input holds ``video`` under the 0.999 condition mix,
    and the tail's audio clean."""
    clean_rows = minimax_h3_patchify_video_latent(video, patch_size=[1, 2, 2])
    assert len(run.seen) == 3
    for video_in, audio_in in run.seen:
        assert not torch.equal(video_in, clean_rows)
        torch.testing.assert_close(video_in, clean_rows, rtol=0, atol=0.01)
        assert torch.equal(audio_in, minimax_h3_pack_audio_latent(run.guide_audio))


def _assert_decoded_from_the_tail(run) -> None:
    """The overlap is the clean tail; the rest is what the loop sampled."""
    latents, audio_latents = run.batch.latents, run.batch.audio_latents
    assert latents.shape == (1, 24, 12, 4, 6)
    assert torch.equal(latents[:, :, :7], run.guide_video)
    assert torch.equal(latents[:, :, 7:], run.sampled[:, :, 7:])
    assert not torch.equal(run.sampled[:, :, :7], run.guide_video)
    assert torch.equal(audio_latents[..., : run.guide_audio.shape[-1]], run.guide_audio)


def test_the_window_is_conditioned_on_the_tail_and_decoded_from_it():
    """The DiT sees the tail at the target's first positions, never updates it,
    and the published latents start with the clean tail rather than the
    sampled overlap."""
    run = _run_window()
    positive, g = run.positive, run.positions
    guide_rows = int(positive.cond_row_idx.numel())
    assert guide_rows == 7 * 2 * 3
    assert int(positive.audio_ref_row_idx.numel()) == 2 * run.guide_audio.shape[-1]
    # on the source's timeline, the tail where the window's first frames are
    assert g[positive.img_target_seq_idx[0], 0] == pytest.approx(3 + run.start * 5 / 3)
    assert torch.equal(
        g[positive.img_cond_seq_idx], g[positive.img_target_seq_idx[:guide_rows]]
    )
    _assert_each_step_saw(run, run.guide_video)
    _assert_decoded_from_the_tail(run)


def test_a_reanchored_window_sees_the_anchor_but_decodes_the_tail():
    """The keystone stands in for the tail's first plane and the capstone
    follows the target, in every step; neither reaches the decode."""
    anchor = torch.randn(1, 24, 2, 4, 6, generator=torch.Generator().manual_seed(9))
    run = _run_window(anchor)
    positive, g = run.positive, run.positions
    frame_rows = 2 * 3
    assert int(positive.cond_row_idx.numel()) == (7 + 1) * frame_rows
    capstone_rows = positive.img_cond_seq_idx[-frame_rows:]
    assert bool((g[capstone_rows, 0] > g[positive.img_target_seq_idx, 0].max()).all())
    _assert_each_step_saw(
        run,
        torch.cat(
            [anchor[:, :, :1], run.guide_video[:, :, 1:], anchor[:, :, 1:]], dim=2
        ),
    )
    _assert_decoded_from_the_tail(run)


def test_a_keystone_only_window_has_no_block_past_the_target():
    """Without its capstone, an anchored window swaps in the keystone and adds
    nothing after the target."""
    keystone = torch.randn(1, 24, 1, 4, 6, generator=torch.Generator().manual_seed(9))
    run = _run_window(keystone)
    positive, g = run.positive, run.positions
    assert int(positive.cond_row_idx.numel()) == 7 * 2 * 3
    assert bool(
        (
            g[positive.img_cond_seq_idx, 0] <= g[positive.img_target_seq_idx, 0].max()
        ).all()
    )
    _assert_each_step_saw(run, torch.cat([keystone, run.guide_video[:, :, 1:]], dim=2))
    _assert_decoded_from_the_tail(run)
