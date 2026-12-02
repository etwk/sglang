# SPDX-License-Identifier: Apache-2.0
"""Keystone attention for a re-anchored MiniMax H3 continuation.

A re-anchored window conditions on a latent guide whose first plane is the
anchor clip's keystone and whose other planes carry the previous window's tail
(continuation.py). In the chosen DiT blocks, each query's attention to the
keystone and to the carried planes is re-split, keeping their sum: the keystone
takes ``balance * pK / (balance * pK + pC)`` of it, the carried planes the
rest. Every other key keeps its exact share. This is the method of Geiru's
Keystone Attention ComfyUI node ("context slice" mode,
github.com/roycho87/geiru_context_suite), implemented here independently over
the guide's rows of the packed sequence.

With pK, pC the shares and oK, oC the outputs of attention over the keystone
keys and the carried keys alone, the re-split output is
``out + (pK' - pK) * (oK - oC)``. The shares come from log-sum-exps: one pass
over the whole segment and two small passes over the two key groups.
"""

from __future__ import annotations

import contextlib
import contextvars
import itertools
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import torch

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# Blocks 30-39 at balance 50 in every window held a 150 s 768p t2va chain's
# saturation and detail where Geiru's brightness set (31-33, 36-44, 47) at 20
# drifted; all 50 blocks, or 20-49, made the joins jolt.
MINIMAX_H3_KEYSTONE_BLOCKS = tuple(range(30, 40))


@dataclass
class MiniMaxH3KeystoneBalance:
    """Packed row indices of the keystone and of the carried guide planes, both
    inside the first attention segment, and the balance and blocks to apply.
    ``last_row`` is the guide's last row, read once rather than per block;
    ``logged`` turns true once the first block has logged the shares it moved."""

    keystone: torch.Tensor
    context: torch.Tensor
    balance: float
    blocks: frozenset[int]
    last_row: int = field(init=False, compare=False)
    logged: bool = field(default=False, compare=False)

    def __post_init__(self) -> None:
        self.last_row = int(torch.cat([self.keystone, self.context]).max())


_BALANCE: contextvars.ContextVar[MiniMaxH3KeystoneBalance | None] = (
    contextvars.ContextVar("minimax_h3_keystone_balance", default=None)
)


@contextlib.contextmanager
def minimax_h3_keystone_balance(
    value: MiniMaxH3KeystoneBalance | None,
) -> Iterator[None]:
    """Apply ``value`` to the DiT forwards run inside the block."""
    token = _BALANCE.set(value)
    try:
        yield
    finally:
        _BALANCE.reset(token)


def minimax_h3_keystone_balance_for(block_index: int | None):
    """The balance active for this block, or None."""
    value = _BALANCE.get()
    if value is None or block_index not in value.blocks:
        return None
    return value


def _attend(impl, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    """Attention of q over k/v ([T, H, D]) through the layer's backend, as
    ``(out [Tq, H, D], fp32 log-sum-exp [Tq, H, 1])``."""
    out, lse = impl.forward(
        q.unsqueeze(0),
        k.unsqueeze(0).contiguous(),
        v.unsqueeze(0).contiguous(),
        None,
        return_softmax_lse=True,
    )[:2]
    heads, rows = q.shape[1], q.shape[0]
    if tuple(lse.shape) != (1, heads, rows):
        raise RuntimeError(
            f"expected a [1, {heads}, {rows}] log-sum-exp, got {tuple(lse.shape)}"
        )
    return out[0], lse[0].float().transpose(0, 1).unsqueeze(-1)


def _balanced_segment(
    impl,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    value: MiniMaxH3KeystoneBalance,
) -> torch.Tensor:
    out, lse = _attend(impl, q, k, v)
    out_k, lse_k = _attend(impl, q, k[value.keystone], v[value.keystone])
    out_c, lse_c = _attend(impl, q, k[value.context], v[value.context])
    p_k = torch.exp(lse_k - lse)
    p_c = torch.exp(lse_c - lse)
    weighted = value.balance * p_k
    denom = weighted + p_c
    new_p_k = torch.where(
        denom > 1e-12, (p_k + p_c) * weighted / denom.clamp_min(1e-12), p_k
    )
    if not value.logged:
        value.logged = True
        logger.info(
            "keystone balance x%g: keystone share %.2f%% -> %.2f%%, carried planes "
            "%.2f%% -> %.2f%% (mean over queries and heads, first balanced block)",
            value.balance,
            100 * float(p_k.mean()),
            100 * float(new_p_k.mean()),
            100 * float(p_c.mean()),
            100 * float((p_k + p_c - new_p_k).mean()),
        )
    # out + (pK' - pK) * (oK - oC), in one fp32 buffer: at ~90k rows a 768p
    # window's [T, H, D] is 2.6 GB in fp32
    shifted = out_k.float().sub_(out_c).mul_(new_p_k - p_k).add_(out)
    return shifted.to(q.dtype)


def minimax_h3_keystone_balanced_attention(
    impl,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bounds: Sequence[int],
    value: MiniMaxH3KeystoneBalance,
) -> torch.Tensor:
    """Packed varlen attention, ``[T, H, D]`` -> ``[T, H, D]``, with the
    keystone balance applied in the segment that holds the guide."""
    out = torch.empty_like(q)
    for start, stop in itertools.pairwise(bounds):
        if start == stop:
            continue
        rows = slice(start, stop)
        if start <= value.last_row < stop:
            if start:
                raise ValueError("the guide must sit in the first attention segment")
            out[rows] = _balanced_segment(impl, q[rows], k[rows], v[rows], value)
        else:
            out[rows] = impl.forward(
                q[rows].unsqueeze(0), k[rows].unsqueeze(0), v[rows].unsqueeze(0), None
            )[0]
    return out


__all__ = [
    "MINIMAX_H3_KEYSTONE_BLOCKS",
    "MiniMaxH3KeystoneBalance",
    "minimax_h3_keystone_balance",
    "minimax_h3_keystone_balance_for",
    "minimax_h3_keystone_balanced_attention",
]
