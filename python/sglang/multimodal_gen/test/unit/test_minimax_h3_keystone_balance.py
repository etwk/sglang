# SPDX-License-Identifier: Apache-2.0
"""Keystone attention: the re-split of the keystone's and the carried planes'
attention, against an explicitly reweighted softmax."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as h3
from sglang.multimodal_gen.runtime.models.dits.minimax_h3_keystone_balance import (
    MINIMAX_H3_KEYSTONE_BLOCKS,
    MiniMaxH3KeystoneBalance,
    minimax_h3_keystone_balance,
    minimax_h3_keystone_balance_for,
    minimax_h3_keystone_balanced_attention,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.request_validation import (
    minimax_h3_validate_canonical_request,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.denoising import (
    _keystone_balance,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

SCALE = 0.25


def _weights(q, k):
    """Softmax weights [H, Tq, Tk] of q over k ([T, H, D])."""
    scores = torch.einsum("qhd,khd->hqk", q.double(), k.double()) * SCALE
    return scores.softmax(-1)


class _Impl:
    """A backend that attends exactly, with the [B, H, T] log-sum-exp."""

    def forward(self, q, k, v, attn_metadata, *, return_softmax_lse=False):
        q, k, v = q[0], k[0], v[0]
        scores = torch.einsum("qhd,khd->hqk", q.double(), k.double()) * SCALE
        out = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v.double())
        out = out.to(q.dtype).unsqueeze(0)
        if return_softmax_lse:
            return out, scores.logsumexp(-1).float().unsqueeze(0)
        return out


def _qkv(rows=40, heads=3, dim=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(rows, heads, dim, generator=g) for _ in range(3)]


def _balance(value, keystone=range(10, 14), context=range(14, 30)):
    return MiniMaxH3KeystoneBalance(
        keystone=torch.tensor(list(keystone)),
        context=torch.tensor(list(context)),
        balance=value,
        blocks=frozenset({3}),
    )


def test_the_keystone_takes_its_balance_of_the_shared_slice():
    q, k, v = _qkv()
    b = _balance(10.0)
    out = minimax_h3_keystone_balanced_attention(_Impl(), q, k, v, (0, 40), b)

    w = _weights(q, k)
    p_k = w[..., b.keystone].sum(-1, keepdim=True)
    p_c = w[..., b.context].sum(-1, keepdim=True)
    new_p_k = (p_k + p_c) * 10 * p_k / (10 * p_k + p_c)
    w2 = w.clone()
    w2[..., b.keystone] *= new_p_k / p_k
    w2[..., b.context] *= (p_k + p_c - new_p_k) / p_c
    # every other key keeps its exact share, and the shares still sum to one
    others = torch.ones(40, dtype=torch.bool)
    others[b.keystone] = others[b.context] = False
    assert torch.equal(w2[..., others], w[..., others])
    torch.testing.assert_close(w2.sum(-1), torch.ones_like(w2.sum(-1)))
    expected = torch.einsum("hqk,khd->qhd", w2, v.double()).float()
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)
    assert not torch.allclose(out, _Impl().forward(q[None], k[None], v[None], None)[0])


def test_balance_one_is_plain_attention():
    q, k, v = _qkv(seed=1)
    out = minimax_h3_keystone_balanced_attention(
        _Impl(), q, k, v, (0, 40), _balance(1.0)
    )
    torch.testing.assert_close(
        out, _Impl().forward(q[None], k[None], v[None], None)[0], rtol=1e-5, atol=1e-5
    )


def test_padding_segments_attend_among_themselves():
    q, k, v = _qkv(rows=48, seed=2)
    out = minimax_h3_keystone_balanced_attention(
        _Impl(), q, k, v, (0, 40, 48), _balance(10.0)
    )
    torch.testing.assert_close(
        out[40:], _Impl().forward(q[None, 40:], k[None, 40:], v[None, 40:], None)[0]
    )
    with pytest.raises(ValueError, match="first attention segment"):
        minimax_h3_keystone_balanced_attention(
            _Impl(), q, k, v, (0, 8, 48), _balance(10.0)
        )


def test_the_balance_applies_inside_its_blocks_only():
    value = _balance(10.0)
    assert minimax_h3_keystone_balance_for(3) is None
    with minimax_h3_keystone_balance(value):
        assert minimax_h3_keystone_balance_for(3) is value
        assert minimax_h3_keystone_balance_for(4) is None
        assert minimax_h3_keystone_balance_for(None) is None
    assert minimax_h3_keystone_balance_for(3) is None


def _validated(**fields):
    return minimax_h3_validate_canonical_request(
        task="t2va",
        prompt="p",
        conditions=[],
        target={"short_edge": 768, "aspect_ratio": "16:9", "duration_seconds": 5},
        continuation={"latents": "/a.safetensors", "overlap_frames": 22, **fields},
    )["continuation"]


def test_a_keystone_balance_needs_an_anchor_and_defaults_its_blocks():
    anchored = _validated(anchor="/0.safetensors", capstone=False, keystone_balance=20)
    assert anchored["keystone_balance"] == 20.0
    assert anchored["keystone_blocks"] == list(MINIMAX_H3_KEYSTONE_BLOCKS)
    assert _validated(
        anchor="/0.safetensors", keystone_balance=10, keystone_blocks=[39, 30, 30]
    )["keystone_blocks"] == [30, 39]
    assert "keystone_balance" not in _validated(anchor="/0.safetensors")
    for fields, message in (
        ({"keystone_balance": 10}, "requires continuation.anchor"),
        ({"anchor": "/0.safetensors", "keystone_balance": 0}, "positive number"),
        ({"anchor": "/0.safetensors", "keystone_balance": True}, "positive number"),
        ({"anchor": "/0.safetensors", "keystone_blocks": [31]}, "requires"),
        (
            {"anchor": "/0.safetensors", "keystone_balance": 2, "keystone_blocks": []},
            "non-empty list",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            _validated(**fields)


@pytest.mark.parametrize("planes", [1, 2])
def test_the_balance_holds_the_guide_rows(planes):
    # 4 reference rows, a 7-plane guide of 6 rows a plane, then the capstone's
    frame_rows = 6
    cond = torch.arange(100, 100 + 4 + 7 * frame_rows + (planes - 1) * frame_rows)
    ctx = SimpleNamespace(
        plan=SimpleNamespace(
            continuation={"keystone_balance": 20.0, "keystone_blocks": [31, 47]}
        ),
        anchor=torch.zeros(1, 24, planes, 4, 6),
        guide=(torch.zeros(1, 24, 7, 4, 6), None),
        latent_h=4,
        latent_w=6,
    )
    positive = SimpleNamespace(img_cond_seq_idx=cond)
    dit = SimpleNamespace(blocks=[None] * 50)
    value = _keystone_balance(ctx, positive, dit, ())
    assert torch.equal(value.keystone, torch.arange(104, 110))
    assert torch.equal(value.context, torch.arange(110, 104 + 7 * frame_rows))
    assert (value.balance, value.blocks) == (20.0, frozenset({31, 47}))
    with pytest.raises(ValueError, match="past the DiT's 47"):
        _keystone_balance(ctx, positive, SimpleNamespace(blocks=[None] * 47), ())
    with pytest.raises(ValueError, match="full forward, not Cache-DiT"):
        _keystone_balance(ctx, positive, dit, ["Cache-DiT"])
    ctx.plan.continuation = {}
    assert _keystone_balance(ctx, positive, dit, ["Cache-DiT"]) is None


def _block_attention(backend):
    attn = h3.MiniMaxH3Attention.__new__(h3.MiniMaxH3Attention)
    attn.num_heads, attn.head_dim = 2, 8
    attn.q_norm = attn.k_norm = None
    attn.to_gate_compress = None
    attn._block_index = 3
    attn._use_fused_qknorm_rope = True
    attn._attention_impl = object()
    attn._attention_backend_enum = backend
    return attn


def _attend(attn, *, ulysses_active=False):
    q = torch.zeros(16, 2, 8)
    # under Ulysses, a rope cache sends fused qk-norm/rope to its pipelined path
    rope_cache = (torch.zeros(16, 8), torch.arange(16)) if ulysses_active else None
    return attn._attend(
        torch.zeros(16, 16),
        q,
        q,
        q,
        rope_cache=rope_cache,
        cu_seqlens=torch.tensor([0, 16], dtype=torch.int32),
        cu_seqlens_host=(0, 16),
        max_seqlen=16,
        subblock_sparse_query_block_mask=None,
        ulysses_active=ulysses_active,
        ring_active=False,
    )


def test_a_balanced_block_needs_single_rank_lse_attention(monkeypatch):
    balanced = Mock(return_value=torch.ones(16, 2, 8))
    fast_path = Mock(return_value=torch.ones(16, 2, 8))
    monkeypatch.setattr(h3, "minimax_h3_keystone_balanced_attention", balanced)
    monkeypatch.setattr(h3, "_minimax_h3_qknorm_rope_pipelined_attention", fast_path)
    monkeypatch.setattr(h3, "_apply_qk_norm", lambda q, k, *a, **kw: (q, k))
    with minimax_h3_keystone_balance(_balance(10.0, range(0, 2), range(2, 6))):
        torch.testing.assert_close(
            _attend(_block_attention(AttentionBackendEnum.FA)), torch.ones(16, 16)
        )
        assert balanced.call_count == 1
        with pytest.raises(NotImplementedError, match="single-rank"):
            _attend(_block_attention(AttentionBackendEnum.FA), ulysses_active=True)
        with pytest.raises(NotImplementedError, match="softmax LSE"):
            _attend(_block_attention(AttentionBackendEnum.TORCH_SDPA))
    assert (balanced.call_count, fast_path.call_count) == (1, 0)
