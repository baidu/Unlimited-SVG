"""Unit tests for Fused MoE, Split-K FlashDecoding, and Static KV Cache."""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from fast_decode import BucketedStaticKVCache, _find_ngram_draft
from flash_decode import triton_flash_decode
from fused_moe import TRITON_AVAILABLE, fused_moe_bf16_decode, pack_and_patch_moe


class _SwiGLUExpert(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MockSwiGLUMoE(nn.Module):
    def __init__(self, num_experts: int = 8, hidden: int = 64, inter: int = 32) -> None:
        super().__init__()
        self.ep_size = 1
        self.ep_rank = 0
        self.experts_per_rank = num_experts
        self.experts = nn.ModuleList(
            [_SwiGLUExpert(hidden, inter) for _ in range(num_experts)]
        )

    @torch.no_grad()
    def moe_infer(
        self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weight: torch.Tensor
    ) -> torch.Tensor:
        outs = []
        for t in range(x.shape[0]):
            acc = torch.zeros_like(x[t : t + 1], dtype=torch.float32)
            for k in range(topk_ids.shape[1]):
                eid = int(topk_ids[t, k].item())
                acc = acc + self.experts[eid](x[t : t + 1]).float() * topk_weight[t, k]
            outs.append(acc.to(x.dtype))
        return torch.cat(outs, dim=0)


class TestFastDecodeAndMoE(unittest.TestCase):
    def test_fused_moe_bf16_cpu_pack_and_infer(self) -> None:
        torch.manual_seed(0)
        moe = _MockSwiGLUMoE(num_experts=8, hidden=64, inter=32)
        x_dec = torch.randn(1, 64)
        ids_dec = torch.tensor([[2, 5, 0]], dtype=torch.long)
        w_dec = torch.tensor([[0.5, 0.3, 0.2]], dtype=torch.float32)

        x_pre = torch.randn(12, 64)
        ids_pre = torch.randint(0, 8, (12, 3), dtype=torch.long)
        w_pre = torch.softmax(torch.randn(12, 3), dim=-1)

        ref_dec = moe.moe_infer(x_dec, ids_dec, w_dec)
        ref_pre = moe.moe_infer(x_pre, ids_pre, w_pre)

        mode = pack_and_patch_moe(moe, use_triton=False)
        self.assertEqual(mode, "bf16_fused")
        self.assertEqual(len(moe.experts), 0)

        out_dec = moe.moe_infer(x_dec, ids_dec, w_dec)
        out_pre = moe.moe_infer(x_pre, ids_pre, w_pre)
        self.assertTrue(torch.allclose(out_dec, ref_dec, atol=1e-5))
        self.assertTrue(torch.allclose(out_pre, ref_pre, atol=1e-5))

    def test_bucketed_static_kv_cache_cpu(self) -> None:
        cache = BucketedStaticKVCache(
            num_layers=2,
            num_kv_heads=4,
            head_dim=16,
            max_total_len=64,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        k_pre = torch.randn(1, 4, 10, 16)
        v_pre = torch.randn(1, 4, 10, 16)
        k_out, v_out = cache.update(k_pre, v_pre, layer_idx=0)
        self.assertEqual(k_out.shape, (1, 4, 10, 16))
        self.assertEqual(cache.get_seq_length(), 10)

        cache.prefill_mode = False
        cache.active_len = 32
        k_step = torch.randn(1, 4, 1, 16)
        v_step = torch.randn(1, 4, 1, 16)
        pos = torch.tensor([10], dtype=torch.long)
        k_full, v_full = cache.update(k_step, v_step, layer_idx=0, cache_kwargs={"cache_position": pos})
        self.assertEqual(k_full.shape, (1, 4, 32, 16))
        self.assertTrue(torch.allclose(k_full[:, :, 10:11, :], k_step))
        self.assertTrue(torch.allclose(v_full[:, :, :10, :], v_pre))

    def test_find_ngram_draft_cpu(self) -> None:
        # Repeats [10, 20, 30, 40, 50, 60, 70]
        tokens = [1, 2, 10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30]
        draft = _find_ngram_draft(tokens, draft_len=4)
        self.assertEqual(draft, [40, 50, 60, 70])
        self.assertIsNone(_find_ngram_draft([1, 2, 3, 4], draft_len=4))

    @unittest.skipUnless(
        torch.cuda.is_available() and TRITON_AVAILABLE,
        "Requires CUDA and Triton",
    )
    def test_fused_moe_bf16_triton_cuda(self) -> None:
        torch.manual_seed(7)
        E, H, I, K = 16, 1280, 896, 6
        w13 = torch.randn(E, 2 * I, H, device="cuda", dtype=torch.bfloat16) * 0.02
        w2 = torch.randn(E, H, I, device="cuda", dtype=torch.bfloat16) * 0.02
        for T in (1, 5):
            x = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)
            topk_ids = torch.randint(0, E, (T, K), device="cuda", dtype=torch.int64)
            topk_w = torch.softmax(torch.randn(T, K, device="cuda", dtype=torch.float32), dim=-1)

            ref = fused_moe_bf16_decode(x, w13, w2, topk_ids, topk_w, use_triton=False)
            out = fused_moe_bf16_decode(x, w13, w2, topk_ids, topk_w, use_triton=True)
            self.assertLess((out - ref).abs().max().item(), 2e-2)

    @unittest.skipUnless(
        torch.cuda.is_available() and TRITON_AVAILABLE,
        "Requires CUDA and Triton",
    )
    def test_triton_flash_decode_cuda(self) -> None:
        torch.manual_seed(11)
        q = torch.randn(1, 10, 1, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 10, 2048, 128, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, 10, 2048, 128, device="cuda", dtype=torch.bfloat16)
        seq_len = 1357
        seq_len_gpu = torch.tensor([seq_len], device="cuda", dtype=torch.int64)
        mid_out = torch.empty((10, 8, 128), device="cuda", dtype=torch.float32)
        mid_lse = torch.empty((10, 8), device="cuda", dtype=torch.float32)

        ref = F.scaled_dot_product_attention(q, k[:, :, :seq_len, :], v[:, :, :seq_len, :])
        out = triton_flash_decode(q, k, v, seq_len_gpu, mid_out, mid_lse, num_splits=8)
        self.assertLess((out - ref).abs().max().item(), 1e-2)
        cos = F.cosine_similarity(out.flatten().float(), ref.flatten().float(), dim=0).item()
        self.assertGreater(cos, 0.9999)


if __name__ == "__main__":
    unittest.main()
