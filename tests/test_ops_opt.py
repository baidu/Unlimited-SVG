"""Unit tests for runtime operator optimizations in ops_opt.py."""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from ops_opt import (
    TRITON_AVAILABLE,
    apply_optimizations,
    pytorch_sam_relpos_chunked_attn,
    resolve_backend,
    triton_rmsnorm,
    triton_sam_relpos_flash_attn,
)


class _DummyExpert(nn.Module):
    def __init__(self, dim: int, scale: float) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            self.proj.weight.fill_(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class DeepseekV2MoE(nn.Module):
    """Minimal stand-in matching the moe_infer interface for unit testing."""

    def __init__(self, num_experts: int = 8, dim: int = 16) -> None:
        super().__init__()
        self.ep_size = 1
        self.ep_rank = 0
        self.experts_per_rank = num_experts
        self.experts = nn.ModuleList(
            [_DummyExpert(dim, 0.1 * (i + 1)) for i in range(num_experts)]
        )

    @torch.no_grad()
    def moe_infer(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weight: torch.Tensor,
    ) -> torch.Tensor:
        cnts = topk_ids.new_zeros((topk_ids.shape[0], len(self.experts)))
        cnts.scatter_(1, topk_ids, 1)
        tokens_per_expert = cnts.sum(dim=0)
        idxs = topk_ids.view(-1).argsort()
        sorted_tokens = x[idxs // topk_ids.shape[1]]
        tokens_per_expert_np = tokens_per_expert.cpu().numpy()

        outputs = []
        start_idx = 0
        for i, num_tokens in enumerate(tokens_per_expert_np):
            end_idx = start_idx + int(num_tokens)
            if num_tokens == 0:
                continue
            outputs.append(self.experts[i](sorted_tokens[start_idx:end_idx]))
            start_idx = end_idx

        outs = torch.cat(outputs, dim=0)
        new_x = torch.empty_like(outs)
        new_x[idxs] = outs
        return (
            new_x.view(*topk_ids.shape, -1)
            .type(topk_weight.dtype)
            .mul_(topk_weight.unsqueeze(dim=-1))
            .sum(dim=1)
            .type(new_x.dtype)
        )


class DeepseekV2RMSNorm(nn.Module):
    def __init__(self, hidden_size: int = 64, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class TestOpsOpt(unittest.TestCase):
    def test_resolve_backend(self) -> None:
        self.assertEqual(resolve_backend("none"), "none")
        self.assertEqual(resolve_backend("pytorch"), "pytorch")
        expected_auto = "triton" if TRITON_AVAILABLE else "pytorch"
        self.assertEqual(resolve_backend("auto"), expected_auto)
        with self.assertRaises(ValueError):
            resolve_backend("invalid")

    def test_pytorch_sam_relpos_chunked_cpu(self) -> None:
        torch.manual_seed(0)
        B, H, H_s, W_s, D = 1, 4, 8, 8, 32
        N = H_s * W_s
        q = torch.randn(B, H, N, D)
        k = torch.randn(B, H, N, D)
        v = torch.randn(B, H, N, D)
        rel_h = torch.randn(B, H, N, H_s, 1) * 0.2
        rel_w = torch.randn(B, H, N, 1, W_s) * 0.2

        ref = F.scaled_dot_product_attention(
            q, k, v, attn_mask=(rel_h + rel_w).view(B, H, N, N)
        )
        out = pytorch_sam_relpos_chunked_attn(
            q, k, v, rel_h, rel_w, H_s, W_s, chunk_size=16
        )
        self.assertLess((out - ref).abs().max().item(), 1e-5)

    def test_moe_fast_decode_equivalence(self) -> None:
        torch.manual_seed(0)
        moe = DeepseekV2MoE(num_experts=8, dim=16)
        x = torch.randn(1, 16)
        topk_ids = torch.tensor([[5, 1, 7, 2]], dtype=torch.long)
        topk_weight = torch.tensor([[0.4, 0.3, 0.2, 0.1]], dtype=torch.float32)

        ref = moe.moe_infer(x, topk_ids, topk_weight)
        stats = apply_optimizations(moe, backend="pytorch")
        self.assertEqual(stats["moe_patched"], 1)
        out = moe.moe_infer(x, topk_ids, topk_weight)
        self.assertTrue(torch.allclose(out, ref, atol=1e-6))

    def test_fused_rmsnorm_patch(self) -> None:
        torch.manual_seed(0)
        norm = DeepseekV2RMSNorm(hidden_size=64)
        with torch.no_grad():
            norm.weight.copy_(torch.randn(64))
        x = torch.randn(1, 4, 64)
        ref = norm(x)
        stats = apply_optimizations(norm, backend="pytorch")
        self.assertEqual(stats["rmsnorm_patched"], 1)
        out = norm(x)
        self.assertTrue(torch.allclose(out, ref, atol=1e-5))

    @unittest.skipUnless(
        torch.cuda.is_available() and TRITON_AVAILABLE,
        "Requires CUDA and Triton",
    )
    def test_triton_sam_relpos_flash_attn_cuda(self) -> None:
        device = "cuda"
        dtype = torch.bfloat16
        for H_s, W_s, B, H, D in [(14, 14, 4, 12, 64), (64, 64, 1, 12, 64)]:
            N = H_s * W_s
            torch.manual_seed(42)
            q = torch.randn(B, H, N, D, device=device, dtype=dtype)
            k = torch.randn(B, H, N, D, device=device, dtype=dtype)
            v = torch.randn(B, H, N, D, device=device, dtype=dtype)
            rel_h = torch.randn(B, H, N, H_s, 1, device=device, dtype=dtype) * 0.2
            rel_w = torch.randn(B, H, N, 1, W_s, device=device, dtype=dtype) * 0.2

            ref = F.scaled_dot_product_attention(
                q, k, v, attn_mask=(rel_h + rel_w).view(B, H, N, N)
            )
            out = triton_sam_relpos_flash_attn(
                q.view(B * H, N, D),
                k.view(B * H, N, D),
                v.view(B * H, N, D),
                rel_h.view(B * H, N, H_s),
                rel_w.view(B * H, N, W_s),
                H_s,
                W_s,
            ).view(B, H, N, D)

            max_abs = (out - ref).abs().max().item()
            cos = F.cosine_similarity(
                out.flatten().float(), ref.flatten().float(), dim=0
            ).item()
            self.assertLess(max_abs, 2e-2)
            self.assertGreater(cos, 0.9999)

    @unittest.skipUnless(
        torch.cuda.is_available() and TRITON_AVAILABLE,
        "Requires CUDA and Triton",
    )
    def test_triton_rmsnorm_cuda(self) -> None:
        device = "cuda"
        dtype = torch.bfloat16
        eps = 1e-6
        torch.manual_seed(42)
        w = torch.randn(1280, device=device, dtype=dtype)
        x = torch.randn(1, 16, 1280, device=device, dtype=dtype)
        xf = x.to(torch.float32)
        ref = w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(dtype)
        out = triton_rmsnorm(x, w, eps)
        self.assertLess((out - ref).abs().max().item(), 2e-2)


if __name__ == "__main__":
    unittest.main()
