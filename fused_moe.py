"""Fused MoE operators (BF16/FP16 & bitsandbytes 4-bit NF4) for DeepseekV2MoE.

Eliminates per-layer GPU->CPU synchronization (topk_ids.tolist()) and collapses
`top_k * 3` separate nn.Linear / Linear4bit launches per MoE layer into 2 fused
Triton kernels (gate_up + SiLU, then down + weighted sum) with zero extra VRAM
overhead. Both paths are 100% CUDA-Graph capturable for small decode batches.
"""

from __future__ import annotations

import gc
import types
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    TRITON_AVAILABLE = False


# =============================================================================
# 1. Triton Kernels: BF16/FP16 Fused MoE
# =============================================================================

if TRITON_AVAILABLE:

    @triton.jit
    def _fused_moe_bf16_gate_up_silu_kernel(
        X_ptr,
        W13_ptr,
        TopK_ids_ptr,
        Inter_ptr,
        stride_x_t,
        stride_w_e,
        stride_w_n,
        stride_i_tk,
        H: tl.constexpr,
        I: tl.constexpr,
        TOP_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        tk = tl.program_id(0)
        pid_n = tl.program_id(1)

        t = tk // TOP_K
        eid = tl.load(TopK_ids_ptr + tk).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < I

        acc_g = tl.zeros([BLOCK_N], dtype=tl.float32)
        acc_u = tl.zeros([BLOCK_N], dtype=tl.float32)

        w_base_g = W13_ptr + eid * stride_w_e + offs_n[:, None] * stride_w_n
        w_base_u = W13_ptr + eid * stride_w_e + (I + offs_n[:, None]) * stride_w_n
        x_base = X_ptr + t * stride_x_t

        for kb in range(0, H, BLOCK_K):
            offs_k = kb + tl.arange(0, BLOCK_K)
            mask_k = offs_k < H
            x_vec = tl.load(x_base + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            mask_nk = mask_n[:, None] & mask_k[None, :]
            w_g = tl.load(w_base_g + offs_k[None, :], mask=mask_nk, other=0.0).to(tl.float32)
            w_u = tl.load(w_base_u + offs_k[None, :], mask=mask_nk, other=0.0).to(tl.float32)
            acc_g += tl.sum(w_g * x_vec[None, :], axis=1)
            acc_u += tl.sum(w_u * x_vec[None, :], axis=1)

        out = (acc_g * tl.sigmoid(acc_g)) * acc_u
        tl.store(
            Inter_ptr + tk * stride_i_tk + offs_n,
            out.to(Inter_ptr.dtype.element_ty),
            mask=mask_n,
        )

    @triton.jit
    def _fused_moe_bf16_down_sum_kernel(
        Inter_ptr,
        W2_ptr,
        TopK_ids_ptr,
        TopK_w_ptr,
        Out_ptr,
        stride_i_tk,
        stride_w2_e,
        stride_w2_n,
        stride_o_t,
        H: tl.constexpr,
        I: tl.constexpr,
        TOP_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        t = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < H

        acc_total = tl.zeros([BLOCK_N], dtype=tl.float32)

        for k_slot in tl.static_range(0, TOP_K):
            tk = t * TOP_K + k_slot
            eid = tl.load(TopK_ids_ptr + tk).to(tl.int64)
            rw = tl.load(TopK_w_ptr + tk).to(tl.float32)

            acc_e = tl.zeros([BLOCK_N], dtype=tl.float32)
            w2_base = W2_ptr + eid * stride_w2_e + offs_n[:, None] * stride_w2_n
            i_base = Inter_ptr + tk * stride_i_tk

            for kb in range(0, I, BLOCK_K):
                offs_k = kb + tl.arange(0, BLOCK_K)
                mask_k = offs_k < I
                iv = tl.load(i_base + offs_k, mask=mask_k, other=0.0).to(tl.float32)
                w2 = tl.load(
                    w2_base + offs_k[None, :],
                    mask=mask_n[:, None] & mask_k[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc_e += tl.sum(w2 * iv[None, :], axis=1)

            acc_total += rw * acc_e

        tl.store(
            Out_ptr + t * stride_o_t + offs_n,
            acc_total.to(Out_ptr.dtype.element_ty),
            mask=mask_n,
        )

    # =========================================================================
    # 2. Triton Kernels: 4-bit NF4 (blocksize=64) Fused MoE
    # =========================================================================

    @triton.jit
    def _fused_moe_nf4_gate_up_silu_kernel(
        X_ptr,
        Wg_q_ptr,
        Wg_s_ptr,
        Wu_q_ptr,
        Wu_s_ptr,
        Code_ptr,
        TopK_ids_ptr,
        Inter_ptr,
        stride_x_t,
        stride_q_e,
        stride_q_n,
        stride_s_e,
        stride_s_n,
        stride_i_tk,
        H_BLOCKS: tl.constexpr,
        I: tl.constexpr,
        TOP_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        tk = tl.program_id(0)
        pid_n = tl.program_id(1)

        t = tk // TOP_K
        eid = tl.load(TopK_ids_ptr + tk).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < I
        offs_b = tl.arange(0, 32)

        acc_g = tl.zeros([BLOCK_N], dtype=tl.float32)
        acc_u = tl.zeros([BLOCK_N], dtype=tl.float32)

        x_base = X_ptr + t * stride_x_t
        wg_q_base = Wg_q_ptr + eid * stride_q_e + offs_n[:, None] * stride_q_n
        wu_q_base = Wu_q_ptr + eid * stride_q_e + offs_n[:, None] * stride_q_n
        wg_s_base = Wg_s_ptr + eid * stride_s_e + offs_n * stride_s_n
        wu_s_base = Wu_s_ptr + eid * stride_s_e + offs_n * stride_s_n

        for kb in range(0, H_BLOCKS):
            x_even = tl.load(x_base + kb * 64 + 2 * offs_b).to(tl.float32)
            x_odd = tl.load(x_base + kb * 64 + 2 * offs_b + 1).to(tl.float32)

            bg = tl.load(wg_q_base + kb * 32 + offs_b[None, :], mask=mask_n[:, None], other=0)
            sg = tl.load(wg_s_base + kb, mask=mask_n, other=0.0).to(tl.float32)
            wg_hi = tl.load(Code_ptr + (bg >> 4).to(tl.int32))
            wg_lo = tl.load(Code_ptr + (bg & 0x0F).to(tl.int32))
            acc_g += sg * tl.sum(wg_hi * x_even[None, :] + wg_lo * x_odd[None, :], axis=1)

            bu = tl.load(wu_q_base + kb * 32 + offs_b[None, :], mask=mask_n[:, None], other=0)
            su = tl.load(wu_s_base + kb, mask=mask_n, other=0.0).to(tl.float32)
            wu_hi = tl.load(Code_ptr + (bu >> 4).to(tl.int32))
            wu_lo = tl.load(Code_ptr + (bu & 0x0F).to(tl.int32))
            acc_u += su * tl.sum(wu_hi * x_even[None, :] + wu_lo * x_odd[None, :], axis=1)

        out = (acc_g * tl.sigmoid(acc_g)) * acc_u
        tl.store(
            Inter_ptr + tk * stride_i_tk + offs_n,
            out.to(Inter_ptr.dtype.element_ty),
            mask=mask_n,
        )

    @triton.jit
    def _fused_moe_nf4_down_sum_kernel(
        Inter_ptr,
        Wd_q_ptr,
        Wd_s_ptr,
        Code_ptr,
        TopK_ids_ptr,
        TopK_w_ptr,
        Out_ptr,
        stride_i_tk,
        stride_q_e,
        stride_q_n,
        stride_s_e,
        stride_s_n,
        stride_o_t,
        I_BLOCKS: tl.constexpr,
        H: tl.constexpr,
        TOP_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        t = tl.program_id(0)
        pid_n = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < H
        offs_b = tl.arange(0, 32)

        acc_total = tl.zeros([BLOCK_N], dtype=tl.float32)

        for k_slot in tl.static_range(0, TOP_K):
            tk = t * TOP_K + k_slot
            eid = tl.load(TopK_ids_ptr + tk).to(tl.int64)
            rw = tl.load(TopK_w_ptr + tk).to(tl.float32)

            acc_e = tl.zeros([BLOCK_N], dtype=tl.float32)
            i_base = Inter_ptr + tk * stride_i_tk
            wd_q_base = Wd_q_ptr + eid * stride_q_e + offs_n[:, None] * stride_q_n
            wd_s_base = Wd_s_ptr + eid * stride_s_e + offs_n * stride_s_n

            for kb in range(0, I_BLOCKS):
                i_even = tl.load(i_base + kb * 64 + 2 * offs_b).to(tl.float32)
                i_odd = tl.load(i_base + kb * 64 + 2 * offs_b + 1).to(tl.float32)

                bd = tl.load(wd_q_base + kb * 32 + offs_b[None, :], mask=mask_n[:, None], other=0)
                sd = tl.load(wd_s_base + kb, mask=mask_n, other=0.0).to(tl.float32)
                wd_hi = tl.load(Code_ptr + (bd >> 4).to(tl.int32))
                wd_lo = tl.load(Code_ptr + (bd & 0x0F).to(tl.int32))
                acc_e += sd * tl.sum(wd_hi * i_even[None, :] + wd_lo * i_odd[None, :], axis=1)

            acc_total += rw * acc_e

        tl.store(
            Out_ptr + t * stride_o_t + offs_n,
            acc_total.to(Out_ptr.dtype.element_ty),
            mask=mask_n,
        )


# =============================================================================
# 3. Python Wrappers & Packing Helpers
# =============================================================================


def fused_moe_bf16_decode(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weight: torch.Tensor,
    use_triton: bool = True,
) -> torch.Tensor:
    """Zero-CPU-sync Fused MoE forward for small decode batches (T <= 8)."""
    T, H = x.shape
    top_k = topk_ids.shape[1]
    I = w2.shape[2]

    if use_triton and TRITON_AVAILABLE and x.is_cuda:
        x_c = x.contiguous()
        ids_c = topk_ids.contiguous()
        w_c = topk_weight.contiguous()
        inter = torch.empty((T * top_k, I), device=x.device, dtype=x.dtype)
        out = torch.empty((T, H), device=x.device, dtype=x.dtype)

        BLOCK_N = 16
        BLOCK_K = 64
        _fused_moe_bf16_gate_up_silu_kernel[(T * top_k, triton.cdiv(I, BLOCK_N))](
            x_c,
            w13,
            ids_c,
            inter,
            x_c.stride(0),
            w13.stride(0),
            w13.stride(1),
            inter.stride(0),
            H=H,
            I=I,
            TOP_K=top_k,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            num_warps=4,
            num_stages=2,
        )
        _fused_moe_bf16_down_sum_kernel[(T, triton.cdiv(H, BLOCK_N))](
            inter,
            w2,
            ids_c,
            w_c,
            out,
            inter.stride(0),
            w2.stride(0),
            w2.stride(1),
            out.stride(0),
            H=H,
            I=I,
            TOP_K=top_k,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            num_warps=4,
            num_stages=2,
        )
        return out

    # Zero-CPU-sync PyTorch fallback (also CUDA-Graph capturable)
    flat_ids = topk_ids.reshape(-1)
    x_rep = x.unsqueeze(1).expand(T, top_k, H).reshape(T * top_k, H, 1)
    w13_sel = w13.index_select(0, flat_ids)
    gu = torch.bmm(w13_sel, x_rep).squeeze(-1)
    gate, up = gu.chunk(2, dim=-1)
    inter = (F.silu(gate) * up).unsqueeze(-1)
    w2_sel = w2.index_select(0, flat_ids)
    outs = torch.bmm(w2_sel, inter).squeeze(-1).view(T, top_k, H)
    return (outs.to(topk_weight.dtype) * topk_weight.unsqueeze(-1)).sum(dim=1).to(x.dtype)


def fused_moe_nf4_decode(
    x: torch.Tensor,
    wg_q: torch.Tensor,
    wg_s: torch.Tensor,
    wu_q: torch.Tensor,
    wu_s: torch.Tensor,
    wd_q: torch.Tensor,
    wd_s: torch.Tensor,
    nf4_code: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weight: torch.Tensor,
) -> torch.Tensor:
    """Zero-CPU-sync Triton Fused 4-bit NF4 MoE forward for small decode batches."""
    T, H = x.shape
    top_k = topk_ids.shape[1]
    I = wg_q.shape[1]

    x_c = x.contiguous()
    ids_c = topk_ids.contiguous()
    w_c = topk_weight.contiguous()
    inter = torch.empty((T * top_k, I), device=x.device, dtype=x.dtype)
    out = torch.empty((T, H), device=x.device, dtype=x.dtype)

    BLOCK_N = 16
    _fused_moe_nf4_gate_up_silu_kernel[(T * top_k, triton.cdiv(I, BLOCK_N))](
        x_c,
        wg_q,
        wg_s,
        wu_q,
        wu_s,
        nf4_code,
        ids_c,
        inter,
        x_c.stride(0),
        wg_q.stride(0),
        wg_q.stride(1),
        wg_s.stride(0),
        wg_s.stride(1),
        inter.stride(0),
        H_BLOCKS=H // 64,
        I=I,
        TOP_K=top_k,
        BLOCK_N=BLOCK_N,
        num_warps=4,
        num_stages=2,
    )
    _fused_moe_nf4_down_sum_kernel[(T, triton.cdiv(H, BLOCK_N))](
        inter,
        wd_q,
        wd_s,
        nf4_code,
        ids_c,
        w_c,
        out,
        inter.stride(0),
        wd_q.stride(0),
        wd_q.stride(1),
        wd_s.stride(0),
        wd_s.stride(1),
        out.stride(0),
        I_BLOCKS=I // 64,
        H=H,
        TOP_K=top_k,
        BLOCK_N=BLOCK_N,
        num_warps=4,
        num_stages=2,
    )
    return out


def _dequant_nf4_2d(
    w_q: torch.Tensor, w_s: torch.Tensor, nf4_code: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """Dequantize a single packed NF4 weight [N, K//2] + absmax [N, K//64] to [N, K]."""
    N, half_K = w_q.shape
    K = half_K * 2
    hi = nf4_code[(w_q >> 4).to(torch.int64)]
    lo = nf4_code[(w_q & 0x0F).to(torch.int64)]
    w = torch.stack((hi, lo), dim=-1).view(N, K // 64, 64)
    return (w * w_s.to(torch.float32).unsqueeze(-1)).view(N, K).to(dtype)


def _extract_bnb_nf4_weight(linear: nn.Module):
    """Extract (q_uint8 [N, K//2], absmax_fp16 [N, K//64], code_fp32 [16]) from Linear4bit."""
    import bitsandbytes.functional as bnb_F

    qs = linear.weight.quant_state
    if qs is None or qs.quant_type != "nf4" or qs.blocksize != 64:
        return None
    N, K = qs.shape
    if K % 64 != 0:
        return None
    q_u8 = linear.weight.data.view(N, K // 2).contiguous()
    if qs.nested:
        absmax = bnb_F.dequantize_blockwise(qs.absmax, qs.state2) + qs.offset
    else:
        absmax = qs.absmax
    absmax_fp16 = absmax.view(N, K // 64).to(torch.float16).contiguous()
    code_fp32 = qs.code.to(torch.float32).contiguous()
    return q_u8, absmax_fp16, code_fp32


def _is_bnb_nf4_linear(mod: nn.Module) -> bool:
    return (
        mod.__class__.__name__ == "Linear4bit"
        and hasattr(mod, "weight")
        and getattr(mod.weight, "quant_state", None) is not None
        and getattr(mod.weight.quant_state, "quant_type", None) == "nf4"
        and getattr(mod.weight.quant_state, "blocksize", None) == 64
    )


def pack_and_patch_moe(mod: nn.Module, use_triton: bool = True) -> Optional[str]:
    """Pack a DeepseekV2MoE module's 64 experts in-place and patch moe_infer.

    Returns:
        "bf16_fused" | "nf4_fused" | None (if unsupported, caller keeps fallback).
    """
    if getattr(mod, "ep_size", 1) != 1 or not hasattr(mod, "experts") or len(mod.experts) == 0:
        return None

    first = mod.experts[0]
    if not (hasattr(first, "gate_proj") and hasattr(first, "up_proj") and hasattr(first, "down_proj")):
        return None

    # Path A: 4-bit NF4 (bitsandbytes Linear4bit) + Triton
    if use_triton and TRITON_AVAILABLE and _is_bnb_nf4_linear(first.gate_proj):
        wg_qs, wg_ss = [], []
        wu_qs, wu_ss = [], []
        wd_qs, wd_ss = [], []
        code_ref = None
        for exp in mod.experts:
            g = _extract_bnb_nf4_weight(exp.gate_proj)
            u = _extract_bnb_nf4_weight(exp.up_proj)
            d = _extract_bnb_nf4_weight(exp.down_proj)
            if g is None or u is None or d is None:
                return None
            wg_qs.append(g[0])
            wg_ss.append(g[1])
            wu_qs.append(u[0])
            wu_ss.append(u[1])
            wd_qs.append(d[0])
            wd_ss.append(d[1])
            if code_ref is None:
                code_ref = g[2]

        mod._fused_wg_q = torch.stack(wg_qs, dim=0).contiguous()
        mod._fused_wg_s = torch.stack(wg_ss, dim=0).contiguous()
        mod._fused_wu_q = torch.stack(wu_qs, dim=0).contiguous()
        mod._fused_wu_s = torch.stack(wu_ss, dim=0).contiguous()
        mod._fused_wd_q = torch.stack(wd_qs, dim=0).contiguous()
        mod._fused_wd_s = torch.stack(wd_ss, dim=0).contiguous()
        mod._fused_nf4_code = code_ref
        mod._fused_num_experts = len(mod.experts)

        # Free original per-expert Linear4bit weights to keep VRAM neutral
        del wg_qs, wg_ss, wu_qs, wu_ss, wd_qs, wd_ss
        mod.experts = nn.ModuleList()
        gc.collect()

        @torch.no_grad()
        def _nf4_fused_moe_infer(
            self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weight: torch.Tensor
        ) -> torch.Tensor:
            T = x.shape[0]
            if T <= 8 and x.is_cuda:
                return fused_moe_nf4_decode(
                    x,
                    self._fused_wg_q,
                    self._fused_wg_s,
                    self._fused_wu_q,
                    self._fused_wu_s,
                    self._fused_wd_q,
                    self._fused_wd_s,
                    self._fused_nf4_code,
                    topk_ids,
                    topk_weight,
                )
            # Prefill path: grouped per-expert dequant + BF16 GEMM (no persistent extra VRAM)
            tokens_per_expert = (
                torch.bincount(topk_ids.view(-1), minlength=self._fused_num_experts).cpu().numpy()
            )
            idxs = topk_ids.view(-1).argsort()
            sorted_tokens = x[idxs // topk_ids.shape[1]]
            outputs = []
            start_idx = 0
            for eid, num_tokens in enumerate(tokens_per_expert):
                num_tokens = int(num_tokens)
                if num_tokens == 0:
                    continue
                end_idx = start_idx + num_tokens
                toks = sorted_tokens[start_idx:end_idx]
                wg = _dequant_nf4_2d(self._fused_wg_q[eid], self._fused_wg_s[eid], self._fused_nf4_code, x.dtype)
                wu = _dequant_nf4_2d(self._fused_wu_q[eid], self._fused_wu_s[eid], self._fused_nf4_code, x.dtype)
                inter = F.silu(F.linear(toks, wg)) * F.linear(toks, wu)
                wd = _dequant_nf4_2d(self._fused_wd_q[eid], self._fused_wd_s[eid], self._fused_nf4_code, x.dtype)
                outputs.append(F.linear(inter, wd))
                start_idx = end_idx
            outs = torch.cat(outputs, dim=0)
            new_x = torch.empty_like(outs)
            new_x[idxs] = outs
            return (
                new_x.view(*topk_ids.shape, -1)
                .type(topk_weight.dtype)
                .mul_(topk_weight.unsqueeze(-1))
                .sum(dim=1)
                .type(x.dtype)
            )

        mod.moe_infer = types.MethodType(_nf4_fused_moe_infer, mod)
        return "nf4_fused"

    # Path B: Standard dense nn.Linear (BF16 / FP16 / FP32)
    if (
        isinstance(first.gate_proj, nn.Linear)
        and first.gate_proj.bias is None
        and first.up_proj.bias is None
        and first.down_proj.bias is None
    ):
        w13 = torch.stack(
            [torch.cat((exp.gate_proj.weight.data, exp.up_proj.weight.data), dim=0) for exp in mod.experts],
            dim=0,
        ).contiguous()
        w2 = torch.stack([exp.down_proj.weight.data for exp in mod.experts], dim=0).contiguous()
        mod._fused_w13 = w13
        mod._fused_w2 = w2
        mod._fused_num_experts = len(mod.experts)
        mod._fused_use_triton = use_triton

        # Free original per-expert nn.Linear weights to keep VRAM neutral
        mod.experts = nn.ModuleList()
        gc.collect()

        @torch.no_grad()
        def _bf16_fused_moe_infer(
            self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weight: torch.Tensor
        ) -> torch.Tensor:
            T = x.shape[0]
            if T <= 8:
                return fused_moe_bf16_decode(
                    x,
                    self._fused_w13,
                    self._fused_w2,
                    topk_ids,
                    topk_weight,
                    use_triton=self._fused_use_triton,
                )
            # Prefill path: grouped per-expert fused gate_up + down GEMM
            tokens_per_expert = (
                torch.bincount(topk_ids.view(-1), minlength=self._fused_num_experts).cpu().numpy()
            )
            idxs = topk_ids.view(-1).argsort()
            sorted_tokens = x[idxs // topk_ids.shape[1]]
            outputs = []
            start_idx = 0
            for eid, num_tokens in enumerate(tokens_per_expert):
                num_tokens = int(num_tokens)
                if num_tokens == 0:
                    continue
                end_idx = start_idx + num_tokens
                toks = sorted_tokens[start_idx:end_idx]
                gu = F.linear(toks, self._fused_w13[eid])
                gate, up = gu.chunk(2, dim=-1)
                inter = F.silu(gate) * up
                outputs.append(F.linear(inter, self._fused_w2[eid]))
                start_idx = end_idx
            outs = torch.cat(outputs, dim=0)
            new_x = torch.empty_like(outs)
            new_x[idxs] = outs
            return (
                new_x.view(*topk_ids.shape, -1)
                .type(topk_weight.dtype)
                .mul_(topk_weight.unsqueeze(-1))
                .sum(dim=1)
                .type(x.dtype)
            )

        mod.moe_infer = types.MethodType(_bf16_fused_moe_infer, mod)
        return "bf16_fused"

    return None
