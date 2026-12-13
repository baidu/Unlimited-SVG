"""Custom Triton & PyTorch operator optimizations for baidu/Unlimited-SVG.

Targets the 3 measured bottlenecks on RTX 4060 (8GB VRAM, SM 8.9):
1. SAM ViT-B decomposed relative-position global attention (deepencoder.Attention):
   Eliminates the 6.0 GB [B, 12, 16384, 16384] attn_bias materialization via a fused
   Triton FlashAttention kernel (or Q-chunked PyTorch SDPA fallback).
2. LLM MHA attention (LlamaAttention forced to eager in modeling_deepseekv2.py):
   Switches to PyTorch Flash/MemEfficient SDPA with zero-mask fast paths for bsz=1
   prefill & decode, plus a fused Triton RMSNorm kernel for DeepseekV2RMSNorm.
3. DeepSeek-V2 MoE single-token decode (DeepseekV2MoE.moe_infer):
   Eliminates per-layer (1, 64) scatter/argsort + 64-expert Python loop on q_len=1.
"""

from __future__ import annotations

import types
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from flash_decode import triton_flash_decode
from fused_moe import pack_and_patch_moe

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    TRITON_AVAILABLE = False


# =============================================================================
# 1. SAM Decomposed Relative-Position FlashAttention (Triton + PyTorch Fallback)
# =============================================================================

if TRITON_AVAILABLE:

    @triton.jit
    def _sam_relpos_flash_attn_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        RelH_ptr,
        RelW_ptr,
        Out_ptr,
        stride_q_bh,
        stride_q_n,
        stride_q_d,
        stride_k_bh,
        stride_k_n,
        stride_k_d,
        stride_v_bh,
        stride_v_n,
        stride_v_d,
        stride_rh_bh,
        stride_rh_n,
        stride_rh_h,
        stride_rw_bh,
        stride_rw_n,
        stride_rw_w,
        stride_o_bh,
        stride_o_n,
        stride_o_d,
        N,
        H_s,
        W_s,
        sm_scale,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_m = offs_m < N

        q_ptrs = (
            Q_ptr
            + pid_bh * stride_q_bh
            + offs_m[:, None] * stride_q_n
            + offs_d[None, :] * stride_q_d
        )
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        LOG2E: tl.constexpr = 1.4426950408889634
        qk_scale = sm_scale * LOG2E

        rh_base = RelH_ptr + pid_bh * stride_rh_bh + offs_m[:, None] * stride_rh_n
        rw_base = RelW_ptr + pid_bh * stride_rw_bh + offs_m[:, None] * stride_rw_n

        for start_n in range(0, N, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < N

            k_ptrs = (
                K_ptr
                + pid_bh * stride_k_bh
                + offs_n[:, None] * stride_k_n
                + offs_d[None, :] * stride_k_d
            )
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)

            # Compute scaled QK^T in FP32 (in log2 domain)
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * qk_scale

            # On-the-fly decomposed 2D relative position bias (zero HBM materialization)
            k_y = tl.minimum(offs_n // W_s, H_s - 1)
            k_x = offs_n % W_s
            mask_mn = mask_m[:, None] & mask_n[None, :]
            rh = tl.load(rh_base + k_y[None, :] * stride_rh_h, mask=mask_mn, other=0.0).to(tl.float32)
            rw = tl.load(rw_base + k_x[None, :] * stride_rw_w, mask=mask_mn, other=0.0).to(tl.float32)

            qk = qk + (rh + rw) * LOG2E
            qk = tl.where(mask_n[None, :], qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            v_ptrs = (
                V_ptr
                + pid_bh * stride_v_bh
                + offs_n[:, None] * stride_v_n
                + offs_d[None, :] * stride_v_d
            )
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)
            acc = tl.dot(p.to(v.dtype), v, acc=acc)
            m_i = m_ij

        acc = acc / l_i[:, None]
        o_ptrs = (
            Out_ptr
            + pid_bh * stride_o_bh
            + offs_m[:, None] * stride_o_n
            + offs_d[None, :] * stride_o_d
        )
        tl.store(o_ptrs, acc.to(Out_ptr.dtype.element_ty), mask=mask_m[:, None])

    @triton.jit
    def _sam_relpos_flash_attn_aligned_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        RelH_ptr,
        RelW_ptr,
        Out_ptr,
        stride_q_bh,
        stride_q_n,
        stride_q_d,
        stride_k_bh,
        stride_k_n,
        stride_k_d,
        stride_v_bh,
        stride_v_n,
        stride_v_d,
        stride_rh_bh,
        stride_rh_n,
        stride_rh_h,
        stride_rw_bh,
        stride_rw_n,
        stride_rw_w,
        stride_o_bh,
        stride_o_n,
        stride_o_d,
        N,
        W_s,
        sm_scale,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """Fast path when W_s % BLOCK_N == 0 (e.g. 128x128 and 64x64 global attn).

        Every K tile lies within a single spatial row k_y = start_n // W_s, so:
        - rel_h is a 1D vector [BLOCK_M] (64x fewer HBM loads than 2D gather)
        - rel_w is a contiguous [BLOCK_M, BLOCK_N] slice (100% coalesced loads)
        """
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        offs_n_local = tl.arange(0, BLOCK_N)

        q_ptrs = (
            Q_ptr
            + pid_bh * stride_q_bh
            + offs_m[:, None] * stride_q_n
            + offs_d[None, :] * stride_q_d
        )
        q = tl.load(q_ptrs)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        LOG2E: tl.constexpr = 1.4426950408889634
        qk_scale = sm_scale * LOG2E

        rh_base = RelH_ptr + pid_bh * stride_rh_bh + offs_m * stride_rh_n
        rw_base = RelW_ptr + pid_bh * stride_rw_bh + offs_m[:, None] * stride_rw_n
        k_base = K_ptr + pid_bh * stride_k_bh + offs_d[None, :] * stride_k_d
        v_base = V_ptr + pid_bh * stride_v_bh + offs_d[None, :] * stride_v_d

        for start_n in range(0, N, BLOCK_N):
            offs_n = start_n + offs_n_local
            k = tl.load(k_base + offs_n[:, None] * stride_k_n)

            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * qk_scale

            k_y = start_n // W_s
            k_x_start = start_n - k_y * W_s
            rh = tl.load(rh_base + k_y * stride_rh_h).to(tl.float32)
            rw = tl.load(rw_base + (k_x_start + offs_n_local[None, :]) * stride_rw_w).to(tl.float32)

            qk = qk + (rh[:, None] + rw) * LOG2E

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            v = tl.load(v_base + offs_n[:, None] * stride_v_n)
            acc = tl.dot(p.to(v.dtype), v, acc=acc)
            m_i = m_ij

        acc = acc / l_i[:, None]
        o_ptrs = (
            Out_ptr
            + pid_bh * stride_o_bh
            + offs_m[:, None] * stride_o_n
            + offs_d[None, :] * stride_o_d
        )
        tl.store(o_ptrs, acc.to(Out_ptr.dtype.element_ty))

    @triton.jit
    def _rmsnorm_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        stride_x_row,
        stride_y_row,
        N,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        offs = tl.arange(0, BLOCK_SIZE)
        mask = offs < N

        x = tl.load(X_ptr + row_idx * stride_x_row + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + offs, mask=mask, other=0.0)
        var = tl.sum(x * x, axis=0) / N
        rstd = tl.math.rsqrt(var + eps)
        normed = (x * rstd).to(Y_ptr.dtype.element_ty)
        y = normed * w
        tl.store(Y_ptr + row_idx * stride_y_row + offs, y, mask=mask)


def triton_sam_relpos_flash_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_h: torch.Tensor,
    rel_w: torch.Tensor,
    H_s: int,
    W_s: int,
) -> torch.Tensor:
    """Fused Triton FlashAttention with SAM 2D decomposed relative position bias.

    Args:
        q, k, v: (BH, N, D) contiguous CUDA tensors (BF16/FP16).
        rel_h: (BH, N, H_s) contiguous CUDA tensor.
        rel_w: (BH, N, W_s) contiguous CUDA tensor.
    """
    BH, N, D = q.shape
    assert D in (32, 64, 128), f"Unsupported head_dim={D}"
    orig_dtype = q.dtype
    compute_dtype = torch.bfloat16 if orig_dtype == torch.float32 else orig_dtype
    q = q.to(compute_dtype).contiguous()
    k = k.to(compute_dtype).contiguous()
    v = v.to(compute_dtype).contiguous()
    rel_h = rel_h.to(compute_dtype).contiguous()
    rel_w = rel_w.to(compute_dtype).contiguous()

    out = torch.empty_like(q)
    sm_scale = D ** -0.5

    if W_s % 64 == 0 and N % 128 == 0:
        BLOCK_M = 128
        BLOCK_N = 64
        grid = (N // BLOCK_M, BH)
        _sam_relpos_flash_attn_aligned_kernel[grid](
            q,
            k,
            v,
            rel_h,
            rel_w,
            out,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            rel_h.stride(0),
            rel_h.stride(1),
            rel_h.stride(2),
            rel_w.stride(0),
            rel_w.stride(1),
            rel_w.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            N,
            W_s,
            sm_scale,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            HEAD_DIM=D,
            num_warps=4,
            num_stages=2,
        )
        return out.to(orig_dtype)

    BLOCK_M = 64
    BLOCK_N = 64
    num_warps = 4
    num_stages = 2

    grid = (triton.cdiv(N, BLOCK_M), BH)
    _sam_relpos_flash_attn_kernel[grid](
        q,
        k,
        v,
        rel_h,
        rel_w,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        rel_h.stride(0),
        rel_h.stride(1),
        rel_h.stride(2),
        rel_w.stride(0),
        rel_w.stride(1),
        rel_w.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        N,
        H_s,
        W_s,
        sm_scale,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        HEAD_DIM=D,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out.to(orig_dtype)


def pytorch_sam_relpos_chunked_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_h: torch.Tensor,
    rel_w: torch.Tensor,
    H_s: int,
    W_s: int,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Memory-safe PyTorch fallback: Q-chunked SDPA keeping attn_bias under ~192 MB.

    Args:
        q, k, v: (B, num_heads, N, D)
        rel_h: (B, num_heads, N, H_s, 1)
        rel_w: (B, num_heads, N, 1, W_s)
    """
    B, num_heads, N, _ = q.shape
    if N <= chunk_size:
        attn_bias = (rel_h + rel_w).view(B, num_heads, N, H_s * W_s)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)

    out = torch.empty_like(q)
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        bias_chunk = (rel_h[:, :, start:end] + rel_w[:, :, start:end]).view(
            B, num_heads, end - start, H_s * W_s
        )
        out[:, :, start:end, :] = F.scaled_dot_product_attention(
            q[:, :, start:end, :], k, v, attn_mask=bias_chunk
        )
    return out


def triton_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Fused Triton RMSNorm avoiding intermediate FP32 HBM round-trip."""
    orig_shape = x.shape
    N = orig_shape[-1]
    x_2d = x.reshape(-1, N).contiguous()
    M = x_2d.shape[0]
    y_2d = torch.empty_like(x_2d)
    BLOCK_SIZE = triton.next_power_of_2(N)
    num_warps = 4 if BLOCK_SIZE <= 2048 else 8
    _rmsnorm_kernel[(M,)](
        x_2d,
        weight,
        y_2d,
        x_2d.stride(0),
        y_2d.stride(0),
        N,
        eps,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )
    return y_2d.view(orig_shape)


# =============================================================================
# 2. Runtime Patchers for Unlimited-SVG Submodules
# =============================================================================

def _make_sam_attention_forward(use_triton: bool):
    def _sam_attn_forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, _ = x.shape
        N = H * W
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, B * self.num_heads, N, -1).unbind(0)

        if self.use_rel_pos:
            # Import lazily from module where Attention lives
            mod = __import__(self.__class__.__module__, fromlist=["add_decomposed_rel_pos"])
            rel_h, rel_w = mod.add_decomposed_rel_pos(q, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W))

            if use_triton and q.is_cuda and N > 1024 and q.shape[-1] in (32, 64, 128):
                out = triton_sam_relpos_flash_attn(
                    q, k, v, rel_h.squeeze(-1), rel_w.squeeze(-2), H, W
                )
                out = out.view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
            else:
                q4 = q.view(B, self.num_heads, N, -1)
                k4 = k.view(B, self.num_heads, N, -1)
                v4 = v.view(B, self.num_heads, N, -1)
                rel_h5 = rel_h.view(B, self.num_heads, N, H, 1)
                rel_w5 = rel_w.view(B, self.num_heads, N, 1, W)
                out = pytorch_sam_relpos_chunked_attn(q4, k4, v4, rel_h5, rel_w5, H, W)
                out = out.view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        else:
            q4 = q.view(B, self.num_heads, N, -1)
            k4 = k.view(B, self.num_heads, N, -1)
            v4 = v.view(B, self.num_heads, N, -1)
            out = F.scaled_dot_product_attention(q4, k4, v4)
            out = out.view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)

        return self.proj(out)

    return _sam_attn_forward


def _make_llama_sdpa_forward():
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv

    def _llama_sdpa_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value=None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ):
        if output_attentions:
            return self._orig_forward(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if position_embeddings is None:
            cos, sin = self.rotary_emb(value_states, position_ids)
        else:
            cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        if self.num_key_value_groups > 1:
            key_states = repeat_kv(key_states, self.num_key_value_groups)
            value_states = repeat_kv(value_states, self.num_key_value_groups)

        kv_len = key_states.shape[-2]

        # Unlock Triton Split-K FlashDecoding for dynamic-length Static KV Cache (CUDA Graph safe)
        if (
            bsz == 1
            and q_len == 1
            and TRITON_AVAILABLE
            and query_states.is_cuda
            and getattr(past_key_value, "cur_len_gpu", None) is not None
            and not getattr(past_key_value, "prefill_mode", False)
        ):
            attn_output = triton_flash_decode(
                query_states,
                key_states,
                value_states,
                past_key_value.cur_len_gpu,
                past_key_value.flash_mid_out,
                past_key_value.flash_mid_lse,
                num_splits=8,
            )
        # Unlock FlashAttention / MemEfficient SDPA fast paths for single-sequence inference
        elif bsz == 1 and q_len == 1 and attention_mask is None:
            # Single unpadded decode token attends to all valid cached keys
            attn_output = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=False,
            )
        elif bsz == 1 and q_len == kv_len and attention_mask is None:
            # Standard causal prefill without padding
            attn_output = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                attn_mask=None,
                dropout_p=0.0,
                is_causal=True,
            )
        else:
            causal_mask = attention_mask
            if attention_mask is not None:
                causal_mask = causal_mask[:, :, :, :kv_len]
            if query_states.device.type == "cuda" and causal_mask is not None:
                query_states = query_states.contiguous()
                key_states = key_states.contiguous()
                value_states = value_states.contiguous()
            is_causal = causal_mask is None and q_len > 1
            attn_output = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                attn_mask=causal_mask,
                dropout_p=0.0,
                is_causal=is_causal,
            )

        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, -1)
        attn_output = self.o_proj(attn_output)
        return attn_output, None, past_key_value

    return _llama_sdpa_forward


def _make_moe_fast_infer():
    @torch.no_grad()
    def _fast_moe_infer(self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weight: torch.Tensor) -> torch.Tensor:
        # Fast path for single-token autoregressive decode (ep_size == 1)
        if self.ep_size == 1 and x.shape[0] == 1:
            expert_ids = topk_ids[0].tolist()
            outs = torch.cat([self.experts[eid](x) for eid in expert_ids], dim=0)
            final_out = (
                outs.to(topk_weight.dtype)
                .mul_(topk_weight[0].unsqueeze(-1))
                .sum(dim=0, keepdim=True)
                .to(x.dtype)
            )
            return final_out
        return self._orig_moe_infer(x, topk_ids, topk_weight)

    return _fast_moe_infer


def _make_fused_rmsnorm_forward():
    has_native_rms_norm = hasattr(F, "rms_norm")

    def _fused_rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if has_native_rms_norm:
            return F.rms_norm(
                hidden_states,
                (hidden_states.shape[-1],),
                self.weight,
                self.variance_epsilon,
            )
        return self._orig_forward(hidden_states)

    return _fused_rmsnorm_forward


def resolve_backend(backend: str) -> str:
    if backend == "none":
        return "none"
    if backend == "triton":
        if not TRITON_AVAILABLE:
            raise RuntimeError("Requested --opt-backend triton, but triton is not installed.")
        return "triton"
    if backend == "pytorch":
        return "pytorch"
    if backend == "auto":
        return "triton" if TRITON_AVAILABLE else "pytorch"
    raise ValueError(f"Unknown backend: {backend}")


def apply_optimizations(model: nn.Module, backend: str = "auto") -> Dict[str, int | str]:
    """Patch Unlimited-SVG modules in-place at runtime without modifying cached files."""
    resolved = resolve_backend(backend)
    stats: Dict[str, int | str] = {
        "backend": resolved,
        "sam_attn_patched": 0,
        "llm_sdpa_patched": 0,
        "moe_patched": 0,
        "moe_mode": "none",
        "rmsnorm_patched": 0,
    }
    if resolved == "none":
        return stats

    use_triton = resolved == "triton"
    sam_fwd = _make_sam_attention_forward(use_triton=use_triton)
    llama_sdpa_fwd = _make_llama_sdpa_forward()
    moe_fast_infer = _make_moe_fast_infer()
    rmsnorm_fwd = _make_fused_rmsnorm_forward()

    for mod in model.modules():
        cls_name = mod.__class__.__name__

        # 1. SAM ViT-B Attention (deepencoder.Attention)
        if cls_name == "Attention" and hasattr(mod, "use_rel_pos") and hasattr(mod, "qkv"):
            if not hasattr(mod, "_orig_forward"):
                mod._orig_forward = mod.forward
            mod.forward = types.MethodType(sam_fwd, mod)
            stats["sam_attn_patched"] += 1

        # 2. LLM MHA Attention (LlamaAttention)
        elif cls_name == "LlamaAttention" and hasattr(mod, "q_proj") and hasattr(mod, "o_proj"):
            if not hasattr(mod, "_orig_forward"):
                mod._orig_forward = mod.forward
            mod.forward = types.MethodType(llama_sdpa_fwd, mod)
            stats["llm_sdpa_patched"] += 1

        # 3. DeepSeek-V2 MoE fused decode (BF16 / 4-bit NF4) with fallback
        elif cls_name == "DeepseekV2MoE" and hasattr(mod, "moe_infer"):
            if not hasattr(mod, "_orig_moe_infer"):
                mod._orig_moe_infer = mod.moe_infer
            fused_mode = pack_and_patch_moe(mod, use_triton=use_triton)
            if fused_mode is not None:
                stats["moe_mode"] = fused_mode
            else:
                mod.moe_infer = types.MethodType(moe_fast_infer, mod)
                stats["moe_mode"] = "python_topk"
            stats["moe_patched"] += 1

        # 4. Native C++ Fused RMSNorm (DeepseekV2RMSNorm)
        elif cls_name == "DeepseekV2RMSNorm" and hasattr(mod, "variance_epsilon"):
            if not hasattr(mod, "_orig_forward"):
                mod._orig_forward = mod.forward
            mod.forward = types.MethodType(rmsnorm_fwd, mod)
            stats["rmsnorm_patched"] += 1

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return stats
