"""Triton Split-K FlashDecoding for dynamic-length Static KV Cache (CUDA-Graph safe).

Reads `seq_len` from a 1-element GPU tensor (`cur_len_ptr`) inside the kernel so
a single CUDA Graph covers the entire generation without bucket re-captures and
without reading padded KV slots beyond `cur_pos`.
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.jit
    def _flash_decode_splitk_stage1(
        Q_ptr,
        K_ptr,
        V_ptr,
        SeqLen_ptr,
        MidOut_ptr,
        MidLse_ptr,
        stride_q_h,
        stride_k_h,
        stride_k_n,
        stride_v_h,
        stride_v_n,
        stride_mo_h,
        stride_mo_s,
        stride_ml_h,
        sm_scale,
        NUM_SPLITS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        h = tl.program_id(0)
        split_id = tl.program_id(1)

        seq_len = tl.load(SeqLen_ptr).to(tl.int32)
        blocks_total = (seq_len + BLOCK_N - 1) // BLOCK_N
        blocks_per_split = (blocks_total + NUM_SPLITS - 1) // NUM_SPLITS
        start_n = split_id * blocks_per_split * BLOCK_N
        end_n = tl.minimum(start_n + blocks_per_split * BLOCK_N, seq_len)

        offs_d = tl.arange(0, HEAD_DIM)
        if start_n >= end_n:
            tl.store(MidLse_ptr + h * stride_ml_h + split_id, -1.0e20)
            tl.store(MidOut_ptr + h * stride_mo_h + split_id * stride_mo_s + offs_d, 0.0)
            return

        q = tl.load(Q_ptr + h * stride_q_h + offs_d).to(tl.float32) * sm_scale
        k_base = K_ptr + h * stride_k_h
        v_base = V_ptr + h * stride_v_h

        m_i = -1.0e20
        l_i = 0.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        for cur_n in range(start_n, end_n, BLOCK_N):
            offs_n = cur_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < end_n

            k = tl.load(
                k_base + offs_n[:, None] * stride_k_n + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
            qk = tl.sum(k * q[None, :], axis=1)
            qk = tl.where(mask_n, qk, -1.0e20)

            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new)

            v = tl.load(
                v_base + offs_n[:, None] * stride_v_n + offs_d[None, :],
                mask=mask_n[:, None],
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            m_i = m_new

        tl.store(MidOut_ptr + h * stride_mo_h + split_id * stride_mo_s + offs_d, acc / l_i)
        tl.store(MidLse_ptr + h * stride_ml_h + split_id, m_i + tl.log(l_i))

    @triton.jit
    def _flash_decode_splitk_stage2(
        MidOut_ptr,
        MidLse_ptr,
        Out_ptr,
        stride_mo_h,
        stride_mo_s,
        stride_ml_h,
        stride_o_h,
        NUM_SPLITS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        h = tl.program_id(0)
        offs_s = tl.arange(0, NUM_SPLITS)
        offs_d = tl.arange(0, HEAD_DIM)

        lse = tl.load(MidLse_ptr + h * stride_ml_h + offs_s)
        m_max = tl.max(lse, axis=0)
        w = tl.exp(lse - m_max)
        w = tl.where(lse > -1.0e19, w, 0.0)
        w_sum = tl.sum(w, axis=0)

        mid_out = tl.load(
            MidOut_ptr + h * stride_mo_h + offs_s[:, None] * stride_mo_s + offs_d[None, :]
        )
        out = tl.sum(w[:, None] * mid_out, axis=0) / w_sum
        tl.store(Out_ptr + h * stride_o_h + offs_d, out.to(Out_ptr.dtype.element_ty))


def triton_flash_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    seq_len_gpu: torch.Tensor,
    mid_out: torch.Tensor,
    mid_lse: torch.Tensor,
    num_splits: int = 8,
) -> torch.Tensor:
    """Split-K FlashDecoding for bsz=1, q_len=1 with dynamic GPU seq_len.

    Args:
        q: `[1, H, 1, D]`
        k_cache: `[1, H, max_len, D]`
        v_cache: `[1, H, max_len, D]`
        seq_len_gpu: 1-element int64/int32 CUDA tensor holding valid KV length (`cur_pos + 1`)
        mid_out: preallocated scratch `[H, num_splits, D]` float32
        mid_lse: preallocated scratch `[H, num_splits]` float32
    """
    _, H, _, D = q.shape
    out = torch.empty_like(q)
    sm_scale = 1.0 / math.sqrt(D)

    _flash_decode_splitk_stage1[(H, num_splits)](
        q,
        k_cache,
        v_cache,
        seq_len_gpu,
        mid_out,
        mid_lse,
        q.stride(1),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(1),
        v_cache.stride(2),
        mid_out.stride(0),
        mid_out.stride(1),
        mid_lse.stride(0),
        sm_scale,
        NUM_SPLITS=num_splits,
        BLOCK_N=64,
        HEAD_DIM=D,
        num_warps=4,
        num_stages=2,
    )
    _flash_decode_splitk_stage2[(H,)](
        mid_out,
        mid_lse,
        out,
        mid_out.stride(0),
        mid_out.stride(1),
        mid_lse.stride(0),
        out.stride(1),
        NUM_SPLITS=num_splits,
        HEAD_DIM=D,
        num_warps=4,
    )
    return out
