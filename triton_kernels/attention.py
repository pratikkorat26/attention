"""
Triton Flash Attention Kernels.

Provides optimized attention implementations for:
- Prefill phase (processing prompt tokens)
- Decode phase (autoregressive token generation)
- KV cache management with RoPE

Features:
- Block pointers (tl.make_block_ptr) for efficient memory access
- Cache eviction policies for L2 optimization
- Tile swizzling for improved cache locality

All kernels support Grouped Query Attention (GQA).
"""

import math
import torch
import triton
import triton.language as tl
from typing import Optional, Tuple


# ============================================================================
#  Helper Functions
# ============================================================================

@triton.jit
def _swizzle_tile(pid, num_m_blocks, GROUP_SIZE: tl.constexpr):
    """Compute swizzled tile index for better L2 cache utilization."""
    num_groups = tl.cdiv(num_m_blocks, GROUP_SIZE)
    group_id = pid // GROUP_SIZE
    first_pid_m = group_id * GROUP_SIZE
    group_size_m = min(num_m_blocks - first_pid_m, GROUP_SIZE)
    pid_m = first_pid_m + (pid % group_size_m)
    return pid_m


# ============================================================================
#  Flash Decode Kernel (Block Pointer Version)
# ============================================================================

@triton.autotune(
    configs=[
        triton.Config({'BLOCK_N': 16}, num_warps=4, num_stages=2),
        triton.Config({'BLOCK_N': 32}, num_warps=4, num_stages=2),
        triton.Config({'BLOCK_N': 64}, num_warps=4, num_stages=2),
    ],
    key=['D', 'Hkv']
)
@triton.jit
def flash_decode_blkptr_kernel(
        Q, K_cache, V_cache, Out, cache_lens,
        stride_q_b, stride_q_h, stride_q_d,
        stride_kc_b, stride_kc_h, stride_kc_t, stride_kc_d,
        stride_vc_b, stride_vc_h, stride_vc_t, stride_vc_d,
        stride_o_b, stride_o_h, stride_o_d,
        sm_scale,
        B: tl.constexpr, Hq: tl.constexpr, Hkv: tl.constexpr,
        MAX_T: tl.constexpr, D: tl.constexpr, GQA_GROUP: tl.constexpr,
        BLOCK_N: tl.constexpr
):
    """
    Flash Attention decode kernel using block pointers.
    
    Uses tl.make_block_ptr and tl.advance for efficient memory access.
    """
    pid = tl.program_id(0)
    b = pid // Hq
    hq = pid % Hq
    hkv = hq // GQA_GROUP

    if b >= B or hq >= Hq:
        return

    n_ctx = tl.load(cache_lens + b).to(tl.int32)

    # Load query using block pointer (single row)
    q_block_ptr = tl.make_block_ptr(
        base=Q,
        shape=(B * Hq, D),
        strides=(stride_q_h, stride_q_d),
        offsets=(b * Hq + hq, 0),
        block_shape=(1, D),
        order=(1, 0)
    )
    q = tl.load(q_block_ptr, boundary_check=(0, 1)).to(tl.float16)

    # Initialize accumulators for online softmax
    m_i = tl.full([1], -float('inf'), dtype=tl.float32)
    l_i = tl.full([1], 1.0e-5, dtype=tl.float32)
    acc = tl.zeros([1, D], dtype=tl.float32)

    # Create block pointers for K and V cache
    # K_cache shape: [B, Hkv, MAX_T, D]
    k_block_ptr = tl.make_block_ptr(
        base=K_cache + b * stride_kc_b + hkv * stride_kc_h,
        shape=(MAX_T, D),
        strides=(stride_kc_t, stride_kc_d),
        offsets=(0, 0),
        block_shape=(BLOCK_N, D),
        order=(1, 0)
    )
    
    v_block_ptr = tl.make_block_ptr(
        base=V_cache + b * stride_vc_b + hkv * stride_vc_h,
        shape=(MAX_T, D),
        strides=(stride_vc_t, stride_vc_d),
        offsets=(0, 0),
        block_shape=(BLOCK_N, D),
        order=(1, 0)
    )

    # Iterate over KV blocks
    for start_n in range(0, n_ctx, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < n_ctx

        # Load K and V blocks with eviction policy
        k_blk = tl.load(k_block_ptr, boundary_check=(0, 1), 
                        eviction_policy="evict_first").to(tl.float16)
        v_blk = tl.load(v_block_ptr, boundary_check=(0, 1), 
                        eviction_policy="evict_first").to(tl.float16)

        # Compute attention scores: Q @ K^T
        qk = tl.dot(q, tl.trans(k_blk))
        qk *= sm_scale
        qk = tl.where(mask_n[None, :], qk, -float('inf'))

        # Online softmax update
        m_ij = tl.max(qk, 1)
        m_new = tl.maximum(m_i, m_ij)
        p = tl.exp(qk - m_new)
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)

        # Accumulate weighted values
        acc = acc * alpha + tl.dot(p.to(tl.float16), v_blk)
        m_i = m_new

        # Advance block pointers
        k_block_ptr = tl.advance(k_block_ptr, (BLOCK_N, 0))
        v_block_ptr = tl.advance(v_block_ptr, (BLOCK_N, 0))

    # Normalize output
    out = (acc / l_i).to(tl.float16)

    # Store output using block pointer
    o_block_ptr = tl.make_block_ptr(
        base=Out,
        shape=(B * Hq, D),
        strides=(stride_o_h, stride_o_d),
        offsets=(b * Hq + hq, 0),
        block_shape=(1, D),
        order=(1, 0)
    )
    tl.store(o_block_ptr, out, boundary_check=(0, 1))


# ============================================================================
#  Flash Prefill Kernel (Block Pointer Version)
# ============================================================================

@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64, 'GROUP_SIZE': 8}, num_warps=4, num_stages=4),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64, 'GROUP_SIZE': 8}, num_warps=4, num_stages=2),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 32, 'GROUP_SIZE': 8}, num_warps=4, num_stages=3),
    ],
    key=['D', 'Hkv', 'Hq']
)
@triton.jit
def flash_attn_prefill_blkptr_fwd(
        Q, K, V, Out,
        q_lens, k_lens,
        sm_scale,
        stride_q_b, stride_q_h, stride_q_t, stride_q_d,
        stride_k_b, stride_k_h, stride_k_t, stride_k_d,
        stride_v_b, stride_v_h, stride_v_t, stride_v_d,
        stride_o_b, stride_o_h, stride_o_t, stride_o_d,
        B: tl.constexpr, MAX_SEQ: tl.constexpr,
        Hq: tl.constexpr, Hkv: tl.constexpr, D: tl.constexpr, GQA_GROUP: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, GROUP_SIZE: tl.constexpr,
):
    """
    Flash Attention prefill kernel using block pointers.
    
    Features:
    - tl.make_block_ptr for memory access
    - tl.advance for block iteration
    - Tile swizzling for L2 cache optimization
    - Causal masking
    """
    pid_bh = tl.program_id(1)
    b = pid_bh // Hq
    hq = pid_bh % Hq
    hkv = hq // GQA_GROUP

    q_len = tl.load(q_lens + b).to(tl.int32)
    k_len = tl.load(k_lens + b).to(tl.int32)

    prog_id = tl.program_id(0)
    num_m_blocks = tl.cdiv(q_len, BLOCK_M)

    # Apply tile swizzling for better cache locality
    pid_m = _swizzle_tile(prog_id, num_m_blocks, GROUP_SIZE)

    if pid_m >= num_m_blocks:
        return

    # Base offsets for this block
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    q_mask = offs_m < q_len

    # Create Q block pointer
    q_block_ptr = tl.make_block_ptr(
        base=Q + b * stride_q_b + hq * stride_q_h,
        shape=(MAX_SEQ, D),
        strides=(stride_q_t, stride_q_d),
        offsets=(pid_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, D),
        order=(1, 0)
    )
    
    # Load Q block with eviction policy (used once per K iteration)
    q_blk = tl.load(q_block_ptr, boundary_check=(0, 1), 
                    eviction_policy="evict_last").to(tl.float16)

    # Initialize online softmax accumulators
    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)

    # Create K and V block pointers
    k_block_ptr = tl.make_block_ptr(
        base=K + b * stride_k_b + hkv * stride_k_h,
        shape=(MAX_SEQ, D),
        strides=(stride_k_t, stride_k_d),
        offsets=(0, 0),
        block_shape=(BLOCK_N, D),
        order=(1, 0)
    )
    
    v_block_ptr = tl.make_block_ptr(
        base=V + b * stride_v_b + hkv * stride_v_h,
        shape=(MAX_SEQ, D),
        strides=(stride_v_t, stride_v_d),
        offsets=(0, 0),
        block_shape=(BLOCK_N, D),
        order=(1, 0)
    )

    # Causal attention: only attend to positions <= current position
    loop_limit = min(k_len, (pid_m + 1) * BLOCK_M)

    for start_n in range(0, loop_limit, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k_mask = offs_n < k_len

        # Load K and V with eviction policies
        # K/V are reused across Q tiles in the same group -> evict_last
        k_blk = tl.load(k_block_ptr, boundary_check=(0, 1),
                        eviction_policy="evict_first").to(tl.float16)
        v_blk = tl.load(v_block_ptr, boundary_check=(0, 1),
                        eviction_policy="evict_first").to(tl.float16)

        # Compute attention scores
        scores = tl.dot(q_blk, tl.trans(k_blk)) * sm_scale

        # Apply causal mask
        causal = offs_n[None, :] > offs_m[:, None]
        scores = tl.where(causal, -float("inf"), scores)

        # Online softmax
        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        p = tl.exp(scores - m_new[:, None])
        l_new = l_i * tl.exp(m_i - m_new) + tl.sum(p, axis=1)

        # Accumulate output
        acc = acc * tl.exp(m_i - m_new)[:, None] + tl.dot(p.to(tl.float16), v_blk).to(tl.float32)
        m_i, l_i = m_new, l_new

        # Advance K and V block pointers
        k_block_ptr = tl.advance(k_block_ptr, (BLOCK_N, 0))
        v_block_ptr = tl.advance(v_block_ptr, (BLOCK_N, 0))

    # Normalize and store output
    out = (acc / l_i[:, None]).to(tl.float16)

    o_block_ptr = tl.make_block_ptr(
        base=Out + b * stride_o_b + hq * stride_o_h,
        shape=(MAX_SEQ, D),
        strides=(stride_o_t, stride_o_d),
        offsets=(pid_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, D),
        order=(1, 0)
    )
    tl.store(o_block_ptr, out, boundary_check=(0, 1))


# ============================================================================
#  KV Append with RoPE Kernel
# ============================================================================

@triton.jit
def kv_append_rope_kernel(
        K_new, V_new, K_cache, V_cache, Cos, Sin, pos,
        stride_kn_b, stride_kn_h, stride_kn_d,
        stride_kc_b, stride_kc_h, stride_kc_t, stride_kc_d,
        stride_vn_b, stride_vn_h, stride_vn_d,
        stride_vc_b, stride_vc_h, stride_vc_t, stride_vc_d,
        stride_cos_t, stride_cos_d,
        B: tl.constexpr, Hkv: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """
    Append KV to cache with fused RoPE application.
    
    Uses adjacent-pairs rotation for RoPE.
    """
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    
    if pid_b >= B or pid_h >= Hkv:
        return

    t = tl.load(pos + pid_b).to(tl.int32)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    # Load new K and V
    k_ptr = K_new + pid_b * stride_kn_b + pid_h * stride_kn_h + offs_d * stride_kn_d
    v_ptr = V_new + pid_b * stride_vn_b + pid_h * stride_vn_h + offs_d * stride_vn_d
    k = tl.load(k_ptr, mask=mask_d, other=0.0)
    v = tl.load(v_ptr, mask=mask_d, other=0.0)

    # Load cos/sin for RoPE
    cos_ptr = Cos + t * stride_cos_t + offs_d * stride_cos_d
    sin_ptr = Sin + t * stride_cos_t + offs_d * stride_cos_d
    c = tl.load(cos_ptr, mask=mask_d, other=0.0)
    s = tl.load(sin_ptr, mask=mask_d, other=0.0)

    # Apply RoPE with adjacent pairs rotation
    is_even = (offs_d % 2) == 0
    offs_d_swap = offs_d + tl.where(is_even, 1, -1)
    k_swap_ptr = K_new + pid_b * stride_kn_b + pid_h * stride_kn_h + offs_d_swap * stride_kn_d
    k_swap = tl.load(k_swap_ptr, mask=mask_d, other=0.0)
    sign = tl.where(is_even, -1.0, 1.0)
    k_rot = k * c + k_swap * s * sign

    # Store to cache
    kc_ptr = K_cache + pid_b * stride_kc_b + pid_h * stride_kc_h + t * stride_kc_t + offs_d * stride_kc_d
    vc_ptr = V_cache + pid_b * stride_vc_b + pid_h * stride_vc_h + t * stride_vc_t + offs_d * stride_vc_d
    tl.store(kc_ptr, k_rot.to(tl.float16), mask=mask_d)
    tl.store(vc_ptr, v, mask=mask_d)


# ============================================================================
#  Python Wrappers
# ============================================================================

def flash_decode(q, k_cache, v_cache, cache_lens, gqa_group=1):
    """
    Flash attention for decode phase (single token generation).
    
    Args:
        q: Query tensor [B, Hq, D]
        k_cache: Key cache [B, Hkv, T, D]
        v_cache: Value cache [B, Hkv, T, D]
        cache_lens: Current cache lengths per batch [B]
        gqa_group: Number of query heads per KV head
    
    Returns:
        Attention output [B, Hq, D]
    """
    B, Hq, D = q.shape
    _, Hkv, MAX_T, _ = k_cache.shape
    out = torch.empty((B, Hq, D), device=q.device, dtype=torch.float16)
    sm_scale = 1.0 / math.sqrt(D)

    grid = lambda META: (B * Hq,)

    flash_decode_blkptr_kernel[grid](
        q, k_cache, v_cache, out, cache_lens,
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        out.stride(0), out.stride(1), out.stride(2),
        sm_scale,
        B=B, Hq=Hq, Hkv=Hkv, MAX_T=MAX_T, D=D, GQA_GROUP=gqa_group
    )
    return out


def flash_prefill(q, k, v, q_lens, k_lens, gqa_group=1):
    """
    Flash attention for prefill phase (processing prompt).
    
    Args:
        q: Query tensor [B, Hq, L, D]
        k: Key tensor [B, Hkv, L, D]
        v: Value tensor [B, Hkv, L, D]
        q_lens: Query sequence lengths per batch [B]
        k_lens: Key sequence lengths per batch [B]
        gqa_group: Number of query heads per KV head
    
    Returns:
        Attention output [B, Hq, L, D]
    """
    B, Hq, Q_len, D = q.shape
    Hkv = k.shape[1]
    out = torch.empty((B, Hq, Q_len, D), device=q.device, dtype=torch.float16)
    sm_scale = 1.0 / math.sqrt(D)

    # Use next power of 2 for MAX_SEQ to simplify block pointer bounds
    MAX_SEQ = triton.next_power_of_2(Q_len)

    grid = lambda META: (triton.cdiv(Q_len, META['BLOCK_M']), B * Hq)

    flash_attn_prefill_blkptr_fwd[grid](
        q, k, v, out,
        q_lens, k_lens,
        sm_scale,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        B=B, MAX_SEQ=MAX_SEQ, Hq=Hq, Hkv=Hkv, D=D, GQA_GROUP=gqa_group,
    )
    return out


def kv_append(k_new, v_new, k_cache, v_cache, pos, cos_table, sin_table):
    """
    Append new KV to cache with fused RoPE application.
    
    Args:
        k_new: New key tensor [B, Hkv, D]
        v_new: New value tensor [B, Hkv, D]
        k_cache: Key cache [B, Hkv, T, D] (modified in-place)
        v_cache: Value cache [B, Hkv, T, D] (modified in-place)
        pos: Position indices per batch [B]
        cos_table: Cosine table for RoPE [T, D]
        sin_table: Sine table for RoPE [T, D]
    """
    B, Hkv, D = k_new.shape
    grid = (B, Hkv)
    kv_append_rope_kernel[grid](
        k_new, v_new, k_cache, v_cache, cos_table, sin_table, pos,
        k_new.stride(0), k_new.stride(1), k_new.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_new.stride(0), v_new.stride(1), v_new.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        cos_table.stride(0), cos_table.stride(1),
        B=B, Hkv=Hkv, D=D, BLOCK_D=triton.next_power_of_2(D), num_warps=4,
    )
