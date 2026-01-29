"""
Triton Fused MLP Kernels.

Provides optimized MLP operations for Gemma-style GeGLU:
- rmsnorm_geglu: Fused RMSNorm + GeGLU activation
- matmul_add: Fused MatMul + Residual addition

Features:
- Block Pointers (tl.make_block_ptr)
- Cache Eviction Policies
- Tile Swizzling for L2 cache optimization
"""

import torch
import triton
import triton.language as tl

__all__ = ["rmsnorm_geglu", "matmul_add"]


# ============================================================================
#  Device Functions
# ============================================================================

@triton.jit
def _tanh(x):
    """Numerically stable tanh implementation."""
    exp2x = tl.exp(2.0 * x)
    return (exp2x - 1.0) / (exp2x + 1.0)


@triton.jit
def _gelu_approx(x):
    """PyTorch-compatible tanh GELU approximation."""
    return 0.5 * x * (1.0 + _tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


@triton.jit
def _swizzle_tile(pid, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, GROUP_SIZE_M: tl.constexpr):
    """Compute swizzled tile indices for L2 cache optimization."""
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    width = GROUP_SIZE_M * grid_n
    group_id = pid // width
    group_size_m = min(grid_m - group_id * GROUP_SIZE_M, GROUP_SIZE_M)
    pid_m = group_id * GROUP_SIZE_M + (pid % group_size_m)
    pid_n = (pid % width) // group_size_m
    return pid_m, pid_n


# ============================================================================
#  Autotune Configurations
# ============================================================================

def get_autotune_configs():
    """Generate autotune configurations for MLP kernels."""
    configs = []
    for BLOCK_M in [64, 128, 256]:
        for BLOCK_N in [64, 128, 256]:
            for BLOCK_K in [32, 64]:
                for num_warps in [4, 8]:
                    for num_stages in [2, 3, 4]:
                        configs.append(triton.Config(
                            {'BLOCK_M': BLOCK_M, 'BLOCK_N': BLOCK_N, 'BLOCK_K': BLOCK_K, 'GROUP_SIZE_M': 8},
                            num_warps=num_warps, num_stages=num_stages
                        ))
    return configs


# ============================================================================
#  Kernel 1: Fused RMSNorm + GeGLU
# ============================================================================

@triton.autotune(
    configs=get_autotune_configs(),
    key=['M', 'N', 'K'],
)
@triton.jit
def rmsnorm_geglu_kernel(
    X_ptr, W1_ptr, W3_ptr, Y_ptr,
    stride_xm, stride_xk,
    stride_w1k, stride_w1n,
    stride_w3k, stride_w3n,
    stride_ym, stride_yn,
    M, K, N, eps,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """
    Fused RMSNorm + GeGLU kernel.
    
    Computes: Y = GELU(RMSNorm(X) @ W1) * (RMSNorm(X) @ W3)
    """
    pid = tl.program_id(0)
    pid_m, pid_n = _swizzle_tile(pid, M, N, BLOCK_M, BLOCK_N, GROUP_SIZE_M)

    # -----------------------------------------------------------
    # Pass 1: RMSNorm (Streaming Reduction)
    # -----------------------------------------------------------
    x_ptr_rms = tl.make_block_ptr(
        base=X_ptr,
        shape=(M, K),
        strides=(stride_xm, stride_xk),
        offsets=(pid_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, BLOCK_K),
        order=(1, 0)
    )

    rms_acc = tl.zeros([BLOCK_M], dtype=tl.float32)

    for k in range(0, K, BLOCK_K):
        x_chunk = tl.load(x_ptr_rms, boundary_check=(0, 1), padding_option="zero").to(tl.float32)
        rms_acc += tl.sum(x_chunk * x_chunk, axis=1)
        x_ptr_rms = tl.advance(x_ptr_rms, (0, BLOCK_K))

    rstd = tl.rsqrt(rms_acc / K + eps)

    # -----------------------------------------------------------
    # Pass 2: Fused MatMul
    # -----------------------------------------------------------
    x_ptr = tl.make_block_ptr(
        base=X_ptr,
        shape=(M, K),
        strides=(stride_xm, stride_xk),
        offsets=(pid_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, BLOCK_K),
        order=(1, 0)
    )

    w1_ptr = tl.make_block_ptr(
        base=W1_ptr,
        shape=(K, N),
        strides=(stride_w1k, stride_w1n),
        offsets=(0, pid_n * BLOCK_N),
        block_shape=(BLOCK_K, BLOCK_N),
        order=(1, 0)
    )

    w3_ptr = tl.make_block_ptr(
        base=W3_ptr,
        shape=(K, N),
        strides=(stride_w3k, stride_w3n),
        offsets=(0, pid_n * BLOCK_N),
        block_shape=(BLOCK_K, BLOCK_N),
        order=(1, 0)
    )

    acc1 = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for k in range(0, K, BLOCK_K):
        # Eviction Policy:
        # X: 'evict_first' -> Input data is used once per K-step and then discarded
        # W: 'evict_last'  -> Weights are reused across the "Swizzled Group"
        x_chunk = tl.load(x_ptr, boundary_check=(0, 1), padding_option="zero", eviction_policy="evict_first")
        w1_chunk = tl.load(w1_ptr, boundary_check=(0, 1), padding_option="zero", eviction_policy="evict_last")
        w3_chunk = tl.load(w3_ptr, boundary_check=(0, 1), padding_option="zero", eviction_policy="evict_last")

        # RMSNorm on-the-fly
        x_norm = (x_chunk.to(tl.float32) * rstd[:, None]).to(tl.float16)

        acc1 += tl.dot(x_norm, w1_chunk, out_dtype=tl.float32)
        acc3 += tl.dot(x_norm, w3_chunk, out_dtype=tl.float32)

        x_ptr = tl.advance(x_ptr, (0, BLOCK_K))
        w1_ptr = tl.advance(w1_ptr, (BLOCK_K, 0))
        w3_ptr = tl.advance(w3_ptr, (BLOCK_K, 0))

    # -----------------------------------------------------------
    # Epilogue: GeGLU activation
    # -----------------------------------------------------------
    out = _gelu_approx(acc1) * acc3

    y_ptr = tl.make_block_ptr(
        base=Y_ptr,
        shape=(M, N),
        strides=(stride_ym, stride_yn),
        offsets=(pid_m * BLOCK_M, pid_n * BLOCK_N),
        block_shape=(BLOCK_M, BLOCK_N),
        order=(1, 0)
    )

    tl.store(y_ptr, out.to(tl.float16), boundary_check=(0, 1))


# ============================================================================
#  Kernel 2: Fused MatMul + Residual
# ============================================================================

@triton.autotune(
    configs=get_autotune_configs(),
    key=['M', 'N', 'K'],
)
@triton.jit
def matmul_add_kernel(
    G_ptr, W2_ptr, X_ptr, Out_ptr,
    stride_gm, stride_gk,
    stride_w2k, stride_w2n,
    stride_xm, stride_xn,
    stride_om, stride_on,
    M, K, N,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr
):
    """
    Fused MatMul + Residual addition kernel.
    
    Computes: Out = G @ W2 + X
    """
    pid = tl.program_id(0)
    pid_m, pid_n = _swizzle_tile(pid, M, N, BLOCK_M, BLOCK_N, GROUP_SIZE_M)

    g_ptr = tl.make_block_ptr(
        base=G_ptr,
        shape=(M, K),
        strides=(stride_gm, stride_gk),
        offsets=(pid_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, BLOCK_K),
        order=(1, 0)
    )

    w2_ptr = tl.make_block_ptr(
        base=W2_ptr,
        shape=(K, N),
        strides=(stride_w2k, stride_w2n),
        offsets=(0, pid_n * BLOCK_N),
        block_shape=(BLOCK_K, BLOCK_N),
        order=(1, 0)
    )

    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for k in range(0, K, BLOCK_K):
        g_chunk = tl.load(g_ptr, boundary_check=(0, 1), padding_option="zero", eviction_policy="evict_first")
        w2_chunk = tl.load(w2_ptr, boundary_check=(0, 1), padding_option="zero", eviction_policy="evict_last")

        acc += tl.dot(g_chunk, w2_chunk, out_dtype=tl.float32)

        g_ptr = tl.advance(g_ptr, (0, BLOCK_K))
        w2_ptr = tl.advance(w2_ptr, (BLOCK_K, 0))

    # Residual Add
    x_ptr = tl.make_block_ptr(
        base=X_ptr,
        shape=(M, N),
        strides=(stride_xm, stride_xn),
        offsets=(pid_m * BLOCK_M, pid_n * BLOCK_N),
        block_shape=(BLOCK_M, BLOCK_N),
        order=(1, 0)
    )

    x_chunk = tl.load(x_ptr, boundary_check=(0, 1), padding_option="zero", eviction_policy="evict_first").to(tl.float32)
    acc += x_chunk

    out_ptr = tl.make_block_ptr(
        base=Out_ptr,
        shape=(M, N),
        strides=(stride_om, stride_on),
        offsets=(pid_m * BLOCK_M, pid_n * BLOCK_N),
        block_shape=(BLOCK_M, BLOCK_N),
        order=(1, 0)
    )
    tl.store(out_ptr, acc.to(tl.float16), boundary_check=(0, 1))


# ============================================================================
#  Python API Wrappers
# ============================================================================

def rmsnorm_geglu(x: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Fused RMSNorm + GeGLU operation.
    
    Args:
        x: Input tensor [M, K]
        w1: Gate weight [K, N]
        w3: Up weight [K, N]
        eps: Epsilon for RMSNorm
    
    Returns:
        Output tensor [M, N]
    """
    if not x.is_contiguous(): x = x.contiguous()
    M, K = x.shape
    N = w1.shape[1]
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    grid = lambda META: (triton.cdiv(M, META['BLOCK_M']) * triton.cdiv(N, META['BLOCK_N']), )
    rmsnorm_geglu_kernel[grid](
        x, w1, w3, y,
        x.stride(0), x.stride(1), w1.stride(0), w1.stride(1),
        w3.stride(0), w3.stride(1), y.stride(0), y.stride(1),
        M, K, N, eps
    )
    return y


def matmul_add(g: torch.Tensor, w2: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """
    Fused MatMul + Residual addition.
    
    Args:
        g: Intermediate tensor [M, K]
        w2: Down projection weight [K, N]
        x: Residual tensor [M, N]
    
    Returns:
        Output tensor [M, N] = g @ w2 + x
    """
    if not g.is_contiguous(): g = g.contiguous()
    if not x.is_contiguous(): x = x.contiguous()
    M, K = g.shape
    N = w2.shape[1]
    out = torch.empty((M, N), device=g.device, dtype=g.dtype)
    grid = lambda META: (triton.cdiv(M, META['BLOCK_M']) * triton.cdiv(N, META['BLOCK_N']), )
    matmul_add_kernel[grid](
        g, w2, x, out,
        g.stride(0), g.stride(1), w2.stride(0), w2.stride(1),
        x.stride(0), x.stride(1), out.stride(0), out.stride(1),
        M, K, N
    )
    return out
