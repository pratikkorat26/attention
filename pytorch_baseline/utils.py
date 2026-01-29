"""
RoPE (Rotary Position Embedding) Utilities.

Provides functions for computing and applying RoPE embeddings,
shared between PyTorch baseline and Triton implementations.
"""

import torch
from typing import Optional, Tuple


def precompute_freqs_cis(
    dim: int,
    end: int,
    theta: float = 10000.0,
    *,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Precompute RoPE cos/sin tables.
    
    Args:
        dim: Dimension of the embedding (must be even)
        end: Maximum sequence length
        theta: Base frequency for RoPE (default: 10000.0)
        device: Device to place tensors on
        dtype: Output dtype for cos/sin tables
    
    Returns:
        Tuple of (cos, sin) tensors with shape [end, dim]
    
    Raises:
        ValueError: If dim is not a positive even integer, end is negative, or theta <= 0
    """
    if dim <= 0 or (dim % 2) != 0:
        raise ValueError(f"`dim` must be a positive even integer, got {dim}.")
    if end < 0:
        raise ValueError(f"`end` must be non-negative, got {end}.")
    if theta <= 0:
        raise ValueError(f"`theta` must be > 0, got {theta}.")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Compute in fp32 for stable trig, cast at the end
    inv_freq = 1.0 / (float(theta) ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    t = torch.arange(end, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # [end, dim//2]

    # Expand to [end, dim] without repeat_interleave
    freqs2 = torch.empty((end, dim), device=device, dtype=torch.float32)
    freqs2[:, 0::2] = freqs
    freqs2[:, 1::2] = freqs

    cos = torch.cos(freqs2).to(dtype=dtype)
    sin = torch.sin(freqs2).to(dtype=dtype)
    return cos, sin


def apply_rope_torch(x, cos, sin):
    """
    Apply RoPE to input tensor using PyTorch operations.
    
    Uses adjacent pairs rotation scheme.
    
    Args:
        x: Input tensor [B, H, L, D] or [B, H, D]
        cos: Cosine table [L, D] or broadcastable shape
        sin: Sine table [L, D] or broadcastable shape
    
    Returns:
        Rotated tensor with same shape as input
    """
    # Handle 3D input (add sequence dimension)
    if x.ndim == 3:
        x = x.unsqueeze(2)

    # Reshape x: [..., D] -> [..., D//2, 2]
    x_reshaped = x.view(*x.shape[:-1], -1, 2)
    x0 = x_reshaped[..., 0]
    x1 = x_reshaped[..., 1]

    # Reshape and slice cos/sin
    if cos.ndim == 2:
        c = cos.view(1, 1, cos.shape[0], cos.shape[1] // 2, 2)[..., 0]
        s = sin.view(1, 1, sin.shape[0], sin.shape[1] // 2, 2)[..., 0]
    else:
        c = cos.view(*cos.shape[:-1], -1, 2)[..., 0]
        s = sin.view(*sin.shape[:-1], -1, 2)[..., 0]

    # Apply rotation
    x0_rot = x0 * c - x1 * s
    x1_rot = x1 * c + x0 * s

    x_out = torch.stack([x0_rot, x1_rot], dim=-1).flatten(-2)

    if x.ndim == 3:
        return x_out.squeeze(2).to(x.dtype)
    return x_out.to(x.dtype)
