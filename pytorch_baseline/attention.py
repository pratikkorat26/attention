"""
PyTorch Baseline Attention Layer.

Provides a standard PyTorch attention implementation using SDPA
for comparison with Triton flash attention kernels.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from pytorch_baseline.utils import precompute_freqs_cis, apply_rope_torch


class PyTorchBaselineAttention(nn.Module):
    """
    PyTorch Baseline Attention Layer with KV Cache.
    
    Uses scaled dot-product attention (SDPA) with:
    - RoPE positional embeddings
    - KV caching for autoregressive generation
    - GQA (Grouped Query Attention) support
    
    Args:
        d_model: Model dimension
        num_heads: Number of query heads
        num_kv_heads: Number of key/value heads (for GQA)
        max_seq_len: Maximum sequence length for RoPE and cache
    """
    
    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int, max_seq_len: int = 4096):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_heads
        self.gqa = num_heads // num_kv_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        cos, sin = precompute_freqs_cis(self.head_dim, max_seq_len)
        self.register_buffer("cos_table", cos, persistent=False)
        self.register_buffer("sin_table", sin, persistent=False)

        self.k_cache: Optional[torch.Tensor] = None
        self.v_cache: Optional[torch.Tensor] = None
        self.register_buffer("cache_idx", torch.tensor(0, dtype=torch.int32))

    def reset_cache(self, batch_size: int, device: torch.device):
        """Reset KV cache for new sequence generation."""
        self.k_cache = torch.zeros(
            (batch_size, self.num_kv_heads, 4096, self.head_dim),
            device=device, dtype=torch.float16
        )
        self.v_cache = torch.zeros(
            (batch_size, self.num_kv_heads, 4096, self.head_dim),
            device=device, dtype=torch.float16
        )
        self.cache_idx.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through attention layer.
        
        Args:
            x: Input tensor [B, L, D]
        
        Returns:
            Output tensor [B, L, D]
        """
        B, L, _ = x.shape

        q = self.q_proj(x).view(B, L, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(B, L, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(B, L, self.num_kv_heads, self.head_dim)

        if self.k_cache is None or self.k_cache.shape[0] != B:
            self.reset_cache(B, x.device)

        current_pos = self.cache_idx.item()

        c = self.cos_table[current_pos: current_pos + L]
        s = self.sin_table[current_pos: current_pos + L]

        q_rot = apply_rope_torch(q.transpose(1, 2), c, s).transpose(1, 2)
        k_rot = apply_rope_torch(k.transpose(1, 2), c, s).transpose(1, 2)

        self.k_cache[:, :, current_pos: current_pos + L, :] = k_rot.transpose(1, 2)
        self.v_cache[:, :, current_pos: current_pos + L, :] = v.transpose(1, 2)

        self.cache_idx += L

        q_curr = q_rot.transpose(1, 2)
        k_curr = self.k_cache[:, :, :self.cache_idx, :]
        v_curr = self.v_cache[:, :, :self.cache_idx, :]

        if self.gqa > 1:
            k_curr = k_curr.repeat_interleave(self.gqa, dim=1)
            v_curr = v_curr.repeat_interleave(self.gqa, dim=1)

        out = F.scaled_dot_product_attention(q_curr, k_curr, v_curr, is_causal=(L > 1))
        out = out.transpose(1, 2).reshape(B, L, self.d_model)

        return self.o_proj(out)
