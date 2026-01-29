"""
Triton-Accelerated Transformer Decoder Block.

Uses custom Triton kernels for:
- Flash Attention (prefill)
- Fused RMSNorm + GeGLU MLP
"""

import torch
import torch.nn as nn
from typing import Optional

from triton_kernels.attention import flash_prefill
from triton_kernels.mlp import rmsnorm_geglu, matmul_add
from pytorch_baseline.utils import precompute_freqs_cis, apply_rope_torch


class TritonDecoderBlock(nn.Module):
    """
    Transformer Decoder Block using custom Triton kernels.
    
    Architecture: Pre-Norm (Gemma-style)
        Input -> RMSNorm -> Attention -> Residual
              -> RMSNorm -> MLP (GeGLU) -> Residual -> Output
    
    Uses:
        - flash_prefill for attention
        - rmsnorm_geglu + matmul_add for MLP
    """
    
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        expansion_ratio: int = 4,
        eps: float = 1e-6,
        max_seq_len: int = 4096,
        dtype: torch.dtype = torch.float16,
        device: str = "cuda",
    ):
        """
        Initialize TritonDecoderBlock.
        
        Args:
            d_model: Model dimension
            num_heads: Number of attention heads
            expansion_ratio: MLP expansion ratio
            eps: Epsilon for RMSNorm
            max_seq_len: Maximum sequence length
            dtype: Parameter dtype
            device: Device to place parameters on
        """
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.expansion_size = d_model * expansion_ratio
        self.eps = eps

        # Attention Projections
        self.q_proj = nn.Linear(d_model, d_model, bias=False, dtype=dtype, device=device)
        self.k_proj = nn.Linear(d_model, d_model, bias=False, dtype=dtype, device=device)
        self.v_proj = nn.Linear(d_model, d_model, bias=False, dtype=dtype, device=device)
        self.o_proj = nn.Linear(d_model, d_model, bias=False, dtype=dtype, device=device)

        # RoPE Tables
        cos, sin = precompute_freqs_cis(self.head_dim, max_seq_len, device=device, dtype=dtype)
        self.register_buffer("cos_table", cos, persistent=False)
        self.register_buffer("sin_table", sin, persistent=False)

        # MLP Weights (GeGLU style: gate, up, down)
        self.w1 = nn.Parameter(torch.empty(d_model, self.expansion_size, device=device, dtype=dtype))
        self.w3 = nn.Parameter(torch.empty(d_model, self.expansion_size, device=device, dtype=dtype))
        self.w2 = nn.Parameter(torch.empty(self.expansion_size, d_model, device=device, dtype=dtype))

        nn.init.normal_(self.w1, std=0.02)
        nn.init.normal_(self.w3, std=0.02)
        nn.init.normal_(self.w2, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the decoder block.
        
        Args:
            x: Input tensor [B, L, D]
        
        Returns:
            Output tensor [B, L, D]
        """
        B, L, D = x.shape
        device = x.device

        # ========== Attention Block (Triton flash_prefill) ==========
        # 1. Pre-Norm (manual RMSNorm)
        var = x.pow(2).mean(-1, keepdim=True)
        normed = x * torch.rsqrt(var + self.eps)

        # 2. QKV Projections
        q = self.q_proj(normed).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(normed).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(normed).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        # 3. RoPE
        cos = self.cos_table[:L]
        sin = self.sin_table[:L]
        q = apply_rope_torch(q, cos, sin)
        k = apply_rope_torch(k, cos, sin)

        # 4. Flash Attention (Triton Kernel)
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()

        q_lens = torch.full((B,), L, device=device, dtype=torch.int32)
        k_lens = torch.full((B,), L, device=device, dtype=torch.int32)

        attn_out = flash_prefill(q, k, v, q_lens, k_lens, gqa_group=1)

        # 5. Output Projection + Residual
        attn_out = attn_out.transpose(1, 2).reshape(B, L, D)
        x = x + self.o_proj(attn_out)

        # ========== MLP Block (Triton rmsnorm_geglu + matmul_add) ==========
        # Reshape to 2D for Triton kernels
        x_2d = x.view(B * L, D).contiguous()

        # Fused RMSNorm + GeGLU
        g = rmsnorm_geglu(x_2d, self.w1, self.w3, eps=self.eps)

        # Fused MatMul + Residual
        out = matmul_add(g, self.w2, x_2d)

        return out.view(B, L, D)
