"""
PyTorch Baseline Decoder Block.

Provides a standard PyTorch transformer decoder block implementation
for comparison with the Triton-accelerated version.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from pytorch_baseline.norms import RMSNorm
from pytorch_baseline.utils import precompute_freqs_cis, apply_rope_torch


class PyTorchDecoderBlock(nn.Module):
    """
    Standard Transformer Decoder Block using PyTorch ops.
    
    Architecture: Pre-Norm (Gemma-style)
        Input -> RMSNorm -> Attention -> Residual
              -> RMSNorm -> MLP (GeGLU) -> Residual -> Output
    
    Args:
        d_model: Model dimension
        num_heads: Number of attention heads
        expansion_ratio: MLP expansion ratio
        eps: Epsilon for RMSNorm
        max_seq_len: Maximum sequence length
        dtype: Parameter dtype
        device: Device to place parameters on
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
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.expansion_size = d_model * expansion_ratio
        self.eps = eps

        # Pre-Attention Norm
        self.attn_norm = RMSNorm(d_model, eps)

        # Attention Projections
        self.q_proj = nn.Linear(d_model, d_model, bias=False, dtype=dtype, device=device)
        self.k_proj = nn.Linear(d_model, d_model, bias=False, dtype=dtype, device=device)
        self.v_proj = nn.Linear(d_model, d_model, bias=False, dtype=dtype, device=device)
        self.o_proj = nn.Linear(d_model, d_model, bias=False, dtype=dtype, device=device)

        # RoPE Tables
        cos, sin = precompute_freqs_cis(self.head_dim, max_seq_len, device=device, dtype=dtype)
        self.register_buffer("cos_table", cos, persistent=False)
        self.register_buffer("sin_table", sin, persistent=False)

        # Pre-MLP Norm
        self.mlp_norm = RMSNorm(d_model, eps)

        # MLP (GeGLU style: gate, up, down)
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

        # ========== Attention Block ==========
        # 1. Pre-Norm
        normed = self.attn_norm(x)

        # 2. QKV Projections
        q = self.q_proj(normed).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(normed).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(normed).view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

        # 3. RoPE
        cos = self.cos_table[:L]
        sin = self.sin_table[:L]
        q = apply_rope_torch(q, cos, sin)
        k = apply_rope_torch(k, cos, sin)

        # 4. Scaled Dot-Product Attention (Causal)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # 5. Output Projection + Residual
        attn_out = attn_out.transpose(1, 2).reshape(B, L, D)
        x = x + self.o_proj(attn_out)

        # ========== MLP Block ==========
        # 1. Pre-Norm
        normed = self.mlp_norm(x)

        # 2. GeGLU: GELU(gate) * up
        gate = torch.matmul(normed, self.w1)
        up = torch.matmul(normed, self.w3)
        hidden = F.gelu(gate, approximate='tanh') * up

        # 3. Down Projection + Residual
        x = x + torch.matmul(hidden, self.w2)

        return x
