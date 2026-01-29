"""
RMSNorm Implementation.

Provides Root Mean Square Layer Normalization without learnable weight,
matching the Triton kernel behavior for fair comparison.
"""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.
    
    Normalizes inputs using RMS (no learnable parameters, no centering).
    This matches the Triton kernel implementation for fair benchmarking.
    
    Formula: output = x * rsqrt(mean(x^2) + eps)
    
    Args:
        dim: Dimension of the input features
        eps: Small constant for numerical stability
    """
    
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply RMSNorm.
        
        Args:
            x: Input tensor [..., dim]
        
        Returns:
            Normalized tensor with same shape as input
        """
        var = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps)
