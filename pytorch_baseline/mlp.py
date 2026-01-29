"""
PyTorch Baseline MLP (GeGLU).

Provides a standard PyTorch implementation of the Gemma-style MLP
for comparison with Triton fused kernels.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EagerGemma3MLP(nn.Module):
    """
    Eager PyTorch implementation of Gemma-style GeGLU MLP.
    
    Architecture:
        Input -> RMSNorm -> Gate (W1) -> GELU
                         -> Up (W3)   ------> * -> Down (W2) -> + Residual -> Output
    
    Args:
        hidden_size: Input/output dimension
        expansion_size: Intermediate (expanded) dimension
        eps: Epsilon for RMSNorm
        dtype: Parameter dtype
        device: Device to place parameters on
    """
    
    def __init__(
        self,
        hidden_size: int = 768,
        expansion_size: int = 3072,
        eps: float = 1e-6,
        dtype: torch.dtype = torch.float16,
        device: str = "cuda"
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.expansion_size = expansion_size
        self.eps = eps

        # Weight matrices (matching fused kernel layout)
        self.w1 = nn.Parameter(torch.empty(hidden_size, expansion_size, device=device, dtype=dtype))
        self.w3 = nn.Parameter(torch.empty(hidden_size, expansion_size, device=device, dtype=dtype))
        self.w2 = nn.Parameter(torch.empty(expansion_size, hidden_size, device=device, dtype=dtype))
        
        nn.init.normal_(self.w1, std=0.02)
        nn.init.normal_(self.w3, std=0.02)
        nn.init.normal_(self.w2, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the MLP.
        
        Args:
            x: Input tensor [B, S, D] or [M, D]
        
        Returns:
            Output tensor with same shape as input
        """
        # 1. RMSNorm (unit scaling, no learnable weight)
        var = x.pow(2).mean(-1, keepdim=True)
        normed_x = x * torch.rsqrt(var + self.eps)

        # 2. Linear Projections (Gate and Up)
        gate = torch.matmul(normed_x, self.w1)
        up = torch.matmul(normed_x, self.w3)

        # 3. GeGLU Activation
        act = F.gelu(gate, approximate='tanh') * up

        # 4. Down Projection
        out = torch.matmul(act, self.w2)

        # 5. Residual Add
        return out + x
