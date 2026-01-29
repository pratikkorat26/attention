"""
PyTorch Baseline Implementations for Transformer Components.

This module provides standard PyTorch implementations for comparison with Triton kernels:
- Attention layers (with SDPA)
- Decoder blocks
- MLP layers
- Normalization layers
- Utility functions (RoPE)
"""

from pytorch_baseline.utils import precompute_freqs_cis, apply_rope_torch
from pytorch_baseline.norms import RMSNorm
from pytorch_baseline.attention import PyTorchBaselineAttention
from pytorch_baseline.decoder_block import PyTorchDecoderBlock
from pytorch_baseline.mlp import EagerGemma3MLP

__all__ = [
    # Utilities
    "precompute_freqs_cis",
    "apply_rope_torch",
    # Normalization
    "RMSNorm",
    # Attention
    "PyTorchBaselineAttention",
    # Decoder Block
    "PyTorchDecoderBlock",
    # MLP
    "EagerGemma3MLP",
]
