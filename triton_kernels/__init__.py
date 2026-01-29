"""
Triton Kernels for Transformer Inference.

This module provides optimized Triton kernels for:
- Flash Attention (prefill and decode phases)
- Fused MLP operations (RMSNorm + GeGLU, MatMul + Residual)
"""

from triton_kernels.attention import (
    flash_decode,
    flash_prefill,
    kv_append,
)
from triton_kernels.mlp import (
    rmsnorm_geglu,
    matmul_add,
)
from triton_kernels.decoder_block import TritonDecoderBlock

__all__ = [
    # Attention
    "flash_decode",
    "flash_prefill",
    "kv_append",
    # MLP
    "rmsnorm_geglu",
    "matmul_add",
    # Decoder Block
    "TritonDecoderBlock",
]
