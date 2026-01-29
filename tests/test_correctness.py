"""
Correctness Tests for Triton vs PyTorch Implementations.

Tests verify numerical agreement between Triton kernels and
PyTorch baseline implementations within acceptable tolerances.

Usage:
    pytest tests/test_correctness.py -v
    pytest tests/test_correctness.py -v -k "test_mlp"
"""

import pytest
import torch
import torch.nn as nn

from pytorch_baseline.mlp import EagerGemma3MLP
from pytorch_baseline.decoder_block import PyTorchDecoderBlock
from pytorch_baseline.norms import RMSNorm
from triton_kernels.mlp import rmsnorm_geglu, matmul_add
from triton_kernels.decoder_block import TritonDecoderBlock


class TestRMSNorm:
    """Tests for RMSNorm implementations."""
    
    def test_rmsnorm_output_shape(self, device, dtype):
        """RMSNorm should preserve input shape."""
        norm = RMSNorm(dim=256).to(device)
        x = torch.randn(4, 64, 256, device=device, dtype=dtype)
        out = norm(x)
        assert out.shape == x.shape
    
    def test_rmsnorm_normalized_magnitude(self, device, dtype):
        """RMSNorm output should have approximately unit RMS."""
        norm = RMSNorm(dim=256).to(device)
        x = torch.randn(4, 64, 256, device=device, dtype=torch.float32)
        out = norm(x)
        
        # Check RMS is approximately 1
        rms = (out ** 2).mean(-1).sqrt()
        assert torch.allclose(rms, torch.ones_like(rms), atol=0.1)


class TestMLPKernels:
    """Tests for Triton MLP kernels vs PyTorch baseline."""
    
    @pytest.fixture
    def mlp_params(self, device, dtype):
        """Common MLP parameters."""
        hidden_size = 256
        expansion_size = 1024
        
        w1 = torch.randn(hidden_size, expansion_size, device=device, dtype=dtype) * 0.02
        w3 = torch.randn(hidden_size, expansion_size, device=device, dtype=dtype) * 0.02
        w2 = torch.randn(expansion_size, hidden_size, device=device, dtype=dtype) * 0.02
        
        return w1, w3, w2
    
    def test_rmsnorm_geglu_correctness(self, device, dtype, mlp_params):
        """Triton rmsnorm_geglu should match PyTorch implementation."""
        w1, w3, w2 = mlp_params
        hidden_size = w1.shape[0]
        
        x = torch.randn(128, hidden_size, device=device, dtype=dtype)
        
        # Triton kernel
        triton_out = rmsnorm_geglu(x, w1, w3, eps=1e-6)
        
        # PyTorch reference
        var = x.pow(2).mean(-1, keepdim=True)
        normed = x * torch.rsqrt(var + 1e-6)
        gate = torch.matmul(normed, w1)
        up = torch.matmul(normed, w3)
        pytorch_out = torch.nn.functional.gelu(gate, approximate='tanh') * up
        
        max_diff = (triton_out - pytorch_out).abs().max().item()
        assert max_diff < 0.05, f"Max diff {max_diff} exceeds tolerance"
    
    def test_matmul_add_correctness(self, device, dtype, mlp_params):
        """Triton matmul_add should match PyTorch implementation."""
        _, _, w2 = mlp_params
        expansion_size = w2.shape[0]
        hidden_size = w2.shape[1]
        
        g = torch.randn(128, expansion_size, device=device, dtype=dtype)
        x = torch.randn(128, hidden_size, device=device, dtype=dtype)
        
        # Triton kernel
        triton_out = matmul_add(g, w2, x)
        
        # PyTorch reference
        pytorch_out = torch.matmul(g, w2) + x
        
        max_diff = (triton_out - pytorch_out).abs().max().item()
        assert max_diff < 0.05, f"Max diff {max_diff} exceeds tolerance"


class TestEagerGemma3MLP:
    """Tests for EagerGemma3MLP module."""
    
    def test_mlp_output_shape(self, device, dtype):
        """MLP should preserve input shape."""
        mlp = EagerGemma3MLP(hidden_size=256, expansion_size=1024, dtype=dtype, device=device)
        x = torch.randn(4, 64, 256, device=device, dtype=dtype)
        out = mlp(x)
        assert out.shape == x.shape
    
    def test_mlp_residual_connection(self, device, dtype):
        """MLP should include residual connection."""
        mlp = EagerGemma3MLP(hidden_size=256, expansion_size=1024, dtype=dtype, device=device)
        
        # Zero out weights to check residual passes through
        with torch.no_grad():
            mlp.w1.zero_()
            mlp.w3.zero_()
            mlp.w2.zero_()
        
        x = torch.randn(4, 64, 256, device=device, dtype=dtype)
        out = mlp(x)
        
        # Output should equal input (only residual)
        max_diff = (out - x).abs().max().item()
        assert max_diff < 0.01


class TestDecoderBlock:
    """Tests for decoder block implementations."""
    
    @pytest.fixture
    def decoder_config(self):
        """Common decoder configuration."""
        return {
            "d_model": 256,
            "num_heads": 4,
            "expansion_ratio": 4,
            "dtype": torch.float16,
            "device": "cuda",
        }
    
    def test_decoder_output_shape(self, decoder_config):
        """Decoder block should preserve input shape."""
        block = PyTorchDecoderBlock(**decoder_config)
        x = torch.randn(2, 32, 256, device="cuda", dtype=torch.float16)
        out = block(x)
        assert out.shape == x.shape
    
    def test_triton_vs_pytorch_decoder(self, decoder_config):
        """Triton decoder should match PyTorch baseline within tolerance."""
        pytorch_block = PyTorchDecoderBlock(**decoder_config).eval()
        triton_block = TritonDecoderBlock(**decoder_config).eval()
        
        # Sync weights
        with torch.no_grad():
            triton_block.q_proj.weight.copy_(pytorch_block.q_proj.weight)
            triton_block.k_proj.weight.copy_(pytorch_block.k_proj.weight)
            triton_block.v_proj.weight.copy_(pytorch_block.v_proj.weight)
            triton_block.o_proj.weight.copy_(pytorch_block.o_proj.weight)
            triton_block.w1.copy_(pytorch_block.w1)
            triton_block.w3.copy_(pytorch_block.w3)
            triton_block.w2.copy_(pytorch_block.w2)
        
        x = torch.randn(2, 64, 256, device="cuda", dtype=torch.float16)
        
        with torch.inference_mode():
            pytorch_out = pytorch_block(x)
            triton_out = triton_block(x)
        
        max_diff = (pytorch_out - triton_out).abs().max().item()
        mean_diff = (pytorch_out - triton_out).abs().mean().item()
        
        # Allow some tolerance due to FP16 accumulation differences
        assert max_diff < 0.5, f"Max diff {max_diff} exceeds tolerance"
        assert mean_diff < 0.01, f"Mean diff {mean_diff} exceeds tolerance"
    
    def test_decoder_stack_correctness(self, decoder_config):
        """Multi-layer decoder stack should maintain reasonable accuracy."""
        num_layers = 4
        
        pytorch_layers = nn.ModuleList([
            PyTorchDecoderBlock(**decoder_config).eval()
            for _ in range(num_layers)
        ])
        
        triton_layers = nn.ModuleList([
            TritonDecoderBlock(**decoder_config).eval()
            for _ in range(num_layers)
        ])
        
        # Sync weights
        with torch.no_grad():
            for i in range(num_layers):
                triton_layers[i].q_proj.weight.copy_(pytorch_layers[i].q_proj.weight)
                triton_layers[i].k_proj.weight.copy_(pytorch_layers[i].k_proj.weight)
                triton_layers[i].v_proj.weight.copy_(pytorch_layers[i].v_proj.weight)
                triton_layers[i].o_proj.weight.copy_(pytorch_layers[i].o_proj.weight)
                triton_layers[i].w1.copy_(pytorch_layers[i].w1)
                triton_layers[i].w3.copy_(pytorch_layers[i].w3)
                triton_layers[i].w2.copy_(pytorch_layers[i].w2)
        
        x = torch.randn(2, 64, 256, device="cuda", dtype=torch.float16)
        
        with torch.inference_mode():
            pytorch_out = x
            for layer in pytorch_layers:
                pytorch_out = layer(pytorch_out)
            
            triton_out = x
            for layer in triton_layers:
                triton_out = layer(triton_out)
        
        max_diff = (pytorch_out - triton_out).abs().max().item()
        
        # Multi-layer stack may have more accumulated error
        assert max_diff < 2.0, f"Max diff {max_diff} in 4-layer stack exceeds tolerance"
