"""
Pytest fixtures for Transformer correctness tests.
"""

import pytest
import torch


@pytest.fixture(scope="session")
def device():
    """Get CUDA device or skip tests if not available."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return "cuda"


@pytest.fixture(scope="session")
def dtype():
    """Default dtype for tests."""
    return torch.float16


@pytest.fixture
def small_input(device, dtype):
    """Small input tensor for quick tests."""
    return torch.randn(2, 64, 256, device=device, dtype=dtype)


@pytest.fixture
def medium_input(device, dtype):
    """Medium input tensor for standard tests."""
    return torch.randn(4, 256, 512, device=device, dtype=dtype)
