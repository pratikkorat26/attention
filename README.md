# Triton Transformer Kernels

High-performance Triton kernels for Transformer inference, benchmarked against PyTorch baselines.

## Features

- **Flash Attention**: Optimized attention kernels for prefill and decode phases
- **Fused MLP**: RMSNorm + GeGLU and MatMul + Residual fusion
- **GQA Support**: Grouped Query Attention for efficient KV caching
- **Comprehensive Benchmarks**: Compare Triton vs PyTorch eager vs torch.compile

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/triton-transformer-kernels
cd triton-transformer-kernels

# Install dependencies
pip install -r requirements.txt

# Install as package (optional)
pip install -e .
```

## Requirements

- Python 3.9+
- PyTorch 2.0+
- Triton 2.0+
- CUDA-capable GPU

## Project Structure

```
├── triton_kernels/          # Optimized Triton kernels
│   ├── attention.py         # Flash attention (prefill, decode, kv_append)
│   ├── mlp.py               # Fused MLP kernels
│   └── decoder_block.py     # Full decoder block
├── pytorch_baseline/        # Reference PyTorch implementations
│   ├── attention.py         # SDPA-based attention
│   ├── decoder_block.py     # Standard decoder block
│   ├── mlp.py               # Eager MLP
│   ├── norms.py             # RMSNorm
│   └── utils.py             # RoPE utilities
├── benchmarks/              # Performance benchmarks
│   ├── benchmark_attention.py
│   ├── benchmark_decoder.py
│   └── benchmark_mlp.py
└── tests/                   # Correctness tests
    └── test_correctness.py
```

## Quick Start

### Run Decoder Benchmark

```bash
python -m benchmarks.benchmark_decoder

# Custom configuration
python -m benchmarks.benchmark_decoder --batch-size 16 --seq-len 2048 --num-layers 24
```

### Run MLP Benchmark

```bash
python -m benchmarks.benchmark_mlp
```

### Run Attention Benchmark

```bash
python -m benchmarks.benchmark_attention
```

### Run Correctness Tests

```bash
pytest tests/test_correctness.py -v
```

## Usage

```python
from triton_kernels import flash_prefill, rmsnorm_geglu, TritonDecoderBlock
from pytorch_baseline import PyTorchDecoderBlock

# Create decoder blocks
triton_block = TritonDecoderBlock(d_model=1024, num_heads=16)
pytorch_block = PyTorchDecoderBlock(d_model=1024, num_heads=16)

# Forward pass
x = torch.randn(8, 1024, 1024, device="cuda", dtype=torch.float16)
out_triton = triton_block(x)
out_pytorch = pytorch_block(x)
```

## Architecture

### Triton Kernels

- **Flash Attention**: Online softmax for memory efficiency
- **Fused MLP**: Two-pass approach with streaming RMSNorm
- **Cache Eviction**: Optimized L2 cache utilization
- **Tile Swizzling**: Improved memory access patterns

### Key Optimizations

1. **Fusion**: Combine multiple ops to reduce memory bandwidth
2. **Block Pointers**: Efficient memory addressing with `tl.make_block_ptr`
3. **Autotune**: Multiple configurations for different tensor shapes
4. **GQA**: Shared KV heads for efficient inference


## Acknowledgments

- [Triton](https://github.com/openai/triton) by OpenAI
- [Flash Attention](https://github.com/Dao-AILab/flash-attention) for algorithm inspiration
