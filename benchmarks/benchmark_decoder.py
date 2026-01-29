"""
Benchmark: 12-Layer Transformer Decoder Stack.

Compares:
1. PyTorch Eager: Standard PyTorch ops
2. PyTorch Compiled: torch.compile with max-autotune
3. Triton-Accelerated: Custom Triton kernels

Usage:
    python -m benchmarks.benchmark_decoder
    python -m benchmarks.benchmark_decoder --batch-size 16 --seq-len 2048
"""

import argparse
import time
import torch
import torch.nn as nn

from pytorch_baseline.decoder_block import PyTorchDecoderBlock
from triton_kernels.decoder_block import TritonDecoderBlock


class StackWrapper(nn.Module):
    """Wrapper to run multiple decoder layers sequentially."""
    
    def __init__(self, layers: nn.ModuleList):
        super().__init__()
        self.layers = layers
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def benchmark_decoder_stack(
    batch_size: int = 8,
    seq_len: int = 1024,
    hidden_size: int = 1024,
    num_heads: int = 16,
    expansion_ratio: int = 4,
    num_layers: int = 12,
    warmup: int = 20,
    iters: int = 50,
):
    """
    Benchmark 12-layer decoder stack: PyTorch eager vs torch.compile vs Triton.
    
    Args:
        batch_size: Batch size
        seq_len: Sequence length
        hidden_size: Model dimension
        num_heads: Number of attention heads
        expansion_ratio: MLP expansion ratio
        num_layers: Number of decoder layers
        warmup: Number of warmup iterations
        iters: Number of benchmark iterations
    """
    torch.manual_seed(42)
    device = "cuda"
    dtype = torch.float16

    print("=" * 60)
    print("TRANSFORMER DECODER STACK BENCHMARK")
    print("=" * 60)
    print(f"Config: B={batch_size} S={seq_len} H={hidden_size} Heads={num_heads}")
    print(f"        ExpRatio={expansion_ratio} Layers={num_layers} Dtype={dtype}")
    print("=" * 60)

    # -------- Build models --------
    print("\nInitializing models...")

    pytorch_layers = nn.ModuleList([
        PyTorchDecoderBlock(
            d_model=hidden_size, num_heads=num_heads,
            expansion_ratio=expansion_ratio, dtype=dtype, device=device
        ).eval()
        for _ in range(num_layers)
    ])

    triton_layers = nn.ModuleList([
        TritonDecoderBlock(
            d_model=hidden_size, num_heads=num_heads,
            expansion_ratio=expansion_ratio, dtype=dtype, device=device
        ).eval()
        for _ in range(num_layers)
    ])

    pytorch_stack = StackWrapper(pytorch_layers).eval()
    triton_stack = StackWrapper(triton_layers).eval()

    # Compiled PyTorch stack
    print("Compiling PyTorch stack (mode='max-autotune')...")
    compiled_stack = torch.compile(pytorch_stack, mode="max-autotune")

    # -------- Sync weights --------
    print("Synchronizing weights (PyTorch -> Triton)...")
    with torch.no_grad():
        for i in range(num_layers):
            triton_layers[i].q_proj.weight.copy_(pytorch_layers[i].q_proj.weight)
            triton_layers[i].k_proj.weight.copy_(pytorch_layers[i].k_proj.weight)
            triton_layers[i].v_proj.weight.copy_(pytorch_layers[i].v_proj.weight)
            triton_layers[i].o_proj.weight.copy_(pytorch_layers[i].o_proj.weight)
            triton_layers[i].w1.copy_(pytorch_layers[i].w1)
            triton_layers[i].w3.copy_(pytorch_layers[i].w3)
            triton_layers[i].w2.copy_(pytorch_layers[i].w2)

    # -------- Input data --------
    x = torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=dtype)

    # -------- Correctness check --------
    print("\n--- Correctness Check ---")
    with torch.inference_mode():
        y_eager = pytorch_stack(x)
        y_comp = compiled_stack(x)
        y_triton = triton_stack(x)

    max_diff_triton = (y_eager - y_triton).abs().max().item()
    mean_diff_triton = (y_eager - y_triton).abs().mean().item()
    max_diff_comp = (y_eager - y_comp).abs().max().item()

    print(f"Triton vs Eager  | Max: {max_diff_triton:.6f}  Mean: {mean_diff_triton:.6f}")
    print(f"Compile vs Eager | Max: {max_diff_comp:.6f}")

    # -------- Benchmark --------
    print("\n--- Performance Benchmark ---")

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    def bench(model, inp, warmup_iters, bench_iters, extra_warmup=0):
        with torch.inference_mode():
            for _ in range(warmup_iters + extra_warmup):
                model(inp)

        torch.cuda.synchronize()
        start_event.record()
        with torch.inference_mode():
            for _ in range(bench_iters):
                model(inp)
        end_event.record()
        torch.cuda.synchronize()
        return start_event.elapsed_time(end_event) / bench_iters

    print("Warming up Eager stack...")
    eager_ms = bench(pytorch_stack, x, warmup, iters)

    print("Warming up Compiled stack...")
    compiled_ms = bench(compiled_stack, x, warmup, iters, extra_warmup=40)

    print("Warming up Triton stack...")
    triton_ms = bench(triton_stack, x, warmup, iters)

    # -------- Results --------
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"PyTorch eager:    {eager_ms:.3f} ms")
    print(f"PyTorch compiled: {compiled_ms:.3f} ms")
    print(f"Triton stack:     {triton_ms:.3f} ms")
    print("-" * 60)
    print(f"Triton vs Eager:    {eager_ms / triton_ms:.2f}x")
    print(f"Triton vs Compiled: {compiled_ms / triton_ms:.2f}x")
    print(f"Compiled vs Eager:  {eager_ms / compiled_ms:.2f}x")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Benchmark Transformer Decoder Stack")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--seq-len", type=int, default=1024, help="Sequence length")
    parser.add_argument("--hidden-size", type=int, default=1024, help="Hidden dimension")
    parser.add_argument("--num-heads", type=int, default=16, help="Number of attention heads")
    parser.add_argument("--num-layers", type=int, default=12, help="Number of decoder layers")
    parser.add_argument("--warmup", type=int, default=20, help="Warmup iterations")
    parser.add_argument("--iters", type=int, default=50, help="Benchmark iterations")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA not available. Benchmark requires GPU.")
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    benchmark_decoder_stack(
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        hidden_size=args.hidden_size,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        warmup=args.warmup,
        iters=args.iters,
    )


if __name__ == "__main__":
    main()
