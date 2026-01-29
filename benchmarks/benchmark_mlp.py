"""
Benchmark: MLP Layer (Triton Fused vs PyTorch).

Compares:
1. PyTorch Eager: Standard PyTorch ops
2. PyTorch Compiled: torch.compile with max-autotune
3. Triton Fused: Custom Triton kernels (rmsnorm_geglu + matmul_add)

Usage:
    python -m benchmarks.benchmark_mlp
    python -m benchmarks.benchmark_mlp --batch-size 16 --hidden-size 2048
"""

import argparse
import time
import torch
import torch.nn as nn

from pytorch_baseline.mlp import EagerGemma3MLP
from triton_kernels.mlp import rmsnorm_geglu, matmul_add


class Gemma3FusedMLP(nn.Module):
    """Triton-fused Gemma-style MLP using custom kernels."""
    
    def __init__(
        self,
        hidden_size: int = 768,
        expansion_size: int = 3072,
        eps: float = 1e-6,
        dtype: torch.dtype = torch.float16,
        device: str = "cuda",
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.expansion_size = expansion_size
        self.eps = eps

        self.w1 = nn.Parameter(torch.empty(hidden_size, expansion_size, device=device, dtype=dtype))
        self.w3 = nn.Parameter(torch.empty(hidden_size, expansion_size, device=device, dtype=dtype))
        self.w2 = nn.Parameter(torch.empty(expansion_size, hidden_size, device=device, dtype=dtype))

        nn.init.normal_(self.w1, std=0.02)
        nn.init.normal_(self.w3, std=0.02)
        nn.init.normal_(self.w2, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError("Expected input shape [B, S, D].")
        
        b, s, d = x.shape
        x_2d = x.reshape(b * s, d).contiguous()

        # Fused Op 1: RMSNorm + GeGLU
        g = rmsnorm_geglu(x_2d, self.w1, self.w3, eps=self.eps)

        # Fused Op 2: Matmul + Residual Add
        out = matmul_add(g, self.w2, x_2d)

        return out.reshape(b, s, d)


class StackWrapper(nn.Module):
    """Wrapper to run multiple MLP layers sequentially."""
    
    def __init__(self, layers: nn.ModuleList):
        super().__init__()
        self.layers = layers
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


def benchmark_mlp(
    batch_size: int = 8,
    seq_len: int = 1024,
    hidden_size: int = 1024,
    expansion_size: int = 4096,
    num_layers: int = 12,
    warmup: int = 10,
    iters: int = 50,
):
    """
    Benchmark MLP layer stack: PyTorch eager vs torch.compile vs Triton fused.
    
    Args:
        batch_size: Batch size
        seq_len: Sequence length
        hidden_size: Model dimension
        expansion_size: MLP intermediate dimension
        num_layers: Number of MLP layers
        warmup: Number of warmup iterations
        iters: Number of benchmark iterations
    """
    torch.manual_seed(42)
    device = "cuda"
    dtype = torch.float16

    print("=" * 60)
    print("MLP LAYER BENCHMARK")
    print("=" * 60)
    print(f"Config: B={batch_size} S={seq_len} H={hidden_size} Exp={expansion_size}")
    print(f"        Layers={num_layers} Dtype={dtype}")
    print("=" * 60)

    # -------- Build models --------
    print("\nInitializing models...")

    fused_layers = nn.ModuleList([
        Gemma3FusedMLP(hidden_size=hidden_size, expansion_size=expansion_size, dtype=dtype, device=device)
        for _ in range(num_layers)
    ])

    eager_layers = nn.ModuleList([
        EagerGemma3MLP(hidden_size=hidden_size, expansion_size=expansion_size, dtype=dtype, device=device)
        for _ in range(num_layers)
    ])

    # Sync weights
    with torch.no_grad():
        for i in range(num_layers):
            eager_layers[i].w1.data.copy_(fused_layers[i].w1.data)
            eager_layers[i].w3.data.copy_(fused_layers[i].w3.data)
            eager_layers[i].w2.data.copy_(fused_layers[i].w2.data)

    eager_stack = StackWrapper(eager_layers).eval()
    fused_stack = StackWrapper(fused_layers).eval()

    print("Compiling PyTorch model (mode='max-autotune')...")
    compiled_stack = torch.compile(eager_stack, mode='max-autotune')

    # -------- Input data --------
    x = torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=dtype)

    # -------- Correctness check --------
    print("\n--- Correctness Check ---")
    with torch.no_grad():
        y_eager = eager_stack(x)
        y_fused = fused_stack(x)

    max_diff = (y_eager - y_fused).abs().max().item()
    print(f"Fused vs Eager Max Diff: {max_diff:.6f}")

    # -------- Benchmark --------
    print("\n--- Running Benchmarks ---")

    def benchmark(name, model, input_tensor):
        torch.cuda.synchronize()
        start = time.time()
        with torch.inference_mode():
            for _ in range(iters):
                model(input_tensor)
        torch.cuda.synchronize()
        return (time.time() - start) / iters * 1000

    # Warmup
    print("Warming up Eager model...")
    with torch.inference_mode():
        for _ in range(warmup):
            eager_stack(x)
    eager_time = benchmark("Eager PyTorch", eager_stack, x)
    print(f"Eager PyTorch:    {eager_time:.3f} ms")

    print("Warming up Compiled model...")
    with torch.inference_mode():
        for _ in range(warmup + 20):
            compiled_stack(x)
    compiled_time = benchmark("Compiled PyTorch", compiled_stack, x)
    print(f"Compiled PyTorch: {compiled_time:.3f} ms")

    print("Warming up Fused model...")
    with torch.inference_mode():
        for _ in range(warmup):
            fused_stack(x)
    fused_time = benchmark("Triton Fused", fused_stack, x)
    print(f"Triton Fused:     {fused_time:.3f} ms")

    # -------- Results --------
    print("\n" + "=" * 60)
    print("SPEEDUPS")
    print("=" * 60)
    print(f"Triton vs Eager:    {eager_time / fused_time:.2f}x")
    print(f"Triton vs Compiled: {compiled_time / fused_time:.2f}x")
    print(f"Compiled vs Eager:  {eager_time / compiled_time:.2f}x")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Benchmark MLP Layers")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--seq-len", type=int, default=1024, help="Sequence length")
    parser.add_argument("--hidden-size", type=int, default=1024, help="Hidden dimension")
    parser.add_argument("--expansion-size", type=int, default=4096, help="MLP expansion size")
    parser.add_argument("--num-layers", type=int, default=12, help="Number of MLP layers")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations")
    parser.add_argument("--iters", type=int, default=50, help="Benchmark iterations")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA not available. Benchmark requires GPU.")
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    benchmark_mlp(
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        hidden_size=args.hidden_size,
        expansion_size=args.expansion_size,
        num_layers=args.num_layers,
        warmup=args.warmup,
        iters=args.iters,
    )


if __name__ == "__main__":
    main()
