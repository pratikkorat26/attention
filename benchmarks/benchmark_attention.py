"""
Benchmark: Attention Layer (Triton Flash vs PyTorch SDPA).

Compares:
1. PyTorch Baseline: SDPA with KV cache
2. Triton Flash: Custom flash attention kernels

Usage:
    python -m benchmarks.benchmark_attention
"""

import argparse
import time
import torch
import torch.nn as nn

from pytorch_baseline.attention import PyTorchBaselineAttention
from triton_kernels.attention import flash_prefill, flash_decode, kv_append
from pytorch_baseline.utils import precompute_freqs_cis, apply_rope_torch


class FlashAttentionLayer(nn.Module):
    """Attention layer using Triton flash attention kernels."""
    
    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int, max_seq_len: int = 4096):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_heads
        self.max_seq_len = max_seq_len
        self.gqa_group = num_heads // num_kv_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        cos, sin = precompute_freqs_cis(self.head_dim, max_seq_len)
        self.register_buffer("cos_table", cos, persistent=False)
        self.register_buffer("sin_table", sin, persistent=False)

        self.k_cache = None
        self.v_cache = None
        self.cache_lens = None

    def reset_cache(self, batch_size: int, device: torch.device):
        self.k_cache = torch.zeros(
            (batch_size, self.num_kv_heads, self.max_seq_len, self.head_dim),
            device=device, dtype=torch.float16
        )
        self.v_cache = torch.zeros(
            (batch_size, self.num_kv_heads, self.max_seq_len, self.head_dim),
            device=device, dtype=torch.float16
        )
        self.cache_lens = torch.zeros((batch_size,), device=device, dtype=torch.int32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        device = x.device

        q = self.q_proj(x).view(B, L, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(B, L, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(B, L, self.num_kv_heads, self.head_dim)

        if self.k_cache is None or self.k_cache.shape[0] != B:
            self.reset_cache(B, device)

        if L > 1:
            # Prefill
            c_rope = self.cos_table[:L].view(L, self.head_dim)
            s_rope = self.sin_table[:L].view(L, self.head_dim)

            q_rot = apply_rope_torch(q.transpose(1, 2), c_rope, s_rope)
            k_rot = apply_rope_torch(k.transpose(1, 2), c_rope, s_rope)

            self.k_cache[:, :, :L, :] = k_rot
            self.v_cache[:, :, :L, :] = v.transpose(1, 2)
            self.cache_lens.fill_(L)

            q_in = q_rot.contiguous()
            k_in = k_rot.contiguous()
            v_in = v.transpose(1, 2).contiguous()

            q_lens = torch.full((B,), L, device=device, dtype=torch.int32)
            attn_out = flash_prefill(q_in, k_in, v_in, q_lens, self.cache_lens, self.gqa_group)
            output = attn_out.transpose(1, 2).reshape(B, L, self.d_model)
        else:
            # Decode
            cur_pos = self.cache_lens
            c_list = self.cos_table[cur_pos.long()].view(B, 1, 1, self.head_dim)
            s_list = self.sin_table[cur_pos.long()].view(B, 1, 1, self.head_dim)

            q_rot = apply_rope_torch(q.transpose(1, 2), c_list, s_list).transpose(1, 2)

            k_new = k.squeeze(1)
            v_new = v.squeeze(1)

            kv_append(k_new.contiguous(), v_new.contiguous(),
                      self.k_cache, self.v_cache,
                      self.cache_lens,
                      self.cos_table, self.sin_table)

            self.cache_lens += 1

            q_in = q_rot.transpose(1, 2).squeeze(2).contiguous()
            attn_out = flash_decode(q_in, self.k_cache, self.v_cache, self.cache_lens, self.gqa_group)
            output = attn_out.unsqueeze(1).reshape(B, L, self.d_model)

        return self.o_proj(output)


def benchmark_attention(
    batch_size: int = 4,
    prefill_len: int = 512,
    decode_steps: int = 50,
    d_model: int = 4096,
    num_heads: int = 32,
    num_kv_heads: int = 32,
    warmup: int = 5,
    iters: int = 20,
):
    """Benchmark attention layer: PyTorch SDPA vs Triton Flash."""
    device = "cuda"

    print("=" * 60)
    print("ATTENTION LAYER BENCHMARK")
    print("=" * 60)
    print(f"Config: B={batch_size} Prefill={prefill_len} D={d_model}")
    print(f"        Heads={num_heads} KV_Heads={num_kv_heads}")
    print("=" * 60)

    # Initialize layers
    triton_layer = FlashAttentionLayer(d_model, num_heads, num_kv_heads).to(device).half()
    torch_layer = PyTorchBaselineAttention(d_model, num_heads, num_kv_heads).to(device).half()

    torch_layer.load_state_dict(triton_layer.state_dict(), strict=False)

    print("Compiling PyTorch Baseline...")
    torch_layer = torch.compile(torch_layer)

    # Correctness Check
    print("\n--- Correctness Check ---")
    triton_layer.reset_cache(batch_size, device)
    torch_layer.reset_cache(batch_size, device)
    prompt = torch.randn(batch_size, prefill_len, d_model, device=device, dtype=torch.float16)

    out_tri = triton_layer(prompt)
    out_torch = torch_layer(prompt)
    print(f"Max Diff (Prefill): {(out_tri - out_torch).abs().max().item():.6f}")

    # Decode correctness
    decode_token = torch.randn(batch_size, 1, d_model, device=device, dtype=torch.float16)
    max_dec_diff = 0.0
    for _ in range(10):
        out_tri_d = triton_layer(decode_token)
        out_torch_d = torch_layer(decode_token)
        max_dec_diff = max(max_dec_diff, (out_tri_d - out_torch_d).abs().max().item())
    print(f"Max Diff (Decode):  {max_dec_diff:.6f}")

    # Performance Test
    print("\n--- Performance Test ---")

    # Prefill benchmark
    for _ in range(warmup):
        triton_layer.reset_cache(batch_size, device)
        triton_layer(prompt)

    torch.cuda.synchronize()
    start = time.time()
    for _ in range(iters):
        triton_layer.reset_cache(batch_size, device)
        triton_layer(prompt)
    torch.cuda.synchronize()
    tri_pre_ms = (time.time() - start) / iters * 1000

    for _ in range(warmup):
        torch_layer.reset_cache(batch_size, device)
        torch_layer(prompt)

    torch.cuda.synchronize()
    start = time.time()
    for _ in range(iters):
        torch_layer.reset_cache(batch_size, device)
        torch_layer(prompt)
    torch.cuda.synchronize()
    torch_pre_ms = (time.time() - start) / iters * 1000

    print(f"Prefill | PyTorch: {torch_pre_ms:.2f} ms | Triton: {tri_pre_ms:.2f} ms | Speedup: {torch_pre_ms/tri_pre_ms:.2f}x")

    # Decode benchmark
    triton_layer.reset_cache(batch_size, device)
    triton_layer(prompt)
    torch_layer.reset_cache(batch_size, device)
    torch_layer(prompt)

    for _ in range(warmup):
        triton_layer(decode_token)

    torch.cuda.synchronize()
    start = time.time()
    for _ in range(decode_steps):
        triton_layer(decode_token)
    torch.cuda.synchronize()
    tri_dec_ms = (time.time() - start) / decode_steps * 1000

    for _ in range(warmup):
        torch_layer(decode_token)

    torch.cuda.synchronize()
    start = time.time()
    for _ in range(decode_steps):
        torch_layer(decode_token)
    torch.cuda.synchronize()
    torch_dec_ms = (time.time() - start) / decode_steps * 1000

    print(f"Decode  | PyTorch: {torch_dec_ms:.3f} ms | Triton: {tri_dec_ms:.3f} ms | Speedup: {torch_dec_ms/tri_dec_ms:.2f}x")


def main():
    parser = argparse.ArgumentParser(description="Benchmark Attention Layer")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--prefill-len", type=int, default=512, help="Prefill sequence length")
    parser.add_argument("--decode-steps", type=int, default=50, help="Number of decode steps")
    parser.add_argument("--d-model", type=int, default=4096, help="Model dimension")
    parser.add_argument("--num-heads", type=int, default=32, help="Number of attention heads")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA not available. Benchmark requires GPU.")
        return

    benchmark_attention(
        batch_size=args.batch_size,
        prefill_len=args.prefill_len,
        decode_steps=args.decode_steps,
        d_model=args.d_model,
        num_heads=args.num_heads,
    )


if __name__ == "__main__":
    main()
