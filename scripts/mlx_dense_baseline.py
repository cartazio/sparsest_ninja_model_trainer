#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mlx==0.32.0",
# ]
# ///
"""Dense fp32 control for the NightRoad byte-transformer experiments.

The model and corpus geometry intentionally mirror the Rust mini architecture.
Training starts use the Rust trainer's legacy SplitMix64 stream so paired arms
consume identical byte windows. Validation starts are fixed and RNG-free.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten


MASK64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15


class SplitMix64:
    def __init__(self, seed: int):
        self.state = (seed ^ GOLDEN) & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + GOLDEN) & MASK64
        value = self.state
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
        return (value ^ (value >> 31)) & MASK64


class Linear(nn.Module):
    def __init__(self, input_width: int, output_width: int):
        super().__init__()
        self.weight = mx.random.normal((output_width, input_width)) * 0.02

    def __call__(self, inputs: mx.array) -> mx.array:
        return inputs @ self.weight.T


class RmsNorm(nn.Module):
    def __init__(self, width: int, epsilon: float = 1.0e-6):
        super().__init__()
        self.weight = mx.ones((width,))
        self.epsilon = epsilon

    def __call__(self, inputs: mx.array) -> mx.array:
        scale = mx.rsqrt(mx.mean(inputs * inputs, axis=-1, keepdims=True) + self.epsilon)
        return inputs * scale * self.weight


def rope(inputs: mx.array, theta: float = 10_000.0) -> mx.array:
    # inputs: [batch, time, heads, head_width]
    time_extent = inputs.shape[1]
    half = inputs.shape[-1] // 2
    frequencies = mx.exp(-mx.arange(half, dtype=mx.float32) * (2.0 / inputs.shape[-1]) * mx.log(mx.array(theta)))
    angles = mx.arange(time_extent, dtype=mx.float32)[:, None] * frequencies[None, :]
    cosine = mx.cos(angles)[None, :, None, :]
    sine = mx.sin(angles)[None, :, None, :]
    even = inputs[..., 0::2]
    odd = inputs[..., 1::2]
    return mx.stack((even * cosine - odd * sine, even * sine + odd * cosine), axis=-1).reshape(inputs.shape)


class Block(nn.Module):
    def __init__(self, width: int, heads: int, head_width: int, ff_width: int):
        super().__init__()
        self.heads = heads
        self.head_width = head_width
        self.n1 = RmsNorm(width)
        self.q = Linear(width, heads * head_width)
        self.k = Linear(width, heads * head_width)
        self.v = Linear(width, heads * head_width)
        self.o = Linear(heads * head_width, width)
        self.n2 = RmsNorm(width)
        self.gate = Linear(width, ff_width)
        self.up = Linear(width, ff_width)
        self.down = Linear(ff_width, width)

    def __call__(self, inputs: mx.array) -> mx.array:
        batch, time_extent, _ = inputs.shape
        normalized = self.n1(inputs)
        shape = (batch, time_extent, self.heads, self.head_width)
        query = rope(self.q(normalized).reshape(shape)).transpose(0, 2, 1, 3)
        key = rope(self.k(normalized).reshape(shape)).transpose(0, 2, 1, 3)
        value = self.v(normalized).reshape(shape).transpose(0, 2, 1, 3)
        scores = (query @ key.transpose(0, 1, 3, 2)) / self.head_width**0.5
        causal = mx.triu(mx.full((time_extent, time_extent), -1.0e9), k=1)
        probability = mx.softmax(scores + causal, axis=-1)
        attended = (probability @ value).transpose(0, 2, 1, 3).reshape(batch, time_extent, -1)
        hidden = inputs + self.o(attended)
        normalized = self.n2(hidden)
        return hidden + self.down(nn.silu(self.gate(normalized)) * self.up(normalized))


class DenseByteTransformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, head_width: int, ff_width: int):
        super().__init__()
        self.embedding = mx.random.normal((256, width)) * 0.02
        self.blocks = [Block(width, heads, head_width, ff_width) for _ in range(layers)]
        self.final_norm = RmsNorm(width)

    def __call__(self, tokens: mx.array) -> mx.array:
        hidden = self.embedding[tokens]
        for block in self.blocks:
            hidden = block(hidden)
        return self.final_norm(hidden) @ self.embedding.T


def loss(model: DenseByteTransformer, tokens: mx.array, targets: mx.array) -> mx.array:
    logits = model(tokens)
    return mx.mean(nn.losses.cross_entropy(logits, targets))


def fixed_validation_starts(data_length: int, sequence_length: int, count: int) -> list[int]:
    train_end = int(data_length * 0.95)
    first = train_end
    choices = data_length - train_end - sequence_length
    if count == 1:
        return [first]
    return [first + (choices - 1) * index // (count - 1) for index in range(count)]


def window(data: bytes, start: int, sequence_length: int) -> tuple[mx.array, mx.array]:
    tokens = mx.array(list(data[start : start + sequence_length]), dtype=mx.int32)[None, :]
    targets = mx.array(list(data[start + 1 : start + sequence_length + 1]), dtype=mx.int32)[None, :]
    return tokens, targets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--d-model", type=int, default=768)
    parser.add_argument("--n-layer", type=int, default=17)
    parser.add_argument("--n-head", type=int, default=12)
    parser.add_argument("--d-head", type=int, default=64)
    parser.add_argument("--d-ff", type=int, default=1536)
    parser.add_argument("--seq-len", type=int, default=257)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--val-windows", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data-seed", type=int)
    parser.add_argument("--metadata", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.n_head * args.d_head != args.d_model:
        raise ValueError("n_head * d_head must equal d_model")
    data = args.data.read_bytes()
    train_end = int(len(data) * 0.95)
    train_starts = train_end - args.seq_len
    if train_starts <= 0:
        raise ValueError("training split is shorter than one sequence")
    data_seed = args.data_seed if args.data_seed is not None else args.seed ^ 0xDA7A
    sampler = SplitMix64(data_seed)
    mx.random.seed(args.seed & 0xFFFFFFFF)
    mx.reset_peak_memory()
    model = DenseByteTransformer(args.d_model, args.n_layer, args.n_head, args.d_head, args.d_ff)
    optimizer = optim.Adam(learning_rate=args.lr)
    loss_and_grad = nn.value_and_grad(model, loss)
    mx.eval(model.parameters())
    parameter_count = sum(value.size for _, value in tree_flatten(model.trainable_parameters()))
    linear_ambient = args.n_layer * (
        4 * args.d_model * args.d_model + 3 * args.d_model * args.d_ff
    )
    validation = [window(data, start, args.seq_len) for start in fixed_validation_starts(
        len(data), args.seq_len, args.val_windows
    )]
    print(json.dumps({
        "schema": "nightroad.mlx-dense-baseline.v1",
        "device": mx.device_info(),
        "dtype": "float32",
        "parameter_count": parameter_count,
        "linear_ambient": linear_ambient,
        "seed": args.seed,
        "data_seed": data_seed,
        "train_windows": train_starts,
        "validation_starts": fixed_validation_starts(len(data), args.seq_len, args.val_windows),
    }, sort_keys=True), flush=True)
    print("step\ttrain\tval\twall_s\tpeak_metal_bytes", flush=True)
    start_time = time.perf_counter()
    running_loss = 0.0
    running_count = 0
    for step in range(1, args.steps + 1):
        start = sampler.next_u64() % train_starts
        tokens, targets = window(data, start, args.seq_len)
        value, gradients = loss_and_grad(model, tokens, targets)
        optimizer.update(model, gradients)
        mx.eval(model.parameters(), optimizer.state, value)
        running_loss += value.item()
        running_count += 1
        if step % args.eval_every == 0 or step == args.steps:
            validation_losses = [loss(model, tokens, targets) for tokens, targets in validation]
            mx.eval(*validation_losses)
            validation_loss = sum(item.item() for item in validation_losses) / len(validation_losses)
            print(
                f"{step}\t{running_loss / running_count:.6f}\t{validation_loss:.6f}\t"
                f"{time.perf_counter() - start_time:.3f}\t{mx.get_peak_memory()}",
                flush=True,
            )
            running_loss = 0.0
            running_count = 0
    if args.metadata is not None:
        args.metadata.write_text(json.dumps({
            "schema": "nightroad.mlx-dense-baseline.v1",
            "steps": args.steps,
            "seed": args.seed,
            "data_seed": data_seed,
            "parameter_count": parameter_count,
            "linear_ambient": linear_ambient,
            "peak_metal_bytes": mx.get_peak_memory(),
        }, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
