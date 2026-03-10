from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Make `python scripts/benchmark.py` work by adding project root to sys.path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_wrapper import ModelWrapper


def benchmark(model_name: str, resolution: int, frames: int, device_name: str) -> float:
    """Run synthetic benchmark and return average FPS."""
    device = torch.device(device_name)
    model = ModelWrapper(model_name=model_name, device=device)

    rng = np.random.default_rng(42)
    dummy = (rng.random((resolution, resolution, 3)) * 255).astype(np.uint8)
    l_channel = model.extract_l_channel(dummy)

    # Warm-up passes reduce one-time kernel/model startup effects.
    for _ in range(5):
        _ = model.colorize_from_l_channel(l_channel)

    start = time.perf_counter()
    for _ in range(frames):
        _ = model.colorize_from_l_channel(l_channel)
    total = time.perf_counter() - start

    return frames / total if total > 0 else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark colorization FPS on CPU/GPU.")
    parser.add_argument("--model", choices=["eccv16", "siggraph17"], default="eccv16")
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--frames", type=int, default=100)
    args = parser.parse_args()

    cpu_fps = benchmark(args.model, args.resolution, args.frames, "cpu")
    print(f"CPU FPS: {cpu_fps:.2f}")

    if torch.cuda.is_available():
        gpu_fps = benchmark(args.model, args.resolution, args.frames, "cuda")
        print(f"GPU FPS: {gpu_fps:.2f}")
    else:
        print("GPU FPS: CUDA not available")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
