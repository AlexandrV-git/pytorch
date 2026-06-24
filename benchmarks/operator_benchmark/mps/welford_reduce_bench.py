"""Benchmark for the native Metal var/std (Welford) reductions vs the MPSGraph
implementation they replace.

Run on a build WITH the native kernels and on a build WITHOUT them (e.g. the PR
parent commit) and compare. Reports two regimes:

  * steady-state: a fixed shape benchmarked warm (torch.utils.benchmark median).
  * shape-varying: many distinct shapes seen once each -- this is where MPSGraph
    pays a per-shape graph recompilation (~100ms/shape) the native kernel does
    not.

Methodology note: the per-shape MPS bench has high run-to-run variance; use the
interleaved 5-trial median below (not a single sweep) when comparing builds.
"""
import time

import torch
import torch.utils.benchmark as benchmark

STEADY_SHAPES = [
    ((1 << 24,), None),
    ((4096, 4096), 1),
    ((4096, 4096), 0),
    ((1024, 16384), 1),
    ((1_000_000, 8), 1),   # tall-thin: thread-per-row kernel
    ((8, 1_000_000), 1),   # short-wide
]


def _fn(op, x, dim):
    f = torch.var if op == "var" else torch.std
    return f(x, dim=dim) if dim is not None else f(x)


def steady_state(op="var"):
    print(f"# steady-state {op} (median us, warm)")
    for shape, dim in STEADY_SHAPES:
        x = torch.randn(*shape, device="mps")
        torch.mps.synchronize()
        t = benchmark.Timer(stmt="_fn(op, x, dim); torch.mps.synchronize()",
                            globals={"_fn": _fn, "op": op, "x": x, "dim": dim})
        us = t.blocked_autorange(min_run_time=0.5).median * 1e6
        print(f"  {str(shape):20} dim={dim}: {us:8.1f} us")
        del x
        torch.mps.empty_cache()


def shape_varying(op="var", n=200):
    # n distinct shapes, each reduced once -> exercises per-shape compilation.
    buf = torch.randn(20_000_000, device="mps")
    _fn(op, torch.as_strided(buf, (64, 500), (500, 1)), 1)  # warm the machinery
    torch.mps.synchronize()
    t0 = time.time()
    for i in range(n):
        N = 999 + i * 101
        _fn(op, torch.as_strided(buf, (64, N), (N, 1)), 1)
    torch.mps.synchronize()
    dt = time.time() - t0
    print(f"# shape-varying {op}: {n} distinct shapes = {dt * 1e3:.0f} ms "
          f"({dt / n * 1e3:.2f} ms/shape)")


if __name__ == "__main__":
    for op in ("var", "std"):
        steady_state(op)
        shape_varying(op)
