#!/usr/bin/env python3
"""Pair A (forced MPSGraph) vs B (Metal) softmax bench results.

speedup = A_us / B_us  (>1 => Metal FASTER = good; <1 => Metal slower = regression)
Per cell we take the median over reps of A and of B independently, then ratio.
A cell is a REGRESSION if speedup < REG_THRESH (default 0.95).
"""
import glob
import json
import os
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/bench_out"
REG = float(os.environ.get("REG_THRESH", "0.95"))


def load(prefix):
    cells = {}  # (shape,dtype,kind) -> list of median_us
    for f in sorted(glob.glob(os.path.join(OUT, prefix + "_*.json"))):
        try:
            d = json.load(open(f))
        except Exception as e:
            print("skip", f, e, file=sys.stderr)
            continue
        for r in d["results"]:
            if "error" in r:
                continue
            k = (r["shape"], r["dtype"], r["kind"])
            cells.setdefault(k, []).append(r["median_us"])
    return cells


def med(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2]


A = load("A")
B = load("B")
keys = sorted(set(A) & set(B))
rows = []
for k in keys:
    a = med(A[k])
    b = med(B[k])
    sp = a / b if b > 0 else float("inf")
    rows.append((k, a, b, sp))

regs = [r for r in rows if r[3] < REG]
regs.sort(key=lambda r: r[3])

print("=== ALL CELLS (speedup = MPSGraph_us / Metal_us; <1 = Metal slower) ===")
print("%-22s %-5s %-7s %9s %9s %7s" % ("shape", "dt", "kind", "A(MG)us", "B(Mtl)us", "speedup"))
for (k, a, b, sp) in sorted(rows, key=lambda r: r[3]):
    flag = "  REG" if sp < REG else ""
    print("%-22s %-5s %-7s %9.2f %9.2f %7.3f%s" % (k[0], k[1], k[2], a, b, sp, flag))

print()
print("=== REGRESSIONS (speedup < %.2f): %d ===" % (REG, len(regs)))
for (k, a, b, sp) in regs:
    print("%-22s %-5s %-7s  Metal=%.2fus MPSGraph=%.2fus  %.3fx  (Metal +%.2fus)" % (
        k[0], k[1], k[2], b, a, sp, b - a))
print()
print("TOTAL CELLS=%d  REGRESSIONS=%d" % (len(rows), len(regs)))
