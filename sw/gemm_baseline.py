#!/usr/bin/env python3
"""
Standalone 2D GEMM Software Baseline & Test-Vector Generator (Project B7).

Features:
- Supports configurable square (--size 64 / 128) or rectangular (--M --N --K) 2D GEMM:
      C[M, N] = A[M, K] @ B[K, N]
- Supports configurable integer precision (--dtype int16 or int32, plus --acc-dtype).
  By default:
    * int16 mode: A, B in int16, accumulation & output C in int32 (matches FPGA DSP48E1 16x16->32 MAC)
    * int32 mode: A, B in int32, accumulation & output C in int32
- Reports total MACs, total OPs (2*M*N*K), memory footprint, arithmetic intensity,
  NumPy baseline latency/GOPS (and optional pure-Python loop baseline for A9 reference).
- Exports C/RTL Co-sim & PYNQ DMA test vectors (.txt, .bin, meta.json).
- Verifies external C-sim / Co-sim / PYNQ output files via --verify.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


DTYPE_MAP = {
    "int8": np.int8,
    "int16": np.int16,
    "int32": np.int32,
    "int64": np.int64,
}


def naive_python_gemm(A_list: list, B_list: list, M: int, N: int, K: int) -> list:
    """Pure-Python 3-nested-loop GEMM reference (useful for small sizes / loop sanity check)."""
    # Transpose B in Python lists for slightly cleaner inner access while remaining pure Python
    B_T = [[B_list[k][n] for k in range(K)] for n in range(N)]
    C_list = [[0] * N for _ in range(M)]
    for m in range(M):
        row_a = A_list[m]
        row_c = C_list[m]
        for n in range(N):
            col_b = B_T[n]
            acc = 0
            for k in range(K):
                acc += row_a[k] * col_b[k]
            row_c[n] = acc
    return C_list


def generate_matrices(
    M: int,
    N: int,
    K: int,
    in_dtype: np.dtype,
    min_val: int,
    max_val: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically generate integer input matrices A (MxK) and B (KxN)."""
    rng = np.random.default_rng(seed)
    A = rng.integers(min_val, max_val + 1, size=(M, K), dtype=in_dtype)
    B = rng.integers(min_val, max_val + 1, size=(K, N), dtype=in_dtype)
    return A, B


def compute_reference_and_benchmark(
    A: np.ndarray,
    B: np.ndarray,
    acc_dtype: np.dtype,
    repeats: int = 50,
    warmup: int = 5,
    run_naive: bool = False,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Compute golden GEMM result in acc_dtype and measure software baseline timings."""
    M, K = A.shape
    _, N = B.shape

    # Cast inputs to accumulator precision before matmul so NumPy accumulates without int16 wrap-around
    A_acc = A.astype(acc_dtype, copy=True)
    B_acc = B.astype(acc_dtype, copy=True)

    for _ in range(warmup):
        _ = np.matmul(A_acc, B_acc)

    timings_ms = []
    C_golden: Optional[np.ndarray] = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        C_golden = np.matmul(A_acc, B_acc)
        t1 = time.perf_counter()
        timings_ms.append((t1 - t0) * 1e3)

    assert C_golden is not None
    total_macs = M * N * K
    total_ops = 2 * total_macs

    median_ms = statistics.median(timings_ms)
    mean_ms = statistics.mean(timings_ms)
    min_ms = min(timings_ms)
    gops_median = (total_ops / (median_ms * 1e-3)) / 1e9 if median_ms > 0 else 0.0

    stats: Dict[str, float] = {
        "numpy_min_ms": round(min_ms, 6),
        "numpy_median_ms": round(median_ms, 6),
        "numpy_mean_ms": round(mean_ms, 6),
        "numpy_gops": round(gops_median, 6),
        "numpy_mops": round(gops_median * 1e3, 4),
    }

    if run_naive:
        A_py = A.tolist()
        B_py = B.tolist()
        t0 = time.perf_counter()
        C_py = naive_python_gemm(A_py, B_py, M, N, K)
        t1 = time.perf_counter()
        naive_ms = (t1 - t0) * 1e3
        C_py_arr = np.array(C_py, dtype=acc_dtype)
        if not np.array_equal(C_golden, C_py_arr):
            raise AssertionError("Internal error: pure-Python GEMM differs from NumPy GEMM!")
        stats["naive_python_ms"] = round(naive_ms, 4)
        stats["naive_python_mops"] = round((total_ops / (naive_ms * 1e-3)) / 1e6, 4)
        stats["numpy_speedup_over_naive"] = round(naive_ms / median_ms, 2) if median_ms > 0 else 0.0

    return C_golden, stats


def save_matrix_txt(path: Path, mat: np.ndarray) -> None:
    """Save 2D integer matrix as row-major whitespace-separated text for C/HLS testbench."""
    np.savetxt(path, mat, fmt="%d", delimiter=" ")


def export_vectors(
    export_dir: Path,
    A: np.ndarray,
    B: np.ndarray,
    C_golden: np.ndarray,
    meta: Dict,
) -> None:
    """Export A, B, C_golden in both .txt (HLS C-sim/Co-sim) and .bin (PYNQ DMA) formats."""
    export_dir.mkdir(parents=True, exist_ok=True)

    save_matrix_txt(export_dir / "A.txt", A)
    save_matrix_txt(export_dir / "B.txt", B)
    save_matrix_txt(export_dir / "C_golden.txt", C_golden)

    np.ascontiguousarray(A).tofile(export_dir / "A.bin")
    np.ascontiguousarray(B).tofile(export_dir / "B.bin")
    np.ascontiguousarray(C_golden).tofile(export_dir / "C_golden.bin")

    with open(export_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def verify_candidate_output(
    candidate_path: Path,
    C_golden: np.ndarray,
) -> bool:
    """Verify an external C-sim / Co-sim / PYNQ output file (.txt or .bin) against C_golden."""
    if not candidate_path.exists():
        print(f"[VERIFY ERROR] File not found: {candidate_path}", file=sys.stderr)
        return False

    if candidate_path.suffix.lower() == ".bin":
        cand = np.fromfile(candidate_path, dtype=C_golden.dtype)
        if cand.size != C_golden.size:
            print(
                f"[VERIFY FAIL] Element count mismatch: got {cand.size}, expected {C_golden.size}",
                file=sys.stderr,
            )
            return False
        cand = cand.reshape(C_golden.shape)
    else:
        cand = np.loadtxt(candidate_path, dtype=np.int64).reshape(C_golden.shape)

    diff = np.abs(cand.astype(np.int64) - C_golden.astype(np.int64))
    mismatches = int(np.count_nonzero(diff))
    max_err = int(diff.max()) if diff.size > 0 else 0

    if mismatches == 0:
        print(
            f"[VERIFY PASS] {candidate_path} matches C_golden exactly! "
            f"(elements={C_golden.size}, max_abs_err=0, checksum={int(C_golden.astype(np.int64).sum())})"
        )
        return True

    first_idx = tuple(int(x) for x in np.argwhere(diff > 0)[0])
    print(
        f"[VERIFY FAIL] {candidate_path} has {mismatches}/{C_golden.size} mismatches "
        f"(max_abs_err={max_err}). First mismatch at {first_idx}: "
        f"got {cand[first_idx]}, expected {C_golden[first_idx]}",
        file=sys.stderr,
    )
    return False


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="2D GEMM Software Baseline & Golden Vector Generator for Project B7"
    )
    parser.add_argument(
        "--size",
        type=int,
        default=64,
        help="Square matrix dimension M=N=K (default: 64; e.g. 64 or 128). Overridden by --M/--N/--K.",
    )
    parser.add_argument("--M", type=int, default=None, help="Matrix A/C row dimension M")
    parser.add_argument("--N", type=int, default=None, help="Matrix B/C col dimension N")
    parser.add_argument("--K", type=int, default=None, help="Reduction dimension K")
    parser.add_argument(
        "--dtype",
        choices=["int16", "int32"],
        default="int16",
        help="Input element precision for A and B (default: int16)",
    )
    parser.add_argument(
        "--acc-dtype",
        choices=["int16", "int32", "int64"],
        default="int32",
        help="Accumulator & output C precision (default: int32, preventing MAC overflow)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic vectors")
    parser.add_argument("--min-val", type=int, default=-12, help="Minimum random input integer (default: -12)")
    parser.add_argument("--max-val", type=int, default=12, help="Maximum random input integer (default: 12)")
    parser.add_argument("--repeats", type=int, default=100, help="Benchmark repetitions for NumPy GEMM")
    parser.add_argument(
        "--naive",
        action="store_true",
        help="Also benchmark pure-Python triple-nested loop GEMM (recommended for size <= 128)",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Export test vectors to default directory data/vectors/gemm_<M>x<N>x<K>_<dtype>/",
    )
    parser.add_argument(
        "--export-dir",
        type=str,
        default=None,
        help="Custom output directory for exported test vectors (.txt, .bin, meta.json)",
    )
    parser.add_argument(
        "--verify",
        type=str,
        default=None,
        help="Path to a C-sim / Co-sim / PYNQ output matrix (.txt or .bin) to verify against golden C",
    )
    parser.defaults_repo_root = repo_root  # type: ignore[attr-defined]
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    M = args.M if args.M is not None else args.size
    N = args.N if args.N is not None else args.size
    K = args.K if args.K is not None else args.size

    in_dtype = DTYPE_MAP[args.dtype]
    acc_dtype = DTYPE_MAP[args.acc_dtype]
    if np.dtype(acc_dtype).itemsize < np.dtype(in_dtype).itemsize:
        print(
            f"[WARN] Accumulator dtype ({args.acc_dtype}) is narrower than input dtype ({args.dtype}); "
            f"promoting accumulator to {args.dtype}."
        )
        acc_dtype = in_dtype
        args.acc_dtype = args.dtype

    A, B = generate_matrices(M, N, K, in_dtype, args.min_val, args.max_val, args.seed)
    C_golden, bench_stats = compute_reference_and_benchmark(
        A,
        B,
        acc_dtype=acc_dtype,
        repeats=args.repeats,
        run_naive=args.naive,
    )

    total_macs = M * N * K
    total_ops = 2 * total_macs
    bytes_a = A.nbytes
    bytes_b = B.nbytes
    bytes_c = C_golden.nbytes
    total_bytes = bytes_a + bytes_b + bytes_c
    arith_intensity = total_ops / total_bytes if total_bytes > 0 else 0.0
    checksum = int(C_golden.astype(np.int64).sum())
    c_min = int(C_golden.min())
    c_max = int(C_golden.max())

    print("=" * 72)
    print(" B7 2D GEMM Software Baseline & Reference Generator")
    print("=" * 72)
    print(f" Platform          : {platform.machine()} ({platform.system()} {platform.release()})")
    print(f" Python / NumPy    : Python {platform.python_version()} / NumPy {np.__version__}")
    print(f" Problem Size      : M={M}, N={N}, K={K}  (C[{M}x{N}] = A[{M}x{K}] * B[{K}x{N}])")
    print(f" Precision         : Input={args.dtype} ({A.itemsize*8}-bit), Acc/Output={args.acc_dtype} ({C_golden.itemsize*8}-bit)")
    print(f" Value Range & Seed: [{args.min_val}, {args.max_val}], seed={args.seed}")
    print("-" * 72)
    print(f" Total MACs        : {total_macs:,}")
    print(f" Total Operations  : {total_ops:,} OPs (2 * M * N * K)")
    print(
        f" Memory Footprint  : A={bytes_a/1024:.2f} KB, B={bytes_b/1024:.2f} KB, "
        f"C={bytes_c/1024:.2f} KB (Total={total_bytes/1024:.2f} KB)"
    )
    print(f" Arith. Intensity  : {arith_intensity:.2f} OPs/Byte (compulsory traffic)")
    print("-" * 72)
    print(
        f" NumPy Baseline    : median={bench_stats['numpy_median_ms']:.4f} ms "
        f"(min={bench_stats['numpy_min_ms']:.4f} ms, mean={bench_stats['numpy_mean_ms']:.4f} ms)"
    )
    print(
        f" NumPy Throughput  : {bench_stats['numpy_mops']:.2f} MOPS "
        f"({bench_stats['numpy_gops']:.4f} GOPS)"
    )
    if "naive_python_ms" in bench_stats:
        print(
            f" Pure-Python Loop  : {bench_stats['naive_python_ms']:.2f} ms "
            f"({bench_stats['naive_python_mops']:.2f} MOPS, "
            f"NumPy speedup={bench_stats['numpy_speedup_over_naive']}x)"
        )
    print("-" * 72)
    print(f" Golden Summary    : checksum={checksum}, range=[{c_min}, {c_max}]")
    preview_r = min(4, M)
    preview_c = min(4, N)
    print(f" C_golden[0:{preview_r}, 0:{preview_c}] preview:")
    for r in range(preview_r):
        vals = " ".join(f"{int(C_golden[r, c]):7d}" for c in range(preview_c))
        print(f"   row {r}: [{vals}]")
    print("=" * 72)

    export_dir: Optional[Path] = None
    if args.export_dir:
        export_dir = Path(args.export_dir)
    elif args.export:
        tag = f"gemm_{M}x{N}x{K}_{args.dtype}"
        export_dir = repo_root / "data" / "vectors" / tag

    meta = {
        "M": M,
        "N": N,
        "K": K,
        "input_dtype": args.dtype,
        "acc_dtype": args.acc_dtype,
        "seed": args.seed,
        "min_val": args.min_val,
        "max_val": args.max_val,
        "total_macs": total_macs,
        "total_ops": total_ops,
        "total_bytes": total_bytes,
        "arithmetic_intensity_ops_per_byte": round(arith_intensity, 4),
        "checksum": checksum,
        "c_min": c_min,
        "c_max": c_max,
        "platform": {
            "machine": platform.machine(),
            "system": platform.system(),
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "benchmark": bench_stats,
    }

    if export_dir is not None:
        export_vectors(export_dir, A, B, C_golden, meta)
        print(f"[EXPORT] Saved golden test vectors (.txt, .bin, meta.json) to: {export_dir}")

    if args.verify is not None:
        ok = verify_candidate_output(Path(args.verify), C_golden)
        return 0 if ok else 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
