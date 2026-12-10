#!/usr/bin/env python3
"""
PYNQ-Z2 On-Board Hardware Benchmark & Verification Runner for Project B7 (2D GEMM DSE).

Features:
  1. Runs the ARM Cortex-A9 software baseline via `sw/gemm_baseline.py` (NumPy + optional
     pure-Python loop nest) and records A9 latency (ms) and throughput (GOPS).
  2. Discovers and benchmarks single (`--bit`) or multiple (`--overlay-dir`) Vivado
     `.bit` + `.hwh` pairs (`gemm_dse_<DP>.bit` / `gemm_dse_<DP>.hwh`).
  3. Streams golden vectors (`A.bin`, `B.bin`) from `data/vectors/` through AXI DMA
     (`M_AXIS_MM2S -> gemm_axis -> S_AXIS_S2MM`), verifies 0 numerical mismatches against
     `C_golden.bin`, and measures PL latency (ms), GOPS, DMA bandwidth (MB/s), and speedup.
  4. Supports `--check-only` for offline pre-flight verification of `.bit`/`.hwh` pairs and
     DMA buffer sizes on a workstation without the `pynq` package installed.

Usage on PYNQ-Z2 (as root):
  # Benchmark all exported DSE bitstreams in pynq/overlays/ + A9 software baseline:
  sudo python3 pynq/run_pynq_dse.py --overlay-dir pynq/overlays --naive

  # Benchmark a single bitstream:
  sudo python3 pynq/run_pynq_dse.py --bit pynq/overlays/gemm_dse_DP7.bit --repeats 100

  # Workstation pre-flight check (no PYNQ board required):
  python3 pynq/run_pynq_dse.py --overlay-dir pynq/overlays --check-only
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "sw"))

from gemm_baseline import (  # noqa: E402
    DTYPE_MAP,
    compute_reference_and_benchmark,
    export_vectors,
    generate_matrices,
)

# 23-bit AXI DMA Buffer Length Register maximum transfer size (2^23 - 1 = 8,388,607 bytes)
AXI_DMA_MAX_BYTES_23BIT = (1 << 23) - 1


def ensure_vectors(vec_dir: Path, size: int, dtype_name: str, acc_dtype_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Load golden .bin vectors from vec_dir, generating them via gemm_baseline if missing."""
    in_dtype = DTYPE_MAP[dtype_name]
    acc_dtype = DTYPE_MAP[acc_dtype_name]
    a_bin = vec_dir / "A.bin"
    b_bin = vec_dir / "B.bin"
    c_bin = vec_dir / "C_golden.bin"
    meta_json = vec_dir / "meta.json"

    if not (a_bin.exists() and b_bin.exists() and c_bin.exists()):
        print(f"[PYNQ] Golden vectors not found in {vec_dir}; generating via sw/gemm_baseline.py...")
        A, B = generate_matrices(size, size, size, in_dtype, -12, 12, seed=42)
        C_golden, stats = compute_reference_and_benchmark(A, B, acc_dtype=acc_dtype, repeats=20, run_naive=False)
        meta = {
            "M": size,
            "N": size,
            "K": size,
            "input_dtype": dtype_name,
            "acc_dtype": acc_dtype_name,
            "seed": 42,
            "min_val": -12,
            "max_val": 12,
            "total_macs": size ** 3,
            "total_ops": 2 * (size ** 3),
            "checksum": int(C_golden.astype(np.int64).sum()),
            "benchmark": stats,
        }
        export_vectors(vec_dir, A, B, C_golden, meta)

    meta = json.loads(meta_json.read_text(encoding="utf-8")) if meta_json.exists() else {
        "M": size, "N": size, "K": size, "input_dtype": dtype_name, "acc_dtype": acc_dtype_name
    }
    M, N, K = int(meta["M"]), int(meta["N"]), int(meta["K"])
    in_dt = DTYPE_MAP[meta.get("input_dtype", dtype_name)]
    acc_dt = DTYPE_MAP[meta.get("acc_dtype", acc_dtype_name)]

    A = np.fromfile(a_bin, dtype=in_dt).reshape(M, K)
    B = np.fromfile(b_bin, dtype=in_dt).reshape(K, N)
    C_golden = np.fromfile(c_bin, dtype=acc_dt).reshape(M, N)
    return A, B, C_golden, meta


def discover_overlays(bit_arg: Optional[str], overlay_dir: Path) -> List[Tuple[str, Path, Path]]:
    """Return list of (design_tag, bit_path, hwh_path) pairs."""
    pairs: List[Tuple[str, Path, Path]] = []
    if bit_arg:
        bit_paths = [Path(bit_arg).resolve()]
    else:
        bit_paths = sorted(overlay_dir.resolve().glob("*.bit"))

    for bp in bit_paths:
        hp = bp.with_suffix(".hwh")
        tag = bp.stem.replace("gemm_dse_", "")
        pairs.append((tag, bp, hp))
    return pairs


def resolve_dma_handle(overlay, dma_name: Optional[str]):
    """Locate the AXI DMA instance on a loaded PYNQ Overlay."""
    if dma_name and hasattr(overlay, dma_name):
        return getattr(overlay, dma_name)
    for candidate in ("axi_dma_0", "axi_dma", "dma"):
        if hasattr(overlay, candidate):
            return getattr(overlay, candidate)
    for key in getattr(overlay, "ip_dict", {}):
        if "axi_dma" in key.lower():
            return getattr(overlay, key.split("/")[0])
    raise RuntimeError(f"Could not find AXI DMA IP in overlay. Available IPs: {list(getattr(overlay, 'ip_dict', {}).keys())}")


def benchmark_single_overlay(
    tag: str,
    bit_path: Path,
    A: np.ndarray,
    B: np.ndarray,
    C_golden: np.ndarray,
    repeats: int,
    warmup: int,
    dma_name: Optional[str],
    a9_numpy_ms: float,
    target_clk_mhz: float = 100.0,
) -> Dict:
    """Download bitstream, set FCLK0 clock, run DMA transfers, verify 0 mismatches, and return metrics."""
    from pynq import Clocks, Overlay, allocate

    M, K = A.shape
    _, N = B.shape
    total_ops = 2.0 * M * N * K

    ol = Overlay(str(bit_path), download=True)
    if target_clk_mhz > 0:
        Clocks.fclk0_mhz = float(target_clk_mhz)
    actual_clk_mhz = round(float(Clocks.fclk0_mhz), 2)
    dma = resolve_dma_handle(ol, dma_name)

    in_words = M * K + K * N
    out_words = M * N
    in_buf = allocate(shape=(in_words,), dtype=np.int32)
    out_buf = allocate(shape=(out_words,), dtype=np.int32)

    try:
        in_buf[: M * K] = A.astype(np.int32).ravel()
        in_buf[M * K :] = B.astype(np.int32).ravel()
        out_buf[:] = 0
        in_buf.flush()
        out_buf.flush()

        # Warm-up transfers + immediate functional verification on first run
        for w in range(max(1, warmup)):
            dma.sendchannel.transfer(in_buf)
            dma.recvchannel.transfer(out_buf)
            dma.sendchannel.wait()
            dma.recvchannel.wait()
            if w == 0:
                out_buf.invalidate()
                c_hw_first = np.array(out_buf, dtype=np.int32).reshape(M, N)
                diff = np.abs(c_hw_first.astype(np.int64) - C_golden.astype(np.int64))
                mismatches = int(np.count_nonzero(diff))
                if mismatches != 0:
                    max_err = int(diff.max())
                    raise AssertionError(
                        f"[{tag}] Functional mismatch on warm-up: {mismatches}/{M*N} elements differ (max_abs_err={max_err})"
                    )

        timings_ms: List[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            dma.sendchannel.transfer(in_buf)
            dma.recvchannel.transfer(out_buf)
            dma.sendchannel.wait()
            dma.recvchannel.wait()
            t1 = time.perf_counter()
            timings_ms.append((t1 - t0) * 1e3)

        # Also measure direct AXI-DMA register-level MMIO latency (PG021 offsets:
        # MM2S_DMASR=0x04, MM2S_SA=0x18, MM2S_LENGTH=0x28, S2MM_DMASR=0x34, S2MM_DA=0x48, S2MM_LENGTH=0x58)
        # to isolate true hardware DMA+PL latency from Python pynq.lib.dma wrapper overhead.
        mmio_arr = dma.mmio.array
        in_addr = int(in_buf.device_address)
        out_addr = int(out_buf.device_address)
        in_nbytes = in_words * 4
        out_nbytes = out_words * 4

        out_buf[:] = 0
        out_buf.flush()
        mmio_timings_ms: List[float] = []
        for it in range(repeats):
            t0 = time.perf_counter()
            mmio_arr[1] = 0x7000   # Clear MM2S IOC_Irq (W1C)
            mmio_arr[13] = 0x7000  # Clear S2MM IOC_Irq (W1C)
            mmio_arr[18] = out_addr
            mmio_arr[22] = out_nbytes
            mmio_arr[6] = in_addr
            mmio_arr[10] = in_nbytes
            while (mmio_arr[13] & 0x1002) != 0x1002:
                pass
            t1 = time.perf_counter()
            mmio_timings_ms.append((t1 - t0) * 1e3)
            if it == 0:
                out_buf.invalidate()
                c_mmio_chk = np.array(out_buf, dtype=np.int32).reshape(M, N)
                if not np.array_equal(c_mmio_chk, C_golden):
                    raise AssertionError(f"[{tag}] Direct MMIO DMA output mismatch against C_golden!")

        out_buf.invalidate()
        C_hw = np.array(out_buf, dtype=np.int32).reshape(M, N)
        diff = np.abs(C_hw.astype(np.int64) - C_golden.astype(np.int64))
        mismatches = int(np.count_nonzero(diff))
        max_err = int(diff.max()) if diff.size else 0
        checksum_hw = int(C_hw.astype(np.int64).sum())

        med_ms = statistics.median(timings_ms)
        min_ms = min(timings_ms)
        mean_ms = statistics.mean(timings_ms)

        mmio_med_ms = statistics.median(mmio_timings_ms)
        mmio_min_ms = min(mmio_timings_ms)
        mmio_gops = (total_ops / (mmio_med_ms * 1e-3)) / 1e9 if mmio_med_ms > 0 else 0.0
        dma_bytes = (in_words + out_words) * 4
        mmio_mb_s = (dma_bytes / (1024.0 * 1024.0)) / (mmio_med_ms * 1e-3) if mmio_med_ms > 0 else 0.0
        mmio_speedup = (a9_numpy_ms / mmio_med_ms) if mmio_med_ms > 0 else 0.0

        gops = (total_ops / (med_ms * 1e-3)) / 1e9 if med_ms > 0 else 0.0
        dma_mb_s = (dma_bytes / (1024.0 * 1024.0)) / (med_ms * 1e-3) if med_ms > 0 else 0.0
        speedup = (a9_numpy_ms / med_ms) if med_ms > 0 else 0.0

        return {
            "design_point": tag,
            "bitstream": bit_path.name,
            "fclk0_mhz": actual_clk_mhz,
            "status": "PASS" if mismatches == 0 else "FAIL",
            "mismatches": mismatches,
            "max_abs_err": max_err,
            "checksum": checksum_hw,
            "pl_mmio_min_ms": round(mmio_min_ms, 4),
            "pl_mmio_median_ms": round(mmio_med_ms, 4),
            "pl_mmio_gops": round(mmio_gops, 4),
            "pl_mmio_mb_s": round(mmio_mb_s, 2),
            "speedup_mmio_vs_cpu_numpy": round(mmio_speedup, 2),
            "pl_min_ms": round(min_ms, 4),
            "pl_median_ms": round(med_ms, 4),
            "pl_mean_ms": round(mean_ms, 4),
            "pl_gops": round(gops, 4),
            "dma_throughput_mb_s": round(dma_mb_s, 2),
            "speedup_vs_cpu_numpy": round(speedup, 2),
        }
    finally:
        in_buf.freebuffer()
        out_buf.freebuffer()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PYNQ-Z2 Hardware DSE Benchmark & Verification Runner (Project B7)")
    parser.add_argument("--bit", type=str, default=None, help="Path to a single .bit overlay to test")
    parser.add_argument(
        "--overlay-dir",
        type=str,
        default=str(REPO_ROOT / "pynq" / "overlays"),
        help="Directory containing exported gemm_dse_<DP>.bit/.hwh pairs (default: pynq/overlays)",
    )
    parser.add_argument(
        "--vector-dir",
        type=str,
        default=None,
        help="Directory containing A.bin, B.bin, C_golden.bin (default: data/vectors/gemm_<size>x<size>x<size>_<dtype>)",
    )
    parser.add_argument("--size", type=int, default=64, help="Square matrix dimension M=N=K (default: 64)")
    parser.add_argument("--dtype", choices=["int16", "int32"], default="int16", help="Input precision (default: int16)")
    parser.add_argument("--acc-dtype", choices=["int32", "int64"], default="int32", help="Accumulator precision (default: int32)")
    parser.add_argument("--repeats", type=int, default=50, help="DMA timed repetitions per overlay (default: 50)")
    parser.add_argument("--warmup", type=int, default=5, help="Warm-up runs before timing (default: 5)")
    parser.add_argument("--clock-mhz", type=float, default=100.0, help="PL FCLK0 frequency in MHz (default: 100.0)")
    parser.add_argument("--dma-name", type=str, default=None, help="Explicit AXI DMA IP name if non-default")
    parser.add_argument("--naive", action="store_true", help="Also run pure-Python triple-loop baseline on CPU/A9")
    parser.add_argument(
        "--out-csv",
        type=str,
        default=str(REPO_ROOT / "dse" / "results" / "pynq_board_results.csv"),
        help="Output CSV path for on-board measurements",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate .bit/.hwh pairs, golden vectors, and AXI DMA transfer sizes without requiring a PYNQ board",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    vec_dir = (
        Path(args.vector_dir)
        if args.vector_dir
        else (REPO_ROOT / "data" / "vectors" / f"gemm_{args.size}x{args.size}x{args.size}_{args.dtype}")
    )

    A, B, C_golden, meta = ensure_vectors(vec_dir, args.size, args.dtype, args.acc_dtype)
    M, K = A.shape
    _, N = B.shape

    # 1. Measure host / ARM Cortex-A9 software baseline
    _, cpu_stats = compute_reference_and_benchmark(
        A,
        B,
        acc_dtype=DTYPE_MAP[args.acc_dtype],
        repeats=max(10, args.repeats),
        run_naive=args.naive,
    )

    in_dma_bytes = (M * K + K * N) * 4
    out_dma_bytes = (M * N) * 4
    checksum_ref = int(C_golden.astype(np.int64).sum())

    print("=" * 96)
    print(" B7 PYNQ-Z2 GEMM DSE Hardware Benchmark & Golden Verification")
    print("=" * 96)
    print(f" Host Platform       : {platform.machine()} ({platform.system()} {platform.release()})")
    print(f" Problem Size        : M={M}, N={N}, K={K} (in={args.dtype}, acc={args.acc_dtype}, checksum={checksum_ref})")
    print(f" Vector Directory    : {vec_dir}")
    print(
        f" AXI DMA Payload     : MM2S={in_dma_bytes:,} B ({in_dma_bytes/1024:.1f} KB), "
        f"S2MM={out_dma_bytes:,} B ({out_dma_bytes/1024:.1f} KB) [23-bit max={AXI_DMA_MAX_BYTES_23BIT:,} B]"
    )
    print(
        f" CPU NumPy Baseline  : median={cpu_stats['numpy_median_ms']:.4f} ms "
        f"({cpu_stats['numpy_gops']:.4f} GOPS)"
    )
    if "naive_python_ms" in cpu_stats:
        print(
            f" CPU Pure-Python     : {cpu_stats['naive_python_ms']:.2f} ms "
            f"({cpu_stats['naive_python_mops']:.2f} MOPS)"
        )
    print("-" * 96)

    if in_dma_bytes > AXI_DMA_MAX_BYTES_23BIT or out_dma_bytes > AXI_DMA_MAX_BYTES_23BIT:
        print("[ERROR] DMA transfer exceeds 23-bit AXI DMA Buffer Length Register!", file=sys.stderr)
        return 1

    pairs = discover_overlays(args.bit, Path(args.overlay_dir))
    if not pairs:
        print(f"[ERROR] No .bit files found (checked --bit={args.bit}, --overlay-dir={args.overlay_dir})", file=sys.stderr)
        return 1

    missing_ok = True
    for tag, bp, hp in pairs:
        b_ok = bp.exists() and bp.stat().st_size > 0
        h_ok = hp.exists() and hp.stat().st_size > 0
        if not (b_ok and h_ok):
            missing_ok = False
            print(f"[ERROR] Incomplete overlay pair for {tag}: bit={bp} ({b_ok}), hwh={hp} ({h_ok})", file=sys.stderr)
        elif args.check_only:
            print(
                f" [PRE-FLIGHT OK] {tag:<22} | {bp.name} ({bp.stat().st_size/1024:.1f} KB) + "
                f"{hp.name} ({hp.stat().st_size/1024:.1f} KB)"
            )

    if not missing_ok:
        return 1

    if args.check_only:
        print("=" * 96)
        print(f"[CHECK PASS] Verified {len(pairs)} matched (.bit, .hwh) pair(s) and golden vectors.")
        print("=" * 96)
        return 0

    try:
        import pynq  # noqa: F401
    except ImportError:
        print(
            "[ERROR] Python package 'pynq' is not available on this host.\n"
            "        Use '--check-only' on the HLS/Vivado workstation, or run on PYNQ-Z2 with 'sudo python3 ...'.",
            file=sys.stderr,
        )
        return 1

    rows: List[Dict] = []
    all_pass = True
    for idx, (tag, bp, _) in enumerate(pairs, start=1):
        print(f"[{idx}/{len(pairs)}] Benchmarking {tag:<22} ({bp.name}) ...", end=" ", flush=True)
        res = benchmark_single_overlay(
            tag=tag,
            bit_path=bp,
            A=A,
            B=B,
            C_golden=C_golden,
            repeats=args.repeats,
            warmup=args.warmup,
            dma_name=args.dma_name,
            a9_numpy_ms=cpu_stats["numpy_median_ms"],
            target_clk_mhz=args.clock_mhz,
        )
        res["cpu_numpy_median_ms"] = cpu_stats["numpy_median_ms"]
        res["cpu_numpy_gops"] = cpu_stats["numpy_gops"]
        if "naive_python_ms" in cpu_stats:
            res["cpu_naive_ms"] = cpu_stats["naive_python_ms"]
        rows.append(res)
        if res["status"] != "PASS":
            all_pass = False
        print(
            f"{res['status']} | HW(MMIO)={res['pl_mmio_median_ms']:.4f} ms ({res['pl_mmio_gops']:.4f} GOPS, "
            f"{res['pl_mmio_mb_s']:.1f} MB/s, {res['speedup_mmio_vs_cpu_numpy']:.2f}x vs A9) | "
            f"PYNQ-API={res['pl_median_ms']:.4f} ms ({res['speedup_vs_cpu_numpy']:.2f}x)"
        )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    print("=" * 96)
    print(f"[PYNQ] Saved on-board results CSV: {out_csv}")
    print(f"[PYNQ] Overall Verification      : {'ALL PASSED (0 mismatches)' if all_pass else 'FAILED'}")
    print("=" * 96)
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
