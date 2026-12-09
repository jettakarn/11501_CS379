#!/usr/bin/env python3
"""
Automated Batch Parameter Switcher & Verification/Synthesis Runner for Project B7.

Modes (--mode):
  - gcc  : Compiles hls/gemm_kernel.cpp + hls/gemm_tb.cpp via g++ for each design point,
           executes C-simulation against golden vectors from sw/gemm_baseline.py, and
           cross-verifies numerical accuracy (works without Vitis/Vivado HLS installed!).
  - hls  : Invokes `vitis_hls` or `vivado_hls` with scripts/run_hls.tcl for each design
           point (csim / csynth / cosim / export), parses csynth.xml latency & resource
           reports, and compares actual HLS numbers against dse/dse_model.py predictions!
  - auto : Uses `hls` if vitis_hls/vivado_hls is detected on PATH, otherwise runs `gcc`.

Examples:
  # 1. Offline batch C-simulation across all 8 representative design points (DP1..DP8):
  python3 scripts/run_dse_batch.py --mode gcc

  # 2. Verify all 6 loop orders (MNK, MKN, NMK, NKM, KMN, KNM):
  python3 scripts/run_dse_batch.py --mode gcc --all-orders

  # 3. Single custom design point from CLI:
  python3 scripts/run_dse_batch.py --mode gcc --custom \
      --loop-order MKN --tile 32,32,16 --unroll 2,4,1 --part-mode cyclic --part-factor 4

  # 4. Run Vitis/Vivado HLS C-sim + C-synthesis on selected points:
  python3 scripts/run_dse_batch.py --mode hls --points DP1,DP4,DP5,DP6,DP7,DP8 --hls-steps csim,csynth
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "dse"))

from dse_model import (  # noqa: E402
    LOOP_ORDER_ENUM,
    PART_MODE_ENUM,
    VALID_LOOP_ORDERS,
    DesignConfig,
    build_representative_points,
    evaluate_design,
)


def config_to_cflags(cfg: DesignConfig, use_axis: bool = False) -> List[str]:
    """Convert a DesignConfig into compile-time -D macro flags for gemm_config.h."""
    return [
        f"-DMAT_M={cfg.M}",
        f"-DMAT_N={cfg.N}",
        f"-DMAT_K={cfg.K}",
        f"-DINPUT_BITS={cfg.in_bits}",
        f"-DACC_BITS={cfg.acc_bits}",
        f"-DLOOP_ORDER={LOOP_ORDER_ENUM[cfg.loop_order]}",
        f"-DTILE_M={cfg.Tm}",
        f"-DTILE_N={cfg.Tn}",
        f"-DTILE_K={cfg.Tk}",
        f"-DUNROLL_M={cfg.Um}",
        f"-DUNROLL_N={cfg.Un}",
        f"-DUNROLL_K={cfg.Uk}",
        f"-DPART_MODE={PART_MODE_ENUM[cfg.part_mode]}",
        f"-DPART_FACTOR={cfg.part_factor}",
        f"-DUSE_AXIS_INTERFACE={1 if use_axis else 0}",
    ]


def ensure_golden_vectors(M: int, N: int, K: int, in_bits: int, acc_bits: int) -> Path:
    """Ensure Python golden test vectors exist for (M, N, K, dtype); generate if missing."""
    in_dtype = "int16" if in_bits == 16 else "int32"
    acc_dtype = f"int{acc_bits}"
    tag = f"gemm_{M}x{N}x{K}_{in_dtype}"
    vec_dir = REPO_ROOT / "data" / "vectors" / tag
    if not (vec_dir / "C_golden.txt").exists():
        print(f"[BATCH] Generating golden vectors via sw/gemm_baseline.py -> {vec_dir}")
        cmd = [
            sys.executable,
            str(REPO_ROOT / "sw" / "gemm_baseline.py"),
            "--M", str(M),
            "--N", str(N),
            "--K", str(K),
            "--dtype", in_dtype,
            "--acc-dtype", acc_dtype,
            "--export-dir", str(vec_dir),
        ]
        subprocess.run(cmd, check=True)
    return vec_dir


def detect_hls_binary() -> Optional[str]:
    for tool in ("vitis_hls", "vivado_hls"):
        found = shutil.which(tool)
        if found:
            return found
    return None


def run_gcc_point(cfg: DesignConfig, vec_dir: Path, build_dir: Path, verbose: bool = False) -> Tuple[bool, str]:
    """Compile and run C testbench via g++, then cross-check output with gemm_baseline.py."""
    gxx = shutil.which("g++")
    if not gxx:
        return False, "g++ compiler not found on PATH"

    pt_dir = build_dir / cfg.name
    pt_dir.mkdir(parents=True, exist_ok=True)
    bin_path = pt_dir / "gemm_tb_bin"
    out_c_txt = pt_dir / "C_csim.txt"

    cflags = config_to_cflags(cfg, use_axis=False)
    compile_cmd = [
        gxx,
        "-O2",
        "-std=c++14",
        "-Wno-unknown-pragmas",
        f"-I{REPO_ROOT / 'hls'}",
        *cflags,
        str(REPO_ROOT / "hls" / "gemm_kernel.cpp"),
        str(REPO_ROOT / "hls" / "gemm_tb.cpp"),
        "-o",
        str(bin_path),
    ]

    comp = subprocess.run(compile_cmd, capture_output=True, text=True)
    if comp.returncode != 0:
        return False, f"Compile error:\n{comp.stderr}"

    run = subprocess.run(
        [str(bin_path), str(vec_dir), str(out_c_txt)],
        capture_output=True,
        text=True,
    )
    if verbose:
        print(run.stdout)
    if run.returncode != 0:
        return False, f"Testbench failed:\n{run.stdout}\n{run.stderr}"

    # Secondary Python golden cross-check
    in_dtype = "int16" if cfg.in_bits == 16 else "int32"
    verify_cmd = [
        sys.executable,
        str(REPO_ROOT / "sw" / "gemm_baseline.py"),
        "--M", str(cfg.M),
        "--N", str(cfg.N),
        "--K", str(cfg.K),
        "--dtype", in_dtype,
        "--acc-dtype", f"int{cfg.acc_bits}",
        "--repeats", "1",
        "--verify", str(out_c_txt),
    ]
    ver = subprocess.run(verify_cmd, capture_output=True, text=True)
    if ver.returncode != 0:
        return False, f"Python cross-verify failed:\n{ver.stderr}"

    return True, "PASS (C-TB + Python Golden Verified)"


def parse_csynth_xml(xml_path: Path) -> Dict[str, str]:
    """Extract Latency (cycles), compute Pipeline II, and Resource Utilization from HLS csynth.xml."""
    if not xml_path.exists():
        return {}
    tree = ET.parse(xml_path)
    root = tree.getroot()

    def find_text(xpath: str, default: str = "N/A") -> str:
        elem = root.find(xpath)
        return elem.text.strip() if (elem is not None and elem.text) else default

    dsp_val = find_text("./AreaEstimates/Resources/DSP", "N/A")
    if dsp_val == "N/A":
        dsp_val = find_text("./AreaEstimates/Resources/DSP48E", "N/A")

    # Extract achieved compute-loop PipelineII from sub-module *_Pipeline_*INTRA*_csynth.xml (Vitis HLS 2022+)
    # or from top-level SummaryOfLoopLatency (Vivado HLS)
    achieved_ii = "N/A"
    rpt_dir = xml_path.parent
    intra_xmls = sorted(rpt_dir.glob("*Pipeline*INTRA*_csynth.xml"))
    for ix in intra_xmls:
        try:
            itree = ET.parse(ix)
            ii_elem = itree.getroot().find(".//PipelineII")
            if ii_elem is not None and ii_elem.text:
                achieved_ii = ii_elem.text.strip()
                break
        except ET.ParseError:
            pass
    if achieved_ii == "N/A":
        ii_elem = root.find(".//PipelineII")
        if ii_elem is not None and ii_elem.text:
            achieved_ii = ii_elem.text.strip()

    return {
        "hls_ii": achieved_ii,
        "hls_lat_min_cycles": find_text("./PerformanceEstimates/SummaryOfOverallLatency/Best-caseLatency"),
        "hls_lat_max_cycles": find_text("./PerformanceEstimates/SummaryOfOverallLatency/Worst-caseLatency"),
        "hls_est_clk_ns": find_text("./PerformanceEstimates/SummaryOfTimingAnalysis/EstimatedClockPeriod"),
        "hls_bram18k": find_text("./AreaEstimates/Resources/BRAM_18K"),
        "hls_dsp48": dsp_val,
        "hls_ff": find_text("./AreaEstimates/Resources/FF"),
        "hls_lut": find_text("./AreaEstimates/Resources/LUT"),
    }


def parse_cosim_rpt(rpt_path: Path) -> Dict[str, str]:
    """Extract RTL Co-Simulation status and cycle latency from *_cosim.rpt."""
    if not rpt_path.exists():
        return {}
    result: Dict[str, str] = {}
    for line in rpt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("|") and ("Verilog" in s or "VHDL" in s):
            cols = [c.strip() for c in s.strip("|").split("|")]
            if len(cols) >= 5 and cols[0] in ("Verilog", "VHDL") and cols[1] != "NA":
                result["cosim_status"] = cols[1]
                result["cosim_lat_min_cycles"] = cols[2]
                result["cosim_lat_max_cycles"] = cols[4]
                break
    return result


def run_hls_point(
    hls_bin: str,
    cfg: DesignConfig,
    vec_dir: Path,
    work_dir: Path,
    steps: Sequence[str],
    fpga_part: str,
    clk_ns: float,
    use_axis: bool,
) -> Tuple[bool, str, Dict[str, str]]:
    """Invoke Vitis/Vivado HLS via scripts/run_hls.tcl and parse synthesis/cosim reports."""
    proj_name = f"proj_axis_{cfg.name}" if use_axis else f"proj_{cfg.name}"
    top_func = "gemm_axis" if use_axis else "gemm_accel"
    cflags_str = " ".join(config_to_cflags(cfg, use_axis=use_axis))

    env = os.environ.copy()
    env.update({
        "HLS_PROJ_NAME": proj_name,
        "HLS_WORK_DIR": work_dir.as_posix(),
        "HLS_PART": fpga_part,
        "HLS_CLK_PERIOD": f"{clk_ns:.2f}",
        "HLS_TOP": top_func,
        "HLS_CFLAGS": cflags_str,
        "HLS_VECTOR_DIR": vec_dir.as_posix(),
        "HLS_RUN_CSIM": "1" if "csim" in steps else "0",
        "HLS_RUN_CSYNTH": "1" if "csynth" in steps else "0",
        "HLS_RUN_COSIM": "1" if "cosim" in steps else "0",
        "HLS_EXPORT_IP": "1" if "export" in steps else "0",
    })

    work_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / f"{proj_name}.run.log"
    with open(log_path, "w", encoding="utf-8") as log_f:
        proc = subprocess.run(
            [hls_bin, "-f", (REPO_ROOT / "scripts" / "run_hls.tcl").as_posix()],
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            text=True,
        )

    if proc.returncode != 0:
        return False, f"HLS failed (see {log_path})", {}

    xml_path = work_dir / proj_name / "solution1" / "syn" / "report" / f"{top_func}_csynth.xml"
    metrics = parse_csynth_xml(xml_path) if ("csynth" in steps or xml_path.exists()) else {}
    if "cosim" in steps:
        cosim_rpt = work_dir / proj_name / "solution1" / "sim" / "report" / f"{top_func}_cosim.rpt"
        metrics.update(parse_cosim_rpt(cosim_rpt))
    return True, "PASS (HLS Completed)", metrics


def parse_triplet(raw: str) -> Tuple[int, int, int]:
    parts = [int(x.strip()) for x in raw.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(f"Expected 3 comma-separated integers (e.g. 32,32,32), got '{raw}'")
    return parts[0], parts[1], parts[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch Parameter Switcher & C-Sim / HLS Synthesis Runner for Project B7"
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "gcc", "hls"],
        default="auto",
        help="Execution backend: 'gcc' (fast offline C-sim), 'hls' (vitis_hls/vivado_hls), or 'auto' (default)",
    )
    parser.add_argument("--size", type=int, default=64, help="Square GEMM size M=N=K (default: 64)")
    parser.add_argument("--dtype", choices=["int16", "int32"], default="int16", help="Input precision (default: int16)")
    parser.add_argument("--acc-bits", type=int, default=32, choices=[16, 32, 64], help="Accumulator bitwidth (default: 32)")
    parser.add_argument(
        "--points",
        type=str,
        default="all",
        help="Comma-separated prefix filter of representative points (e.g. 'DP1,DP4,DP7' or 'all')",
    )
    parser.add_argument(
        "--all-orders",
        action="store_true",
        help="Run a dedicated verification sweep across all 6 loop orders (MNK, MKN, NMK, NKM, KMN, KNM)",
    )
    parser.add_argument("--custom", action="store_true", help="Run a custom single configuration defined via CLI flags")
    parser.add_argument("--name", type=str, default="CUSTOM_PT", help="Custom design point name")
    parser.add_argument("--loop-order", choices=list(VALID_LOOP_ORDERS), default="MNK", help="Custom loop order")
    parser.add_argument("--tile", type=parse_triplet, default=(32, 32, 32), help="Custom tile Tm,Tn,Tk (default: 32,32,32)")
    parser.add_argument("--unroll", type=parse_triplet, default=(4, 4, 1), help="Custom unroll Um,Un,Uk (default: 4,4,1)")
    parser.add_argument("--part-mode", choices=list(PART_MODE_ENUM.keys()), default="cyclic", help="Custom partition mode")
    parser.add_argument("--part-factor", type=int, default=4, help="Custom partition factor")
    parser.add_argument(
        "--hls-steps",
        type=str,
        default="csim,csynth",
        help="Comma-separated HLS steps when running in hls mode: csim,csynth,cosim,export",
    )
    parser.add_argument("--part", type=str, default="xc7z020clg400-1", help="Target FPGA part (default: PYNQ-Z2 xc7z020clg400-1)")
    parser.add_argument("--clock-mhz", type=float, default=100.0, help="Target clock in MHz (default: 100.0)")
    parser.add_argument("--axis", action="store_true", help="Synthesize gemm_axis AXI-Stream wrapper in HLS mode")
    parser.add_argument("--out-csv", type=str, default=None, help="Optional custom output CSV path")
    parser.add_argument("--verbose", action="store_true", help="Print full C testbench stdout for each point")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    in_bits = 16 if args.dtype == "int16" else 32
    acc_bits = max(in_bits, args.acc_bits)

    hls_bin = detect_hls_binary()
    if args.mode == "auto":
        mode = "hls" if hls_bin else "gcc"
    else:
        mode = args.mode

    if mode == "hls" and not hls_bin:
        print(
            "[ERROR] --mode hls requested, but neither 'vitis_hls' nor 'vivado_hls' was found on PATH.\n"
            "        Source Xilinx settings64.sh first, or use '--mode gcc' for offline C verification.",
            file=sys.stderr,
        )
        return 1

    # Assemble target list of DesignConfig points
    configs: List[DesignConfig] = []
    if args.custom:
        tm, tn, tk = args.tile
        um, un, uk = args.unroll
        configs.append(
            DesignConfig(
                name=args.name,
                M=args.size, N=args.size, K=args.size,
                in_bits=in_bits, acc_bits=acc_bits,
                loop_order=args.loop_order,
                Tm=tm, Tn=tn, Tk=tk,
                Um=um, Un=un, Uk=uk,
                part_mode=args.part_mode,
                part_factor=args.part_factor,
                note="User custom CLI configuration",
            )
        )
    elif args.all_orders:
        t = min(16, args.size)
        for order in VALID_LOOP_ORDERS:
            configs.append(
                DesignConfig(
                    name=f"ORDER_TEST_{order}",
                    M=args.size, N=args.size, K=args.size,
                    in_bits=in_bits, acc_bits=acc_bits,
                    loop_order=order,
                    Tm=t, Tn=t, Tk=t,
                    Um=2, Un=2, Uk=1,
                    part_mode="cyclic", part_factor=2,
                    note=f"Loop-order verification for {order}",
                )
            )
    else:
        all_rep = build_representative_points(args.size, in_bits, acc_bits)
        if args.points.strip().lower() == "all":
            configs = all_rep
        else:
            prefixes = [p.strip() for p in args.points.split(",") if p.strip()]
            configs = [
                c for c in all_rep
                if any(c.name == pref or c.name.startswith(pref + "_") for pref in prefixes)
            ]
            if not configs:
                print(f"[ERROR] No design points matched --points '{args.points}'", file=sys.stderr)
                return 1

    vec_dir = ensure_golden_vectors(args.size, args.size, args.size, in_bits, acc_bits)
    build_dir = REPO_ROOT / "build" / "gcc_dse"
    hls_work_dir = REPO_ROOT / "hls_work"
    hls_steps = [s.strip() for s in args.hls_steps.split(",") if s.strip()]
    clk_ns = 1000.0 / args.clock_mhz

    print("=" * 116)
    print(f" B7 Batch DSE Runner | Backend: {mode.upper()} "
          f"{'(' + hls_bin + ')' if (mode == 'hls' and hls_bin) else '(g++ offline C-sim)'} | "
          f"Size: {args.size}x{args.size} ({args.dtype} -> int{acc_bits})")
    print("=" * 116)

    summary_rows: List[Dict] = []
    all_passed = True

    for idx, cfg in enumerate(configs, start=1):
        pred = evaluate_design(cfg, clock_mhz=args.clock_mhz)
        print(
            f"[{idx}/{len(configs)}] Running {cfg.name:<20} | "
            f"Order={cfg.loop_order} Tile={pred.tiling:<8} Unroll={pred.unroll:<6} Part={pred.partition:<10} ...",
            end=" ",
            flush=True,
        )

        hls_metrics: Dict[str, str] = {}
        if mode == "gcc":
            ok, msg = run_gcc_point(cfg, vec_dir, build_dir, verbose=args.verbose)
        else:
            assert hls_bin is not None
            ok, msg, hls_metrics = run_hls_point(
                hls_bin=hls_bin,
                cfg=cfg,
                vec_dir=vec_dir,
                work_dir=hls_work_dir,
                steps=hls_steps,
                fpga_part=args.part,
                clk_ns=clk_ns,
                use_axis=args.axis,
            )

        if not ok:
            all_passed = False
            print(f"FAIL\n{msg}")
        else:
            extra = ""
            if hls_metrics:
                cosim_str = (
                    f", CoSim={hls_metrics.get('cosim_status')}({hls_metrics.get('cosim_lat_min_cycles')} cyc)"
                    if hls_metrics.get("cosim_status")
                    else ""
                )
                extra = (
                    f" | HLS II={hls_metrics.get('hls_ii')}, Lat={hls_metrics.get('hls_lat_min_cycles')} cyc, "
                    f"BRAM18K={hls_metrics.get('hls_bram18k')}, DSP={hls_metrics.get('hls_dsp48')}{cosim_str}"
                )
            print(f"{msg} | PredLat={pred.pred_latency_seq_ms:.4f} ms, PredBRAM={pred.bram18k_est}{extra}")

        row = {
            "name": cfg.name,
            "mode": f"{mode}_axis" if (mode == "hls" and args.axis) else mode,
            "status": "PASS" if ok else "FAIL",
            "loop_order": cfg.loop_order,
            "tiling": pred.tiling,
            "unroll": pred.unroll,
            "partition": pred.partition,
            "pred_ii": pred.eff_ii,
            "pred_compute_cycles": pred.compute_cycles,
            "pred_total_cycles_seq": pred.total_cycles_seq,
            "pred_latency_ms": pred.pred_latency_seq_ms,
            "pred_psum": pred.psum_count,
            "pred_bram18k": pred.bram18k_est,
            "pred_dsp48": pred.dsp48_est,
            "hls_ii": hls_metrics.get("hls_ii", ""),
            "hls_lat_min_cycles": hls_metrics.get("hls_lat_min_cycles", ""),
            "hls_lat_max_cycles": hls_metrics.get("hls_lat_max_cycles", ""),
            "hls_est_clk_ns": hls_metrics.get("hls_est_clk_ns", ""),
            "hls_bram18k": hls_metrics.get("hls_bram18k", ""),
            "hls_dsp48": hls_metrics.get("hls_dsp48", ""),
            "hls_ff": hls_metrics.get("hls_ff", ""),
            "hls_lut": hls_metrics.get("hls_lut", ""),
            "cosim_status": hls_metrics.get("cosim_status", ""),
            "cosim_lat_min_cycles": hls_metrics.get("cosim_lat_min_cycles", ""),
            "cosim_lat_max_cycles": hls_metrics.get("cosim_lat_max_cycles", ""),
        }
        summary_rows.append(row)

    if args.out_csv:
        out_csv = Path(args.out_csv)
    elif mode == "hls" and args.axis:
        out_csv = REPO_ROOT / "dse" / "results" / "batch_run_axis_summary.csv"
    elif mode == "hls":
        out_csv = REPO_ROOT / "dse" / "results" / "batch_run_summary.csv"
    else:
        out_csv = REPO_ROOT / "dse" / "results" / "batch_run_gcc_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if summary_rows:
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    print("=" * 116)
    print(f"[BATCH] Summary saved to: {out_csv}")
    print(f"[BATCH] Overall Result  : {'ALL PASSED' if all_passed else 'SOME FAILED'} ({sum(r['status']=='PASS' for r in summary_rows)}/{len(summary_rows)})")
    print("=" * 116)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
