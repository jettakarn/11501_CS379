#!/usr/bin/env python3
"""
Automated Vivado 2022.2 Synthesis, Implementation & Bitstream/HWH Batch Builder (Project B7).

For each requested design point (default: DP1,DP4,DP5,DP6,DP7,DP8):
  1. Verifies the exported Vitis HLS AXI-Stream IP exists under
     `hls_work/proj_axis_<DP_NAME>/solution1/impl/ip`.
  2. Runs `vivado -mode batch -source scripts/build_vivado_bd.tcl` targeting
     PYNQ-Z2 (`xc7z020clg400-1` @ 100 MHz, AXI DMA Simple Mode with 23-bit length register).
  3. Parses post-implementation reports (`report_utilization`, `report_timing_summary`,
     `report_power`) for LUT, FF, DSP48, BRAM_18K, WNS, WHS, Fmax, and On-Chip Power (W).
  4. If 100 MHz timing closure fails (`WNS < 0`) and `--fallback-mhz` is enabled, logs the
     100 MHz WNS and automatically tests the fallback clock (default: 75 MHz).
  5. Verifies matched `pynq/overlays/gemm_dse_<DP>.bit` and `.hwh` pairs and writes
     `dse/results/vivado_impl_summary.csv` and `dse/results/vivado_impl_summary.md`.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "dse"))

from dse_model import DesignConfig, build_representative_points  # noqa: E402


def detect_vivado_binary() -> Optional[str]:
    found = shutil.which("vivado")
    if found:
        return found
    default_win = Path("C:/Xilinx/Vivado/2022.2/bin/vivado.bat")
    if default_win.exists():
        return str(default_win)
    return None


def parse_utilization_rpt(rpt_path: Path) -> Dict[str, str]:
    """Extract Slice LUTs, Slice Registers (FF), DSPs, and Block RAM (BRAM_18K equiv) from post-impl report."""
    res = {
        "vivado_lut": "N/A",
        "vivado_lut_pct": "N/A",
        "vivado_ff": "N/A",
        "vivado_ff_pct": "N/A",
        "vivado_bram_tile_36k": "N/A",
        "vivado_ramb36": "0",
        "vivado_ramb18": "0",
        "vivado_bram18k_equiv": "N/A",
        "vivado_bram_pct": "N/A",
        "vivado_dsp48": "N/A",
        "vivado_dsp_pct": "N/A",
    }
    if not rpt_path.exists():
        return res

    for line in rpt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cols = [c.strip() for c in s.strip("|").split("|")]
        if len(cols) < 5:
            continue
        key = cols[0].rstrip("*").strip()
        if key == "Slice LUTs":
            res["vivado_lut"] = cols[1]
            res["vivado_lut_pct"] = cols[-1]
        elif key == "Slice Registers":
            res["vivado_ff"] = cols[1]
            res["vivado_ff_pct"] = cols[-1]
        elif key == "Block RAM Tile":
            res["vivado_bram_tile_36k"] = cols[1]
            res["vivado_bram_pct"] = cols[-1]
            try:
                tile_val = float(cols[1])
                res["vivado_bram18k_equiv"] = str(int(round(tile_val * 2.0)))
            except ValueError:
                pass
        elif key == "RAMB36/FIFO":
            res["vivado_ramb36"] = cols[1]
        elif key == "RAMB18":
            res["vivado_ramb18"] = cols[1]
        elif key == "DSPs":
            res["vivado_dsp48"] = cols[1]
            res["vivado_dsp_pct"] = cols[-1]
    return res


def parse_hier_gemm_util(rpt_path: Path) -> Dict[str, str]:
    """Extract post-implementation LUT/FF/BRAM_18K/DSP strictly inside the gemm_axis_0 instance."""
    res = {
        "kernel_impl_lut": "N/A",
        "kernel_impl_ff": "N/A",
        "kernel_impl_bram18k": "N/A",
        "kernel_impl_dsp48": "N/A",
    }
    if not rpt_path.exists():
        return res

    for line in rpt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "gemm_axis_0" not in line or not line.strip().startswith("|"):
            continue
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        # Standard columns: Instance | Module | Total LUTs | Logic LUTs | LUTRAMs | SRLs | FFs | RAMB36 | RAMB18 | DSP Blocks
        if len(cols) >= 10 and cols[0].endswith("gemm_axis_0"):
            res["kernel_impl_lut"] = cols[2]
            res["kernel_impl_ff"] = cols[6]
            try:
                r36 = int(cols[7])
                r18 = int(cols[8])
                res["kernel_impl_bram18k"] = str(2 * r36 + r18)
            except ValueError:
                pass
            res["kernel_impl_dsp48"] = cols[9]
            break
    return res


def parse_timing_rpt(rpt_path: Path, clock_mhz: float) -> Dict[str, str]:
    """Extract WNS (ns), TNS (ns), WHS (ns), and achievable Fmax (MHz) from report_timing_summary."""
    res = {
        "vivado_wns_ns": "N/A",
        "vivado_tns_ns": "N/A",
        "vivado_whs_ns": "N/A",
        "vivado_fmax_mhz": "N/A",
        "timing_met": "N/A",
    }
    if not rpt_path.exists():
        return res

    lines = rpt_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    for idx, line in enumerate(lines):
        if "WNS(ns)" in line and "TNS(ns)" in line and "WHS(ns)" in line:
            for sub in lines[idx + 1 : idx + 6]:
                tokens = sub.strip().split()
                if len(tokens) >= 6 and re.match(r"^-?\d+(\.\d+)?$", tokens[0]):
                    wns = float(tokens[0])
                    tns = float(tokens[1])
                    whs = float(tokens[4])
                    period_ns = 1000.0 / clock_mhz
                    eff_period = period_ns - wns
                    fmax = (1000.0 / eff_period) if eff_period > 0 else 0.0
                    res["vivado_wns_ns"] = f"{wns:.3f}"
                    res["vivado_tns_ns"] = f"{tns:.3f}"
                    res["vivado_whs_ns"] = f"{whs:.3f}"
                    res["vivado_fmax_mhz"] = f"{fmax:.2f}"
                    res["timing_met"] = "YES" if (wns >= 0.0 and whs >= 0.0) else "NO"
                    return res
    return res


def parse_power_rpt(rpt_path: Path) -> Dict[str, str]:
    """Extract Total On-Chip Power (W), Dynamic (W), and Device Static (W) from report_power."""
    res = {
        "vivado_total_power_w": "N/A",
        "vivado_dynamic_power_w": "N/A",
        "vivado_static_power_w": "N/A",
        "vivado_ps7_power_w": "N/A",
        "vivado_pl_dynamic_w": "N/A",
    }
    if not rpt_path.exists():
        return res

    for line in rpt_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cols = [c.strip() for c in s.strip("|").split("|")]
        if len(cols) < 2:
            continue
        k, v = cols[0], cols[1]
        if k == "Total On-Chip Power (W)":
            res["vivado_total_power_w"] = v
        elif k == "Dynamic (W)":
            res["vivado_dynamic_power_w"] = v
        elif k == "Device Static (W)":
            res["vivado_static_power_w"] = v
        elif k == "PS7":
            res["vivado_ps7_power_w"] = v

    try:
        dyn = float(res["vivado_dynamic_power_w"])
        ps7 = float(res["vivado_ps7_power_w"])
        res["vivado_pl_dynamic_w"] = f"{max(0.0, dyn - ps7):.3f}"
    except ValueError:
        pass
    return res


def run_vivado_for_point(
    vivado_bin: str,
    cfg: DesignConfig,
    short_tag: str,
    clock_mhz: float,
    jobs: int,
    work_root: Path,
    overlay_dir: Path,
    skip_existing: bool = False,
) -> Tuple[bool, str, Dict[str, str]]:
    ip_repo = REPO_ROOT / "hls_work" / f"proj_axis_{cfg.name}" / "solution1" / "impl" / "ip"
    if not ip_repo.exists():
        return False, f"Missing exported HLS IP repo: {ip_repo}", {}

    report_dir = work_root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    bit_path = overlay_dir / f"gemm_dse_{short_tag}.bit"
    hwh_path = overlay_dir / f"gemm_dse_{short_tag}.hwh"
    req_rpts = [
        report_dir / f"{short_tag}_utilization_impl.rpt",
        report_dir / f"{short_tag}_utilization_hier_impl.rpt",
        report_dir / f"{short_tag}_timing_impl.rpt",
        report_dir / f"{short_tag}_power_impl.rpt",
    ]

    if skip_existing and bit_path.exists() and hwh_path.exists() and all(p.exists() for p in req_rpts):
        elapsed_s = 0.0
        reused = True
    else:
        reused = False
        log_path = work_root / f"vivado_{short_tag}_{int(clock_mhz)}MHz.run.log"

        env = os.environ.copy()
        env.update({
            "VIVADO_DP_TAG": cfg.name,
            "VIVADO_SHORT_TAG": short_tag,
            "VIVADO_IP_REPO": ip_repo.as_posix(),
            "VIVADO_WORK_ROOT": work_root.as_posix(),
            "VIVADO_OVERLAY_DIR": overlay_dir.as_posix(),
            "VIVADO_REPORT_DIR": report_dir.as_posix(),
            "VIVADO_CLK_MHZ": f"{int(clock_mhz)}",
            "VIVADO_JOBS": str(jobs),
        })

        cmd = [
            vivado_bin,
            "-mode", "batch",
            "-nojournal",
            "-nolog",
            "-source", (REPO_ROOT / "scripts" / "build_vivado_bd.tcl").as_posix(),
        ]

        t0 = time.perf_counter()
        with open(log_path, "w", encoding="utf-8") as log_f:
            proc = subprocess.run(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, text=True)
        elapsed_s = time.perf_counter() - t0

        if proc.returncode != 0:
            return False, f"Vivado build failed after {elapsed_s:.1f}s (see {log_path})", {}

    util_metrics = parse_utilization_rpt(report_dir / f"{short_tag}_utilization_impl.rpt")
    hier_metrics = parse_hier_gemm_util(report_dir / f"{short_tag}_utilization_hier_impl.rpt")
    timing_metrics = parse_timing_rpt(report_dir / f"{short_tag}_timing_impl.rpt", clock_mhz)
    power_metrics = parse_power_rpt(report_dir / f"{short_tag}_power_impl.rpt")

    bit_path = overlay_dir / f"gemm_dse_{short_tag}.bit"
    hwh_path = overlay_dir / f"gemm_dse_{short_tag}.hwh"
    if not (bit_path.exists() and hwh_path.exists()):
        return False, f"Missing .bit/.hwh output for {short_tag}", {}

    merged: Dict[str, str] = {
        "short_tag": short_tag,
        "clock_mhz": f"{clock_mhz:.0f}",
        "build_time_s": f"{elapsed_s:.1f}",
        **timing_metrics,
        **util_metrics,
        **hier_metrics,
        **power_metrics,
        "bit_path": str(bit_path.relative_to(REPO_ROOT).as_posix()),
        "hwh_path": str(hwh_path.relative_to(REPO_ROOT).as_posix()),
    }
    return True, ("PASS (cached)" if reused else f"PASS ({elapsed_s:.0f}s)"), merged


def write_markdown_summary(md_path: Path, rows: List[Dict[str, str]]) -> None:
    lines = [
        "# Vivado 2022.2 Post-Implementation Results (`xc7z020clg400-1`, AXI DMA + `gemm_axis`)",
        "",
        "System Block Design: **ZYNQ7 Processing System (`S_AXI_HP0` 64-bit, `FCLK_CLK0 = 100 MHz`) + AXI DMA (Simple Mode, 23-bit Buffer Length Register) + `gemm_axis` (`ap_ctrl_none`, 32-bit AXI4-Stream)**.",
        "",
        "| Design Point | Clock (MHz) | WNS (ns) | WHS (ns) | Fmax (MHz) | Sys LUT (%) | Sys FF (%) | Kernel LUT / FF | DSP48 (%) | BRAM_18K (%) | Total Power (W) | PL Dyn (W) | Overlay Pair |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['name']}` | {r['clock_mhz']} | {r['vivado_wns_ns']} | {r['vivado_whs_ns']} | "
            f"{r['vivado_fmax_mhz']} | {r['vivado_lut']} ({r['vivado_lut_pct']}%) | "
            f"{r['vivado_ff']} ({r['vivado_ff_pct']}%) | {r['kernel_impl_lut']} / {r['kernel_impl_ff']} | "
            f"{r['vivado_dsp48']} ({r['vivado_dsp_pct']}%) | {r['vivado_bram18k_equiv']} ({r['vivado_bram_pct']}%) | "
            f"{r['vivado_total_power_w']} | {r['vivado_pl_dynamic_w']} | `{Path(r['bit_path']).stem}.{{bit,hwh}}` |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch Vivado 2022.2 Block Design & Bitstream Builder for Project B7")
    parser.add_argument(
        "--points",
        type=str,
        default="DP1,DP4,DP5,DP6,DP7,DP8",
        help="Comma-separated representative design point prefixes (default: DP1,DP4,DP5,DP6,DP7,DP8)",
    )
    parser.add_argument("--size", type=int, default=64, help="Matrix dimension M=N=K (default: 64)")
    parser.add_argument("--dtype", choices=["int16", "int32"], default="int16", help="Input dtype (default: int16)")
    parser.add_argument("--acc-bits", type=int, default=32, help="Accumulator bits (default: 32)")
    parser.add_argument("--clock-mhz", type=float, default=100.0, help="Target FCLK_CLK0 in MHz (default: 100.0)")
    parser.add_argument("--fallback-mhz", type=float, default=75.0, help="Fallback clock in MHz if WNS < 0 (default: 75.0)")
    parser.add_argument("--jobs", type=int, default=8, help="Parallel Vivado run jobs (default: 8)")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse existing .bit/.hwh and reports if already built")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    vivado_bin = detect_vivado_binary()
    if not vivado_bin:
        print("[ERROR] 'vivado' not found on PATH. Source Vivado 2022.2 settings64 first.", file=sys.stderr)
        return 1

    in_bits = 16 if args.dtype == "int16" else 32
    all_rep = build_representative_points(args.size, in_bits, max(in_bits, args.acc_bits))
    if args.points.strip().lower() == "all":
        configs = all_rep
    else:
        prefs = [p.strip() for p in args.points.split(",") if p.strip()]
        configs = [c for c in all_rep if any(c.name == p or c.name.startswith(p + "_") for p in prefs)]

    if not configs:
        print(f"[ERROR] No points matched '{args.points}'", file=sys.stderr)
        return 1

    work_root = REPO_ROOT / "vivado_proj"
    overlay_dir = REPO_ROOT / "pynq" / "overlays"
    work_root.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 116)
    print(f" B7 Vivado 2022.2 Batch Implementation Runner | Points: {len(configs)} | Target Clock: {args.clock_mhz:.0f} MHz")
    print("=" * 116)

    rows: List[Dict[str, str]] = []
    all_ok = True

    for idx, cfg in enumerate(configs, start=1):
        short_tag = cfg.name.split("_")[0]
        print(f"[{idx}/{len(configs)}] Building Vivado BD + Bitstream for {cfg.name:<22} ...", end=" ", flush=True)
        ok, msg, metrics = run_vivado_for_point(
            vivado_bin=vivado_bin,
            cfg=cfg,
            short_tag=short_tag,
            clock_mhz=args.clock_mhz,
            jobs=args.jobs,
            work_root=work_root,
            overlay_dir=overlay_dir,
            skip_existing=args.skip_existing,
        )

        if not ok:
            all_ok = False
            print(f"FAIL\n  {msg}")
            continue

        wns_100 = metrics.get("vivado_wns_ns", "N/A")
        print(
            f"{msg} | WNS={wns_100} ns, Fmax={metrics.get('vivado_fmax_mhz')} MHz, "
            f"LUT={metrics.get('vivado_lut')}, FF={metrics.get('vivado_ff')}, "
            f"DSP={metrics.get('vivado_dsp48')}, BRAM18K={metrics.get('vivado_bram18k_equiv')}, "
            f"Power={metrics.get('vivado_total_power_w')} W"
        )

        # Fallback check if WNS < 0 at 100 MHz
        try:
            if float(wns_100) < 0.0 and args.fallback_mhz > 0:
                print(f"    -> [FALLBACK] WNS={wns_100} ns < 0 at {args.clock_mhz:.0f} MHz; testing {args.fallback_mhz:.0f} MHz...")
                ok_fb, msg_fb, metrics_fb = run_vivado_for_point(
                    vivado_bin=vivado_bin,
                    cfg=cfg,
                    short_tag=f"{short_tag}_75MHz",
                    clock_mhz=args.fallback_mhz,
                    jobs=args.jobs,
                    work_root=work_root,
                    overlay_dir=overlay_dir,
                )
                if ok_fb:
                    metrics["fallback_75mhz_wns_ns"] = metrics_fb.get("vivado_wns_ns", "")
        except ValueError:
            pass

        row = {"name": cfg.name, "status": "PASS", **metrics}
        rows.append(row)

    out_csv = REPO_ROOT / "dse" / "results" / "vivado_impl_summary.csv"
    out_md = REPO_ROOT / "dse" / "results" / "vivado_impl_summary.md"
    if rows:
        fieldnames = list(rows[0].keys())
        for r in rows[1:]:
            for k in r.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        write_markdown_summary(out_md, rows)

    print("=" * 116)
    print(f"[VIVADO BATCH] Summary CSV : {out_csv}")
    print(f"[VIVADO BATCH] Summary MD  : {out_md}")
    print(f"[VIVADO BATCH] Result      : {'ALL PASSED' if all_ok else 'SOME FAILED'} ({len(rows)}/{len(configs)})")
    print("=" * 116)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
