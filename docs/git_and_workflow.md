# Git Workflow Conventions and 3-Week Development Guide (Project B7)

This document defines the branching strategy, commit message conventions, and 3-week milestone alignment (**Tier B Progress Kit, Dec 1–21, 2026**) for the `11501_CS379` repository.

---

## 1. Repository Status and Initial Push Notes

Current local repository state:
- The initial local branch is named `master`, while the remote (`origin`) default branch is `origin/main` (both pointing to initial commit `bd12ad7`).
- **Rename the local branch to `main` before your first push** so that `master` and `main` do not diverge as separate branches on the remote:

```bash
cd "/home/jetson/Desktop/Embedded Labs/LFR_B7/gh-repo"

# 1. Inspect modified and untracked files
git status

# 2. Rename local branch to main and track origin/main
git branch -M main

# 3. Stage, commit, and push
git add .
git commit -m "feat(init): add GEMM software baseline, Ma2017 DSE model, and parameterized HLS kernel"
git push -u origin main
```

---

## 2. Recommended Branching Strategy

During team collaboration or multi-stage hardware experiments, keep `main` in a clean, reproducible state that builds and passes numerical verification:

| Branch Name | Purpose | Progress Kit Role |
| :--- | :--- | :--- |
| `main` | Stable trunk: verified code, DSE model outputs, and weekly check-in numbers | All Members |
| `feat/hls-axis-dma` | AXI-Stream (`hls::stream`) integration and Vivado AXI DMA Block Design | Hardware |
| `feat/pynq-driver` | PYNQ-Z2 Jupyter / Python `Overlay` driver, A9 baseline, and power measurements | Python Driver |
| `exp/dse-sweep` | Week 3 batch synthesis of 6–8 design points, `csynth.xml` / board measurements, and paper comparison plots | Evaluation & Report |

---

## 3. Commit Message Convention

Use `<type>(<scope>): <summary>` so experimental milestones remain easy to trace when writing the final 6–8 page IEEE report:

- `feat(sw): ...` — Add or extend the Python software baseline or PYNQ driver
- `feat(dse): ...` — Update `dse_model.py` equations or regenerate DSE charts
- `feat(hls): ...` — Modify HLS pragmas, loop nests, or AXI-Stream interfaces
- `exp(board): ...` — Record PYNQ-Z2 board measurements (latency, LUT/DSP/BRAM, power)
- `docs(report): ...` — Update documentation, weekly check-in tables, or report figures

---

## 4. Tracked vs. Ignored Files

- **Track in Git (`git add`)**:
  - Source files and scripts: `sw/*.py`, `dse/*.py`, `hls/*.h`, `hls/*.cpp`, `scripts/*.py`, `scripts/*.tcl`
  - Lightweight reference tables and plots: `dse/results/*.csv`, `dse/results/*.md`, `dse/results/*.svg`, `dse/results/*.png`
  - Fixed-seed small golden test vectors (e.g., `64x64`, a few tens of KB) and Vivado Block Design export `.tcl` scripts
- **Automatically excluded by `.gitignore`**:
  - Temporary build outputs: `build/`, `hls_work/`, `hls_proj*/`
  - Vivado/HLS tool logs and scratch state: `*.log`, `*.jou`, `.Xil/`
  - Large FPGA bitstreams (`*.bit`, `*.ltx`): archive the final frozen `.bit` + `.hwh` pair in a GitHub Release or force-add only the final release overlay under `pynq/` if needed.

---

## 5. Three-Week Milestone Checklist (Tier B Progress Kit)

1. **Week 1 (Reproduce & Baseline)**
   - Run `python3 sw/gemm_baseline.py --size 64 --dtype int16` on both your workstation and the PYNQ-Z2 ARM Cortex-A9 to record the A9 baseline latency (ms) and golden vectors.
   - Use `python3 dse/dse_model.py` to select and reproduce target trends from Ma et al. (FPGA 2017): Loop Order vs. `#Psum`/DRAM traffic and Unroll/Tiling vs. Latency/BRAM Pareto frontier.
   - Prove the AXI-Stream + AXI DMA data path (C/RTL co-sim and Python DMA loopback throughput in MB/s).
2. **Week 2 (Build & Integrate @ 100 MHz)**
   - Run C-sim, C-synth, and Co-sim on the baseline and target design points (e.g., `DP7_2DPE_4x4_TypeD`) via `scripts/run_dse_batch.py`.
   - Integrate the AXI-Stream kernel with AXI DMA in Vivado (verify `TLAST` on the last output beat and matching `.bit` / `.hwh` files) and confirm 0-mismatch hardware execution on PYNQ-Z2 at 100 MHz.
3. **Week 3 (Optimize & Evaluate: 6+ Board Points)**
   - Collect HLS synthesis reports and on-board PYNQ-Z2 measurements (latency, LUT/DSP/BRAM, board power) across 6–8 representative points (`DP1`–`DP8`).
   - Overlay measured results against `dse_model.py` predictions and analyze error sources (AXI DMA setup overhead, pipeline epilogue, BRAM bank quantization).
