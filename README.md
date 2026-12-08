# 11501_CS379 — Project B7: Design-Space Exploration of a GEMM/Conv Loop Nest

This repository contains the engineering skeleton and analytical modeling suite for **Topic B7** of the Embedded System Design and Practice course (CS379 / IN303), based on the reference paper:
> Yufei Ma, Yu Cao, Sarma Vrudhula, and Jae-sun Seo, *"Optimizing Loop Operation and Dataflow in FPGA Acceleration of Deep Convolutional Neural Networks,"* ACM/SIGDA FPGA 2017.

This stage provides an offline-capable software baseline, a design-space exploration (DSE) analytical performance/resource model, a parameterized Vitis HLS / Vivado HLS 2D GEMM kernel, and automated batch verification/synthesis scripts—all runnable without a physical PYNQ-Z2 board connected. It also includes an optional AXI-Stream (`gemm_axis`) wrapper for seamless integration with Vivado AXI DMA and PYNQ-Z2 (`xc7z020clg400-1` @ 100 MHz).

---

## 1. Project Directory Structure

```text
gh-repo/
├── README.md                     # Project overview, quickstart commands, and board integration notes
├── .gitignore                    # Ignores build artifacts (build/, hls_work/, *.log, *.bit, etc.)
├── docs/
│   └── git_and_workflow.md       # Git workflow conventions and 3-week course milestone checklist
├── sw/
│   └── gemm_baseline.py          # Standalone Python 2D GEMM baseline, golden vector exporter, and verifier
├── dse/
│   ├── dse_model.py              # Ma et al. (FPGA 2017) DSE analytical model and chart generator
│   └── results/                  # 8 representative points, grid sweep CSV/Markdown tables, and SVG/PNG plots
├── hls/
│   ├── gemm_config.h             # Compile-time macros (dimensions, precision, loop order, tiling, unroll, partition)
│   ├── gemm_kernel.h             # Kernel and optional AXI-Stream (gemm_axis) declarations
│   ├── gemm_kernel.cpp           # Parameterized Vitis/Vivado HLS 2D GEMM kernel implementation
│   └── gemm_tb.cpp               # C++ testbench (loads Python golden vectors or generates data; prints cycle stats)
├── scripts/
│   ├── run_hls.tcl               # Vitis HLS / Vivado HLS automation script (csim / csynth / cosim / export)
│   └── run_dse_batch.py          # CLI batch parameter runner (offline g++ C-sim and HLS synthesis report parser)
├── data/
│   └── vectors/                  # Exported golden vectors (.txt for C/Co-sim, .bin for PYNQ DMA, meta.json)
└── pynq/
    └── README_PYNQ.md            # Week 2/3 AXI-Stream / AXI DMA integration and PYNQ-Z2 Overlay guide
```

---

## 2. Mapping Convolution Loops to 2D GEMM

Mapping a convolution layer (via `im2col` lowering) or a fully connected layer onto 2D matrix multiplication $C[M][N] = A[M][K] \times B[K][N]$:

| 2D GEMM Dimension | Ma et al. (FPGA 2017) Conv Loop | Tiling Parameter | Unrolling Parameter | Spatial Data Reuse Property |
| :---: | :--- | :---: | :---: | :--- |
| **`M`** ($0 \dots M-1$) | **Loop-3**: Output spatial coordinates $(N_{ox} \times N_{oy})$ | `TILE_M` ($T_m$) | `UNROLL_M` ($U_m$) | Unrolling `M` broadcasts weight $B[k][n]$ across $U_m$ PEs |
| **`N`** ($0 \dots N-1$) | **Loop-4**: Output feature map channels $(N_{of})$ | `TILE_N` ($T_n$) | `UNROLL_N` ($U_n$) | Unrolling `N` broadcasts input $A[m][k]$ across $U_n$ PEs |
| **`K`** ($0 \dots K-1$) | **Loop-1 & 2**: Reduction dimension $(N_{if} \times N_{kx} \times N_{ky})$ | `TILE_K` ($T_k$) | `UNROLL_K` ($U_k$) | Completing `K` earlier (innermost) minimizes stored partial sums (`#Psum`) |

---

## 3. Quickstart Guide (Offline)

Run all commands from the `gh-repo/` directory:

```bash
cd "/home/jetson/Desktop/Embedded Labs/LFR_B7/gh-repo"
```

### Step 1: Run the Python Software Baseline and Export Golden Vectors (`sw/gemm_baseline.py`)

```bash
# 64x64 int16 inputs -> int32 accumulator/output (with pure-Python loop baseline and vector export)
python3 sw/gemm_baseline.py --size 64 --dtype int16 --naive --export

# 128x128 int32 inputs -> int32 accumulator/output with vector export
python3 sw/gemm_baseline.py --size 128 --dtype int32 --export

# Verify an external C-sim / Co-sim / PYNQ output file against the golden reference
python3 sw/gemm_baseline.py --size 64 --dtype int16 --verify <path/to/C_output.txt>
```

> **Tip**: Running `sw/gemm_baseline.py` on the PYNQ-Z2 ARM Cortex-A9 directly produces the **A9 Software Baseline Latency (ms) & GOPS** required for Week 1.

---

### Step 2: Run the DSE Analytical Model and Plot Generator (`dse/dse_model.py`)

```bash
# Generate analytical predictions and charts targeting PYNQ-Z2 (100 MHz, 280 BRAM_18K, 220 DSP48E1)
python3 dse/dse_model.py --size 64 --dtype int16 --clock-mhz 100
```

Outputs generated in `dse/results/`:
- `dse_representative_points.csv` / `.md`: Predictions for **8 representative design points (`DP1`–`DP8`)**, covering compute cycles, memory I/O cycles, effective II, `#Psum` count and storage level, BRAM_18K / DSP48 estimates, and latency.
- `dse_full_sweep.csv`: 405 design points from the full parameter grid sweep.
- 3 prediction plots (exported in both `.svg` and `.png`):
  1. `dse_pareto_latency_bram.{png,svg}`: Latency vs. BRAM_18K scatter plot with the Pareto-optimal frontier.
  2. `dse_loop_order_psum.{png,svg}`: Reproduces Ma et al. Section 3.2/3.5 insights on how loop order (`KMN` / `MKN` / `NKM` / `MNK`) and `K`-tiling affect `#Psum` and external DRAM traffic.
  3. `dse_unroll_partition_scaling.{png,svg}`: Stacked compute vs. memory I/O cycle breakdown across `DP1`–`DP8`, highlighting the unpartitioned `II=2` BRAM port bottleneck (`DP5` vs. `DP6`) and the transition from compute-bound to DMA-bound (`DP7` -> `DP8`).

---

### Step 3: Batch Simulation and HLS Synthesis (`scripts/run_dse_batch.py`)

#### A. Offline Verification Without Vitis/Vivado HLS (via `g++`)

```bash
# Compile and verify all 8 representative design points (DP1-DP8) against Python golden vectors
python3 scripts/run_dse_batch.py --mode gcc --points all

# Verify numerical correctness across all 6 loop orders (MNK, MKN, NMK, NKM, KMN, KNM)
python3 scripts/run_dse_batch.py --mode gcc --all-orders

# Run a custom configuration from the CLI and print full testbench cycle statistics
python3 scripts/run_dse_batch.py --mode gcc --custom \
    --name MY_PT --loop-order MNK --tile 32,32,32 --unroll 4,4,1 \
    --part-mode cyclic --part-factor 4 --verbose
```

#### B. C-Sim / C-Synth / IP Export on a Vitis HLS / Vivado HLS Workstation

```bash
# Source your Xilinx HLS environment first (adjust path to match your installation)
# source /tools/Xilinx/Vitis_HLS/2023.2/settings64.sh

# Batch-run HLS C-sim and C-synthesis on all 8 points and extract csynth.xml metrics
python3 scripts/run_dse_batch.py --mode hls --points all --hls-steps csim,csynth

# Synthesize and export a Vivado IP Catalog package with the AXI-Stream wrapper for DP7
python3 scripts/run_dse_batch.py --mode hls --points DP7 --axis --hls-steps csynth,export
```

Batch results are aggregated into `dse/results/batch_run_summary.csv` alongside the analytical `pred_*` estimates and `hls_*` synthesis reports.

---

## 4. Implementation Notes & PYNQ-Z2 Integration Checklist

1. **Macro & Pragma Expansion**: `hls/gemm_config.h` uses the C99 `_Pragma` stringification helper `DO_PRAGMA(HLS ...)` so `-DTILE_*`, `-DUNROLL_*`, and `-DPART_FACTOR` expand cleanly as integer constants in both Vitis HLS and Vivado HLS. Compile-time assertions enforce `1 <= UNROLL_* <= TILE_* <= MAT_*` and require `TILE_*` to be an integer multiple of `UNROLL_*`.
2. **Array Partitioning & Port Contention (`DP5` vs. `DP6`)**: Xilinx Dual-Port BRAM provides at most 2 access ports per bank per cycle. Unrolling by > 2 without `ARRAY_PARTITION` (`DP5`) forces the HLS scheduler to raise `II` ($\ge 2$) due to port contention. Partitioning (`DP6`–`DP8`) restores `II=1` at the cost of allocating at least one `BRAM_18K` per bank—the core Latency vs. BRAM trade-off analyzed in Week 3.
3. **AXI-Stream `TLAST` & AXI DMA Length Register**: The built-in `gemm_axis` wrapper in `hls/gemm_kernel.cpp` asserts `pkt.last = 1` on the final output element. When configuring AXI DMA in Vivado Block Design, disable Scatter-Gather and increase **Buffer Length Register Width to 23 bits** (the default 14-bit width is limited to < 16 KB, which truncates `64x64 int32` = 16 KB or `128x128 int32` = 64 KB transfers and hangs `recvchannel.wait()`). See [`pynq/README_PYNQ.md`](pynq/README_PYNQ.md) for the full integration walkthrough.
