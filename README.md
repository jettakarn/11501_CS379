# 11501_CS379 — Project B7: Design-Space Exploration of a GEMM/Conv Loop Nest

This repository contains the complete modeling, HLS/Vivado hardware implementation, and PYNQ-Z2 deployment suite for **Topic B7** of the Embedded System Design and Practice course (CS379 / IN303), based on the reference paper:
> Yufei Ma, Yu Cao, Sarma Vrudhula, and Jae-sun Seo, *"Optimizing Loop Operation and Dataflow in FPGA Acceleration of Deep Convolutional Neural Networks,"* ACM/SIGDA FPGA 2017.

It includes:
- A standalone Python 2D GEMM software baseline and golden test-vector generator (`sw/gemm_baseline.py`).
- An analytical design-space exploration (DSE) performance and resource model (`dse/dse_model.py`).
- A parameterized Vitis HLS / Vivado HLS 2D GEMM kernel with an optional AXI4-Stream (`gemm_axis`) DMA wrapper (`hls/`).
- Automated Vitis HLS 2022.2 & Vivado 2022.2 synthesis, co-simulation, block-design implementation, and model-calibration pipelines (`scripts/`), with all 8 representative design points (`DP1`–`DP8`) verified via RTL Co-Simulation and implemented at **100 MHz** on **PYNQ-Z2 (`xc7z020clg400-1`)** (`pynq/overlays/`).

---

## 1. Project Directory Structure

```text
gh-repo/
├── LICENSE                                # MIT License
├── README.md                              # Project overview, quickstart commands, and board integration notes
├── .gitignore                             # Ignores scratch builds while tracking release overlays and reports
├── docs/
│   └── git_and_workflow.md                # Git workflow conventions and 3-week course milestone checklist
├── sw/
│   └── gemm_baseline.py                   # Standalone Python 2D GEMM baseline, golden vector exporter, and verifier
├── dse/
│   ├── dse_model.py                       # Ma et al. (FPGA 2017) DSE analytical model and chart generator
│   └── results/                           # Analytical predictions, HLS/Vivado summaries, calibration plots, and .rpt files
│       ├── dse_representative_points.*    # 8-point analytical model table (.csv, .md)
│       ├── batch_run_summary.csv          # 8-point Vitis HLS 2022.2 C-sim, C-synth, and RTL Co-sim summary
│       ├── batch_run_axis_summary.csv     # 8-point gemm_axis AXI-Stream HLS synthesis summary
│       ├── vivado_impl_summary.*          # 8-point Vivado 2022.2 100 MHz post-implementation summary (.csv, .md)
│       ├── pynq_board_results.csv         # 8-point physical PYNQ-Z2 @ 100 MHz on-board measurements (0 mismatches)
│       ├── hw_vs_model_calibration.*      # Unified Model vs. HLS vs. Vivado vs. PYNQ-Z2 calibration report (.csv, .md)
│       ├── hw_*.{png,svg}                 # Model vs. RTL vs. PYNQ-Z2 latency, Pareto, and Vivado power plots
│       ├── pynq_onboard_speedup_*.{png,svg}# On-board PYNQ-Z2 speedup over ARM Cortex-A9, GOPS, and energy plots
│       └── reports/{hls,vivado}/          # Archived Vitis HLS csynth/cosim and Vivado post-impl .rpt files (DP1-DP8)
├── hls/
│   ├── gemm_config.h                      # Compile-time macros (dimensions, precision, loop order, tiling, unroll, partition)
│   ├── gemm_kernel.h                      # Core (gemm_accel) and AXI-Stream (gemm_axis) declarations
│   ├── gemm_kernel.cpp                    # Parameterized Vitis/Vivado HLS 2D GEMM kernel implementation
│   └── gemm_tb.cpp                        # C++ testbench (supports both gemm_accel and gemm_axis + TLAST check)
├── scripts/
│   ├── run_hls.tcl                        # Vitis HLS / Vivado HLS TCL driver (csim / csynth / cosim / export)
│   ├── run_dse_batch.py                   # Batch parameter runner for offline g++ C-sim or HLS synthesis/co-sim
│   ├── build_vivado_bd.tcl                # Automated Vivado 2022.2 Zynq PS7 + AXI DMA + gemm_axis Block Design builder
│   ├── run_vivado_batch.py                # Batch Vivado 2022.2 implementation runner and report parser
│   └── evaluate_hw_calibration.py         # Model vs. Vitis HLS vs. Vivado calibration table and chart generator
├── data/
│   └── vectors/                           # Exported golden vectors (.txt for C/Co-sim, .bin for PYNQ DMA, meta.json)
└── pynq/
    ├── README_PYNQ.md                     # AXI-Stream / AXI DMA hardware integration and PYNQ-Z2 deployment guide
    ├── run_pynq_dse.py                    # On-board PYNQ-Z2 benchmark (A9 baseline + multi-overlay DMA runner)
    └── overlays/                          # Pre-built 100 MHz PYNQ-Z2 bitstreams & hardware handoffs (gemm_dse_DP1..DP8.{bit,hwh})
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

## 3. Quickstart Guide

Run all commands from the `gh-repo/` directory:

```bash
cd "/home/jetson/Desktop/Embedded Labs/LFR_B7/gh-repo"
```

### Step 1: Python Software Baseline and Golden Test Vectors (`sw/gemm_baseline.py`)

```bash
# 64x64 int16 inputs -> int32 accumulator/output (with pure-Python loop baseline and vector export)
python3 sw/gemm_baseline.py --size 64 --dtype int16 --naive --export

# 128x128 int32 inputs -> int32 accumulator/output with vector export
python3 sw/gemm_baseline.py --size 128 --dtype int32 --export

# Verify an external C-sim / Co-sim / PYNQ output file against the golden reference
python3 sw/gemm_baseline.py --size 64 --dtype int16 --verify <path/to/C_output.txt>
```

---

### Step 2: Analytical DSE Model & Hardware Calibration (`dse/dse_model.py`, `scripts/evaluate_hw_calibration.py`)

```bash
# Generate analytical predictions and baseline DSE plots (100 MHz, 280 BRAM_18K, 220 DSP48E1)
python3 dse/dse_model.py --size 64 --dtype int16 --clock-mhz 100

# Regenerate unified Analytical Model vs. Vitis HLS 2022.2 vs. Vivado 2022.2 calibration tables & plots
python3 scripts/evaluate_hw_calibration.py
```

Key reports in `dse/results/`:
- `hw_vs_model_calibration.md`: End-to-end 8-point calibration across **Ma et al. Model**, **Vitis HLS 2022.2 RTL Co-Sim**, **Vivado 2022.2 Implementation**, and **Physical PYNQ-Z2 Silicon @ 100.0 MHz** (`0` mismatches across `DP1`–`DP8`; `DP8` achieves **`0.4014 ms`** median / **`0.3946 ms`** min latency, **`1.3061 GOPS`**, **`116.77 MB/s`** DMA bandwidth, and **`5.75x` speedup / `5.08x` energy reduction** over ARM Cortex-A9 NumPy `2.3068 ms`).
- `vivado_impl_summary.md`: Post-implementation utilization, positive timing slack (`WNS = +1.358 ns` to `+2.574 ns` at 100 MHz, `Fmax = 115.7–134.7 MHz`), and on-chip power (`1.703–1.874 W`) across `DP1`–`DP8`.
- `pynq_board_results.csv`: Raw 100-run on-board PYNQ-Z2 benchmark measurements (both Direct Register-Level MMIO AXI-DMA and high-level `pynq.lib.dma` API).

---

### Step 3: Batch Simulation, HLS Synthesis & Vivado Implementation

#### A. Offline Functional Verification Without Xilinx Tools (via `g++`)

```bash
# Compile and verify all 8 representative design points (DP1-DP8) against Python golden vectors
python3 scripts/run_dse_batch.py --mode gcc --points all

# Verify numerical correctness across all 6 loop orders (MNK, MKN, NMK, NKM, KMN, KNM)
python3 scripts/run_dse_batch.py --mode gcc --all-orders
```

#### B. Vitis HLS 2022.2 & Vivado 2022.2 Hardware Flow

```bash
# 1. Run HLS C-sim, C-synthesis, and RTL Co-simulation across all 8 points
python3 scripts/run_dse_batch.py --mode hls --points all --hls-steps csim,csynth,cosim

# 2. Synthesize and export Vivado IP Catalog packages with the AXI-Stream wrapper (gemm_axis)
python3 scripts/run_dse_batch.py --mode hls --points all --axis --hls-steps csim,csynth,export

# 3. Build Vivado 2022.2 Block Designs (PS7 + AXI DMA + gemm_axis) and export .bit/.hwh overlays
python3 scripts/run_vivado_batch.py --points all --clock-mhz 100
```

---

### Step 4: PYNQ-Z2 On-Board Execution (`pynq/run_pynq_dse.py`)

```bash
# Pre-flight check on any host (verifies all 8 matched .bit/.hwh pairs and golden vectors)
python3 pynq/run_pynq_dse.py --overlay-dir pynq/overlays --check-only

# On PYNQ-Z2 (loads XRT + pynq-venv, locks FCLK0=100 MHz, measures A9 baseline + all 8 PL bitstreams)
sudo bash -lc 'python3 pynq/run_pynq_dse.py --overlay-dir pynq/overlays --clock-mhz 100 --repeats 100 --naive'
```

---

## 4. Implementation Notes & PYNQ-Z2 Integration Checklist

1. **Macro & Pragma Expansion**: `hls/gemm_config.h` uses the C99 `_Pragma` stringification helper `DO_PRAGMA(HLS ...)` so `-DTILE_*`, `-DUNROLL_*`, and `-DPART_FACTOR` expand cleanly as integer constants in both Vitis HLS and Vivado HLS. Compile-time assertions enforce `1 <= UNROLL_* <= TILE_* <= MAT_*` and require `TILE_*` to be an integer multiple of `UNROLL_*`.
2. **Array Partitioning & Port Contention (`DP5` vs. `DP6`)**: Unpartitioned buffers are explicitly bound to dual-port BRAM (`BIND_STORAGE type=ram_2p impl=bram`) with automatic throughput partitioning disabled (`config_array_partition -throughput_driven off`), so unrolling by 4 without partitioning (`DP5`) faithfully exhibits `II=2` port contention (`209,233` cycles), while `cyclic(4)` partitioning (`DP6`) restores `II=1` (`123,217` cycles).
3. **AXI-Stream `TLAST` & AXI DMA Length Register**: `gemm_axis` asserts `pkt.last = 1` on the final output beat (verified in `hls/gemm_tb.cpp`), and `scripts/build_vivado_bd.tcl` configures AXI DMA in Simple Mode (Scatter-Gather disabled) with a **23-bit Buffer Length Register** (up to 8 MB per transfer). See [`pynq/README_PYNQ.md`](pynq/README_PYNQ.md) for details.
