# Stage 3 Calibration Report: Ma et al. (FPGA 2017) Analytical Model vs. Vitis HLS 2022.2 & Vivado 2022.2

Target Platform: **PYNQ-Z2 (`xc7z020clg400-1` @ 100 MHz, 280 BRAM_18K, 220 DSP48E1, 53,200 LUTs, 106,400 FFs)** — Problem Size: **`64x64x64` (`int16` -> `int32`)**.

## 1. Unified 8-Point Model vs. Vitis HLS (`gemm_accel` & `gemm_axis`) Table

| Design Point | Order / Tile / Unroll / Part | Pred II | HLS II | Pred Cycles | HLS C-Synth Cycles | RTL Co-Sim Cycles (ms) | Lat. Diff (%) | Est. Clk (ns) | Pred / HLS Core / AXIS BRAM_18K | Pred / HLS DSP48 | Core LUT / FF |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `DP1_Base_MNK_Full` | `MNK` `T=64x64x64` `U=1x1x1` `none` | 1 | **1** | 274,447 | 311,305 | **303,109** (3.0311) | -9.5% | 6.508 | 16 / 16 / 32 | 1 / 1 | 1,146 / 515 |
| `DP2_OuterK_KMN_T16` | `KMN` `T=16x16x16` `U=1x1x1` `none` | 1 | **1** | 302,016 | 300,321 | **299,905** (2.9990) | +0.7% | 7.206 | 3 / 3 / 19 | 1 / 1 | 1,493 / 434 |
| `DP3_MidK_MKN_T16` | `MKN` `T=16x16x16` `U=1x1x1` `none` | 1 | **1** | 302,016 | 300,321 | **299,905** (2.9990) | +0.7% | 7.206 | 3 / 3 / 19 | 1 / 1 | 1,481 / 434 |
| `DP4_Tiled_MNK_T16` | `MNK` `T=16x16x16` `U=1x1x1` `none` | 1 | **1** | 299,968 | 451,089 | **418,129** (4.1813) | -28.3% | 6.508 | 3 / 3 / 19 | 1 / 1 | 1,340 / 528 |
| `DP5_UnrollN4_NoPart` | `MNK` `T=16x16x16` `U=1x4x1` `none` | 2 | **2** | 160,704 | 217,617 | **209,233** (2.0923) | -23.2% | 6.508 | 3 / 4 / 20 | 4 / 4 | 1,423 / 653 |
| `DP6_UnrollN4_Part4` | `MNK` `T=16x16x16` `U=1x4x1` `cyclic(4)` | 1 | **1** | 91,072 | 131,601 | **123,217** (1.2322) | -26.1% | 6.811 | 9 / 9 / 25 | 4 / 4 | 1,615 / 684 |
| `DP7_2DPE_4x4_TypeD` | `MNK` `T=32x32x32` `U=4x4x1` `cyclic(4)` | 1 | **1** | 29,816 | 38,997 | **37,941** (0.3794) | -21.4% | 6.846 | 12 / 16 / 32 | 16 / 16 | 2,199 / 1,571 |
| `DP8_2DPE_8x8_FullK` | `MNK` `T=32x32x64` `U=8x8x1` `cyclic(8)` | 1 | **1** | 14,652 | 17,449 | **17,305** (0.1731) | -15.3% | 6.846 | 24 / 32 / 48 | 64 / 64 | 4,411 / 4,864 |

## 2. Vivado 2022.2 Post-Implementation System & Kernel Results (`100 MHz` Target)

| Design Point | `gemm_axis` Latency (cyc / ms) | WNS (ns) | WHS (ns) | Fmax (MHz) | System LUT / FF | `gemm_axis` Post-Impl LUT / FF | Post-Impl DSP48 | Sys / Kernel BRAM_18K | Total Power (W) | PL Dynamic (W) | Exported Overlay |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :--- |
| `DP1_Base_MNK_Full` | 323,610 (3.2361) | **+2.517** | +0.023 | 133.6 | 4,497 / 6,216 | 538 / 665 | 1 | 36 / 32 | 1.714 | 0.058 | `gemm_dse_DP1` |
| `DP2_OuterK_KMN_T16` | 312,626 (3.1263) | **+2.574** | +0.018 | 134.7 | 4,430 / 6,160 | 473 / 609 | 1 | 23 / 19 | 1.703 | 0.048 | `gemm_dse_DP2` |
| `DP3_MidK_MKN_T16` | 312,626 (3.1263) | **+2.366** | +0.014 | 131.0 | 4,440 / 6,157 | 483 / 606 | 1 | 23 / 19 | 1.703 | 0.048 | `gemm_dse_DP3` |
| `DP4_Tiled_MNK_T16` | 463,394 (4.6339) | **+2.415** | +0.009 | 131.8 | 4,436 / 6,176 | 477 / 625 | 1 | 23 / 19 | 1.705 | 0.050 | `gemm_dse_DP4` |
| `DP5_UnrollN4_NoPart` | 229,922 (2.2992) | **+2.373** | +0.010 | 131.1 | 4,601 / 6,375 | 642 / 824 | 4 | 24 / 20 | 1.713 | 0.058 | `gemm_dse_DP5` |
| `DP6_UnrollN4_Part4` | 143,906 (1.4391) | **+2.375** | +0.015 | 131.2 | 4,654 / 6,367 | 696 / 816 | 4 | 29 / 25 | 1.714 | 0.058 | `gemm_dse_DP6` |
| `DP7_2DPE_4x4_TypeD` | 51,318 (0.5132) | **+2.426** | +0.021 | 132.0 | 5,416 / 7,178 | 1,459 / 1,627 | 16 | 36 / 32 | 1.743 | 0.087 | `gemm_dse_DP7` |
| `DP8_2DPE_8x8_FullK` | 29,764 (0.2976) | **+1.358** | +0.016 | 115.7 | 8,454 / 10,291 | 4,497 / 4,740 | 64 | 52 / 48 | 1.874 | 0.212 | `gemm_dse_DP8` |

## 3. Model-vs-Hardware Calibration & Error Analysis

- **Exact Pipeline II & DSP48 Prediction (`8/8` II match, `8/8` DSP48 match)**: Every 16-bit MAC maps 1:1 onto a Xilinx `DSP48E1` slice (`1, 4, 16, 64` DSPs), and the analytical port-contention rule `II = max(ceil(Um*Uk / 2*Banks_A), ceil(Uk*Un / 2*Banks_B))` predicts `II = 2` on unpartitioned `DP5_UnrollN4_NoPart` and `II = 1` on `cyclic`-partitioned `DP6`–`DP8`.
- **Cycle Latency Accuracy (Mean Absolute Percentage Error = `15.6%`)**: The analytical model closely tracks RTL cycle scaling across an **18x latency range** (`418k` cycles down to `17.3k` cycles). Residual differences arise from:
  1. **Sequential On-Chip Tile Copy Pipelines**: In `gemm_accel`, `load_tile_A`, `load_tile_B`, `init_or_load_tile_C`, and `store_tile_C` execute sequentially as non-overlapped `II=1` sub-pipelines with FSM call/return handshakes (~4–6 cycles per sub-pipeline invocation across `nt_m * nt_n * nt_k` tiles).
  2. **Non-Flattened Outer Loop Latches (`WARNING [HLS 200-960]`)**: For `MNK` with `Tk < K` (`DP4`–`DP7`), `psum_reg` load and write-back surround `INTRA_K`, preventing `INTRA_N` loop flattening and adding ~6–9 control states per `(m0, n0)` strip-mined block.
  3. **`gemm_axis` Stream Buffering Overhead**: `gemm_axis` adds deterministic AXI-Stream ingress (`64*64 + 64*64 = 8,192` cycles) and egress (`64*64 = 4,096` cycles) around `gemm_accel`, matching `12,288` stream beats.
- **BRAM_18K Quantization & Packing Differences**:
  1. Five of eight points (`DP1=16`, `DP2=3`, `DP3=3`, `DP4=3`, `DP6=9`) match the analytical `BRAM_18K` prediction **exactly**. On `DP5` (`4` vs. `3`), `DP7` (`16` vs. `12`), and `DP8` (`32` vs. `24`), Vitis HLS allocates dual `RAMB18` SDP pairs on the 32-bit `local_C` accumulator banks (`cyclic(4)` -> 8 `BRAM_18K`, `cyclic(8)` -> 16 `BRAM_18K`) to sustain simultaneous 32-bit read/write ports.
  2. In `gemm_axis` + Vivado post-implementation, the wrapper's full-frame `buf_A[64][64]`, `buf_B[64][64]` (`16 KB` total), and `buf_C[64][64]` (`16 KB`) add stage buffers alongside AXI DMA's internal MM2S/S2MM line buffers (`2 BRAM_36K` = `4 BRAM_18K`), while Vivado's post-synthesis technology mapper packs small unpartitioned `16x16` tile arrays into LUTRAM/FFs when beneficial.
