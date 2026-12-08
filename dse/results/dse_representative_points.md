# B7 GEMM Design-Space Exploration Predictions (64x64x64, in=16b/acc=32b @ 100 MHz)

Analytical predictions based on **Ma et al. (FPGA 2017)** mapped to 2D GEMM on **PYNQ-Z2 (`xc7z020clg400-1`: 280 BRAM_18K, 220 DSP48E1)**.

| Design Point | Order | Tile (Tm,Tn,Tk) | Unroll (Um,Un,Uk) | Partition | PEs | Eff. II | Compute Cycles | Mem I/O Cycles | Pred. Latency (ms) | Pred. GOPS | `#Psum` & Hierarchy | DRAM Bytes | BRAM_18K (%) | DSP48 (%) | Bottleneck |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | :--- |
| `DP1_Base_MNK_Full` | `MNK` | `64x64x64` | `1x1x1` | `none` | 1 | 1 | 266,243 | 8,204 | 2.7445 | 0.191 | 1 (Registers (Eq.4.2)) | 32,768 | 16 (5.7%) | 1 (0.5%) | Compute (MAC) Bound |
| `DP2_OuterK_KMN_T16` | `KMN` | `16x16x16` | `1x1x1` | `none` | 1 | 1 | 262,336 | 39,680 | 3.0202 | 0.174 | 4,096 (Off-chip DRAM (Eq.4.7)) | 155,648 | 3 (1.1%) | 1 (0.5%) | Compute (MAC) Bound |
| `DP3_MidK_MKN_T16` | `MKN` | `16x16x16` | `1x1x1` | `none` | 1 | 1 | 262,336 | 39,680 | 3.0202 | 0.174 | 1,024 (Off-chip DRAM (Eq.4.9)) | 155,648 | 3 (1.1%) | 1 (0.5%) | Compute (MAC) Bound |
| `DP4_Tiled_MNK_T16` | `MNK` | `16x16x16` | `1x1x1` | `none` | 1 | 1 | 278,720 | 21,248 | 2.9997 | 0.175 | 256 (On-chip BRAM (Eq.4.6)) | 81,920 | 3 (1.1%) | 1 (0.5%) | Compute (MAC) Bound |
| `DP5_UnrollN4_NoPart` | `MNK` | `16x16x16` | `1x4x1` | `none` | 4 | 2 | 139,456 | 21,248 | 1.6070 | 0.326 | 256 (On-chip BRAM (Eq.4.6)) | 81,920 | 3 (1.1%) | 4 (1.8%) | BRAM Port Contention (II=2) |
| `DP6_UnrollN4_Part4` | `MNK` | `16x16x16` | `1x4x1` | `cyclic(4)` | 4 | 1 | 69,824 | 21,248 | 0.9107 | 0.576 | 256 (On-chip BRAM (Eq.4.6)) | 81,920 | 9 (3.2%) | 4 (1.8%) | Compute (MAC) Bound |
| `DP7_2DPE_4x4_TypeD` | `MNK` | `32x32x32` | `4x4x1` | `cyclic(4)` | 16 | 1 | 17,432 | 12,384 | 0.2982 | 1.758 | 1,024 (On-chip BRAM (Eq.4.6)) | 49,152 | 12 (4.3%) | 16 (7.3%) | Compute (MAC) Bound |
| `DP8_2DPE_8x8_FullK` | `MNK` | `32x32x64` | `8x8x1` | `cyclic(8)` | 64 | 1 | 4,364 | 10,288 | 0.1465 | 3.578 | 64 (Registers (Eq.4.2)) | 40,960 | 24 (8.6%) | 64 (29.1%) | Memory / AXI-DMA Bound |

## Design-Point Architectural Insights

- **`DP1_Base_MNK_Full`**: Full-matrix buffered baseline, K-innermost (min #psum=1 reg, 1 PE)
- **`DP2_OuterK_KMN_T16`**: Outer-product K-outermost: worst #psum=M*N & repeated DRAM C R/W
- **`DP3_MidK_MKN_T16`**: Row-stationary K-middle: intermediate #psum=N*Tm
- **`DP4_Tiled_MNK_T16`**: Output-stationary K-innermost tiled: eliminates DRAM psum spill, 3 BRAMs
- **`DP5_UnrollN4_NoPart`**: 1D unroll Un=4 WITHOUT array partition -> dual-port BRAM bottleneck (II=2)
- **`DP6_UnrollN4_Part4`**: 1D unroll Un=4 WITH cyclic(4) partition -> resolves port limit (II=1, 4x speedup)
- **`DP7_2DPE_4x4_TypeD`**: Ma et al. Type-D 2D unroll (Um=4,Un=4, 16 PEs): 4x A & B spatial reuse sweet spot
- **`DP8_2DPE_8x8_FullK`**: High-perf 64-PE Type-D + Tk=K (#psum in 64 regs, transitions to DMA-bound)
