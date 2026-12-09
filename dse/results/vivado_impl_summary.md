# Vivado 2022.2 Post-Implementation Results (`xc7z020clg400-1`, AXI DMA + `gemm_axis`)

System Block Design: **ZYNQ7 Processing System (`S_AXI_HP0` 64-bit, `FCLK_CLK0 = 100 MHz`) + AXI DMA (Simple Mode, 23-bit Buffer Length Register) + `gemm_axis` (`ap_ctrl_none`, 32-bit AXI4-Stream)**.

| Design Point | Clock (MHz) | WNS (ns) | WHS (ns) | Fmax (MHz) | Sys LUT (%) | Sys FF (%) | Kernel LUT / FF | DSP48 (%) | BRAM_18K (%) | Total Power (W) | PL Dyn (W) | Overlay Pair |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `DP1_Base_MNK_Full` | 100 | 2.517 | 0.023 | 133.64 | 4497 (8.45%) | 6216 (5.84%) | 538 / 665 | 1 (0.45%) | 36 (12.86%) | 1.714 | 0.058 | `gemm_dse_DP1.{bit,hwh}` |
| `DP2_OuterK_KMN_T16` | 100 | 2.574 | 0.018 | 134.66 | 4430 (8.33%) | 6160 (5.79%) | 473 / 609 | 1 (0.45%) | 23 (8.21%) | 1.703 | 0.048 | `gemm_dse_DP2.{bit,hwh}` |
| `DP3_MidK_MKN_T16` | 100 | 2.366 | 0.014 | 130.99 | 4440 (8.35%) | 6157 (5.79%) | 483 / 606 | 1 (0.45%) | 23 (8.21%) | 1.703 | 0.048 | `gemm_dse_DP3.{bit,hwh}` |
| `DP4_Tiled_MNK_T16` | 100 | 2.415 | 0.009 | 131.84 | 4436 (8.34%) | 6176 (5.80%) | 477 / 625 | 1 (0.45%) | 23 (8.21%) | 1.705 | 0.050 | `gemm_dse_DP4.{bit,hwh}` |
| `DP5_UnrollN4_NoPart` | 100 | 2.373 | 0.010 | 131.11 | 4601 (8.65%) | 6375 (5.99%) | 642 / 824 | 4 (1.82%) | 24 (8.57%) | 1.713 | 0.058 | `gemm_dse_DP5.{bit,hwh}` |
| `DP6_UnrollN4_Part4` | 100 | 2.375 | 0.015 | 131.15 | 4654 (8.75%) | 6367 (5.98%) | 696 / 816 | 4 (1.82%) | 29 (10.36%) | 1.714 | 0.058 | `gemm_dse_DP6.{bit,hwh}` |
| `DP7_2DPE_4x4_TypeD` | 100 | 2.426 | 0.021 | 132.03 | 5416 (10.18%) | 7178 (6.75%) | 1459 / 1627 | 16 (7.27%) | 36 (12.86%) | 1.743 | 0.087 | `gemm_dse_DP7.{bit,hwh}` |
| `DP8_2DPE_8x8_FullK` | 100 | 1.358 | 0.016 | 115.71 | 8454 (15.89%) | 10291 (9.67%) | 4497 / 4740 | 64 (29.09%) | 52 (18.57%) | 1.874 | 0.212 | `gemm_dse_DP8.{bit,hwh}` |
