# 11501_CS379 — Project B7: Design-Space Exploration of a GEMM/Conv Loop Nest

本專案為嵌入式系統設計與實作（CS379 / IN303）最終專題 **Topic B7** 之工程與分析骨架，參考論文為：
> Yufei Ma, Yu Cao, Sarma Vrudhula, and Jae-sun Seo, *"Optimizing Loop Operation and Dataflow in FPGA Acceleration of Deep Convolutional Neural Networks,"* ACM/SIGDA FPGA 2017.

本階段提供**不需連接 PYNQ-Z2 實體開發板**即可獨立執行的完整離線基準、設計空間探索（DSE）分析預測模型、參數化 Vitis HLS / Vivado HLS 2D GEMM 核心與自動化批次驗證工具，並預留 AXI-Stream (`gemm_axis`) 介面供後續無縫串接 Vivado AXI DMA 與 PYNQ-Z2 (`xc7z020clg400-1` @ 100 MHz) 上板實測。

---

## 1. 專案目錄結構

```text
gh-repo/
├── README.md                     # 專案總覽、快速上手指令與上板注意事項
├── .gitignore                    # 排除建置暫存 (build/, hls_work/, *.log, *.bit 等)
├── docs/
│   └── git_and_workflow.md       # Git 分支/Commit 規範與課程三週檢查點對照
├── sw/
│   └── gemm_baseline.py          # 獨立 Python 2D GEMM 軟體基準、黃金測試向量匯出與結果驗證工具
├── dse/
│   ├── dse_model.py              # Ma et al. (FPGA 2017) DSE 分析預測模型與圖表產生器
│   └── results/                  # 8 組代表性設計點與網格搜尋 CSV/Markdown 報表及 SVG/PNG 預測圖表
├── hls/
│   ├── gemm_config.h             # 編譯期常數/巨集控制 (尺寸、型別、Loop Order、Tiling、Unroll、Partition)
│   ├── gemm_kernel.h             # 核心函式與選配 AXI-Stream (gemm_axis) 介面宣告
│   ├── gemm_kernel.cpp           # 參數化 Vitis/Vivado HLS 2D GEMM 核心實作
│   └── gemm_tb.cpp               # C++ Testbench（支援載入 Python 黃金向量或內建產生，輸出誤差與週期統計）
├── scripts/
│   ├── run_hls.tcl               # Vitis HLS / Vivado HLS 自動化 TCL 腳本 (csim / csynth / cosim / export)
│   └── run_dse_batch.py          # 命令列批次切換參數執行器（支援離線 g++ 快速驗證與 HLS 批次合成報表擷取）
├── data/
│   └── vectors/                  # 匯出之黃金測試向量 (.txt 供 C/Co-sim, .bin 供 PYNQ DMA, meta.json)
└── pynq/
    └── README_PYNQ.md            # Week 2/3 串接 AXI-Stream / AXI DMA 與 PYNQ-Z2 Overlay 操作指南
```

---

## 2. 論文迴圈變數與 2D GEMM 對應關係

將卷積（或經 `im2col` 展開之卷積層 / 全連接層）對應至 2D 矩陣乘法 $C[M][N] = A[M][K] \times B[K][N]$：

| 2D GEMM 維度 | 對應 Ma et al. (FPGA 2017) 卷積迴圈 | 分塊參數 (Tiling) | 展開參數 (Unrolling) | 空間資料重用特性 |
| :---: | :--- | :---: | :---: | :--- |
| **`M`** ($0 \dots M-1$) | **Loop-3**: 輸出特徵圖空間座標 $(N_{ox} \times N_{oy})$ | `TILE_M` ($T_m$) | `UNROLL_M` ($U_m$) | 展開 `M` 可讓權重 $B[k][n]$ 同時廣播給 $U_m$ 個 PE 重用 |
| **`N`** ($0 \dots N-1$) | **Loop-4**: 輸出通道數 $(N_{of})$ | `TILE_N` ($T_n$) | `UNROLL_N` ($U_n$) | 展開 `N` 可讓輸入 $A[m][k]$ 同時廣播給 $U_n$ 個 PE 重用 |
| **`K`** ($0 \dots K-1$) | **Loop-1 & 2**: 累加維度 $(N_{if} \times N_{kx} \times N_{ky})$ | `TILE_K` ($T_k$) | `UNROLL_K` ($U_k$) | 越早（越內層）完成 `K`，所需暫存之 Partial Sum (`#Psum`) 越少 |

---

## 3. 快速上手操作說明（離線即可執行）

所有指令皆在 `gh-repo/` 目錄下執行：

```bash
cd "/home/jetson/Desktop/Embedded Labs/LFR_B7/gh-repo"
```

### Step 1：執行 Python 軟體基準並匯出黃金測試向量 (`sw/gemm_baseline.py`)

```bash
# 64x64 int16 輸入 -> int32 累加輸出（含純 Python 迴圈對照與匯出測試向量）
python3 sw/gemm_baseline.py --size 64 --dtype int16 --naive --export

# 128x128 int32 輸入 -> int32 累加輸出並匯出測試向量
python3 sw/gemm_baseline.py --size 128 --dtype int32 --export

# 驗證外部 C-sim / Co-sim / PYNQ 輸出檔案與黃金參考是否完全一致
python3 sw/gemm_baseline.py --size 64 --dtype int16 --verify <path/to/C_output.txt>
```

> **提示**：日後將 `sw/gemm_baseline.py` 複製到 PYNQ-Z2 的 ARM Cortex-A9 上執行相同指令，即可直接取得課程 Week 1 所需的 **A9 Software Baseline Latency (ms) & GOPS**。

---

### Step 2：執行設計空間探索與預測模型 (`dse/dse_model.py`)

```bash
# 針對 PYNQ-Z2 (100 MHz, 280 BRAM_18K, 220 DSP48E1) 執行分析預測並產生圖表
python3 dse/dse_model.py --size 64 --dtype int16 --clock-mhz 100
```

執行後將於 `dse/results/` 產出：
- `dse_representative_points.csv` / `.md`：**8 組代表性設計點 (`DP1`–`DP8`)** 之計算週期、記憶體週期、有效 II、`#Psum` 數量與儲存階層、BRAM_18K / DSP48 預估與延遲預測表。
- `dse_full_sweep.csv`：405 組網格探索點數據。
- 3 組預測圖表（同時輸出向量圖 `.svg` 與高解析度 `.png`）：
  1. `dse_pareto_latency_bram.{png,svg}`：Latency vs. BRAM_18K 散佈圖與 Pareto Optimal Frontier。
  2. `dse_loop_order_psum.{png,svg}`：重現 Ma et al. Section 3.2/3.5 不同迴圈順序 (`KMN` / `MKN` / `NKM` / `MNK`) 與 `K`-Tiling 對 `#Psum` 及外部 DRAM 流量之影響。
  3. `dse_unroll_partition_scaling.{png,svg}`：`DP1`–`DP8` 計算週期與記憶體 I/O 週期拆解（展示未切分陣列之 `II=2` 瓶頸與高平行度下轉為 DMA-Bound 之趨勢）。

---

### Step 3：參數化 HLS 核心批次模擬與合成 (`scripts/run_dse_batch.py`)

#### A. 無 Vitis/Vivado HLS 環境時（使用 `g++` 離線批次數值驗證）

```bash
# 一次編譯並驗證全部 8 組代表性設計點 (DP1 ~ DP8)，自動與 Python 黃金向量交叉比對
python3 scripts/run_dse_batch.py --mode gcc --points all

# 驗證全部 6 種迴圈順序 (MNK, MKN, NMK, NKM, KMN, KNM) 數值正確性
python3 scripts/run_dse_batch.py --mode gcc --all-orders

# 自訂任意單一組參數並印出完整 Testbench 週期統計報告
python3 scripts/run_dse_batch.py --mode gcc --custom \
    --name MY_PT --loop-order MNK --tile 32,32,32 --unroll 4,4,1 \
    --part-mode cyclic --part-factor 4 --verbose
```

#### B. 於安裝 Vitis HLS / Vivado HLS 的工作站執行 C-Sim / C-Synth / IP 匯出

```bash
# 先載入 Xilinx 環境設定 (依工作站實際安裝路徑調整)
# source /tools/Xilinx/Vitis_HLS/2023.2/settings64.sh

# 批次對 8 組設計點執行 HLS C-sim 與 C-synthesis，並自動擷取 csynth.xml 整理成對照表
python3 scripts/run_dse_batch.py --mode hls --points all --hls-steps csim,csynth

# 針對目標設計點 (例如 DP7) 啟用 AXI-Stream 介面並匯出 Vivado IP Catalog 封包
python3 scripts/run_dse_batch.py --mode hls --points DP7 --axis --hls-steps csynth,export
```

執行結果會自動彙整至 `dse/results/batch_run_summary.csv`（並排列出 `pred_*` 模型預測值與 `hls_*` 實際合成數據）。

---

## 4. Git 版本控制說明（交由本人 Commit & Push）

所有檔案均已建立於 `gh-repo/` 中且**尚未執行 commit**。由於本地初始分支名稱為 `master` 而遠端為 `origin/main`，建議首次推送時對齊分支名稱：

```bash
cd "/home/jetson/Desktop/Embedded Labs/LFR_B7/gh-repo"
git status
git branch -M main
git add .
git commit -m "feat(b7): initialize GEMM baseline, Ma2017 DSE model, and parameterized HLS suite"
git push -u origin main
```

更詳細的分支管理與三週實驗紀錄規範請參閱 [`docs/git_and_workflow.md`](docs/git_and_workflow.md)。

---

## 5. 注意事項與後續上板（PYNQ-Z2）銜接重點

1. **巨集與 Pragma 展開機制**：`hls/gemm_config.h` 使用 C99 `_Pragma` 字串化巨集 `DO_PRAGMA(HLS ...)`，確保 `-DTILE_*`、`-DUNROLL_*`、`-DPART_FACTOR` 在 Vitis HLS 與 Vivado HLS 中皆能正確展開為整數常數；同時注意編譯期約束 `1 <= UNROLL_* <= TILE_* <= MAT_*`，且 `TILE_*` 須為 `UNROLL_*` 的整數倍。
2. **陣列切分與 Port Contention (`DP5` vs `DP6`)**：Xilinx Dual-Port BRAM 每個 Bank 每週期最多提供 2 個存取埠。當展開因子 > 2 而未搭配 `ARRAY_PARTITION` 時（如 `DP5`），HLS 排程器會因記憶體埠衝突將 `II` 拉高至 $\ge 2$；切分後（如 `DP6`–`DP8`）雖可達成 `II=1`，但每個 Bank 至少佔用整數顆 `BRAM_18K`，這正是 Week 3 報告分析 Latency-BRAM Trade-off 的核心觀察點。
3. **AXI-Stream `TLAST` 與 AXI DMA 長度暫存器**：`hls/gemm_kernel.cpp` 內建的 `gemm_axis` 已在最後一筆輸出元素自動拉高 `pkt.last = 1`。在 Vivado Block Design 設定 AXI DMA 時，務必關閉 Scatter-Gather 並將 **Buffer Length Register Width 調大至 23 bits**（預設 14 bits 僅支援 <16 KB，在 `64x64 int32` 輸出 16 KB 或 `128x128` 64 KB 時會發生截斷或 `wait()` 卡死）。詳見 [`pynq/README_PYNQ.md`](pynq/README_PYNQ.md)。
