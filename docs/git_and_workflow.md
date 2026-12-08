# Git 版本控制規範與三週開發流程指南 (B7 Project)

本文件說明 `11501_CS379` 儲存庫的分支管理、Commit 訊息慣例，以及如何對應課程 **Tier B Progress Kit (Dec 1–21, 2026)** 的三週檢查點。

---

## 1. 目前儲存庫狀態與首次推送注意事項

檢視目前本地端 Git 狀態：
- 本地預設分支名稱為 `master`，遠端 (`origin`) 預設分支為 `origin/main`（指向同一個初始 commit `bd12ad7`）。
- **建議在首次 commit 後將本地分支統一對齊為 `main`**，避免後續 push 產生 `master` 與 `main` 雙分支：

```bash
cd "/home/jetson/Desktop/Embedded Labs/LFR_B7/gh-repo"

# 1. 檢視變更檔案
git status

# 2. 將本地分支重新命名為 main，並追蹤 origin/main
git branch -M main

# 3. 加入所有基礎骨架與模型檔案並由您本人 Commit & Push
git add .
git commit -m "feat(init): add GEMM software baseline, Ma2017 DSE model, and parameterized HLS kernel"
git push -u origin main
```

---

## 2. 建議分支策略 (Branching Strategy)

多人協作或分階段實驗時，建議保持 `main` 為隨時可編譯/可重現數據的穩定版本：

| 分支名稱 | 用途說明 | 對應角色 (Progress Kit) |
| :--- | :--- | :--- |
| `main` | 穩定主幹：通過數值驗證的程式碼、DSE 模型結果與每週進度報告數據 | 全員 |
| `feat/hls-axis-dma` | 將 `hls/gemm_kernel.cpp` 封裝為 AXI-Stream (`hls::stream`) 並接上 Vivado AXI DMA | Hardware |
| `feat/pynq-driver` | PYNQ-Z2 Jupyter / Python `Overlay` 驅動、A9 實測基準與功耗量測 | Python Driver |
| `exp/dse-sweep` | Week 3 批次合成 6~8 組設計點、收集 `csynth.xml` / 上板實測數據並繪製論文對照圖 | Evaluation & Report |

---

## 3. Commit 訊息建議格式

採用簡潔的 `<type>(<scope>): <summary>` 格式，方便最終撰寫 IEEE 6–8 頁報告時回溯實驗紀錄：

- `feat(sw): ...` — 新增或擴充 Python 軟體基準 / PYNQ 驅動功能
- `feat(dse): ...` — 更新 `dse_model.py` 分析公式或新增設計點圖表
- `feat(hls): ...` — 修改 HLS 核心 pragma、loop nest 或 AXI-Stream 介面
- `exp(board): ...` — 記錄 PYNQ-Z2 上板實測數據（延遲、LUT/DSP/BRAM、功耗）
- `docs(report): ...` — 更新 README、每週 check-in 數據或報告圖表

---

## 4. 哪些檔案應該版控？哪些不該放入 Git？

- **應該納入 Git (`git add`)**：
  - 所有原始碼與腳本：`sw/*.py`、`dse/*.py`、`hls/*.h`、`hls/*.cpp`、`scripts/*.py`、`scripts/*.tcl`
  - 輕量級參考配置與分析圖表：`dse/results/*.csv`、`dse/results/*.md`、`dse/results/*.svg`、`dse/results/*.png`
  - 固定種子的小型黃金測試向量（如 `64x64` 約數十 KB）或重現命令，以及 Vivado Block Design 匯出的 `.tcl` 重建腳本
- **已由 `.gitignore` 自動排除（不納入 Git）**：
  - `build/`、`hls_work/`、`hls_proj*/` 等每次執行 HLS / `g++` 產生的暫存建置目錄
  - `*.log`、`*.jou`、`.Xil/` 等 Vivado 執行紀錄
  - 數 MB 以上的 `*.bit` 二進位檔（最終 Freeze 的穩定版 `.bit` + `.hwh` 可獨立放在 GitHub Release 或指定 `pynq/overlay/` 後以 `git add -f` 手動封存最後一版）

---

## 5. 對應課程三週里程碑 (Tier B Progress Kit Checklist)

1. **Week 1 (Reproduce & Baseline)**
   - 在本機與 PYNQ-Z2 ARM Cortex-A9 上執行 `python3 sw/gemm_baseline.py --size 64 --dtype int16`，記錄 A9 軟體基準時間 (ms) 與輸出黃金向量。
   - 以 `python3 dse/dse_model.py` 選定欲重現之 Ma et al. (FPGA 2017) 趨勢圖（Loop Order vs. `#Psum`/DRAM access，以及 Unroll/Tiling vs. Latency/BRAM Pareto 圖）。
2. **Week 2 (Build & Integrate @ 100 MHz)**
   - 使用 `scripts/run_dse_batch.py` 驗證基準設計點與目標設計點 (`DP7_2DPE_4x4_TypeD`) 的 C-sim / C-synth / Co-sim。
   - 接上 AXI-Stream wrapper 與 AXI DMA（確認 `TLAST` 在最後一筆輸出拉高、`.bit` 與 `.hwh` 成對一致），於 100 MHz 時脈下上板跑出與 `C_golden` 誤差為 0 的結果。
3. **Week 3 (Optimize & Evaluate: 6+ Board Points)**
   - 對 `dse_model.py` 產出的 6~8 組代表性設計點 (`DP1`–`DP8`) 收集 HLS 合成與上板實測 Latency / BRAM / DSP / Power，與 `dse_model.py` 預測曲線疊圖比較並分析誤差來源（如 AXI DMA 啟動開銷、pipeline epilogue、BRAM bank quantization）。
