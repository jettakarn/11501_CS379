# PYNQ-Z2 上板整合指南 (AXI-Stream + AXI DMA 銜接說明)

目前專案已完成離線軟體基準 (`sw/`)、分析預測模型 (`dse/`) 與參數化 HLS 核心 (`hls/`)。當您準備進入 **Week 2 / Week 3** 連接實體 **PYNQ-Z2 (`xc7z020clg400-1`, PL Clock = 100 MHz)** 時，可依下列步驟無縫接軌：

---

## 1. HLS 核心接上 AXI-Stream (`hls::stream`) 的建議做法

目前 `hls/gemm_kernel.cpp` 已將「計算核心 (`gemm_accel`)」與資料型別 (`in_t`, `acc_t`) 模組化，且支援編譯期切換介面模式：
- `INTERFACE_MODE == 0`（預設）：標準陣列介面，最適合快速執行 `g++` 批次數值驗證、Vitis HLS C-sim 與 DSE 批次合成評估核心週期與 BRAM 用量。
- 當要串接 **Vivado AXI DMA** 時，建議使用 **32-bit AXI-Stream (`ap_axiu<32, 0, 0, 0>`)**：
  - 輸入通道 (`s_axis_in`)：依序串流送入矩陣 `A` (`M*K` 個元素) 與矩陣 `B` (`K*N` 個元素)。若 `in_t` 為 `int16_t`，可每筆 32-bit Beat 打包 2 個 `int16_t`（提升 2 倍 DMA 傳輸頻寬），或每筆 32-bit 放 1 個元素以簡化初版驗證。
  - 輸出通道 (`m_axis_out`)：串流送出矩陣 `C` (`M*N` 個 `int32_t` 元素)。
  - **`TLAST` 關鍵檢查（避免 AXI DMA `sendchannel.wait()` / `recvchannel.wait()` 卡死）**：
    - 在輸出最後一筆元素 (`idx == MAT_M * MAT_N - 1`) 時，**務必設定 `pkt.last = 1`**，其餘皆為 `pkt.last = 0`！
    - 控制介面若設為 `#pragma HLS INTERFACE ap_ctrl_none port=return`，由資料流自動觸發執行，Python 端就不需額外透過 AXI-Lite 寫 `ap_start`。

---

## 2. Vivado Block Design 檢查清單 (100 MHz)

1. 加入 **ZYNQ7 Processing System**，啟用 `FCLK_CLK0 = 100 MHz` 與 `S_AXI_HP0` (64-bit 或 32-bit High Performance Slave Port)。
2. 加入 **AXI Direct Memory Access (AXI DMA)**：
   - **關閉 Scatter Gather Engine**（取消勾選 `Enable Scatter Gather Engine`，使用 Simple DMA 模式）。
   - `Width of Buffer Length Register` 調大至 **23 bits**（預設 14 bits 最大僅能傳 16 KB，若測 `128x128 int32 = 64 KB` 會溢位截斷！）。
3. 將 `AXI DMA` 的 `M_AXIS_MM2S` 接到 `gemm_axis` IP 的輸入流、`gemm_axis` 的輸出流接回 `AXI DMA` 的 `S_AXIS_S2MM`。
4. 產生 Bitstream 後，同時匯出並重新命名為**同名成對檔案**：`gemm_dse.bit` 與 `gemm_dse.hwh`（缺 `.hwh` 或版本不一致會導致 PYNQ 無法解析 DMA 暫存器）。

---

## 3. PYNQ-Z2 Python Driver 對照範本

在 PYNQ-Z2 板端可直接載入 `sw/gemm_baseline.py` 匯出的 `A.bin`、`B.bin`、`C_golden.bin` 做硬體與黃金參考對照：

```python
import time
import numpy as np
from pynq import Overlay, allocate

M, N, K = 64, 64, 64
ol = Overlay("gemm_dse.bit")
dma = ol.axi_dma_0

# 讀取離線產生的測試向量 (或直接於板端呼叫 gemm_baseline.py)
A = np.fromfile("A.bin", dtype=np.int16).reshape(M, K)
B = np.fromfile("B.bin", dtype=np.int16).reshape(K, N)
C_golden = np.fromfile("C_golden.bin", dtype=np.int32).reshape(M, N)

in_buf = allocate(shape=(M * K + K * N,), dtype=np.int32)
out_buf = allocate(shape=(M * N,), dtype=np.int32)

in_buf[:M * K] = A.astype(np.int32).ravel()
in_buf[M * K:] = B.astype(np.int32).ravel()

t0 = time.perf_counter()
dma.sendchannel.transfer(in_buf)
dma.recvchannel.transfer(out_buf)
dma.sendchannel.wait()
dma.recvchannel.wait()
t1 = time.perf_counter()

C_hw = np.array(out_buf).reshape(M, N)
assert np.array_equal(C_hw, C_golden), "Mismatch against golden output!"
latency_ms = (t1 - t0) * 1e3
gops = (2.0 * M * N * K) / ((t1 - t0) * 1e9)
print(f"[PASS] PL Latency: {latency_ms:.4f} ms | Throughput: {gops:.4f} GOPS")
```
