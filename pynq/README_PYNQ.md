# PYNQ-Z2 Board Integration Guide (AXI-Stream + AXI DMA)

The offline software baseline (`sw/`), analytical DSE model (`dse/`), and parameterized HLS kernel (`hls/`) are ready. When moving to **Week 2 / Week 3** hardware integration on a physical **PYNQ-Z2 (`xc7z020clg400-1`, PL Clock = 100 MHz)**, follow the steps below.

---

## 1. Wrapping the HLS Kernel with AXI-Stream (`hls::stream`)

`hls/gemm_kernel.cpp` separates the compute core (`gemm_accel`) from the interface layer and supports compile-time interface selection via `hls/gemm_config.h`:
- `USE_AXIS_INTERFACE == 0` (default): Standard array interface, ideal for fast `g++` batch verification, Vitis HLS C-sim, and DSE batch synthesis to measure core cycle latency and BRAM usage.
- `USE_AXIS_INTERFACE == 1` (`gemm_axis` top function): Enables **32-bit AXI-Stream (`ap_axiu<32, 0, 0, 0>`)** ports for **Vivado AXI DMA**:
  - Input stream (`s_axis_in`): Streams Matrix `A` (`M*K` elements) followed by Matrix `B` (`K*N` elements). For `int16_t` inputs, you can optionally pack two `int16_t` elements per 32-bit beat to double DMA throughput, or send 1 element per 32-bit word first for bring-up simplicity.
  - Output stream (`m_axis_out`): Streams Matrix `C` (`M*N` `int32_t` elements).
  - **Critical `TLAST` check (prevents `sendchannel.wait()` / `recvchannel.wait()` hangs)**:
    - Assert **`pkt.last = 1`** on the very last output element (`i == MAT_M - 1 && j == MAT_N - 1`), and `pkt.last = 0` on all prior beats.
    - Using `#pragma HLS INTERFACE ap_ctrl_none port=return` lets the IP run continuously from stream data without requiring AXI-Lite `ap_start` writes from Python.

---

## 2. Vivado Block Design Checklist (100 MHz)

1. Add **ZYNQ7 Processing System**, configure `FCLK_CLK0 = 100 MHz`, and enable `S_AXI_HP0` (64-bit or 32-bit High-Performance Slave Port).
2. Add **AXI Direct Memory Access (AXI DMA)**:
   - **Disable Scatter Gather Engine** (uncheck `Enable Scatter Gather Engine` to use Simple DMA mode).
   - Increase `Width of Buffer Length Register` to **23 bits** (the default 14-bit width caps transfers below 16 KB, which truncates `64x64 int32` = 16 KB or `128x128 int32` = 64 KB transfers).
3. Connect `AXI DMA` `M_AXIS_MM2S` -> `gemm_axis` `s_axis_in`, and `gemm_axis` `m_axis_out` -> `AXI DMA` `S_AXIS_S2MM`.
4. After bitstream generation, export and rename the matching pair: `gemm_dse.bit` and `gemm_dse.hwh` (PYNQ requires an exact-matching `.hwh` file to parse DMA registers).

---

## 3. PYNQ-Z2 Python Driver Reference Template

On PYNQ-Z2, load the `A.bin`, `B.bin`, and `C_golden.bin` test vectors exported by `sw/gemm_baseline.py` to verify hardware output against the golden reference:

```python
import time
import numpy as np
from pynq import Overlay, allocate

M, N, K = 64, 64, 64
ol = Overlay("gemm_dse.bit")
dma = ol.axi_dma_0

# Load offline-generated golden vectors (or invoke gemm_baseline.py directly on the board)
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
