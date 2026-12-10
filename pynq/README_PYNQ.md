# PYNQ-Z2 Board Integration Guide (AXI-Stream + AXI DMA)

All 8 representative design points (`DP1`–`DP8`) have been synthesized in **Vitis HLS 2022.2**, verified via **C/RTL Co-Simulation**, and implemented in **Vivado 2022.2** at **100 MHz** targeting **PYNQ-Z2 (`xc7z020clg400-1`)**. Matched `.bit` and `.hwh` pairs are pre-packaged under `pynq/overlays/`.

---

## 1. Automated On-Board Benchmark (`pynq/run_pynq_dse.py`)

Copy or clone this repository onto the PYNQ-Z2 board and run:

```bash
# On PYNQ-Z2 (loads PYNQ v3.0+ XRT/venv, locks FCLK0=100.0 MHz, benchmarks A9 + all 8 PL bitstreams)
sudo bash -lc 'python3 pynq/run_pynq_dse.py --overlay-dir pynq/overlays --clock-mhz 100 --repeats 100 --naive'

# Benchmark a single design point (e.g., DP8_2DPE_8x8_FullK)
sudo bash -lc 'python3 pynq/run_pynq_dse.py --bit pynq/overlays/gemm_dse_DP8.bit --clock-mhz 100 --repeats 100'
```

`pynq/run_pynq_dse.py` automatically:
1. Measures the **ARM Cortex-A9** software baseline (`sw/gemm_baseline.py`: `2.3068 ms` NumPy, `393.79 ms` pure Python on `64x64 int16->int32`).
2. Downloads each `gemm_dse_DP*.{bit,hwh}` overlay onto the PL and explicitly locks `Clocks.fclk0_mhz = 100.0` (overriding PYNQ v3.0.1's `62.5 MHz` boot default).
3. Streams `A.bin` and `B.bin` through `axi_dma_0` (`MM2S -> gemm_axis -> S2MM`), flushes/invalidates physical CMA buffers, and verifies **0 mismatches** (`checksum = -24668`) against `C_golden.bin`.
4. Measures both **Direct Register-Level MMIO AXI-DMA** latency (`0.4014 ms` / `1.3061 GOPS` / `5.75x` vs. A9 on `DP8`) and **High-Level `pynq.lib.dma` API** latency (`0.7851 ms` / `2.94x` vs. A9 on `DP8`), saving results to `dse/results/pynq_board_results.csv`.

To run an offline pre-flight check on any workstation without the `pynq` package installed:

```bash
python3 pynq/run_pynq_dse.py --overlay-dir pynq/overlays --check-only
```

---

## 2. Architecture of the Implemented Vivado Block Design (`scripts/build_vivado_bd.tcl`)

1. **ZYNQ7 Processing System**: `FCLK_CLK0 = 100 MHz`, `M_AXI_GP0` enabled for AXI-Lite DMA control, `S_AXI_HP0` (64-bit) enabled for high-bandwidth DDR3 access.
2. **AXI Direct Memory Access (`axi_dma_0`)**:
   - **Simple DMA Mode** (`c_include_sg = 0`, Scatter-Gather disabled).
   - **23-bit Buffer Length Register** (`c_sg_length_width = 23`, supporting transfers up to 8 MB; prevents the 16 KB truncation limit of the default 14-bit width).
3. **HLS Accelerator (`gemm_axis_0`, `USE_AXIS_INTERFACE == 1`)**:
   - 32-bit `ap_axiu<32, 0, 0, 0>` input (`s_axis_in`) and output (`m_axis_out`) streams with `ap_ctrl_none` execution.
   - Asserts **`TLAST = 1`** strictly on the final output element (`i == MAT_M - 1 && j == MAT_N - 1`) so `dma.recvchannel.wait()` terminates cleanly.
4. **Matched Overlay Pairs**: `pynq/overlays/gemm_dse_DP1.{bit,hwh}` through `gemm_dse_DP8.{bit,hwh}` all meet 100 MHz timing (`WNS = +1.358 ns` to `+2.574 ns`).

---

## 3. Minimal Standalone PYNQ Interactive Snippet

If testing interactively inside a PYNQ-Z2 Jupyter Notebook:

```python
import time
import numpy as np
from pynq import Clocks, Overlay, allocate

M, N, K = 64, 64, 64
ol = Overlay("pynq/overlays/gemm_dse_DP8.bit")
Clocks.fclk0_mhz = 100.0
dma = ol.axi_dma_0

# Load golden vectors exported by sw/gemm_baseline.py
vec_dir = "data/vectors/gemm_64x64x64_int16"
A = np.fromfile(f"{vec_dir}/A.bin", dtype=np.int16).reshape(M, K)
B = np.fromfile(f"{vec_dir}/B.bin", dtype=np.int16).reshape(K, N)
C_golden = np.fromfile(f"{vec_dir}/C_golden.bin", dtype=np.int32).reshape(M, N)

in_buf = allocate(shape=(M * K + K * N,), dtype=np.int32)
out_buf = allocate(shape=(M * N,), dtype=np.int32)

in_buf[:M * K] = A.astype(np.int32).ravel()
in_buf[M * K:] = B.astype(np.int32).ravel()
in_buf.flush()

t0 = time.perf_counter()
dma.sendchannel.transfer(in_buf)
dma.recvchannel.transfer(out_buf)
dma.sendchannel.wait()
dma.recvchannel.wait()
t1 = time.perf_counter()

out_buf.invalidate()
C_hw = np.array(out_buf, dtype=np.int32).reshape(M, N)
assert np.array_equal(C_hw, C_golden), "Mismatch against golden output!"
latency_ms = (t1 - t0) * 1e3
gops = (2.0 * M * N * K) / ((t1 - t0) * 1e9)
print(f"[PASS] PL Latency: {latency_ms:.4f} ms | Throughput: {gops:.4f} GOPS")
```
