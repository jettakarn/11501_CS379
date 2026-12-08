#ifndef GEMM_KERNEL_H
#define GEMM_KERNEL_H

#include "gemm_config.h"

// Primary parameterized 2D GEMM kernel for DSE C-sim / C-synth / Co-sim
// Computes C[MAT_M][MAT_N] = A[MAT_M][MAT_K] * B[MAT_K][MAT_N]
void gemm_accel(
    const in_t A[MAT_M][MAT_K],
    const in_t B[MAT_K][MAT_N],
    acc_t C[MAT_M][MAT_N]
);

#if USE_AXIS_INTERFACE == 1
#include <ap_axi_sdata.h>
#include <hls_stream.h>

#ifdef __VITIS_HLS__
typedef ap_axiu<32, 0, 0, 0> axis_pkt_t;
#else
typedef ap_axiu<32, 1, 1, 1> axis_pkt_t;
#endif

// Ready-to-use AXI-Stream top-level wrapper for Vivado AXI DMA + PYNQ-Z2 integration
void gemm_axis(
    hls::stream<axis_pkt_t> &s_axis_in,
    hls::stream<axis_pkt_t> &m_axis_out
);
#endif

#endif // GEMM_KERNEL_H
