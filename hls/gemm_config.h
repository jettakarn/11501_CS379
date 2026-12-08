#ifndef GEMM_CONFIG_H
#define GEMM_CONFIG_H

#include <stdint.h>

// ============================================================================
// Stringified _Pragma macro so compile-time constants expand inside HLS pragmas
// Works identically in Vitis HLS, Vivado HLS, and standard g++ (-Wno-unknown-pragmas)
// ============================================================================
#define PRAGMA_SUB(x) _Pragma(#x)
#define DO_PRAGMA(x)  PRAGMA_SUB(x)

// ============================================================================
// 1. Loop Order Enumerations (Outer -> Middle -> Inner)
//    Mapping to Ma et al. (FPGA 2017):
//      M <-> Loop-3 (output spatial pixels)
//      N <-> Loop-4 (output channels)
//      K <-> Loop-1 & Loop-2 (reduction dimension)
// ============================================================================
#define ORDER_MNK 0   // Output-stationary (row-major): K innermost (min #psum)
#define ORDER_MKN 1   // Row-stationary: K middle, N innermost
#define ORDER_NMK 2   // Output-stationary (col-major): K innermost (min #psum)
#define ORDER_NKM 3   // Col-stationary: K middle, M innermost
#define ORDER_KMN 4   // Outer-product (row-major): K outermost (max #psum)
#define ORDER_KNM 5   // Outer-product (col-major): K outermost (max #psum)

// ============================================================================
// 2. Array Partitioning Mode Enumerations
// ============================================================================
#define PART_NONE     0
#define PART_CYCLIC   1
#define PART_BLOCK    2
#define PART_COMPLETE 3

// ============================================================================
// 3. Matrix Dimensions (Overridable via -DMAT_M=... -DMAT_N=... -DMAT_K=...)
// ============================================================================
#ifndef MAT_M
#define MAT_M 64
#endif

#ifndef MAT_N
#define MAT_N 64
#endif

#ifndef MAT_K
#define MAT_K 64
#endif

// ============================================================================
// 4. Data Precision (Overridable via -DINPUT_BITS=16|32 -DACC_BITS=32|64)
// ============================================================================
#ifndef INPUT_BITS
#define INPUT_BITS 16
#endif

#ifndef ACC_BITS
#define ACC_BITS 32
#endif

#if INPUT_BITS == 8
typedef int8_t in_t;
#elif INPUT_BITS == 16
typedef int16_t in_t;
#elif INPUT_BITS == 32
typedef int32_t in_t;
#else
#error "Unsupported INPUT_BITS: choose 8, 16, or 32"
#endif

#if ACC_BITS == 16
typedef int16_t acc_t;
#elif ACC_BITS == 32
typedef int32_t acc_t;
#elif ACC_BITS == 64
typedef int64_t acc_t;
#else
#error "Unsupported ACC_BITS: choose 16, 32, or 64"
#endif

// ============================================================================
// 5. DSE Knobs: Loop Order, Tiling, Unrolling, Array Partitioning
//    Default configuration corresponds to DP7_2DPE_4x4_TypeD (Ma et al. Type-D)
// ============================================================================
#ifndef LOOP_ORDER
#define LOOP_ORDER ORDER_MNK
#endif

#ifndef TILE_M
#define TILE_M 32
#endif

#ifndef TILE_N
#define TILE_N 32
#endif

#ifndef TILE_K
#define TILE_K 32
#endif

#ifndef UNROLL_M
#define UNROLL_M 4
#endif

#ifndef UNROLL_N
#define UNROLL_N 4
#endif

#ifndef UNROLL_K
#define UNROLL_K 1
#endif

#ifndef PART_MODE
#define PART_MODE PART_CYCLIC
#endif

#ifndef PART_FACTOR
#define PART_FACTOR 4
#endif

// Optional AXI-Stream wrapper toggle for PYNQ-Z2 AXI DMA integration (0 = array interface, 1 = enable gemm_axis)
#ifndef USE_AXIS_INTERFACE
#define USE_AXIS_INTERFACE 0
#endif

// ============================================================================
// Compile-time constraint checks (Ma et al. Section 2.3: 1 <= U* <= T* <= N*)
// ============================================================================
#if (UNROLL_M < 1) || (UNROLL_N < 1) || (UNROLL_K < 1)
#error "UNROLL factors must be >= 1"
#endif

#if (UNROLL_M > TILE_M) || (UNROLL_N > TILE_N) || (UNROLL_K > TILE_K)
#error "UNROLL factors must satisfy UNROLL_* <= TILE_*"
#endif

#if (TILE_M > MAT_M) || (TILE_N > MAT_N) || (TILE_K > MAT_K)
#error "TILE sizes must satisfy TILE_* <= MAT_*"
#endif

#if ((TILE_M % UNROLL_M) != 0) || ((TILE_N % UNROLL_N) != 0) || ((TILE_K % UNROLL_K) != 0)
#error "TILE_* must be an integer multiple of UNROLL_* for clean strip-mined unrolling"
#endif

static inline const char* loop_order_name(int order) {
    switch (order) {
        case ORDER_MNK: return "MNK";
        case ORDER_MKN: return "MKN";
        case ORDER_NMK: return "NMK";
        case ORDER_NKM: return "NKM";
        case ORDER_KMN: return "KMN";
        case ORDER_KNM: return "KNM";
        default:        return "UNKNOWN";
    }
}

static inline const char* part_mode_name(int mode) {
    switch (mode) {
        case PART_NONE:     return "none";
        case PART_CYCLIC:   return "cyclic";
        case PART_BLOCK:    return "block";
        case PART_COMPLETE: return "complete";
        default:            return "unknown";
    }
}

#endif // GEMM_CONFIG_H
