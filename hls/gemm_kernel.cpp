#include "gemm_kernel.h"

// ============================================================================
// Tile Load / Store Helpers (Boundary-safe for arbitrary matrix/tile sizes)
// ============================================================================
static void load_tile_A(
    const in_t A[MAT_M][MAT_K],
    in_t local_A[TILE_M][TILE_K],
    int tm,
    int tk
) {
LOAD_A_M:
    for (int i = 0; i < TILE_M; ++i) {
    LOAD_A_K:
        for (int k = 0; k < TILE_K; ++k) {
            DO_PRAGMA(HLS PIPELINE II=1)
            int gm = tm + i;
            int gk = tk + k;
            local_A[i][k] = (gm < MAT_M && gk < MAT_K) ? A[gm][gk] : (in_t)0;
        }
    }
}

static void load_tile_B(
    const in_t B[MAT_K][MAT_N],
    in_t local_B[TILE_K][TILE_N],
    int tk,
    int tn
) {
LOAD_B_K:
    for (int k = 0; k < TILE_K; ++k) {
    LOAD_B_N:
        for (int j = 0; j < TILE_N; ++j) {
            DO_PRAGMA(HLS PIPELINE II=1)
            int gk = tk + k;
            int gn = tn + j;
            local_B[k][j] = (gk < MAT_K && gn < MAT_N) ? B[gk][gn] : (in_t)0;
        }
    }
}

static void init_or_load_tile_C(
    const acc_t C[MAT_M][MAT_N],
    acc_t local_C[TILE_M][TILE_N],
    int tm,
    int tn,
    bool zero_init
) {
INIT_C_M:
    for (int i = 0; i < TILE_M; ++i) {
    INIT_C_N:
        for (int j = 0; j < TILE_N; ++j) {
            DO_PRAGMA(HLS PIPELINE II=1)
            if (zero_init) {
                local_C[i][j] = (acc_t)0;
            } else {
                int gm = tm + i;
                int gn = tn + j;
                local_C[i][j] = (gm < MAT_M && gn < MAT_N) ? C[gm][gn] : (acc_t)0;
            }
        }
    }
}

static void store_tile_C(
    acc_t C[MAT_M][MAT_N],
    const acc_t local_C[TILE_M][TILE_N],
    int tm,
    int tn
) {
STORE_C_M:
    for (int i = 0; i < TILE_M; ++i) {
    STORE_C_N:
        for (int j = 0; j < TILE_N; ++j) {
            DO_PRAGMA(HLS PIPELINE II=1)
            int gm = tm + i;
            int gn = tn + j;
            if (gm < MAT_M && gn < MAT_N) {
                C[gm][gn] = local_C[i][j];
            }
        }
    }
}

// ============================================================================
// Intra-Tile Compute Engines Parameterized by LOOP_ORDER & UNROLL_*
// ============================================================================
static void compute_tile(
    const in_t local_A[TILE_M][TILE_K],
    const in_t local_B[TILE_K][TILE_N],
    acc_t local_C[TILE_M][TILE_N]
) {
    DO_PRAGMA(HLS INLINE)

#if (LOOP_ORDER == ORDER_MNK)
    // Output-stationary (M -> N -> K): K is innermost, Um x Un accumulators in registers
INTRA_M:
    for (int m0 = 0; m0 < TILE_M; m0 += UNROLL_M) {
    INTRA_N:
        for (int n0 = 0; n0 < TILE_N; n0 += UNROLL_N) {
            acc_t psum_reg[UNROLL_M][UNROLL_N];
            DO_PRAGMA(HLS ARRAY_PARTITION variable=psum_reg complete dim=0)

        LOAD_PSUM_M:
            for (int um = 0; um < UNROLL_M; ++um) {
                DO_PRAGMA(HLS UNROLL)
            LOAD_PSUM_N:
                for (int un = 0; un < UNROLL_N; ++un) {
                    DO_PRAGMA(HLS UNROLL)
                    psum_reg[um][un] = local_C[m0 + um][n0 + un];
                }
            }

        INTRA_K:
            for (int k0 = 0; k0 < TILE_K; k0 += UNROLL_K) {
                DO_PRAGMA(HLS PIPELINE II=1)
            PE_M:
                for (int um = 0; um < UNROLL_M; ++um) {
                    DO_PRAGMA(HLS UNROLL)
                PE_N:
                    for (int un = 0; un < UNROLL_N; ++un) {
                        DO_PRAGMA(HLS UNROLL)
                        acc_t prod_sum = 0;
                    PE_K:
                        for (int uk = 0; uk < UNROLL_K; ++uk) {
                            DO_PRAGMA(HLS UNROLL)
                            prod_sum += (acc_t)local_A[m0 + um][k0 + uk] *
                                        (acc_t)local_B[k0 + uk][n0 + un];
                        }
                        psum_reg[um][un] += prod_sum;
                    }
                }
            }

        WB_PSUM_M:
            for (int um = 0; um < UNROLL_M; ++um) {
                DO_PRAGMA(HLS UNROLL)
            WB_PSUM_N:
                for (int un = 0; un < UNROLL_N; ++un) {
                    DO_PRAGMA(HLS UNROLL)
                    local_C[m0 + um][n0 + un] = psum_reg[um][un];
                }
            }
        }
    }

#elif (LOOP_ORDER == ORDER_NMK)
    // Output-stationary column-major (N -> M -> K): K is innermost
INTRA_N:
    for (int n0 = 0; n0 < TILE_N; n0 += UNROLL_N) {
    INTRA_M:
        for (int m0 = 0; m0 < TILE_M; m0 += UNROLL_M) {
            acc_t psum_reg[UNROLL_M][UNROLL_N];
            DO_PRAGMA(HLS ARRAY_PARTITION variable=psum_reg complete dim=0)

            for (int um = 0; um < UNROLL_M; ++um) {
                DO_PRAGMA(HLS UNROLL)
                for (int un = 0; un < UNROLL_N; ++un) {
                    DO_PRAGMA(HLS UNROLL)
                    psum_reg[um][un] = local_C[m0 + um][n0 + un];
                }
            }

        INTRA_K:
            for (int k0 = 0; k0 < TILE_K; k0 += UNROLL_K) {
                DO_PRAGMA(HLS PIPELINE II=1)
                for (int um = 0; um < UNROLL_M; ++um) {
                    DO_PRAGMA(HLS UNROLL)
                    for (int un = 0; un < UNROLL_N; ++un) {
                        DO_PRAGMA(HLS UNROLL)
                        acc_t prod_sum = 0;
                        for (int uk = 0; uk < UNROLL_K; ++uk) {
                            DO_PRAGMA(HLS UNROLL)
                            prod_sum += (acc_t)local_A[m0 + um][k0 + uk] *
                                        (acc_t)local_B[k0 + uk][n0 + un];
                        }
                        psum_reg[um][un] += prod_sum;
                    }
                }
            }

            for (int um = 0; um < UNROLL_M; ++um) {
                DO_PRAGMA(HLS UNROLL)
                for (int un = 0; un < UNROLL_N; ++un) {
                    DO_PRAGMA(HLS UNROLL)
                    local_C[m0 + um][n0 + un] = psum_reg[um][un];
                }
            }
        }
    }

#elif (LOOP_ORDER == ORDER_MKN)
    // Row-stationary (M -> K -> N): N is innermost pipelined loop, K is middle
INTRA_M:
    for (int m0 = 0; m0 < TILE_M; m0 += UNROLL_M) {
    INTRA_K:
        for (int k0 = 0; k0 < TILE_K; k0 += UNROLL_K) {
        INTRA_N:
            for (int n0 = 0; n0 < TILE_N; n0 += UNROLL_N) {
                DO_PRAGMA(HLS PIPELINE II=1)
                DO_PRAGMA(HLS DEPENDENCE variable=local_C inter false)
                for (int um = 0; um < UNROLL_M; ++um) {
                    DO_PRAGMA(HLS UNROLL)
                    for (int un = 0; un < UNROLL_N; ++un) {
                        DO_PRAGMA(HLS UNROLL)
                        acc_t prod_sum = 0;
                        for (int uk = 0; uk < UNROLL_K; ++uk) {
                            DO_PRAGMA(HLS UNROLL)
                            prod_sum += (acc_t)local_A[m0 + um][k0 + uk] *
                                        (acc_t)local_B[k0 + uk][n0 + un];
                        }
                        local_C[m0 + um][n0 + un] += prod_sum;
                    }
                }
            }
        }
    }

#elif (LOOP_ORDER == ORDER_NKM)
    // Column-stationary (N -> K -> M): M is innermost pipelined loop, K is middle
INTRA_N:
    for (int n0 = 0; n0 < TILE_N; n0 += UNROLL_N) {
    INTRA_K:
        for (int k0 = 0; k0 < TILE_K; k0 += UNROLL_K) {
        INTRA_M:
            for (int m0 = 0; m0 < TILE_M; m0 += UNROLL_M) {
                DO_PRAGMA(HLS PIPELINE II=1)
                DO_PRAGMA(HLS DEPENDENCE variable=local_C inter false)
                for (int um = 0; um < UNROLL_M; ++um) {
                    DO_PRAGMA(HLS UNROLL)
                    for (int un = 0; un < UNROLL_N; ++un) {
                        DO_PRAGMA(HLS UNROLL)
                        acc_t prod_sum = 0;
                        for (int uk = 0; uk < UNROLL_K; ++uk) {
                            DO_PRAGMA(HLS UNROLL)
                            prod_sum += (acc_t)local_A[m0 + um][k0 + uk] *
                                        (acc_t)local_B[k0 + uk][n0 + un];
                        }
                        local_C[m0 + um][n0 + un] += prod_sum;
                    }
                }
            }
        }
    }

#elif (LOOP_ORDER == ORDER_KMN)
    // Outer-product (K -> M -> N): K is outermost, full tile partial sum active in local_C
INTRA_K:
    for (int k0 = 0; k0 < TILE_K; k0 += UNROLL_K) {
    INTRA_M:
        for (int m0 = 0; m0 < TILE_M; m0 += UNROLL_M) {
        INTRA_N:
            for (int n0 = 0; n0 < TILE_N; n0 += UNROLL_N) {
                DO_PRAGMA(HLS PIPELINE II=1)
                DO_PRAGMA(HLS DEPENDENCE variable=local_C inter false)
                for (int um = 0; um < UNROLL_M; ++um) {
                    DO_PRAGMA(HLS UNROLL)
                    for (int un = 0; un < UNROLL_N; ++un) {
                        DO_PRAGMA(HLS UNROLL)
                        acc_t prod_sum = 0;
                        for (int uk = 0; uk < UNROLL_K; ++uk) {
                            DO_PRAGMA(HLS UNROLL)
                            prod_sum += (acc_t)local_A[m0 + um][k0 + uk] *
                                        (acc_t)local_B[k0 + uk][n0 + un];
                        }
                        local_C[m0 + um][n0 + un] += prod_sum;
                    }
                }
            }
        }
    }

#elif (LOOP_ORDER == ORDER_KNM)
    // Outer-product column-major (K -> N -> M): K is outermost
INTRA_K:
    for (int k0 = 0; k0 < TILE_K; k0 += UNROLL_K) {
    INTRA_N:
        for (int n0 = 0; n0 < TILE_N; n0 += UNROLL_N) {
        INTRA_M:
            for (int m0 = 0; m0 < TILE_M; m0 += UNROLL_M) {
                DO_PRAGMA(HLS PIPELINE II=1)
                DO_PRAGMA(HLS DEPENDENCE variable=local_C inter false)
                for (int um = 0; um < UNROLL_M; ++um) {
                    DO_PRAGMA(HLS UNROLL)
                    for (int un = 0; un < UNROLL_N; ++un) {
                        DO_PRAGMA(HLS UNROLL)
                        acc_t prod_sum = 0;
                        for (int uk = 0; uk < UNROLL_K; ++uk) {
                            DO_PRAGMA(HLS UNROLL)
                            prod_sum += (acc_t)local_A[m0 + um][k0 + uk] *
                                        (acc_t)local_B[k0 + uk][n0 + un];
                        }
                        local_C[m0 + um][n0 + un] += prod_sum;
                    }
                }
            }
        }
    }
#else
#error "Invalid LOOP_ORDER macro value"
#endif
}

// ============================================================================
// Top-Level Parameterized 2D GEMM Kernel
// ============================================================================
void gemm_accel(
    const in_t A[MAT_M][MAT_K],
    const in_t B[MAT_K][MAT_N],
    acc_t C[MAT_M][MAT_N]
) {
    in_t  local_A[TILE_M][TILE_K];
    in_t  local_B[TILE_K][TILE_N];
    acc_t local_C[TILE_M][TILE_N];

    // ------------------------------------------------------------------------
    // Compile-Time Array Partitioning Pragmas
    // ------------------------------------------------------------------------
#if (PART_MODE == PART_NONE)
    #ifdef __VITIS_HLS__
    // Bind unpartitioned tile buffers to standard dual-port BRAM (ram_2p) so Vitis HLS
    // does not silently replicate arrays into multi-copy RAM_1WNR banks.
    DO_PRAGMA(HLS BIND_STORAGE variable=local_A type=ram_2p impl=bram)
    DO_PRAGMA(HLS BIND_STORAGE variable=local_B type=ram_2p impl=bram)
    DO_PRAGMA(HLS BIND_STORAGE variable=local_C type=ram_2p impl=bram)
    #endif
#elif (PART_MODE == PART_CYCLIC) && (PART_FACTOR > 1)
    #if (UNROLL_M > 1)
    DO_PRAGMA(HLS ARRAY_PARTITION variable=local_A cyclic factor=PART_FACTOR dim=1)
    #endif
    #if (UNROLL_K > 1)
    DO_PRAGMA(HLS ARRAY_PARTITION variable=local_A cyclic factor=PART_FACTOR dim=2)
    DO_PRAGMA(HLS ARRAY_PARTITION variable=local_B cyclic factor=PART_FACTOR dim=1)
    #endif
    #if (UNROLL_N > 1)
    DO_PRAGMA(HLS ARRAY_PARTITION variable=local_B cyclic factor=PART_FACTOR dim=2)
    DO_PRAGMA(HLS ARRAY_PARTITION variable=local_C cyclic factor=PART_FACTOR dim=2)
    #endif
    #if (UNROLL_M > 1) && (LOOP_ORDER != ORDER_MNK) && (LOOP_ORDER != ORDER_NMK)
    DO_PRAGMA(HLS ARRAY_PARTITION variable=local_C cyclic factor=PART_FACTOR dim=1)
    #endif
#elif (PART_MODE == PART_BLOCK) && (PART_FACTOR > 1)
    #if (UNROLL_M > 1)
    DO_PRAGMA(HLS ARRAY_PARTITION variable=local_A block factor=PART_FACTOR dim=1)
    #endif
    #if (UNROLL_K > 1)
    DO_PRAGMA(HLS ARRAY_PARTITION variable=local_A block factor=PART_FACTOR dim=2)
    DO_PRAGMA(HLS ARRAY_PARTITION variable=local_B block factor=PART_FACTOR dim=1)
    #endif
    #if (UNROLL_N > 1)
    DO_PRAGMA(HLS ARRAY_PARTITION variable=local_B block factor=PART_FACTOR dim=2)
    DO_PRAGMA(HLS ARRAY_PARTITION variable=local_C block factor=PART_FACTOR dim=2)
    #endif
    #if (UNROLL_M > 1) && (LOOP_ORDER != ORDER_MNK) && (LOOP_ORDER != ORDER_NMK)
    DO_PRAGMA(HLS ARRAY_PARTITION variable=local_C block factor=PART_FACTOR dim=1)
    #endif
#elif (PART_MODE == PART_COMPLETE)
    #if (UNROLL_M > 1)
    DO_PRAGMA(HLS ARRAY_PARTITION variable=local_A complete dim=1)
    #endif
    #if (UNROLL_K > 1)
    DO_PRAGMA(HLS ARRAY_PARTITION variable=local_A complete dim=2)
    DO_PRAGMA(HLS ARRAY_PARTITION variable=local_B complete dim=1)
    #endif
    #if (UNROLL_N > 1)
    DO_PRAGMA(HLS ARRAY_PARTITION variable=local_B complete dim=2)
    DO_PRAGMA(HLS ARRAY_PARTITION variable=local_C complete dim=2)
    #endif
#endif

    // ------------------------------------------------------------------------
    // Inter-Tile Loop Nest Following LOOP_ORDER
    // ------------------------------------------------------------------------
#if (LOOP_ORDER == ORDER_MNK)
TILE_LOOP_M:
    for (int tm = 0; tm < MAT_M; tm += TILE_M) {
    TILE_LOOP_N:
        for (int tn = 0; tn < MAT_N; tn += TILE_N) {
            init_or_load_tile_C(C, local_C, tm, tn, true);
        TILE_LOOP_K:
            for (int tk = 0; tk < MAT_K; tk += TILE_K) {
                load_tile_A(A, local_A, tm, tk);
                load_tile_B(B, local_B, tk, tn);
                compute_tile(local_A, local_B, local_C);
            }
            store_tile_C(C, local_C, tm, tn);
        }
    }

#elif (LOOP_ORDER == ORDER_NMK)
TILE_LOOP_N:
    for (int tn = 0; tn < MAT_N; tn += TILE_N) {
    TILE_LOOP_M:
        for (int tm = 0; tm < MAT_M; tm += TILE_M) {
            init_or_load_tile_C(C, local_C, tm, tn, true);
        TILE_LOOP_K:
            for (int tk = 0; tk < MAT_K; tk += TILE_K) {
                load_tile_A(A, local_A, tm, tk);
                load_tile_B(B, local_B, tk, tn);
                compute_tile(local_A, local_B, local_C);
            }
            store_tile_C(C, local_C, tm, tn);
        }
    }

#elif (LOOP_ORDER == ORDER_MKN)
TILE_LOOP_M:
    for (int tm = 0; tm < MAT_M; tm += TILE_M) {
    TILE_LOOP_K:
        for (int tk = 0; tk < MAT_K; tk += TILE_K) {
            load_tile_A(A, local_A, tm, tk);  // Reused across all N-tiles!
        TILE_LOOP_N:
            for (int tn = 0; tn < MAT_N; tn += TILE_N) {
                load_tile_B(B, local_B, tk, tn);
                init_or_load_tile_C(C, local_C, tm, tn, (tk == 0));
                compute_tile(local_A, local_B, local_C);
                store_tile_C(C, local_C, tm, tn);
            }
        }
    }

#elif (LOOP_ORDER == ORDER_NKM)
TILE_LOOP_N:
    for (int tn = 0; tn < MAT_N; tn += TILE_N) {
    TILE_LOOP_K:
        for (int tk = 0; tk < MAT_K; tk += TILE_K) {
            load_tile_B(B, local_B, tk, tn);  // Reused across all M-tiles!
        TILE_LOOP_M:
            for (int tm = 0; tm < MAT_M; tm += TILE_M) {
                load_tile_A(A, local_A, tm, tk);
                init_or_load_tile_C(C, local_C, tm, tn, (tk == 0));
                compute_tile(local_A, local_B, local_C);
                store_tile_C(C, local_C, tm, tn);
            }
        }
    }

#elif (LOOP_ORDER == ORDER_KMN)
TILE_LOOP_K:
    for (int tk = 0; tk < MAT_K; tk += TILE_K) {
    TILE_LOOP_M:
        for (int tm = 0; tm < MAT_M; tm += TILE_M) {
            load_tile_A(A, local_A, tm, tk);
        TILE_LOOP_N:
            for (int tn = 0; tn < MAT_N; tn += TILE_N) {
                load_tile_B(B, local_B, tk, tn);
                init_or_load_tile_C(C, local_C, tm, tn, (tk == 0));
                compute_tile(local_A, local_B, local_C);
                store_tile_C(C, local_C, tm, tn);
            }
        }
    }

#elif (LOOP_ORDER == ORDER_KNM)
TILE_LOOP_K:
    for (int tk = 0; tk < MAT_K; tk += TILE_K) {
    TILE_LOOP_N:
        for (int tn = 0; tn < MAT_N; tn += TILE_N) {
            load_tile_B(B, local_B, tk, tn);
        TILE_LOOP_M:
            for (int tm = 0; tm < MAT_M; tm += TILE_M) {
                load_tile_A(A, local_A, tm, tk);
                init_or_load_tile_C(C, local_C, tm, tn, (tk == 0));
                compute_tile(local_A, local_B, local_C);
                store_tile_C(C, local_C, tm, tn);
            }
        }
    }
#endif
}

// ============================================================================
// Optional AXI-Stream Wrapper for Vivado AXI DMA + PYNQ-Z2 Integration
// Enable via -DUSE_AXIS_INTERFACE=1 and set top function to `gemm_axis`
// ============================================================================
#if USE_AXIS_INTERFACE == 1
void gemm_axis(
    hls::stream<axis_pkt_t> &s_axis_in,
    hls::stream<axis_pkt_t> &m_axis_out
) {
    DO_PRAGMA(HLS INTERFACE axis port=s_axis_in)
    DO_PRAGMA(HLS INTERFACE axis port=m_axis_out)
    DO_PRAGMA(HLS INTERFACE ap_ctrl_none port=return)

    in_t  buf_A[MAT_M][MAT_K];
    in_t  buf_B[MAT_K][MAT_N];
    acc_t buf_C[MAT_M][MAT_N];

    // 1. Stream in Matrix A (MAT_M * MAT_K elements)
STREAM_IN_A_M:
    for (int i = 0; i < MAT_M; ++i) {
    STREAM_IN_A_K:
        for (int k = 0; k < MAT_K; ++k) {
            DO_PRAGMA(HLS PIPELINE II=1)
            axis_pkt_t pkt = s_axis_in.read();
            buf_A[i][k] = (in_t)pkt.data;
        }
    }

    // 2. Stream in Matrix B (MAT_K * MAT_N elements)
STREAM_IN_B_K:
    for (int k = 0; k < MAT_K; ++k) {
    STREAM_IN_B_N:
        for (int j = 0; j < MAT_N; ++j) {
            DO_PRAGMA(HLS PIPELINE II=1)
            axis_pkt_t pkt = s_axis_in.read();
            buf_B[k][j] = (in_t)pkt.data;
        }
    }

    // 3. Execute parameterized GEMM core
    gemm_accel(buf_A, buf_B, buf_C);

    // 4. Stream out Matrix C with TLAST asserted on the final element
STREAM_OUT_C_M:
    for (int i = 0; i < MAT_M; ++i) {
    STREAM_OUT_C_N:
        for (int j = 0; j < MAT_N; ++j) {
            DO_PRAGMA(HLS PIPELINE II=1)
            axis_pkt_t pkt;
            pkt.data = (int32_t)buf_C[i][j];
            pkt.keep = 0xF;
            pkt.strb = 0xF;
            pkt.last = ((i == MAT_M - 1) && (j == MAT_N - 1)) ? 1 : 0;
            m_axis_out.write(pkt);
        }
    }
}
#endif
