#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "gemm_kernel.h"

static int ceil_div_int(int a, int b) {
    return (a + b - 1) / b;
}

static bool load_txt_matrix_in(const std::string &path, in_t *buf, int rows, int cols) {
    FILE *fp = std::fopen(path.c_str(), "r");
    if (!fp) return false;
    for (int i = 0; i < rows * cols; ++i) {
        long long val = 0;
        if (std::fscanf(fp, "%lld", &val) != 1) {
            std::fclose(fp);
            return false;
        }
        buf[i] = static_cast<in_t>(val);
    }
    std::fclose(fp);
    return true;
}

static bool load_txt_matrix_acc(const std::string &path, long long *buf, int rows, int cols) {
    FILE *fp = std::fopen(path.c_str(), "r");
    if (!fp) return false;
    for (int i = 0; i < rows * cols; ++i) {
        long long val = 0;
        if (std::fscanf(fp, "%lld", &val) != 1) {
            std::fclose(fp);
            return false;
        }
        buf[i] = val;
    }
    std::fclose(fp);
    return true;
}

static bool save_txt_matrix_acc(const std::string &path, const acc_t C[MAT_M][MAT_N]) {
    FILE *fp = std::fopen(path.c_str(), "w");
    if (!fp) return false;
    for (int i = 0; i < MAT_M; ++i) {
        for (int j = 0; j < MAT_N; ++j) {
            std::fprintf(fp, "%lld%s", static_cast<long long>(C[i][j]), (j + 1 == MAT_N) ? "\n" : " ");
        }
    }
    std::fclose(fp);
    return true;
}

// Compute analytical cycle & resource estimate matching dse/dse_model.py
static void print_analytical_cycle_stats(double host_ms) {
    const int num_pes = UNROLL_M * UNROLL_N * UNROLL_K;
    const int nt_m = ceil_div_int(MAT_M, TILE_M);
    const int nt_n = ceil_div_int(MAT_N, TILE_N);
    const int nt_k = ceil_div_int(MAT_K, TILE_K);
    const int inter_tiles = nt_m * nt_n * nt_k;

    const int intra_m = ceil_div_int(TILE_M, UNROLL_M);
    const int intra_n = ceil_div_int(TILE_N, UNROLL_N);
    const int intra_k = ceil_div_int(TILE_K, UNROLL_K);
    const int intra_iters = intra_m * intra_n * intra_k;

    auto eff_banks = [](int dim_len) -> int {
        if (PART_MODE == PART_NONE || PART_FACTOR <= 1) return 1;
        if (PART_MODE == PART_COMPLETE) return dim_len;
        return (dim_len < PART_FACTOR) ? dim_len : PART_FACTOR;
    };

    const int banks_a = ((UNROLL_M > 1) ? eff_banks(TILE_M) : 1) *
                        ((UNROLL_K > 1) ? eff_banks(TILE_K) : 1);
    const int banks_b = ((UNROLL_K > 1) ? eff_banks(TILE_K) : 1) *
                        ((UNROLL_N > 1) ? eff_banks(TILE_N) : 1);
    const int banks_c = eff_banks(TILE_N);

    const bool k_inner = (LOOP_ORDER == ORDER_MNK) || (LOOP_ORDER == ORDER_NMK);
    const int ii_a = ceil_div_int(UNROLL_M * UNROLL_K, 2 * banks_a);
    const int ii_b = ceil_div_int(UNROLL_K * UNROLL_N, 2 * banks_b);
    const int ii_c = k_inner ? 1 : ceil_div_int(2 * UNROLL_M * UNROLL_N, 2 * banks_c);
    int eff_ii = 1;
    if (ii_a > eff_ii) eff_ii = ii_a;
    if (ii_b > eff_ii) eff_ii = ii_b;
    if (ii_c > eff_ii) eff_ii = ii_c;

    int log2_uk = 0;
    for (int v = 1; v < UNROLL_K; v <<= 1) ++log2_uk;
    const int pipe_depth = 3 + log2_uk;
    const int wb_overhead = k_inner
        ? (intra_m * intra_n * ceil_div_int(UNROLL_M * UNROLL_N, 2 * banks_c))
        : 0;

    const long long ideal_mac_cycles = (1LL * MAT_M * MAT_N * MAT_K) / num_pes;
    const long long tile_comp_cycles = 1LL * intra_iters * eff_ii + pipe_depth + wb_overhead;
    const long long est_comp_cycles = 1LL * inter_tiles * tile_comp_cycles;

    // #Psum (Ma et al. Fig. 4)
    long long psum_count = 0;
    if (UNROLL_K >= MAT_K && TILE_K >= MAT_K) {
        psum_count = 0;
    } else if (TILE_K >= MAT_K) {
        if (k_inner) psum_count = 1LL * UNROLL_M * UNROLL_N;
        else if (LOOP_ORDER == ORDER_KMN || LOOP_ORDER == ORDER_KNM) psum_count = 1LL * TILE_M * TILE_N;
        else if (LOOP_ORDER == ORDER_NKM) psum_count = 1LL * UNROLL_N * TILE_M;
        else psum_count = 1LL * TILE_N * UNROLL_M;
    } else {
        if (k_inner) psum_count = 1LL * TILE_M * TILE_N;
        else if (LOOP_ORDER == ORDER_KMN || LOOP_ORDER == ORDER_KNM) psum_count = 1LL * MAT_M * MAT_N;
        else if (LOOP_ORDER == ORDER_NKM) psum_count = 1LL * TILE_N * MAT_M;
        else psum_count = 1LL * MAT_N * TILE_M;
    }

    const double tile_buf_kb = (
        1.0 * TILE_M * TILE_K * (INPUT_BITS / 8.0) +
        1.0 * TILE_K * TILE_N * (INPUT_BITS / 8.0) +
        1.0 * TILE_M * TILE_N * (ACC_BITS / 8.0)
    ) / 1024.0;

    const double clk_mhz = 100.0;
    const double comp_lat_ms = est_comp_cycles / (clk_mhz * 1e3);
    const double comp_gops = (2.0 * MAT_M * MAT_N * MAT_K) / (comp_lat_ms * 1e-3 * 1e9);

    std::printf("------------------------------------------------------------------------\n");
    std::printf(" Analytical Cycle & Resource Statistics (Ma et al. Model @ 100 MHz)\n");
    std::printf("------------------------------------------------------------------------\n");
    std::printf("  Parallel MAC PEs (Pm)    : %d (Um=%d, Un=%d, Uk=%d)\n",
                num_pes, UNROLL_M, UNROLL_N, UNROLL_K);
    std::printf("  Inter-Tile Trips         : %d (%dx%dx%d tiles)\n",
                inter_tiles, nt_m, nt_n, nt_k);
    std::printf("  Intra-Tile Pipe Trips    : %d per tile\n", intra_iters);
    std::printf("  Port-Aware Effective II  : %d\n", eff_ii);
    std::printf("  Ideal MAC Cycles (Nm/Pm) : %lld cycles\n", ideal_mac_cycles);
    std::printf("  Est. Compute Cycles      : %lld cycles (%.4f ms @ 100 MHz, %.3f GOPS)\n",
                est_comp_cycles, comp_lat_ms, comp_gops);
    std::printf("  Active Partial Sums      : %lld elements\n", psum_count);
    std::printf("  On-Chip Tile Buffer Size : %.2f KB\n", tile_buf_kb);
    std::printf("  Host C-Sim Wall Time     : %.4f ms\n", host_ms);
    std::printf("  Note: Exact RTL cycle latency & BRAM_18K are extracted from csynth.xml\n");
    std::printf("        when running `scripts/run_dse_batch.py --mode hls`.\n");
}

int main(int argc, char **argv) {
    static in_t  A[MAT_M][MAT_K];
    static in_t  B[MAT_K][MAT_N];
    static acc_t C_hw[MAT_M][MAT_N];
    static long long C_ref[MAT_M][MAT_N];

    bool loaded_external = false;
    std::string vec_dir = "";
    std::string out_c_path = "";

    if (argc >= 2 && std::strlen(argv[1]) > 0) {
        vec_dir = argv[1];
    }
    if (argc >= 3 && std::strlen(argv[2]) > 0) {
        out_c_path = argv[2];
    }

    if (!vec_dir.empty()) {
        bool ok_a = load_txt_matrix_in(vec_dir + "/A.txt", &A[0][0], MAT_M, MAT_K);
        bool ok_b = load_txt_matrix_in(vec_dir + "/B.txt", &B[0][0], MAT_K, MAT_N);
        bool ok_c = load_txt_matrix_acc(vec_dir + "/C_golden.txt", &C_ref[0][0], MAT_M, MAT_N);
        if (ok_a && ok_b && ok_c) {
            loaded_external = true;
        } else {
            std::fprintf(stderr,
                "[TB WARN] Could not load full vector set from '%s'; falling back to internal generator.\n",
                vec_dir.c_str());
        }
    }

    if (!loaded_external) {
        // Deterministic internal pseudo-random matrix generation in [-12, 12]
        unsigned int state = 42u;
        for (int i = 0; i < MAT_M; ++i) {
            for (int k = 0; k < MAT_K; ++k) {
                state = state * 1664525u + 1013904223u;
                int v = static_cast<int>((state >> 16) % 25) - 12;
                A[i][k] = static_cast<in_t>(v);
            }
        }
        for (int k = 0; k < MAT_K; ++k) {
            for (int j = 0; j < MAT_N; ++j) {
                state = state * 1664525u + 1013904223u;
                int v = static_cast<int>((state >> 16) % 25) - 12;
                B[k][j] = static_cast<in_t>(v);
            }
        }
        for (int i = 0; i < MAT_M; ++i) {
            for (int j = 0; j < MAT_N; ++j) {
                long long sum = 0;
                for (int k = 0; k < MAT_K; ++k) {
                    sum += static_cast<long long>(A[i][k]) * static_cast<long long>(B[k][j]);
                }
                C_ref[i][j] = sum;
            }
        }
    }

    // Zero output array prior to kernel call
    for (int i = 0; i < MAT_M; ++i) {
        for (int j = 0; j < MAT_N; ++j) {
            C_hw[i][j] = 0;
        }
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    int tlast_errors = 0;
#if USE_AXIS_INTERFACE == 1
    hls::stream<axis_pkt_t> s_axis_in("s_axis_in");
    hls::stream<axis_pkt_t> m_axis_out("m_axis_out");

    for (int i = 0; i < MAT_M; ++i) {
        for (int k = 0; k < MAT_K; ++k) {
            axis_pkt_t pkt;
            pkt.data = static_cast<uint32_t>(static_cast<int32_t>(A[i][k]));
            pkt.keep = 0xF;
            pkt.strb = 0xF;
            pkt.last = 0;
            s_axis_in.write(pkt);
        }
    }
    for (int k = 0; k < MAT_K; ++k) {
        for (int j = 0; j < MAT_N; ++j) {
            axis_pkt_t pkt;
            pkt.data = static_cast<uint32_t>(static_cast<int32_t>(B[k][j]));
            pkt.keep = 0xF;
            pkt.strb = 0xF;
            pkt.last = ((k == MAT_K - 1) && (j == MAT_N - 1)) ? 1 : 0;
            s_axis_in.write(pkt);
        }
    }

    gemm_axis(s_axis_in, m_axis_out);

    for (int i = 0; i < MAT_M; ++i) {
        for (int j = 0; j < MAT_N; ++j) {
            axis_pkt_t pkt = m_axis_out.read();
            C_hw[i][j] = static_cast<acc_t>(static_cast<int32_t>(static_cast<uint32_t>(pkt.data)));
            int exp_last = ((i == MAT_M - 1) && (j == MAT_N - 1)) ? 1 : 0;
            if (static_cast<int>(pkt.last) != exp_last) {
                ++tlast_errors;
            }
        }
    }
    if (!m_axis_out.empty()) {
        ++tlast_errors;
    }
#else
    gemm_accel(A, B, C_hw);
#endif
    auto t1 = std::chrono::high_resolution_clock::now();
    double host_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (!out_c_path.empty()) {
        if (!save_txt_matrix_acc(out_c_path, C_hw)) {
            std::fprintf(stderr, "[TB WARN] Failed to write output matrix to %s\n", out_c_path.c_str());
        }
    }

    // Numerical verification against golden reference
    int mismatches = 0;
    long long max_abs_err = 0;
    long long checksum_hw = 0;
    long long checksum_ref = 0;
    int first_err_i = -1, first_err_j = -1;

    for (int i = 0; i < MAT_M; ++i) {
        for (int j = 0; j < MAT_N; ++j) {
            long long hw_val = static_cast<long long>(C_hw[i][j]);
            long long ref_val = C_ref[i][j];
            checksum_hw += hw_val;
            checksum_ref += ref_val;
            long long err = std::llabs(hw_val - ref_val);
            if (err > 0) {
                if (mismatches == 0) {
                    first_err_i = i;
                    first_err_j = j;
                }
                ++mismatches;
                if (err > max_abs_err) max_abs_err = err;
            }
        }
    }

    std::printf("========================================================================\n");
    std::printf(" B7 HLS 2D GEMM Testbench Report\n");
    std::printf("========================================================================\n");
    std::printf("  Matrix Dimensions        : M=%d, N=%d, K=%d\n", MAT_M, MAT_N, MAT_K);
    std::printf("  Data Precision           : in_t=int%d_t, acc_t=int%d_t\n", INPUT_BITS, ACC_BITS);
    std::printf("  Loop Order               : %s (code=%d)\n", loop_order_name(LOOP_ORDER), LOOP_ORDER);
    std::printf("  Tiling (Tm, Tn, Tk)      : (%d, %d, %d)\n", TILE_M, TILE_N, TILE_K);
    std::printf("  Unrolling (Um, Un, Uk)   : (%d, %d, %d)\n", UNROLL_M, UNROLL_N, UNROLL_K);
    std::printf("  Array Partitioning       : mode=%s, factor=%d\n", part_mode_name(PART_MODE), PART_FACTOR);
    std::printf("  Vector Source            : %s\n",
                loaded_external ? ("Python Golden Vectors (" + vec_dir + ")").c_str()
                                : "Internal Deterministic Generator (seed=42)");
    std::printf("------------------------------------------------------------------------\n");

    if (mismatches == 0 && tlast_errors == 0) {
        std::printf("  Verification Status      : [PASS] 0 mismatches out of %d elements\n", MAT_M * MAT_N);
#if USE_AXIS_INTERFACE == 1
        std::printf("  AXI-Stream TLAST Check   : [PASS] TLAST=1 only on final beat (%d)\n", MAT_M * MAT_N - 1);
#endif
        std::printf("  Checksum (HW == Golden)  : %lld\n", checksum_hw);
        std::printf("  C_hw[0..3][0..3] sample  : [%lld, %lld, %lld, %lld]\n",
                    static_cast<long long>(C_hw[0][0]),
                    static_cast<long long>(C_hw[0][1]),
                    static_cast<long long>(C_hw[0][2]),
                    static_cast<long long>(C_hw[0][3]));
    } else {
        std::printf("  Verification Status      : [FAIL] %d / %d mismatches (max_abs_err=%lld, tlast_errors=%d)\n",
                    mismatches, MAT_M * MAT_N, max_abs_err, tlast_errors);
        if (mismatches > 0) {
            std::printf("  First Mismatch at (%d,%d) : HW=%lld vs Golden=%lld\n",
                        first_err_i, first_err_j,
                        static_cast<long long>(C_hw[first_err_i][first_err_j]),
                        C_ref[first_err_i][first_err_j]);
        }
    }

    print_analytical_cycle_stats(host_ms);
    std::printf("========================================================================\n");

    return (mismatches == 0 && tlast_errors == 0) ? 0 : 1;
}
