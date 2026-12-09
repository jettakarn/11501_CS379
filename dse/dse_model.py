#!/usr/bin/env python3
"""
Design-Space Exploration (DSE) & Analytical Performance/Resource Model for 2D GEMM
Reference: Y. Ma, Y. Cao, S. Vrudhula, and J.-s. Seo,
           "Optimizing Loop Operation and Dataflow in FPGA Acceleration of
            Deep Convolutional Neural Networks," ACM/SIGDA FPGA 2017.

Mapping Convolution Loops (Ma et al.) -> 2D GEMM (C[M][N] += A[M][K] * B[K][N]):
  - Dimension M (0..M-1)  <-> Loop-3 (Output spatial pixels Nox * Noy)
  - Dimension N (0..N-1)  <-> Loop-4 (Output channels Nof)
  - Dimension K (0..K-1)  <-> Loop-1 & Loop-2 (Reduction over Nif * Nkx * Nky)

Target FPGA Platform Defaults:
  - PYNQ-Z2 (Xilinx Zynq-7020 xc7z020clg400-1)
  - Available resources: 280 BRAM_18K blocks (140 BRAM_36K), 220 DSP48E1 slices,
                         53,200 LUTs, 106,400 FFs
  - Default PL clock: 100 MHz, 32-bit AXI-Stream DMA interface (1 beat/cycle peak)

Outputs:
  - 8 representative design points (CSV + Markdown table)
  - Full grid DSE sweep + Pareto frontier (CSV)
  - 3 analytical prediction charts exported in both PNG and SVG formats:
      1. dse_pareto_latency_bram.{png,svg}
      2. dse_loop_order_psum.{png,svg}
      3. dse_unroll_partition_scaling.{png,svg}
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


# PYNQ-Z2 (XC7Z020-1CLG400C) Hardware Resource Limits
PYNQ_Z2_BRAM18K = 280
PYNQ_Z2_DSP48E1 = 220
PYNQ_Z2_LUTS = 53200
PYNQ_Z2_FFS = 106400

VALID_LOOP_ORDERS = ("MNK", "MKN", "NMK", "NKM", "KMN", "KNM")
LOOP_ORDER_ENUM = {name: idx for idx, name in enumerate(VALID_LOOP_ORDERS)}
PART_MODE_ENUM = {"none": 0, "cyclic": 1, "block": 2, "complete": 3}


@dataclass(frozen=True)
class DesignConfig:
    name: str
    M: int
    N: int
    K: int
    in_bits: int
    acc_bits: int
    loop_order: str        # Outer-to-inner permutation of M, N, K (e.g. "MNK" -> K innermost)
    Tm: int
    Tn: int
    Tk: int
    Um: int
    Un: int
    Uk: int
    part_mode: str         # "none", "cyclic", "block", "complete"
    part_factor: int       # Array partition factor along unrolled dimensions
    note: str = ""


@dataclass
class DesignPrediction:
    name: str
    loop_order: str
    tiling: str
    unroll: str
    partition: str
    num_pes: int
    eff_ii: int
    inter_tiles: int
    intra_iters_per_tile: int
    compute_cycles: int
    mem_io_cycles: int
    total_cycles_seq: int
    total_cycles_dataflow: int
    pred_latency_seq_ms: float
    pred_latency_df_ms: float
    pred_gops_seq: float
    psum_count: int
    psum_level: str
    dram_reads_a_factor: float
    dram_reads_b_factor: float
    dram_rw_c_factor: float
    total_dram_bytes: int
    onchip_buffer_kb: float
    bram18k_est: int
    bram18k_util_pct: float
    dsp48_est: int
    dsp48_util_pct: float
    bottleneck: str
    fits_pynq_z2: bool
    note: str


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def estimate_single_array_bram18k(
    rows: int,
    cols: int,
    bitwidth: int,
    part_mode: str,
    part_dim_size: int,
    part_factor: int,
) -> int:
    """
    Estimate Xilinx 7-Series BRAM_18K blocks for a 2D on-chip buffer after array partitioning.
    - Each BRAM_18K holds up to 18 Kb (1024 x 16-bit words, or 512 x 32-bit words in SDP mode).
    - When an array is partitioned into `B` banks, each bank holds `ceil(total_elements / B)`
      words and consumes `ceil(words_per_bank / capacity_per_bram18k)` BRAM_18K blocks.
    - Very small completely-partitioned arrays (<= 64 elements total) map to FFs/LUTRAM (0 BRAM).
    """
    total_elems = rows * cols
    if part_mode == "complete" and part_factor >= part_dim_size:
        banks = part_dim_size
    elif part_mode in ("cyclic", "block") and part_factor > 1:
        banks = min(part_dim_size, part_factor)
    else:
        banks = 1

    elems_per_bank = ceil_div(total_elems, banks)
    # HLS typically maps tiny sub-banks (<= 16 words) when completely partitioned to LUTRAM/FF
    if part_mode == "complete" and elems_per_bank <= 16:
        return 0

    if bitwidth <= 18:
        cap_per_bram18k = 1024
    elif bitwidth <= 36:
        cap_per_bram18k = 512
    else:
        cap_per_bram18k = 256

    brams_per_bank = max(1, ceil_div(elems_per_bank, cap_per_bram18k))
    return banks * brams_per_bank


def compute_psum_metrics(cfg: DesignConfig) -> Tuple[int, str]:
    """
    Implement Ma et al. (FPGA 2017) Section 3.2 Figure 4 decision tree for #psum,
    mapped directly to 2D GEMM (M <-> Loop-3, N <-> Loop-4, K <-> Loop-1&2).
    Note: loop_order is written outer-to-inner (e.g. 'MNK' -> K is innermost, computed first).
    """
    order = cfg.loop_order
    # Eq. (4.1): Reduction loop K is completely unrolled across full K
    if cfg.Uk >= cfg.K and cfg.Tk >= cfg.K:
        return 0, "None (AdderTree)"

    k_pos = order.index("K")  # 2 = innermost, 1 = middle, 0 = outermost
    m_pos = order.index("M")
    n_pos = order.index("N")

    if cfg.Tk >= cfg.K:
        # Full reduction dimension covered within one tile (Eq. 4.2 - 4.5)
        if k_pos == 2:
            # Eq. (4.2): K is innermost intra-tile loop -> held in PE local registers
            return cfg.Um * cfg.Un, "Registers (Eq.4.2)"
        if k_pos == 0:
            # Eq. (4.3): K is outermost intra-tile loop -> full tile held in on-chip BRAM
            return cfg.Tm * cfg.Tn, "On-chip BRAM (Eq.4.3)"
        # K is middle intra-tile loop (k_pos == 1)
        if m_pos > n_pos:
            # Order is NKM: M (Loop-3) is innermost (computed before N / Loop-4) -> Eq. (4.4)
            return cfg.Un * cfg.Tm, "On-chip BRAM (Eq.4.4)"
        # Order is MKN: N (Loop-4) is innermost (computed before M / Loop-3) -> Eq. (4.5)
        return cfg.Tn * cfg.Um, "On-chip BRAM (Eq.4.5)"

    # cfg.Tk < cfg.K: Reduction split across multiple inter-tile steps (Eq. 4.6 - 4.9)
    if k_pos == 2:
        # Eq. (4.6): K is innermost inter-tile loop -> tile C stays on-chip across K/Tk tiles
        return cfg.Tm * cfg.Tn, "On-chip BRAM (Eq.4.6)"
    if k_pos == 0:
        # Eq. (4.7): K is outermost inter-tile loop -> entire MxN partial sum lives in DRAM
        return cfg.M * cfg.N, "Off-chip DRAM (Eq.4.7)"
    if m_pos > n_pos:
        # Order NKM -> Eq. (4.8)
        return cfg.Tn * cfg.M, "Off-chip DRAM (Eq.4.8)"
    # Order MKN -> Eq. (4.9)
    return cfg.N * cfg.Tm, "Off-chip DRAM (Eq.4.9)"


def compute_dram_access_factors(cfg: DesignConfig) -> Tuple[float, float, float]:
    """
    Implement Ma et al. (FPGA 2017) Section 3.5 Figure 5 external memory access multiples:
      - dram_a_factor: average times each element of A[M][K] is fetched from DRAM
      - dram_b_factor: average times each element of B[K][N] is fetched from DRAM
      - dram_c_factor: total read+write DRAM transfers per element of C[M][N]
                       (1.0 = write-only once when K is innermost or Tk==K;
                        >1.0 when partial sums spill to DRAM across K-tiles)
    """
    nt_m = ceil_div(cfg.M, cfg.Tm)
    nt_n = ceil_div(cfg.N, cfg.Tn)
    nt_k = ceil_div(cfg.K, cfg.Tk)

    full_a = (cfg.Tm >= cfg.M) and (cfg.Tk >= cfg.K)
    full_b = (cfg.Tk >= cfg.K) and (cfg.Tn >= cfg.N)

    order = cfg.loop_order
    inner_loop = order[2]

    # Input A[M][K] is invariant to N; if N is innermost inter-tile loop (or Tn==N or full_a),
    # A tile can stay buffered while N sweeps -> fetched once; else refetched across N tiles.
    if full_a or nt_n == 1:
        dram_a = 1.0
    elif inner_loop == "N":
        dram_a = 1.0
    elif order == "MNK" and cfg.Tk >= cfg.K:
        # K has only 1 tile (nt_k==1), so N is effectively the innermost varying tile loop!
        dram_a = 1.0
    else:
        # When K varies inside N (e.g. MNK with nt_k > 1), each (tm, tn) reloads A across K tiles -> nt_n times
        dram_a = float(nt_n)

    # Input B[K][N] is invariant to M; if M is innermost varying tile loop (or Tm==M or full_b), fetched once.
    if full_b or nt_m == 1:
        dram_b = 1.0
    elif inner_loop == "M":
        dram_b = 1.0
    elif order == "NMK" and cfg.Tk >= cfg.K:
        dram_b = 1.0
    else:
        dram_b = float(nt_m)

    # Output / partial-sum C[M][N] DRAM traffic:
    # If nt_k == 1 or K is innermost inter-tile loop (MNK/NMK), local_C accumulates across all K tiles on-chip
    # and writes final C to DRAM once (factor = 1.0).
    # Otherwise, partial-sum C tile must be read from DRAM (for tk > 0) and written back every K tile!
    if nt_k == 1 or inner_loop == "K":
        dram_c = 1.0
    else:
        # First K-tile: 1 write; remaining (nt_k - 1) K-tiles: 1 read + 1 write each -> 2*nt_k - 1 accesses
        dram_c = float(2 * nt_k - 1)

    return dram_a, dram_b, dram_c


def evaluate_design(
    cfg: DesignConfig,
    clock_mhz: float = 100.0,
    axi_bus_bits: int = 32,
) -> DesignPrediction:
    """Evaluate a 2D GEMM hardware design point analytically."""
    if cfg.loop_order not in VALID_LOOP_ORDERS:
        raise ValueError(f"Unsupported loop_order: {cfg.loop_order}")

    num_pes = cfg.Um * cfg.Un * cfg.Uk

    # Bank counts along partitioned dimensions
    def eff_banks(dim_len: int) -> int:
        if cfg.part_mode == "none" or cfg.part_factor <= 1:
            return 1
        if cfg.part_mode == "complete":
            return dim_len
        return min(dim_len, cfg.part_factor)

    # In our HLS kernel:
    # - local_A[Tm][Tk] is partitioned along dim=1 (M) when Um>1 and dim=2 (K) when Uk>1
    # - local_B[Tk][Tn] is partitioned along dim=2 (N) when Un>1 and dim=1 (K) when Uk>1
    # - local_C[Tm][Tn] is partitioned along dim=2 (N) (and psum_reg[Um][Un] is complete in registers for K-inner)
    banks_a_m = eff_banks(cfg.Tm) if cfg.Um > 1 else 1
    banks_a_k = eff_banks(cfg.Tk) if cfg.Uk > 1 else 1
    banks_a = banks_a_m * banks_a_k

    banks_b_k = eff_banks(cfg.Tk) if cfg.Uk > 1 else 1
    banks_b_n = eff_banks(cfg.Tn) if cfg.Un > 1 else 1
    banks_b = banks_b_k * banks_b_n

    banks_c = eff_banks(cfg.Tn)

    # Dual-port BRAM provides 2 ports per bank per cycle
    avail_ports_a = 2 * banks_a
    avail_ports_b = 2 * banks_b
    avail_ports_c = 2 * banks_c

    req_ports_a = cfg.Um * cfg.Uk
    req_ports_b = cfg.Uk * cfg.Un

    k_is_inner = cfg.loop_order[2] == "K"
    if k_is_inner:
        # Partial sums reside in complete-partitioned psum_reg[Um][Un] FFs during the K pipeline
        ii_c = 1
    else:
        # Read + Write on local_C BRAM every inner pipeline step
        req_ports_c = 2 * cfg.Um * cfg.Un
        ii_c = ceil_div(req_ports_c, avail_ports_c)

    ii_a = ceil_div(req_ports_a, avail_ports_a)
    ii_b = ceil_div(req_ports_b, avail_ports_b)
    eff_ii = max(1, ii_a, ii_b, ii_c)

    # Inter-tile & Intra-tile cycle equations (Ma et al. Eq. 6 & Eq. 7 + pipeline epilogue)
    nt_m = ceil_div(cfg.M, cfg.Tm)
    nt_n = ceil_div(cfg.N, cfg.Tn)
    nt_k = ceil_div(cfg.K, cfg.Tk)
    inter_tiles = nt_m * nt_n * nt_k

    intra_m = ceil_div(cfg.Tm, cfg.Um)
    intra_n = ceil_div(cfg.Tn, cfg.Un)
    intra_k = ceil_div(cfg.Tk, cfg.Uk)
    intra_iters = intra_m * intra_n * intra_k

    pipe_depth = 3 + int(math.ceil(math.log2(max(1, cfg.Uk))))
    # If K-innermost, psum_reg writeback adds Um*Un/avail_ports_c cycles per (m0,n0) sub-block
    writeback_overhead = 0
    if k_is_inner:
        writeback_per_subtile = ceil_div(cfg.Um * cfg.Un, avail_ports_c)
        writeback_overhead = intra_m * intra_n * writeback_per_subtile

    tile_compute_cycles = intra_iters * eff_ii + pipe_depth + writeback_overhead
    compute_cycles = inter_tiles * tile_compute_cycles

    # External memory / AXI-Stream DMA transfer cycles
    dram_a_fac, dram_b_fac, dram_c_fac = compute_dram_access_factors(cfg)
    bytes_a_total = int(round(cfg.M * cfg.K * (cfg.in_bits // 8) * dram_a_fac))
    bytes_b_total = int(round(cfg.K * cfg.N * (cfg.in_bits // 8) * dram_b_fac))
    bytes_c_total = int(round(cfg.M * cfg.N * (cfg.acc_bits // 8) * dram_c_fac))
    total_dram_bytes = bytes_a_total + bytes_b_total + bytes_c_total

    bytes_per_axi_cycle = axi_bus_bits / 8.0
    dma_overhead_cycles = inter_tiles * 12  # Burst / loop setup overhead
    mem_io_cycles = int(math.ceil(total_dram_bytes / bytes_per_axi_cycle)) + dma_overhead_cycles

    # Total cycles:
    # 1) Sequential single-buffer execution (Load -> Compute -> Store)
    total_cycles_seq = compute_cycles + mem_io_cycles
    # 2) Double-buffered / Ping-pong DATAFLOW execution (overlaps compute and DMA I/O per tile)
    avg_tile_mem_cycles = ceil_div(mem_io_cycles, inter_tiles)
    total_cycles_df = inter_tiles * max(tile_compute_cycles, avg_tile_mem_cycles) + avg_tile_mem_cycles

    pred_lat_seq_ms = total_cycles_seq / (clock_mhz * 1e3)
    pred_lat_df_ms = total_cycles_df / (clock_mhz * 1e3)
    total_ops = 2.0 * cfg.M * cfg.N * cfg.K
    pred_gops_seq = (total_ops / (pred_lat_seq_ms * 1e-3)) / 1e9

    psum_count, psum_level = compute_psum_metrics(cfg)

    # On-chip buffer capacity & BRAM_18K estimation
    buf_bits = (
        cfg.Tm * cfg.Tk * cfg.in_bits
        + cfg.Tk * cfg.Tn * cfg.in_bits
        + cfg.Tm * cfg.Tn * cfg.acc_bits
    )
    onchip_buffer_kb = buf_bits / (8.0 * 1024.0)

    bram_a = estimate_single_array_bram18k(
        cfg.Tm, cfg.Tk, cfg.in_bits, cfg.part_mode,
        cfg.Tm if cfg.Um >= cfg.Uk else cfg.Tk,
        max(cfg.part_factor, 1) if (cfg.Um > 1 or cfg.Uk > 1) else 1,
    )
    bram_b = estimate_single_array_bram18k(
        cfg.Tk, cfg.Tn, cfg.in_bits, cfg.part_mode,
        cfg.Tn if cfg.Un >= cfg.Uk else cfg.Tk,
        max(cfg.part_factor, 1) if (cfg.Un > 1 or cfg.Uk > 1) else 1,
    )
    bram_c = estimate_single_array_bram18k(
        cfg.Tm, cfg.Tn, cfg.acc_bits, cfg.part_mode,
        cfg.Tn,
        max(cfg.part_factor, 1) if cfg.Un > 1 else 1,
    )
    bram18k_est = bram_a + bram_b + bram_c
    bram_util = (bram18k_est / PYNQ_Z2_BRAM18K) * 100.0

    # DSP48E1 estimation: 1 DSP48E1 per int16xint16 MAC; 3 DSP48E1 per int32xint32 MAC
    dsp_per_mac = 1 if cfg.in_bits <= 16 else 3
    dsp48_est = num_pes * dsp_per_mac
    dsp_util = (dsp48_est / PYNQ_Z2_DSP48E1) * 100.0

    if eff_ii > 1:
        bottleneck = f"BRAM Port Contention (II={eff_ii})"
    elif mem_io_cycles > compute_cycles:
        bottleneck = "Memory / AXI-DMA Bound"
    else:
        bottleneck = "Compute (MAC) Bound"

    fits = (bram18k_est <= PYNQ_Z2_BRAM18K) and (dsp48_est <= PYNQ_Z2_DSP48E1)

    part_label = "none" if cfg.part_mode == "none" or cfg.part_factor <= 1 else f"{cfg.part_mode}({cfg.part_factor})"

    return DesignPrediction(
        name=cfg.name,
        loop_order=cfg.loop_order,
        tiling=f"{cfg.Tm}x{cfg.Tn}x{cfg.Tk}",
        unroll=f"{cfg.Um}x{cfg.Un}x{cfg.Uk}",
        partition=part_label,
        num_pes=num_pes,
        eff_ii=eff_ii,
        inter_tiles=inter_tiles,
        intra_iters_per_tile=intra_iters,
        compute_cycles=compute_cycles,
        mem_io_cycles=mem_io_cycles,
        total_cycles_seq=total_cycles_seq,
        total_cycles_dataflow=total_cycles_df,
        pred_latency_seq_ms=round(pred_lat_seq_ms, 4),
        pred_latency_df_ms=round(pred_lat_df_ms, 4),
        pred_gops_seq=round(pred_gops_seq, 4),
        psum_count=psum_count,
        psum_level=psum_level,
        dram_reads_a_factor=dram_a_fac,
        dram_reads_b_factor=dram_b_fac,
        dram_rw_c_factor=dram_c_fac,
        total_dram_bytes=total_dram_bytes,
        onchip_buffer_kb=round(onchip_buffer_kb, 2),
        bram18k_est=bram18k_est,
        bram18k_util_pct=round(bram_util, 2),
        dsp48_est=dsp48_est,
        dsp48_util_pct=round(dsp_util, 2),
        bottleneck=bottleneck,
        fits_pynq_z2=fits,
        note=cfg.note,
    )


def build_representative_points(size: int, in_bits: int, acc_bits: int) -> List[DesignConfig]:
    """
    Construct 8 representative design points spanning loop order, tiling, unrolling,
    and array partitioning for systematic validation on HLS & PYNQ-Z2.
    """
    t_small = min(16, size)
    t_med = min(32, size)
    t_full = size

    return [
        DesignConfig(
            name="DP1_Base_MNK_Full",
            M=size, N=size, K=size, in_bits=in_bits, acc_bits=acc_bits,
            loop_order="MNK", Tm=t_full, Tn=t_full, Tk=t_full,
            Um=1, Un=1, Uk=1, part_mode="none", part_factor=1,
            note="Full-matrix buffered baseline, K-innermost (min #psum=1 reg, 1 PE)",
        ),
        DesignConfig(
            name="DP2_OuterK_KMN_T16",
            M=size, N=size, K=size, in_bits=in_bits, acc_bits=acc_bits,
            loop_order="KMN", Tm=t_small, Tn=t_small, Tk=t_small,
            Um=1, Un=1, Uk=1, part_mode="none", part_factor=1,
            note="Outer-product K-outermost: worst #psum=M*N & repeated DRAM C R/W",
        ),
        DesignConfig(
            name="DP3_MidK_MKN_T16",
            M=size, N=size, K=size, in_bits=in_bits, acc_bits=acc_bits,
            loop_order="MKN", Tm=t_small, Tn=t_small, Tk=t_small,
            Um=1, Un=1, Uk=1, part_mode="none", part_factor=1,
            note="Row-stationary K-middle: intermediate #psum=N*Tm",
        ),
        DesignConfig(
            name="DP4_Tiled_MNK_T16",
            M=size, N=size, K=size, in_bits=in_bits, acc_bits=acc_bits,
            loop_order="MNK", Tm=t_small, Tn=t_small, Tk=t_small,
            Um=1, Un=1, Uk=1, part_mode="none", part_factor=1,
            note="Output-stationary K-innermost tiled: eliminates DRAM psum spill, 3 BRAMs",
        ),
        DesignConfig(
            name="DP5_UnrollN4_NoPart",
            M=size, N=size, K=size, in_bits=in_bits, acc_bits=acc_bits,
            loop_order="MNK", Tm=t_small, Tn=t_small, Tk=t_small,
            Um=1, Un=4, Uk=1, part_mode="none", part_factor=1,
            note="1D unroll Un=4 WITHOUT array partition -> dual-port BRAM bottleneck (II=2)",
        ),
        DesignConfig(
            name="DP6_UnrollN4_Part4",
            M=size, N=size, K=size, in_bits=in_bits, acc_bits=acc_bits,
            loop_order="MNK", Tm=t_small, Tn=t_small, Tk=t_small,
            Um=1, Un=4, Uk=1, part_mode="cyclic", part_factor=4,
            note="1D unroll Un=4 WITH cyclic(4) partition -> resolves port limit (II=1, 4x speedup)",
        ),
        DesignConfig(
            name="DP7_2DPE_4x4_TypeD",
            M=size, N=size, K=size, in_bits=in_bits, acc_bits=acc_bits,
            loop_order="MNK", Tm=t_med, Tn=t_med, Tk=t_med,
            Um=4, Un=4, Uk=1, part_mode="cyclic", part_factor=4,
            note="Ma et al. Type-D 2D unroll (Um=4,Un=4, 16 PEs): 4x A & B spatial reuse sweet spot",
        ),
        DesignConfig(
            name="DP8_2DPE_8x8_FullK",
            M=size, N=size, K=size, in_bits=in_bits, acc_bits=acc_bits,
            loop_order="MNK", Tm=t_med, Tn=t_med, Tk=t_full,
            Um=8, Un=8, Uk=1, part_mode="cyclic", part_factor=8,
            note="High-perf 64-PE Type-D + Tk=K (#psum in 64 regs, transitions to DMA-bound)",
        ),
    ]


def build_grid_sweep(size: int, in_bits: int, acc_bits: int, clock_mhz: float) -> List[DesignPrediction]:
    """Explore broader DSE grid across loop orders, tile sizes, unrollings, and partitions."""
    tile_choices = sorted({t for t in (16, 32, 64, size) if t <= size})
    unroll_pairs = [(1, 1), (1, 2), (1, 4), (2, 2), (2, 4), (4, 4), (4, 8), (8, 8)]
    results: List[DesignPrediction] = []
    idx = 0
    for order in ("MNK", "MKN", "KMN"):
        for t in tile_choices:
            for tk in tile_choices:
                for um, un in unroll_pairs:
                    if um > t or un > t:
                        continue
                    for part_mode in ("none", "cyclic"):
                        pf = 1 if part_mode == "none" else max(um, un)
                        if part_mode == "cyclic" and pf == 1:
                            continue
                        idx += 1
                        cfg = DesignConfig(
                            name=f"SWEEP_{idx:03d}",
                            M=size, N=size, K=size,
                            in_bits=in_bits, acc_bits=acc_bits,
                            loop_order=order, Tm=t, Tn=t, Tk=tk,
                            Um=um, Un=un, Uk=1,
                            part_mode=part_mode, part_factor=pf,
                            note="Grid sweep point",
                        )
                        pred = evaluate_design(cfg, clock_mhz=clock_mhz)
                        if pred.fits_pynq_z2:
                            results.append(pred)
    return results


def compute_pareto_frontier(points: Sequence[DesignPrediction]) -> List[DesignPrediction]:
    """Extract Pareto-optimal points minimizing (bram18k_est, pred_latency_seq_ms)."""
    sorted_pts = sorted(points, key=lambda p: (p.bram18k_est, p.pred_latency_seq_ms))
    pareto: List[DesignPrediction] = []
    best_lat = float("inf")
    for p in sorted_pts:
        if p.pred_latency_seq_ms < best_lat - 1e-9:
            pareto.append(p)
            best_lat = p.pred_latency_seq_ms
    return pareto


# ---------------------------------------------------------------------------
# Output Writers (CSV + Markdown + Publication-grade SVG & Pillow PNG charts)
# ---------------------------------------------------------------------------

def write_csv(path: Path, preds: Sequence[DesignPrediction]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not preds:
        return
    fieldnames = list(asdict(preds[0]).keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for p in preds:
            writer.writerow(asdict(p))


def write_markdown_report(
    path: Path,
    preds: Sequence[DesignPrediction],
    size: int,
    in_bits: int,
    acc_bits: int,
    clock_mhz: float,
) -> None:
    lines = [
        f"# B7 GEMM Design-Space Exploration Predictions ({size}x{size}x{size}, in={in_bits}b/acc={acc_bits}b @ {clock_mhz:.0f} MHz)",
        "",
        "Analytical predictions based on **Ma et al. (FPGA 2017)** mapped to 2D GEMM on **PYNQ-Z2 (`xc7z020clg400-1`: 280 BRAM_18K, 220 DSP48E1)**.",
        "",
        "| Design Point | Order | Tile (Tm,Tn,Tk) | Unroll (Um,Un,Uk) | Partition | PEs | Eff. II | Compute Cycles | Mem I/O Cycles | Pred. Latency (ms) | Pred. GOPS | `#Psum` & Hierarchy | DRAM Bytes | BRAM_18K (%) | DSP48 (%) | Bottleneck |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | :--- |",
    ]
    for p in preds:
        lines.append(
            f"| `{p.name}` | `{p.loop_order}` | `{p.tiling}` | `{p.unroll}` | `{p.partition}` | "
            f"{p.num_pes} | {p.eff_ii} | {p.compute_cycles:,} | {p.mem_io_cycles:,} | "
            f"{p.pred_latency_seq_ms:.4f} | {p.pred_gops_seq:.3f} | "
            f"{p.psum_count:,} ({p.psum_level}) | {p.total_dram_bytes:,} | "
            f"{p.bram18k_est} ({p.bram18k_util_pct:.1f}%) | {p.dsp48_est} ({p.dsp48_util_pct:.1f}%) | "
            f"{p.bottleneck} |"
        )
    lines.extend([
        "",
        "## Design-Point Architectural Insights",
        "",
    ])
    for p in preds:
        lines.append(f"- **`{p.name}`**: {p.note}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class DualCanvas:
    """
    Lightweight vector + anti-aliased raster chart renderer producing both crisp SVG
    and high-DPI PNG (via Pillow PIL, zero matplotlib requirement).
    """

    def __init__(self, width: int = 1000, height: int = 620, bg: str = "#FFFFFF") -> None:
        self.w = width
        self.h = height
        self.bg = bg
        self.svg_elems: List[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            f'<rect width="100%" height="100%" fill="{bg}"/>',
        ]
        self._scale = 2  # 2x supersampling for crisp anti-aliased PNG
        self._pil_img = None
        self._pil_draw = None
        self._font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        self._font_bold_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        try:
            from PIL import Image, ImageDraw
            self._pil_img = Image.new("RGB", (width * self._scale, height * self._scale), bg)
            self._pil_draw = ImageDraw.Draw(self._pil_img)
        except ImportError:
            pass

    def _get_font(self, size: int, bold: bool = False):
        from PIL import ImageFont
        candidates = (
            [self._font_bold_path, "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/segoeuib.ttf"]
            if bold
            else [self._font_path, "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/segoeui.ttf"]
        )
        for fpath in candidates:
            if Path(fpath).exists():
                return ImageFont.truetype(fpath, size * self._scale)
        return ImageFont.load_default()

    @staticmethod
    def _esc(text: str) -> str:
        return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    def line(self, x1: float, y1: float, x2: float, y2: float, color: str = "#333333", width: float = 1.5, dashed: bool = False) -> None:
        dash_attr = ' stroke-dasharray="6,4"' if dashed else ""
        self.svg_elems.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"{dash_attr}/>'
        )
        if self._pil_draw is not None:
            s = self._scale
            if not dashed:
                self._pil_draw.line([(x1 * s, y1 * s), (x2 * s, y2 * s)], fill=color, width=max(1, int(round(width * s))))
            else:
                dist = math.hypot(x2 - x1, y2 - y1)
                if dist > 0:
                    step = 10.0
                    n_seg = max(1, int(dist / step))
                    for i in range(n_seg):
                        t0 = i / n_seg
                        t1 = min(1.0, (i + 0.55) / n_seg)
                        sx0, sy0 = (x1 + (x2 - x1) * t0) * s, (y1 + (y2 - y1) * t0) * s
                        sx1, sy1 = (x1 + (x2 - x1) * t1) * s, (y1 + (y2 - y1) * t1) * s
                        self._pil_draw.line([(sx0, sy0), (sx1, sy1)], fill=color, width=max(1, int(round(width * s))))

    def polyline(self, pts: Sequence[Tuple[float, float]], color: str = "#D95F02", width: float = 2.5, dashed: bool = False) -> None:
        for i in range(len(pts) - 1):
            self.line(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], color=color, width=width, dashed=dashed)

    def rect(self, x: float, y: float, w: float, h: float, fill: str = "#4C72B0", stroke: str = "none", stroke_width: float = 1.0) -> None:
        self.svg_elems.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(0.0, w):.1f}" height="{max(0.0, h):.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width}"/>'
        )
        if self._pil_draw is not None:
            s = self._scale
            outline = None if stroke == "none" else stroke
            self._pil_draw.rectangle(
                [x * s, y * s, (x + max(0.0, w)) * s, (y + max(0.0, h)) * s],
                fill=fill,
                outline=outline,
                width=max(1, int(round(stroke_width * s))),
            )

    def circle(self, cx: float, cy: float, r: float, fill: str = "#1F77B4", stroke: str = "#FFFFFF", stroke_width: float = 1.5) -> None:
        self.svg_elems.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width}"/>'
        )
        if self._pil_draw is not None:
            s = self._scale
            outline = None if stroke == "none" else stroke
            self._pil_draw.ellipse(
                [(cx - r) * s, (cy - r) * s, (cx + r) * s, (cy + r) * s],
                fill=fill,
                outline=outline,
                width=max(1, int(round(stroke_width * s))),
            )

    def text(
        self,
        x: float,
        y: float,
        txt: str,
        size: int = 13,
        color: str = "#1A1A1A",
        anchor: str = "start",
        bold: bool = False,
    ) -> None:
        weight = "bold" if bold else "normal"
        svg_anchor = {"start": "start", "center": "middle", "end": "end"}[anchor]
        self.svg_elems.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="DejaVu Sans, Arial, sans-serif" '
            f'font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{svg_anchor}">'
            f'{self._esc(txt)}</text>'
        )
        if self._pil_draw is not None:
            s = self._scale
            font = self._get_font(size, bold=bold)
            bbox = self._pil_draw.textbbox((0, 0), txt, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            px = x * s
            if anchor == "center":
                px -= tw / 2.0
            elif anchor == "end":
                px -= tw
            py = y * s - th * 0.82
            self._pil_draw.text((px, py), txt, fill=color, font=font)

    def save(self, base_path: Path) -> List[Path]:
        saved: List[Path] = []
        svg_path = base_path.with_suffix(".svg")
        svg_content = "\n".join(self.svg_elems + ["</svg>"])
        svg_path.write_text(svg_content, encoding="utf-8")
        saved.append(svg_path)

        if self._pil_img is not None:
            from PIL import Image
            png_path = base_path.with_suffix(".png")
            out_img = self._pil_img.resize((self.w, self.h), resample=Image.Resampling.LANCZOS)
            out_img.save(png_path, format="PNG")
            saved.append(png_path)
        return saved


def plot_pareto_latency_vs_bram(
    out_base: Path,
    rep_preds: Sequence[DesignPrediction],
    sweep_preds: Sequence[DesignPrediction],
    pareto_preds: Sequence[DesignPrediction],
    size: int,
    clock_mhz: float,
) -> List[Path]:
    """Chart 1: Predicted Latency (log10 scale, ms) vs On-chip BRAM_18K Blocks + Pareto Frontier."""
    c = DualCanvas(1040, 640)
    ml, mr, mt, mb = 95, 45, 75, 85
    pw, ph = c.w - ml - mr, c.h - mt - mb

    c.text(c.w / 2, 34, f"B7 GEMM Design-Space Exploration: Latency vs. BRAM_18K ({size}x{size} @ {clock_mhz:.0f} MHz)", size=17, bold=True, anchor="center")
    c.text(c.w / 2, 56, "Ma et al. (FPGA 2017) Analytical Model on PYNQ-Z2 (Limit: 280 BRAM_18K, 220 DSP48E1)", size=12, color="#555555", anchor="center")

    all_pts = list(sweep_preds) + list(rep_preds)
    max_bram = max(max(p.bram18k_est for p in all_pts) * 1.15, 36)
    lats = [p.pred_latency_seq_ms for p in all_pts]
    log_min = math.floor(math.log10(min(lats) * 0.8))
    log_max = math.ceil(math.log10(max(lats) * 1.25))

    def x_pos(bram: float) -> float:
        return ml + (bram / max_bram) * pw

    def y_pos(lat_ms: float) -> float:
        lv = math.log10(max(lat_ms, 1e-6))
        return mt + ph - ((lv - log_min) / (log_max - log_min)) * ph

    # Plot box & grid
    c.rect(ml, mt, pw, ph, fill="#FAFAFC", stroke="#CCCCCC", stroke_width=1.2)

    n_xticks = 6
    for i in range(n_xticks + 1):
        bv = round((max_bram / n_xticks) * i)
        xp = x_pos(bv)
        c.line(xp, mt, xp, mt + ph, color="#E6E6EC", width=1.0)
        c.text(xp, mt + ph + 22, f"{bv}", size=11, color="#333333", anchor="center")

    for exp in range(int(log_min), int(log_max) + 1):
        for mult in (1, 2, 5):
            val = mult * (10 ** exp)
            lv = math.log10(val)
            if log_min <= lv <= log_max:
                yp = y_pos(val)
                is_major = mult == 1
                c.line(ml, yp, ml + pw, yp, color="#DCDCE4" if is_major else "#EFEFF5", width=1.2 if is_major else 0.8)
                label = f"{val:g}"
                c.text(ml - 10, yp + 4, label, size=11, color="#333333", anchor="end")

    c.text(ml + pw / 2, c.h - 24, "Estimated On-Chip BRAM_18K Usage (blocks, out of 280 on PYNQ-Z2)", size=13, bold=True, anchor="center")
    c.text(18, mt - 12, "Predicted Latency (ms, log scale)", size=12, bold=True, anchor="start")

    # Background sweep points
    order_colors = {"MNK": "#8FBBD9", "MKN": "#F4B183", "KMN": "#E09090"}
    for p in sweep_preds:
        c.circle(x_pos(p.bram18k_est), y_pos(p.pred_latency_seq_ms), r=4.2, fill=order_colors.get(p.loop_order, "#BBBBBB"), stroke="#FFFFFF", stroke_width=0.8)

    # Pareto frontier line
    if len(pareto_preds) >= 2:
        p_coords = [(x_pos(p.bram18k_est), y_pos(p.pred_latency_seq_ms)) for p in pareto_preds]
        c.polyline(p_coords, color="#2CA02C", width=2.4, dashed=True)

    # Highlight 8 representative design points
    rep_palette = [
        "#1F77B4", "#D62728", "#FF7F0E", "#2CA02C",
        "#9467BD", "#17BECF", "#E377C2", "#111111",
    ]
    # Smart label offsets to avoid overlap
    offsets = [
        (10, -10), (14, -18), (14, 19), (14, 1),
        (10, -10), (10, -8), (10, -10), (-12, -12),
    ]
    for idx, p in enumerate(rep_preds):
        xp, yp = x_pos(p.bram18k_est), y_pos(p.pred_latency_seq_ms)
        col = rep_palette[idx % len(rep_palette)]
        dx, dy = offsets[idx % len(offsets)]
        if abs(dy) > 14:
            c.line(xp, yp, xp + (dx - 3 if dx > 0 else dx + 3), yp + dy - 3, color=col, width=1.0)
        c.circle(xp, yp, r=6.5, fill=col, stroke="#FFFFFF", stroke_width=1.6)
        short_tag = p.name.split("_")[0] + ":" + "_".join(p.name.split("_")[1:3])
        anchor = "end" if dx < 0 else "start"
        c.text(xp + dx, yp + dy, f"{short_tag} ({p.pred_latency_seq_ms:.2f}ms, {p.bram18k_est}B)", size=10, bold=True, color=col, anchor=anchor)

    # Legend box (top-right)
    lx, ly = ml + pw - 295, mt + 14
    c.rect(lx, ly, 280, 118, fill="#FFFFFF", stroke="#CCCCCC", stroke_width=1.0)
    c.circle(lx + 16, ly + 20, 4.5, fill="#8FBBD9")
    c.text(lx + 30, ly + 24, "Grid Sweep: MNK (K-innermost)", size=11)
    c.circle(lx + 16, ly + 42, 4.5, fill="#F4B183")
    c.text(lx + 30, ly + 46, "Grid Sweep: MKN (K-middle)", size=11)
    c.circle(lx + 16, ly + 64, 4.5, fill="#E09090")
    c.text(lx + 30, ly + 68, "Grid Sweep: KMN (K-outermost)", size=11)
    c.line(lx + 8, ly + 86, lx + 25, ly + 86, color="#2CA02C", width=2.4, dashed=True)
    c.text(lx + 30, ly + 90, "Pareto Optimal Frontier", size=11, bold=True, color="#2CA02C")
    c.circle(lx + 16, ly + 106, 6.0, fill="#1F77B4")
    c.text(lx + 30, ly + 110, "DP1..DP8 Representative Points", size=11, bold=True)

    return c.save(out_base)


def plot_loop_order_psum_and_dram(
    out_base: Path,
    size: int,
    in_bits: int,
    acc_bits: int,
    clock_mhz: float,
) -> List[Path]:
    """
    Chart 2: Reproduce Ma et al. Section 3.2 & 3.5 insight — Effect of Loop Order
    (KMN vs MKN vs NKM vs MNK) on #Psum count and Total External DRAM Traffic (KB)
    at fixed Tile=(16,16,16) and Full-K Tile=(16,16,size).
    """
    t = min(16, size)
    orders = ["KMN", "MKN", "NKM", "MNK"]
    tiled_k_preds = [
        evaluate_design(
            DesignConfig(
                name=f"Order_{o}_Tk16", M=size, N=size, K=size,
                in_bits=in_bits, acc_bits=acc_bits, loop_order=o,
                Tm=t, Tn=t, Tk=t, Um=2, Un=2, Uk=1,
                part_mode="cyclic", part_factor=2,
            ),
            clock_mhz=clock_mhz,
        )
        for o in orders
    ]
    full_k_preds = [
        evaluate_design(
            DesignConfig(
                name=f"Order_{o}_TkFull", M=size, N=size, K=size,
                in_bits=in_bits, acc_bits=acc_bits, loop_order=o,
                Tm=t, Tn=t, Tk=size, Um=2, Un=2, Uk=1,
                part_mode="cyclic", part_factor=2,
            ),
            clock_mhz=clock_mhz,
        )
        for o in orders
    ]

    c = DualCanvas(1040, 580)
    c.text(c.w / 2, 34, f"Effect of Loop Order & K-Tiling on Partial Sums (#Psum) and DRAM Traffic ({size}x{size})", size=16, bold=True, anchor="center")
    c.text(c.w / 2, 55, "Reproducing Ma et al. (FPGA 2017) Sec. 3.2 & 3.5: Computing Reduction Loop K Earlier Minimizes #Psum & Off-Chip Spills", size=11, color="#555555", anchor="center")

    # Left subplot: #Psum (log-scaled bar height for clarity across 4..4096)
    ml1, mt, pw1, ph = 85, 95, 400, 395
    c.rect(ml1, mt, pw1, ph, fill="#FAFAFC", stroke="#CCCCCC")
    c.text(ml1 + pw1 / 2, mt - 12, "Active Partial Sums Stored (#Psum, log10 scale)", size=13, bold=True, anchor="center")

    max_log_p = math.ceil(math.log10(max(p.psum_count for p in tiled_k_preds) * 1.5))
    for e in range(0, int(max_log_p) + 1):
        yp = mt + ph - (e / max_log_p) * ph
        c.line(ml1, yp, ml1 + pw1, yp, color="#E2E2EA")
        c.text(ml1 - 8, yp + 4, f"{10**e:,}", size=10, anchor="end")

    grp_w = pw1 / len(orders)
    bar_w = grp_w * 0.30
    for i, o in enumerate(orders):
        gx = ml1 + i * grp_w + grp_w * 0.16
        for j, (pred, col) in enumerate([(tiled_k_preds[i], "#D95F02"), (full_k_preds[i], "#1B9E77")]):
            lv = math.log10(max(1, pred.psum_count))
            # Give value=1 a small visible baseline stub
            bh = max(8.0, (lv / max_log_p) * ph)
            bx = gx + j * (bar_w + 6)
            by = mt + ph - bh
            c.rect(bx, by, bar_w, bh, fill=col, stroke="#FFFFFF")
            c.text(bx + bar_w / 2, by - 6, f"{pred.psum_count}", size=10, bold=True, color=col, anchor="center")
        c.text(ml1 + (i + 0.5) * grp_w, mt + ph + 22, o, size=12, bold=True, anchor="center")
    c.text(ml1 + pw1 / 2, mt + ph + 48, "Loop Order (Outer -> Inner, Um=2, Un=2)", size=12, bold=True, anchor="center")

    # Right subplot: Total External DRAM Traffic (KB)
    ml2, pw2 = 575, 410
    c.rect(ml2, mt, pw2, ph, fill="#FAFAFC", stroke="#CCCCCC")
    c.text(ml2 + pw2 / 2, mt - 12, "Total External DRAM Traffic (KB)", size=13, bold=True, anchor="center")

    max_kb = max(p.total_dram_bytes / 1024.0 for p in tiled_k_preds) * 1.18
    for i in range(6):
        kv = (max_kb / 5) * i
        yp = mt + ph - (kv / max_kb) * ph
        c.line(ml2, yp, ml2 + pw2, yp, color="#E2E2EA")
        c.text(ml2 - 8, yp + 4, f"{kv:.0f}", size=10, anchor="end")

    grp_w2 = pw2 / len(orders)
    bar_w2 = grp_w2 * 0.30
    for i, o in enumerate(orders):
        gx = ml2 + i * grp_w2 + grp_w2 * 0.16
        for j, (pred, col) in enumerate([(tiled_k_preds[i], "#D95F02"), (full_k_preds[i], "#1B9E77")]):
            kb = pred.total_dram_bytes / 1024.0
            bh = (kb / max_kb) * ph
            bx = gx + j * (bar_w2 + 6)
            by = mt + ph - bh
            c.rect(bx, by, bar_w2, bh, fill=col, stroke="#FFFFFF")
            c.text(bx + bar_w2 / 2, by - 6, f"{kb:.0f}K", size=10, bold=True, color=col, anchor="center")
        c.text(ml2 + (i + 0.5) * grp_w2, mt + ph + 22, o, size=12, bold=True, anchor="center")
    c.text(ml2 + pw2 / 2, mt + ph + 48, "Loop Order (Outer -> Inner, Um=2, Un=2)", size=12, bold=True, anchor="center")

    # Shared bottom legend
    c.rect(300, c.h - 36, 16, 14, fill="#D95F02")
    c.text(322, c.h - 24, f"Split Reduction Tile (Tm=Tn=Tk={t})", size=11, bold=True)
    c.rect(570, c.h - 36, 16, 14, fill="#1B9E77")
    c.text(592, c.h - 24, f"Full Reduction Tile (Tm=Tn={t}, Tk=K={size})", size=11, bold=True)

    return c.save(out_base)


def plot_unroll_and_partition_scaling(
    out_base: Path,
    rep_preds: Sequence[DesignPrediction],
) -> List[Path]:
    """
    Chart 3: Compute vs. Memory I/O Cycle Breakdown across the 8 Representative Design Points,
    highlighting the BRAM port bottleneck (DP5 vs DP6) and Compute->DMA bound transition (DP7->DP8).
    """
    c = DualCanvas(1040, 600)
    ml, mr, mt, mb = 95, 45, 80, 115
    pw, ph = c.w - ml - mr, c.h - mt - mb

    c.text(c.w / 2, 34, "Cycle Breakdown Across Representative Design Points (DP1 - DP8)", size=17, bold=True, anchor="center")
    c.text(c.w / 2, 56, "Stacked Compute Cycles vs. Memory/DMA I/O Cycles (Illustrating Partitioning II Penalty & Roofline Transition)", size=11, color="#555555", anchor="center")

    c.rect(ml, mt, pw, ph, fill="#FAFAFC", stroke="#CCCCCC")

    max_cyc = max(p.total_cycles_seq for p in rep_preds) * 1.15
    for i in range(6):
        cv = (max_cyc / 5) * i
        yp = mt + ph - (cv / max_cyc) * ph
        c.line(ml, yp, ml + pw, yp, color="#E4E4EC")
        c.text(ml - 10, yp + 4, f"{cv/1e3:.0f}k", size=11, anchor="end")

    c.text(18, mt - 12, "Predicted Cycles (thousands)", size=12, bold=True)

    slot_w = pw / len(rep_preds)
    bar_w = slot_w * 0.52

    for i, p in enumerate(rep_preds):
        bx = ml + i * slot_w + (slot_w - bar_w) / 2
        h_comp = (p.compute_cycles / max_cyc) * ph
        h_mem = (p.mem_io_cycles / max_cyc) * ph

        y_comp = mt + ph - h_comp
        y_mem = y_comp - h_mem

        c.rect(bx, y_comp, bar_w, h_comp, fill="#3B7DDD", stroke="#FFFFFF")
        c.rect(bx, y_mem, bar_w, h_mem, fill="#F59E0B", stroke="#FFFFFF")

        tot_k = p.total_cycles_seq / 1e3
        c.text(bx + bar_w / 2, y_mem - 18, f"{tot_k:.1f}k cyc", size=10, bold=True, anchor="center")
        c.text(bx + bar_w / 2, y_mem - 5, f"(II={p.eff_ii}, {p.num_pes}PE)", size=9, color="#444444", anchor="center")

        parts = p.name.split("_")
        c.text(bx + bar_w / 2, mt + ph + 20, parts[0], size=11, bold=True, anchor="center")
        c.text(bx + bar_w / 2, mt + ph + 36, "_".join(parts[1:]), size=9, color="#333333", anchor="center")
        c.text(bx + bar_w / 2, mt + ph + 52, f"T={p.tiling}", size=9, color="#666666", anchor="center")
        c.text(bx + bar_w / 2, mt + ph + 66, f"BRAM={p.bram18k_est}", size=9, color="#1B7F5C", bold=True, anchor="center")

    # Legend
    lx, ly = ml + pw - 310, mt + 14
    c.rect(lx, ly, 295, 62, fill="#FFFFFF", stroke="#CCCCCC")
    c.rect(lx + 14, ly + 12, 16, 14, fill="#3B7DDD")
    c.text(lx + 38, ly + 24, "Compute Cycles (MAC Pipeline + II)", size=11, bold=True)
    c.rect(lx + 14, ly + 36, 16, 14, fill="#F59E0B")
    c.text(lx + 38, ly + 48, "External Memory / AXI-DMA I/O Cycles", size=11, bold=True)

    return c.save(out_base)


def print_console_table(preds: Sequence[DesignPrediction], size: int, clock_mhz: float) -> None:
    print("=" * 118)
    print(f" B7 2D GEMM Design-Space Exploration Model ({size}x{size}x{size} @ {clock_mhz:.0f} MHz on PYNQ-Z2 XC7Z020)")
    print("=" * 118)
    header = (
        f"{'Design Point':<20} {'Ord':<4} {'Tile':<10} {'Unroll':<8} {'Part':<10} "
        f"{'PEs':>4} {'II':>3} {'CompCyc':>9} {'MemCyc':>8} {'Lat(ms)':>8} "
        f"{'#Psum':>6} {'BRAM18K':>8} {'DSP48':>6}  {'Bottleneck'}"
    )
    print(header)
    print("-" * 118)
    for p in preds:
        print(
            f"{p.name:<20} {p.loop_order:<4} {p.tiling:<10} {p.unroll:<8} {p.partition:<10} "
            f"{p.num_pes:>4} {p.eff_ii:>3} {p.compute_cycles:>9,} {p.mem_io_cycles:>8,} "
            f"{p.pred_latency_seq_ms:>8.4f} {p.psum_count:>6} "
            f"{p.bram18k_est:>4}({p.bram18k_util_pct:>4.1f}%) {p.dsp48_est:>5}  {p.bottleneck}"
        )
    print("=" * 118)


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Ma et al. (FPGA 2017) Analytical DSE Model & Chart Generator for 2D GEMM"
    )
    parser.add_argument("--size", type=int, default=64, help="Square GEMM size M=N=K (default: 64)")
    parser.add_argument("--dtype", choices=["int16", "int32"], default="int16", help="Input precision (default: int16)")
    parser.add_argument("--acc-bits", type=int, default=32, choices=[16, 32, 64], help="Accumulator bitwidth (default: 32)")
    parser.add_argument("--clock-mhz", type=float, default=100.0, help="Target FPGA clock in MHz (default: 100.0)")
    parser.add_argument("--axi-bits", type=int, default=32, help="AXI-Stream / DMA bus width in bits (default: 32)")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(repo_root / "dse" / "results"),
        help="Directory to store CSV/Markdown tables and SVG/PNG charts",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    in_bits = 16 if args.dtype == "int16" else 32
    acc_bits = max(in_bits, args.acc_bits)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rep_configs = build_representative_points(args.size, in_bits, acc_bits)
    rep_preds = [
        evaluate_design(cfg, clock_mhz=args.clock_mhz, axi_bus_bits=args.axi_bits)
        for cfg in rep_configs
    ]
    sweep_preds = build_grid_sweep(args.size, in_bits, acc_bits, clock_mhz=args.clock_mhz)
    pareto_preds = compute_pareto_frontier(list(sweep_preds) + list(rep_preds))

    print_console_table(rep_preds, args.size, args.clock_mhz)

    rep_csv = out_dir / "dse_representative_points.csv"
    rep_md = out_dir / "dse_representative_points.md"
    sweep_csv = out_dir / "dse_full_sweep.csv"

    write_csv(rep_csv, rep_preds)
    write_markdown_report(rep_md, rep_preds, args.size, in_bits, acc_bits, args.clock_mhz)
    write_csv(sweep_csv, sweep_preds)

    saved_charts: List[Path] = []
    saved_charts.extend(
        plot_pareto_latency_vs_bram(
            out_dir / "dse_pareto_latency_bram",
            rep_preds,
            sweep_preds,
            pareto_preds,
            args.size,
            args.clock_mhz,
        )
    )
    saved_charts.extend(
        plot_loop_order_psum_and_dram(
            out_dir / "dse_loop_order_psum",
            args.size,
            in_bits,
            acc_bits,
            args.clock_mhz,
        )
    )
    saved_charts.extend(
        plot_unroll_and_partition_scaling(
            out_dir / "dse_unroll_partition_scaling",
            rep_preds,
        )
    )

    print(f"[DSE] Wrote 8 representative points CSV : {rep_csv}")
    print(f"[DSE] Wrote Markdown summary report     : {rep_md}")
    print(f"[DSE] Wrote {len(sweep_preds)} grid sweep points CSV : {sweep_csv}")
    print("[DSE] Generated charts:")
    for ch in saved_charts:
        print(f"      - {ch}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
