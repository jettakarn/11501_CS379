# ==============================================================================
# Vivado 2022.2 Automated Block Design, Implementation & Bitstream/HWH Exporter
# Project B7: 2D GEMM AXI-Stream + AXI DMA Integration for PYNQ-Z2
# Target FPGA: Xilinx Zynq-7020 (xc7z020clg400-1) @ 100 MHz (FCLK_CLK0)
#
# Architecture:
#   ZYNQ7 PS7 (S_AXI_HP0 64b, M_AXI_GP0, FCLK_CLK0=100 MHz)
#     <-> AXI DMA (Simple Mode: Scatter-Gather OFF, Buffer Length Width = 23 bits)
#     <-> gemm_axis HLS IP (ap_ctrl_none, 32-bit AXI4-Stream s_axis_in / m_axis_out)
#
# Usage:
#   set VIVADO_DP_TAG=DP7_2DPE_4x4_TypeD
#   set VIVADO_IP_REPO=F:/test/11501_CS379/hls_work/proj_axis_DP7_2DPE_4x4_TypeD/solution1/impl/ip
#   vivado -mode batch -source scripts/build_vivado_bd.tcl
# ==============================================================================

proc get_env_or_default {var_name default_val} {
    if {[info exists ::env($var_name)] && $::env($var_name) ne ""} {
        return $::env($var_name)
    }
    return $default_val
}

set script_dir   [file dirname [file normalize [info script]]]
set repo_root    [file normalize "$script_dir/.."]

set dp_tag       [get_env_or_default "VIVADO_DP_TAG"      "DP7_2DPE_4x4_TypeD"]
set short_tag    [get_env_or_default "VIVADO_SHORT_TAG"   [lindex [split $dp_tag "_"] 0]]
set ip_repo_dir  [file normalize [get_env_or_default "VIVADO_IP_REPO" "$repo_root/hls_work/proj_axis_${dp_tag}/solution1/impl/ip"]]
set work_root    [file normalize [get_env_or_default "VIVADO_WORK_ROOT" "$repo_root/vivado_proj"]]
set overlay_dir  [file normalize [get_env_or_default "VIVADO_OVERLAY_DIR" "$repo_root/pynq/overlays"]]
set report_dir   [file normalize [get_env_or_default "VIVADO_REPORT_DIR" "$work_root/reports"]]
set fpga_part    [get_env_or_default "VIVADO_PART"        "xc7z020clg400-1"]
set clk_mhz      [get_env_or_default "VIVADO_CLK_MHZ"     "100"]
set num_jobs     [get_env_or_default "VIVADO_JOBS"        "8"]

set proj_name    "vivado_${short_tag}"
set proj_dir     "$work_root/$proj_name"
set cache_dir    "$work_root/ip_cache"
set bd_name      "gemm_dse_bd"

file mkdir $work_root
file mkdir $cache_dir
file mkdir $overlay_dir
file mkdir $report_dir

puts "========================================================================"
puts " \[VIVADO\] Design Point  : $dp_tag ($short_tag)"
puts " \[VIVADO\] Part / Clock  : $fpga_part @ ${clk_mhz} MHz"
puts " \[VIVADO\] HLS IP Repo   : $ip_repo_dir"
puts " \[VIVADO\] Project Dir   : $proj_dir"
puts " \[VIVADO\] Overlay Out   : $overlay_dir/gemm_dse_${short_tag}.{bit,hwh}"
puts "========================================================================"

if {![file isdirectory $ip_repo_dir]} {
    puts "ERROR: HLS exported IP directory does not exist: $ip_repo_dir"
    exit 1
}

create_project -force $proj_name $proj_dir -part $fpga_part
set_property target_language Verilog [current_project]

# Configure shared local IP cache across DSE points so PS7/DMA/Interconnect IPs synthesize once
config_ip_cache -use_cache_location $cache_dir

set_property ip_repo_paths [list $ip_repo_dir] [current_project]
update_ip_catalog -rebuild

set gemm_ipdefs [get_ipdefs -all *gemm_axis*]
if {[llength $gemm_ipdefs] == 0} {
    puts "ERROR: Could not find 'gemm_axis' IP in catalog from $ip_repo_dir"
    exit 1
}
set gemm_vlnv [lindex $gemm_ipdefs 0]
puts " \[VIVADO\] Found HLS IP  : $gemm_vlnv"

# ------------------------------------------------------------------------------
# 1. Create Block Design (PS7 + AXI DMA + gemm_axis)
# ------------------------------------------------------------------------------
create_bd_design $bd_name

# ZYNQ7 Processing System (PYNQ-Z2: 50 MHz PS_CLK, 650 MHz ARM, 512 MB DDR3, FCLK0, S_AXI_HP0)
set ps7 [create_bd_cell -type ip -vlnv xilinx.com:ip:processing_system7:5.5 processing_system7_0]
set_property -dict [list \
    CONFIG.PCW_CRYSTAL_PERIPHERAL_FREQMHZ {50} \
    CONFIG.PCW_APU_PERIPHERAL_FREQMHZ {650} \
    CONFIG.PCW_FPGA0_PERIPHERAL_FREQMHZ $clk_mhz \
    CONFIG.PCW_USE_M_AXI_GP0 {1} \
    CONFIG.PCW_USE_S_AXI_HP0 {1} \
    CONFIG.PCW_S_AXI_HP0_DATA_WIDTH {64} \
    CONFIG.PCW_UIPARAM_DDR_PARTNO {MT41J256M16 RE-125} \
] $ps7

apply_bd_automation -rule xilinx.com:bd_rule:processing_system7 -config { \
    make_external "FIXED_IO, DDR" \
    Master "Disable" \
    Slave "Disable" \
} $ps7

# Processor System Reset
set rst_ps7 [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 rst_ps7_0_100M]

# AXI Direct Memory Access (Simple Mode: SG disabled, 23-bit Buffer Length Register = up to 8 MB)
set axi_dma [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma:7.1 axi_dma_0]
set_property -dict [list \
    CONFIG.c_include_sg {0} \
    CONFIG.c_sg_length_width {23} \
    CONFIG.c_sg_include_stscntrl_strm {0} \
    CONFIG.c_include_mm2s {1} \
    CONFIG.c_include_s2mm {1} \
    CONFIG.c_m_axis_mm2s_tdata_width {32} \
    CONFIG.c_m_axi_mm2s_data_width {32} \
    CONFIG.c_m_axi_s2mm_data_width {32} \
    CONFIG.c_mm2s_burst_size {64} \
    CONFIG.c_s2mm_burst_size {64} \
] $axi_dma

# Parameterized HLS GEMM AXI-Stream Accelerator (ap_ctrl_none)
set gemm_ip [create_bd_cell -type ip -vlnv $gemm_vlnv gemm_axis_0]

# AXI-Lite Control Interconnect (PS7 M_AXI_GP0 -> AXI DMA S_AXI_LITE)
set axi_periph [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_interconnect:2.1 ps7_0_axi_periph]
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {1}] $axi_periph

# AXI SmartConnect for High-Performance Memory Access (AXI DMA MM2S + S2MM -> PS7 S_AXI_HP0)
set axi_smc [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 axi_smc]
set_property -dict [list CONFIG.NUM_SI {2} CONFIG.NUM_MI {1}] $axi_smc

# Interface Connections: AXI-Lite, AXI4 Memory, and AXI4-Stream Dataflow
connect_bd_intf_net [get_bd_intf_pins processing_system7_0/M_AXI_GP0] [get_bd_intf_pins ps7_0_axi_periph/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins ps7_0_axi_periph/M00_AXI] [get_bd_intf_pins axi_dma_0/S_AXI_LITE]

connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXI_MM2S] [get_bd_intf_pins axi_smc/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXI_S2MM] [get_bd_intf_pins axi_smc/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins axi_smc/M00_AXI] [get_bd_intf_pins processing_system7_0/S_AXI_HP0]

connect_bd_intf_net [get_bd_intf_pins axi_dma_0/M_AXIS_MM2S] [get_bd_intf_pins gemm_axis_0/s_axis_in]
connect_bd_intf_net [get_bd_intf_pins gemm_axis_0/m_axis_out] [get_bd_intf_pins axi_dma_0/S_AXIS_S2MM]

# Clock Connections (FCLK_CLK0)
connect_bd_net [get_bd_pins processing_system7_0/FCLK_CLK0] \
    [get_bd_pins processing_system7_0/M_AXI_GP0_ACLK] \
    [get_bd_pins processing_system7_0/S_AXI_HP0_ACLK] \
    [get_bd_pins rst_ps7_0_100M/slowest_sync_clk] \
    [get_bd_pins ps7_0_axi_periph/ACLK] \
    [get_bd_pins ps7_0_axi_periph/S00_ACLK] \
    [get_bd_pins ps7_0_axi_periph/M00_ACLK] \
    [get_bd_pins axi_smc/aclk] \
    [get_bd_pins axi_dma_0/s_axi_lite_aclk] \
    [get_bd_pins axi_dma_0/m_axi_mm2s_aclk] \
    [get_bd_pins axi_dma_0/m_axi_s2mm_aclk] \
    [get_bd_pins gemm_axis_0/ap_clk]

# Reset Connections (FCLK_RESET0_N -> proc_sys_reset -> peripheral_aresetn / interconnect_aresetn)
connect_bd_net [get_bd_pins processing_system7_0/FCLK_RESET0_N] [get_bd_pins rst_ps7_0_100M/ext_reset_in]
connect_bd_net [get_bd_pins rst_ps7_0_100M/interconnect_aresetn] [get_bd_pins ps7_0_axi_periph/ARESETN]
connect_bd_net [get_bd_pins rst_ps7_0_100M/peripheral_aresetn] \
    [get_bd_pins ps7_0_axi_periph/S00_ARESETN] \
    [get_bd_pins ps7_0_axi_periph/M00_ARESETN] \
    [get_bd_pins axi_smc/aresetn] \
    [get_bd_pins axi_dma_0/axi_resetn] \
    [get_bd_pins gemm_axis_0/ap_rst_n]

# Address Mapping & Design Validation
assign_bd_address
validate_bd_design
save_bd_design

set bd_file [get_files "${bd_name}.bd"]
generate_target all $bd_file
export_ip_user_files -of_objects $bd_file -no_script -sync -force -quiet

set wrapper_path [make_wrapper -files $bd_file -top]
add_files -norecurse $wrapper_path
set_property top "${bd_name}_wrapper" [current_fileset]
update_compile_order -fileset sources_1

# ------------------------------------------------------------------------------
# 2. Run Vivado Synthesis, Implementation, and Bitstream Generation
# ------------------------------------------------------------------------------
puts " \[VIVADO\] Launching Synthesis & Implementation -> Write Bitstream (-jobs $num_jobs)..."
launch_runs impl_1 -to_step write_bitstream -jobs $num_jobs
wait_on_run impl_1

set impl_status [get_property STATUS [get_runs impl_1]]
puts " \[VIVADO\] impl_1 final status: $impl_status"
if {![string match "*write_bitstream Complete*" $impl_status]} {
    puts "ERROR: Vivado implementation / bitstream generation failed with status: $impl_status"
    exit 1
}

# ------------------------------------------------------------------------------
# 3. Extract Post-Implementation Reports (Utilization, Timing, Power)
# ------------------------------------------------------------------------------
open_run impl_1

set util_rpt      "$report_dir/${short_tag}_utilization_impl.rpt"
set util_hier_rpt "$report_dir/${short_tag}_utilization_hier_impl.rpt"
set timing_rpt    "$report_dir/${short_tag}_timing_impl.rpt"
set power_rpt     "$report_dir/${short_tag}_power_impl.rpt"

report_utilization -file $util_rpt
report_utilization -hierarchical -file $util_hier_rpt
report_timing_summary -delay_type min_max -max_paths 10 -file $timing_rpt
report_power -file $power_rpt

set wns [get_property SLACK [lindex [get_timing_paths -max_paths 1 -nworst 1 -setup] 0]]
set whs [get_property SLACK [lindex [get_timing_paths -max_paths 1 -nworst 1 -hold] 0]]
puts " \[VIVADO\] Post-Impl Timing Summary: WNS = ${wns} ns, WHS = ${whs} ns (@ ${clk_mhz} MHz)"

# ------------------------------------------------------------------------------
# 4. Export Matched .bit and .hwh Overlay Pair for PYNQ-Z2
# ------------------------------------------------------------------------------
set bit_candidates [glob -nocomplain "$proj_dir/${proj_name}.runs/impl_1/*.bit"]
set hwh_candidates [glob -nocomplain "$proj_dir/${proj_name}.gen/sources_1/bd/${bd_name}/hw_handoff/${bd_name}.hwh"]
if {[llength $hwh_candidates] == 0} {
    set hwh_candidates [glob -nocomplain "$proj_dir/${proj_name}.srcs/sources_1/bd/${bd_name}/hw_handoff/${bd_name}.hwh"]
}

if {[llength $bit_candidates] == 0 || [llength $hwh_candidates] == 0} {
    puts "ERROR: Could not locate generated .bit ($bit_candidates) or .hwh ($hwh_candidates)!"
    exit 1
}

set src_bit [lindex $bit_candidates 0]
set src_hwh [lindex $hwh_candidates 0]
set dst_bit "$overlay_dir/gemm_dse_${short_tag}.bit"
set dst_hwh "$overlay_dir/gemm_dse_${short_tag}.hwh"

file copy -force $src_bit $dst_bit
file copy -force $src_hwh $dst_hwh

puts "========================================================================"
puts " \[VIVADO\] Exported PYNQ-Z2 Overlay Pair:"
puts "            BIT: $dst_bit"
puts "            HWH: $dst_hwh"
puts "            WNS: ${wns} ns | WHS: ${whs} ns"
puts "========================================================================"

close_project
exit 0
