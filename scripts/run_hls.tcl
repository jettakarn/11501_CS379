# ==============================================================================
# Vitis HLS / Vivado HLS Automated Build & DSE Script for Project B7 (2D GEMM)
# Target Board: PYNQ-Z2 (Xilinx Zynq-7020: xc7z020clg400-1 @ 100 MHz / 10.0 ns)
#
# Usage (Direct):
#   HLS_CFLAGS="-DMAT_M=64 -DTILE_M=32 -DUNROLL_M=4" vitis_hls -f scripts/run_hls.tcl
#   (or `vivado_hls -f scripts/run_hls.tcl`)
#
# Usage (Batch via Python helper):
#   python3 scripts/run_dse_batch.py --mode hls --hls-steps csim,csynth
# ==============================================================================

proc get_env_or_default {var_name default_val} {
    if {[info exists ::env($var_name)] && $::env($var_name) ne ""} {
        return $::env($var_name)
    }
    return $default_val
}

set script_dir   [file dirname [file normalize [info script]]]
set repo_root    [file normalize "$script_dir/.."]

set proj_name    [get_env_or_default "HLS_PROJ_NAME"  "hls_gemm_proj"]
set work_dir     [file normalize [get_env_or_default "HLS_WORK_DIR" "$repo_root/hls_work"]]
set fpga_part    [get_env_or_default "HLS_PART"       "xc7z020clg400-1"]
set clk_period   [get_env_or_default "HLS_CLK_PERIOD" "10.0"]
set top_func     [get_env_or_default "HLS_TOP"        "gemm_accel"]
set extra_cflags [get_env_or_default "HLS_CFLAGS"     ""]
set vector_dir   [get_env_or_default "HLS_VECTOR_DIR" ""]
if {$vector_dir ne ""} {
    set vector_dir [file normalize $vector_dir]
}

set run_csim     [get_env_or_default "HLS_RUN_CSIM"   "1"]
set run_csynth   [get_env_or_default "HLS_RUN_CSYNTH" "1"]
set run_cosim    [get_env_or_default "HLS_RUN_COSIM"  "0"]
set run_export   [get_env_or_default "HLS_EXPORT_IP"  "0"]

file mkdir $work_dir
cd $work_dir

puts "========================================================================"
puts " \[HLS\] Project      : $proj_name"
puts " \[HLS\] Part / Clock : $fpga_part @ ${clk_period} ns"
puts " \[HLS\] Top Function : $top_func"
puts " \[HLS\] CFLAGS       : $extra_cflags"
puts "========================================================================"

open_project -reset $proj_name
set_top $top_func

set all_cflags "-std=c++14 -I$repo_root/hls $extra_cflags"
add_files "$repo_root/hls/gemm_kernel.cpp" -cflags $all_cflags
add_files -tb "$repo_root/hls/gemm_tb.cpp" -cflags $all_cflags

open_solution -reset "solution1"
set_part $fpga_part
create_clock -period $clk_period -name default
# Disable Vitis HLS automatic throughput-driven array partitioning so DSE PART_MODE=none
# faithfully exhibits dual-port BRAM contention (wrapped in catch for Vivado HLS compatibility).
catch { config_array_partition -throughput_driven off }

if {$run_csim eq "1"} {
    puts " \[HLS\] Running C Simulation (csim_design)..."
    if {$vector_dir ne ""} {
        csim_design -clean -argv [list $vector_dir]
    } else {
        csim_design -clean
    }
}

if {$run_csynth eq "1"} {
    puts " \[HLS\] Running C Synthesis (csynth_design)..."
    csynth_design
}

if {$run_cosim eq "1"} {
    puts " \[HLS\] Running C/RTL Co-Simulation (cosim_design)..."
    if {$vector_dir ne ""} {
        cosim_design -trace_level port -argv [list $vector_dir]
    } else {
        cosim_design -trace_level port
    }
}

if {$run_export eq "1"} {
    puts " \[HLS\] Exporting Vivado IP Catalog package (export_design)..."
    export_design -format ip_catalog -description "Parameterized B7 2D GEMM Accelerator" -vendor "yzu.cs379" -version "1.0"
}

close_project
exit
