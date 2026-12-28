# Builds the complete PYNQ-ZU design: Zynq processor, AXI DMA, accelerator.
# Result: board/bcnn.bit and board/bcnn.hwh. Run from the repository root:
#   vivado -mode batch -source scripts/vivado/build_block_design.tcl
# The Vivado project goes to sim/bd/ (ignored by git) and is replaced on every
# run. To stop after the block design, for example to look at it in the GUI:
#   vivado -mode batch -source scripts/vivado/build_block_design.tcl -tclargs design_only
#
# Data path:  DDR <-> HP0 port <-> SmartConnect <-> AXI DMA <-> accelerator
# Control:    ARM -> HPM0 port -> SmartConnect -> registers of the accelerator,
#             the two DMAs and the interrupt controller
# dma_spill only receives the cache lines that U-Tagging moves to memory.

set board tul.com.tw:pynqzu:part0:1.1
set proj_dir sim/bd
set root [pwd]
set design_only [expr {[lsearch $argv design_only] >= 0}]

#------------------------------------------------------------------------------
# Project and sources
#------------------------------------------------------------------------------
create_project -force bcnn $proj_dir -part xczu5eg-sfvc784-1-e
set_property board_part $board [current_project]

set f [open rtl/rtl_files.f r]
set sources {}
foreach line [split [read $f] "\n"] {
    set line [string trim $line]
    if {$line ne "" && [string index $line 0] ne "#"} { lappend sources [file join $root $line] }
}
close $f
lappend sources [file join $root rtl/bcnn_pkg.vh]
add_files -norecurse $sources
set_property file_type {Verilog Header} [get_files bcnn_pkg.vh]
set_property include_dirs [file join $root rtl] [get_filesets sources_1]
set_property top bcnn_axi_top [get_filesets sources_1]
update_compile_order -fileset sources_1

#------------------------------------------------------------------------------
# Block design
#------------------------------------------------------------------------------
create_bd_design bcnn

# Zynq processor with the board's settings, one 100 MHz clock for the logic
create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e ps
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1"} [get_bd_cells ps]
set_property -dict [list \
    CONFIG.PSU__FPGA_PL0_ENABLE {1} \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {100} \
    CONFIG.PSU__FPGA_PL1_ENABLE {0} \
    CONFIG.PSU__USE__FABRIC__RST {1} \
    CONFIG.PSU__USE__M_AXI_GP0 {1} \
    CONFIG.PSU__MAXIGP0__DATA_WIDTH {128} \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__M_AXI_GP2 {0} \
    CONFIG.PSU__USE__S_AXI_GP2 {1} \
    CONFIG.PSU__SAXIGP2__DATA_WIDTH {128} \
    CONFIG.PSU__USE__IRQ0 {1} \
] [get_bd_cells ps]

create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset rst
create_bd_cell -type module -reference bcnn_axi_top accel

# Main DMA: weights and layer inputs out of memory, layer outputs into memory
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma dma
set_property -dict [list \
    CONFIG.c_include_sg {0} \
    CONFIG.c_sg_include_stscntrl_strm {0} \
    CONFIG.c_sg_length_width {26} \
    CONFIG.c_addr_width {40} \
    CONFIG.c_include_mm2s {1} \
    CONFIG.c_m_axi_mm2s_data_width {128} \
    CONFIG.c_m_axis_mm2s_tdata_width {128} \
    CONFIG.c_mm2s_burst_size {64} \
    CONFIG.c_include_s2mm {1} \
    CONFIG.c_m_axi_s2mm_data_width {128} \
    CONFIG.c_s2mm_burst_size {64} \
] [get_bd_cells dma]

# Second DMA: spilled cache lines into memory (U-Tagging)
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_dma dma_spill
set_property -dict [list \
    CONFIG.c_include_sg {0} \
    CONFIG.c_sg_include_stscntrl_strm {0} \
    CONFIG.c_sg_length_width {26} \
    CONFIG.c_addr_width {40} \
    CONFIG.c_include_mm2s {0} \
    CONFIG.c_include_s2mm {1} \
    CONFIG.c_m_axi_s2mm_data_width {128} \
    CONFIG.c_s2mm_burst_size {16} \
] [get_bd_cells dma_spill]

create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect ctrl_sc
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {4}] [get_bd_cells ctrl_sc]
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect mem_sc
set_property -dict [list CONFIG.NUM_SI {3} CONFIG.NUM_MI {1}] [get_bd_cells mem_sc]

# PYNQ expects an AXI interrupt controller on the first interrupt of the ARM
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_intc intc
set_property CONFIG.C_IRQ_CONNECTION {1} [get_bd_cells intc]
create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat irqs
set_property CONFIG.NUM_PORTS {4} [get_bd_cells irqs]

# Control
connect_bd_intf_net [get_bd_intf_pins ps/M_AXI_HPM0_FPD] [get_bd_intf_pins ctrl_sc/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins ctrl_sc/M00_AXI] [get_bd_intf_pins accel/s_axi]
connect_bd_intf_net [get_bd_intf_pins ctrl_sc/M01_AXI] [get_bd_intf_pins dma/S_AXI_LITE]
connect_bd_intf_net [get_bd_intf_pins ctrl_sc/M02_AXI] [get_bd_intf_pins dma_spill/S_AXI_LITE]
connect_bd_intf_net [get_bd_intf_pins ctrl_sc/M03_AXI] [get_bd_intf_pins intc/s_axi]

# Data
connect_bd_intf_net [get_bd_intf_pins dma/M_AXIS_MM2S] [get_bd_intf_pins accel/s_axis]
connect_bd_intf_net [get_bd_intf_pins accel/m_axis_out] [get_bd_intf_pins dma/S_AXIS_S2MM]
connect_bd_intf_net [get_bd_intf_pins accel/m_axis_spill] [get_bd_intf_pins dma_spill/S_AXIS_S2MM]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXI_MM2S] [get_bd_intf_pins mem_sc/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins dma/M_AXI_S2MM] [get_bd_intf_pins mem_sc/S01_AXI]
connect_bd_intf_net [get_bd_intf_pins dma_spill/M_AXI_S2MM] [get_bd_intf_pins mem_sc/S02_AXI]
connect_bd_intf_net [get_bd_intf_pins mem_sc/M00_AXI] [get_bd_intf_pins ps/S_AXI_HP0_FPD]

# Interrupts
connect_bd_net [get_bd_pins accel/irq] [get_bd_pins irqs/In0]
connect_bd_net [get_bd_pins dma/mm2s_introut] [get_bd_pins irqs/In1]
connect_bd_net [get_bd_pins dma/s2mm_introut] [get_bd_pins irqs/In2]
connect_bd_net [get_bd_pins dma_spill/s2mm_introut] [get_bd_pins irqs/In3]
connect_bd_net [get_bd_pins irqs/dout] [get_bd_pins intc/intr]
connect_bd_net [get_bd_pins intc/irq] [get_bd_pins ps/pl_ps_irq0]

# One clock and one reset for everything
connect_bd_net [get_bd_pins ps/pl_resetn0] [get_bd_pins rst/ext_reset_in]
connect_bd_net [get_bd_pins ps/pl_clk0] \
    [get_bd_pins ps/maxihpm0_fpd_aclk] [get_bd_pins ps/saxihp0_fpd_aclk] \
    [get_bd_pins rst/slowest_sync_clk] [get_bd_pins accel/aclk] \
    [get_bd_pins ctrl_sc/aclk] [get_bd_pins mem_sc/aclk] [get_bd_pins intc/s_axi_aclk] \
    [get_bd_pins dma/s_axi_lite_aclk] [get_bd_pins dma/m_axi_mm2s_aclk] [get_bd_pins dma/m_axi_s2mm_aclk] \
    [get_bd_pins dma_spill/s_axi_lite_aclk] [get_bd_pins dma_spill/m_axi_s2mm_aclk]
connect_bd_net [get_bd_pins rst/peripheral_aresetn] \
    [get_bd_pins accel/aresetn] [get_bd_pins ctrl_sc/aresetn] [get_bd_pins mem_sc/aresetn] \
    [get_bd_pins intc/s_axi_aresetn] [get_bd_pins dma/axi_resetn] [get_bd_pins dma_spill/axi_resetn]

assign_bd_address
validate_bd_design
save_bd_design

foreach seg [get_bd_addr_segs -of_objects [get_bd_addr_spaces ps/Data]] {
    puts "CHECK ADDRESS $seg [get_property OFFSET $seg] [get_property RANGE $seg]"
}
puts "CHECK CLOCK [get_property CONFIG.FREQ_HZ [get_bd_pins ps/pl_clk0]] Hz"

set bd [get_files bcnn.bd]
make_wrapper -files $bd -top -import
set_property top bcnn_wrapper [get_filesets sources_1]
update_compile_order -fileset sources_1
if {$design_only} { exit }

#------------------------------------------------------------------------------
# Synthesis, place and route, bitstream
#------------------------------------------------------------------------------
set_property strategy Performance_ExplorePostRoutePhysOpt [get_runs impl_1]
launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} {
    error "Build failed: [get_property STATUS [get_runs synth_1]] / [get_property STATUS [get_runs impl_1]]"
}

open_run impl_1
set out $proj_dir/reports
file mkdir $out
report_timing_summary -max_paths 10 -file $out/timing_summary.rpt
report_utilization -file $out/utilization.rpt
report_utilization -hierarchical -hierarchical_depth 3 -file $out/utilization_hier.rpt
report_power -file $out/power.rpt
report_route_status -file $out/route_status.rpt
report_clocks -file $out/clocks.rpt

set wns [get_property SLACK [get_timing_paths -setup -max_paths 1]]
set whs [get_property SLACK [get_timing_paths -hold -max_paths 1]]
puts "CHECK WNS $wns ns"
puts "CHECK WHS $whs ns"
if {$wns < 0 || $whs < 0} {
    error "Timing is not met. The bitstream was not copied to board/."
}

# PYNQ needs both files, with the same name
file mkdir board
file copy -force [glob $proj_dir/bcnn.runs/impl_1/bcnn_wrapper.bit] board/bcnn.bit
file copy -force [glob $proj_dir/bcnn.gen/sources_1/bd/bcnn/hw_handoff/bcnn.hwh] board/bcnn.hwh
puts "CHECK DONE board/bcnn.bit and board/bcnn.hwh"
