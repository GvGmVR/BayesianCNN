# Out-of-context synthesis of the accelerator at 100 MHz for the PYNQ-ZU chip.
# It does not touch any Vivado project. Run from the repository root:
#   vivado -mode batch -source scripts/vivado/synth_check.tcl
# To check one module only, which is much faster, name it and its clock port:
#   vivado -mode batch -source scripts/vivado/synth_check.tcl -tclargs processing_engine clk
# Reports go to sim/vivado_synth/<module>/ (ignored by git).
# Every size comes from rtl/bcnn_pkg.vh, so no generics are needed.
set top bcnn_axi_top
set clk_port aclk
if {[llength $argv] == 2} { lassign $argv top clk_port }
set out sim/vivado_synth/$top
file mkdir $out

# 100 MHz clock, set before synthesis so that Vivado optimises for it
set f [open $out/clock.xdc w]
puts $f "create_clock -name $clk_port -period 10.000 \[get_ports $clk_port\]"
close $f

set f [open rtl/rtl_files.f r]
set sources {}
foreach line [split [read $f] "\n"] {
    set line [string trim $line]
    if {$line ne "" && [string index $line 0] ne "#"} { lappend sources $line }
}
close $f

read_verilog $sources
read_xdc -mode out_of_context $out/clock.xdc
synth_design -top $top -part xczu5eg-sfvc784-1-e -mode out_of_context \
    -include_dirs rtl -verilog_define SYNTHESIS

report_utilization -file $out/utilization.rpt
report_utilization -hierarchical -hierarchical_depth 4 -file $out/utilization_hier.rpt
report_timing_summary -max_paths 10 -file $out/timing_summary.rpt
report_ram_utilization -file $out/ram.rpt
write_checkpoint -force $out/${top}_synth.dcp

set wns [get_property SLACK [get_timing_paths -setup -max_paths 1]]
set whs [get_property SLACK [get_timing_paths -hold -max_paths 1]]
puts "CHECK WNS $wns ns at 100 MHz"
puts "CHECK WHS $whs ns"
puts "CHECK DSP [llength [get_cells -hier -filter {REF_NAME =~ DSP48E2}]]"
puts "CHECK URAM [llength [get_cells -hier -filter {REF_NAME =~ URAM288*}]]"
puts "CHECK LUT [llength [get_cells -hier -filter {REF_NAME =~ LUT*}]]"
