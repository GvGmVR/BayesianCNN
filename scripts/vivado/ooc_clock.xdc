# 100 MHz clock for the out-of-context synthesis check of bcnn_axi_top.
# Do not add this file to a block design: there the clock comes from the Zynq block.
create_clock -name aclk -period 10.000 [get_ports aclk]
