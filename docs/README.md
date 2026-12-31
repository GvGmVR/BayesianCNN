# Project documents

One numbered document per round of work, so the history of the design can be followed together with the commits.

| Document | Covers | Commits |
|---|---|---|
| [01_project_specification.md](01_project_specification.md) | The project and its implementation as they stood before the AXI round | up to `e56ed39` |
| [02_axi_dsp_timing_round.md](02_axi_dsp_timing_round.md) | DroNet sizes as defaults, multipliers in DSPs, weights in UltraRAM, pipelined early-exit check, AXI wrapper | `278753b` to `ca20413` |
| [03_board_bring_up.md](03_board_bring_up.md) | Block design with processor and DMA, bitstream, Python driver, test notebook, and the guide for the first board test | `5f7fed6` |
| [04_one_image_through_dronet.md](04_one_image_through_dronet.md) | First board results, one image through all layers, the published DroNet weights in 8 bits | `af1ff1c` |
| [05_dronet_on_the_board.md](05_dronet_on_the_board.md) | Results of the real DroNet on the board, what does not work yet, and a faster driver | after `af1ff1c` |
| [06_finetuned_weights.md](06_finetuned_weights.md) | DroNet trained further for whole-filter dropout, results on the board, what is still missed | after `af1ff1c` |
| [07_usb_camera.md](07_usb_camera.md) | The See3CAM_CU30 on the USB port: way of a picture, preparation, live notebook | after `8d2955e` |

Vivado results after place and route, with timing, size and power, are in [vivado_reports/](../vivado_reports/README.md).

`documentation.md` in the repository root is the module-by-module reference and always describes the current code. The numbered documents are not rewritten later: each one records what was true when its round ended.

**For the next round:** copy the headings of document 02 into `08_<topic>.md`, and add a row to the table above.
