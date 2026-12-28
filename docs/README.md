# Project documents

One numbered document per round of work, so the history of the design can be followed together with the commits.

| Document | Covers | Commits |
|---|---|---|
| [01_project_specification.md](01_project_specification.md) | The project and its implementation as they stood before the AXI round | up to `e56ed39` |
| [02_axi_dsp_timing_round.md](02_axi_dsp_timing_round.md) | DroNet sizes as defaults, multipliers in DSPs, weights in UltraRAM, pipelined early-exit check, AXI wrapper | `278753b` to `ca20413` |

Vivado results after place and route, with timing, size and power, are in [vivado_reports/](../vivado_reports/README.md).

`documentation.md` in the repository root is the module-by-module reference and always describes the current code. The numbered documents are not rewritten later: each one records what was true when its round ended.

**For the next round:** copy the headings of document 02 into `03_<topic>.md`, and add a row to the table above.
