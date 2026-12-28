# 03. The complete design for the PYNQ-ZU

What was added after commit `a59c374`, 28 December 2026, and how to run the first test on the board. No Verilog was changed in this round. Timing, size and power of this design are in [vivado_reports/02_full_design_bitstream.md](../vivado_reports/02_full_design_bitstream.md).

## 1. What was added

| File | Purpose |
|---|---|
| `scripts/vivado/build_block_design.tcl` | Builds everything from the RTL to the bitstream with one command |
| `board/bcnn.bit` | The bitstream: configures the chip |
| `board/bcnn.hwh` | The hardware description: tells PYNQ which blocks exist and at which address |
| `board/bcnn_driver.py` | Python driver for the accelerator |
| `board/bcnn_test.ipynb` | Jupyter notebook with the first board test |
| `board/dronet_mini.npz`, `board/dronet_full.npz` | Test networks with their expected results |
| `scripts/export_board_data.py` | Makes the `.npz` files from the output of `dronet_golden.py` |

## 2. The block design

The accelerator cannot reach the memory by itself, and the ARM processor cannot reach the accelerator by itself. The block design connects them.

```
              control (settings, start, results)
  ARM ──── SmartConnect ──┬── accelerator registers
                          ├── DMA registers
                          ├── spill DMA registers
                          └── interrupt controller

              data (weights, images, layer outputs)
  DDR ──── SmartConnect ──┬── DMA ──────── accelerator input
  memory   (HP0 port)     ├── DMA ──────── accelerator layer outputs
                          └── spill DMA ── cache lines from U-Tagging
```

| Block | Where it comes from | What it does |
|---|---|---|
| `ps` | Vivado IP, with the settings of the PYNQ-ZU board file | ARM processor, DDR memory, 100 MHz clock |
| `accel` | **Our Verilog**, `bcnn_axi_top` | The accelerator |
| `dma` | Vivado IP, AXI DMA | Copies data between DDR memory and the accelerator, 16 bytes per clock cycle |
| `dma_spill` | Vivado IP, AXI DMA | Copies cache lines to memory when U-Tagging moves them out |
| `ctrl_sc`, `mem_sc` | Vivado IP, SmartConnect | Connect several blocks to one port |
| `rst` | Vivado IP | Clean reset for all blocks |
| `intc`, `irqs` | Vivado IP | Collect the interrupts for the ARM |

Every block except `accel` comes with Vivado. Nothing was downloaded.

| Block | Address for the ARM |
|---|---|
| `accel` | `0xA000_0000` (4 KB) |
| `dma` | `0xA001_0000` |
| `dma_spill` | `0xA002_0000` |
| `intc` | `0xA003_0000` |

## 3. First test on the board

### 3.1 Switch on and connect

1. Put the SD card with the PYNQ image into the board, and set the boot switch to SD.
2. Connect the board to the computer with the USB cable, connect the power supply and switch it on. Starting takes about a minute.
3. Open `http://192.168.3.1:9090` in a browser. This is PYNQ's usual address over USB. With a network cable, use the board's own IP address instead. The password is usually `xilinx`.

### 3.2 Copy the files

1. In Jupyter, make a new folder, for example `bcnn`, and open it.
2. Click **Upload** and choose these six files from the `board/` folder of the repository: `bcnn.bit`, `bcnn.hwh`, `bcnn_driver.py`, `bcnn_test.ipynb`, `dronet_mini.npz`, `dronet_full.npz`.

`bcnn.bit` and `bcnn.hwh` must stay together and keep the same name, because PYNQ finds the second file through the name of the first.

### 3.3 Run the notebook

Open `bcnn_test.ipynb` and run the cells from top to bottom.

| Step | Good result | If not |
|---|---|---|
| 1. Files | All five are `found` | Upload the missing file |
| 2. Load the bitstream | `accel`, `dma` and `dma_spill` are listed, clock 100 MHz | Check that `.bit` and `.hwh` come from the same build |
| 3. Read a register | `ID = 0x00011010` | The ARM does not reach the accelerator. Stop here and report it |
| 4. Small network | Five times PASS | The message names the first wrong layer |
| 5. With UMPS and U-Tagging | Five times PASS | As in step 4 |
| 6. Full 200×200 network, 20 runs | PASS, and all 20 runs correct | As in step 4 |
| 7. Cycles per layer | A table | Optional |

If a cell stops with an error, run step 2 again. It loads the bitstream again and resets everything.

Save the notebook afterwards (File, then Download). The outputs in it are the first measurements on real hardware.

## 4. What the test shows, and what it does not

- It shows that the ARM, the DMA and the accelerator work together, and that the chip calculates every byte exactly like the Python model.
- **The weights and images are random numbers.** The network is not trained, so the result is not a steering command.
- **The time in step 6 is not the frame rate of the car.** All layer inputs are prepared beforehand and sent in one go. With a real image, the ARM has to turn each layer's output into the next layer's input, which costs extra time.
- **The spill DMA will not move data in this test.** The cache has 512 lines and DroNet needs at most 392 of them, so U-Tagging has no reason to move lines to memory.

## 5. How the driver works

`load_network()` writes the layer descriptions, scales, biases and settings into registers, and sends the weights through the DMA. This is needed once per network.

`run()` does one inference:

1. Load the random seed and empty the output buffers.
2. Tell the DMA where the first layer output has to go.
3. Start the accelerator, and send the inputs.
4. After every layer, tell the DMA where the next layer output has to go. If Python is late, the accelerator waits. This costs time, but no data is lost.
5. When the accelerator reports that it is finished, read the mean, variance and cycle counters.

The driver asks for the status again and again (polling). The interrupts are connected in the hardware, but not used yet.

## 6. Build it again

From the repository root, after every change in the RTL:

```
E:\Xilinx\Vivado\2024.1\bin\vivado.bat -mode batch -source scripts/vivado/build_block_design.tcl
```

It replaces `board/bcnn.bit` and `board/bcnn.hwh`, but only if the timing is met. The Vivado project is in `sim/bd/bcnn.xpr`, which git ignores. Open it in Vivado to look at the block design as a drawing.

The test data are made with:

```
python scripts/dronet_golden.py --preset mini --out sim/dronet_mini
python scripts/export_board_data.py sim/dronet_mini board/dronet_mini.npz
python scripts/dronet_golden.py --preset full --strip-rows 10 --out sim/dronet_full
python scripts/export_board_data.py sim/dronet_full board/dronet_full.npz
```

## 7. Checks before the board

The driver ran in a simulation together with the real Verilog of the accelerator, with the same memory sizes as on the chip. The DMA control code of PYNQ 3.0.1 ran unchanged. The DMA block itself, the memory and the processor were replaced by simple models.

| Test | Result |
|---|---|
| Small network, two runs after each other | All output bytes, mean and variance correct |
| Small network with UMPS and U-Tagging | Correct |
| Small network with UMPS and early exit switched on | Correct. The exit condition was not reached, so all 4 samples ran |
| Small network with a cache of only 16 lines, two runs | Correct, 16 lines went to memory and back through the spill DMA |
| Full 200×200 network | Correct, 652,523 clock cycles, which is 6.5 ms at 100 MHz |
| One wrong byte in the expected data | Reported as FAIL, with the right layer |
| Inputs that are too short | The driver stops with a clear message instead of hanging, and asks to load the bitstream again |

**Not tested yet:** Vivado's own DMA block, the memory port, and the notebook on a real PYNQ system. The board test is the first time these run.

## 8. Next steps

1. Run the notebook on the board and note the measured times.
2. Write the part that turns each layer output into the next layer input, so that a real image can run through the network.
3. Train DroNet, convert it to 8 bits, and replace the random weights.
