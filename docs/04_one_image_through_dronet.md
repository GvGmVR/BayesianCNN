# 04. One image through all of DroNet

What changed after commit `5f7fed6`, 30 December 2026. One 200×200 image goes in, and steering, collision probability and their uncertainty come out. The Verilog and the bitstream did not change.

## 1. The first board test

The test from document 03 ran on the PYNQ-ZU (PYNQ 3.1.1) on 30 December 2026. Every check passed.

| Measured on the board | Result |
|---|---|
| Small network, also with UMPS and U-Tagging | Every byte correct |
| Full 200×200 network, 20 runs | Every byte correct in all runs |
| Time in the accelerator | 6.82 to 6.91 ms (simulation: 6.5 ms) |
| Time measured by Python | 8.00 to 8.11 ms |

In that test, the input of every layer was prepared beforehand and sent in one piece.

## 2. What was missing

The accelerator calculates one layer after another. It writes each layer's output to the DDR memory and expects the next layer's input from there. Somebody has to make that connection, and this is now done by the driver:

```
image ─► layer 1 in 10 strips ─► join and pool ─► layer 11 ─► ... ─► layer 20 ─► steering, collision
                                   (ARM)             each output goes straight back in
```

| Data | What has to be done | Who does it |
|---|---|---|
| Image to layer 1 | One pixel per beat of 16 bytes; strips overlap by a few rows | ARM writes the image once, the DMA reads each strip from the right place |
| Layer 1 to the next layer | Ten strips become one map; 3×3 pooling | ARM |
| All other layers | Nothing: the output already has the order of the next input | DMA alone, the ARM never touches the data |
| Padding, shortcuts, ReLU, dropout | | Accelerator |

The ARM joins and pools a strip while the accelerator already works on the next one. *Correction, 31 December:* on the board, this work was slower than the accelerator and made it wait. Document 05 has the measurements and the fix.

## 3. What was added

| File | Purpose |
|---|---|
| `board/bcnn_driver.py` | New function `run_image()`. The old functions still work |
| `board/dronet_image.ipynb` | Notebook for this step |
| `board/dronet_real.npz` | The published DroNet weights in 8 bits, with 8 real test images |
| `scripts/convert_dronet_weights.py` | Makes `dronet_real.npz` from the published weights |
| `board/DRONET_LICENSES.txt` | Origin and licences of the weights and images |

`run_image()` reads the layer list from the layer descriptors, so it also works with other networks of this kind. It needs exactly one Bayesian layer.

## 4. The real DroNet weights

The weights come from the authors of DroNet and were converted to 8 bits, without new training. Two details of DroNet do not match the hardware:

- **Pooling.** DroNet uses 3×3 max pooling after layer 1, and the hardware has only 2×2. The ARM does the 3×3 pooling.
- **Dropout.** DroNet was trained with dropout of single values. The hardware switches off whole filters, as in the paper by Fan et al. The spread between the samples is therefore about twice as large (0.157 instead of 0.071 for steering, on 49 images). **The uncertainty must be calibrated before it is used for a decision.**

Accuracy without dropout, calculated in Python on labelled test images:

| | Steering error (RMSE), 5,279 images | Collision accuracy, 1,576 images |
|---|---|---|
| Original DroNet | 0.111 | 94.7% |
| **8 bits, 3×3 pooling on the ARM** | **0.112** | **94.1%** |
| Original weights with the hardware's 2×2 pooling | 0.126 | 91.6% |

The conversion used 49 images from the same test sets to choose the number ranges, so this is not a fully independent test. The accuracy with dropout has not been measured.

## 5. Tests in simulation

The driver ran together with the real Verilog, as in document 03. The DMA and the memory were simple models.

| Test | Result |
|---|---|
| Small network, image only | Every byte of every layer correct |
| Full network with random weights, image only | Every byte of every layer correct |
| Real weights, 8 images, 16 samples each | Mean and variance equal to the Python model for all 8 |
| Early exit, UMPS with U-Tagging | Correct |
| Old and new functions after each other | Correct |

One image with the real weights takes 663,290 clock cycles, or 6.6 ms, and 0.07 ms of that is waiting for inputs. The simulation does not include the time the ARM needs for its own work. **The real time per image has to be measured on the board**, and the notebook does that.

## 6. How to run it

No Vivado is needed, and the steps are the same on every computer.

1. Get the files: `git pull` on the branch `dronet-rtl`.
2. Connect the board and open `http://192.168.3.1:9090`.
3. Go to the folder that you used for the first test. `bcnn.bit`, `bcnn.hwh` and `dronet_full.npz` are already there.
4. Upload from `board/`: `bcnn_driver.py` (confirm that it replaces the old one), `dronet_real.npz` and `dronet_image.ipynb`.
5. If another notebook is still open, choose Kernel, then Shutdown in it. Two notebooks must not use the accelerator at the same time.
6. Open `dronet_image.ipynb` and run the cells from top to bottom.

| Step | Good result |
|---|---|
| 2. Test network | Five times PASS |
| 3. Trained DroNet | `exact` is True for all 8 images |
| 4. Time | The time per image and its parts |

## 7. A possible change in the hardware

3×3 pooling in the accelerator would remove the only calculation left on the ARM. Whether this is worth a new bitstream depends on the times from step 4, so nothing was changed yet.

## 8. Next steps

1. Run the notebook on the board and note the times.
2. Connect the camera.
3. Calibrate the uncertainty.
