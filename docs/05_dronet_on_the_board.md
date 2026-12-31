# 05. DroNet on the board, and a faster driver

31 December 2026. Board run by Claudius with `board/dronet_image.ipynb`, commit `af1ff1c`, PYNQ image 3.1.1, `bcnn.bit` from commit `5f7fed6`, 100 MHz.

## 1. Goal

The final goal is a small camera car that drives with DroNet on our own accelerator, and that knows when it is unsure. The goal of this step was smaller: one 200×200 image goes in, all layers run without prepared inputs, and steering, collision probability and uncertainty come out, on the real board and with the real weights.

## 2. Summary

| Question | Answer |
|---|---|
| Does the chip calculate correctly? | **Yes.** All layer outputs are correct for the test network, and mean and variance are exact for all 8 real images |
| Does one image run through all layers by itself? | **Yes** |
| Is it fast enough? | **Yes.** 8.64 ms per image with the faster driver, 116 images per second without the camera. The first driver took 14.01 ms |
| Is steering plausible? | **Yes.** It is close to the original DroNet for most of the 8 images |
| Can the car trust the collision value? | **Not yet.** DroNet misses a person who stands a few steps away, and has not been trained indoors |
| Can the car trust the uncertainty? | **No.** This is the main thing that failed |

## 3. What is achieved

### 3.1 Correct on the chip

- Test network with random weights, only the image goes in: output beats, packet lengths, all layer outputs, mean and variance PASS.
- Published DroNet weights in 8 bits, 8 real images, 16 Monte Carlo samples: `exact` is True for all 8.

| Image | Steering, board | Steering, original | Collision, board | Collision, original | True label |
|---|---|---|---|---|---|
| 0 | -0.163 ± 0.127 | -0.076 | 0.004 ± 0.010 | 0.000 | no collision label |
| 1 | -0.028 ± 0.044 | +0.003 | 0.090 ± 0.138 | 0.028 | no collision label |
| 2 | +0.030 ± 0.041 | +0.045 | 0.211 ± 0.258 | 0.048 | no collision label |
| 3 | -0.198 ± 0.261 | -0.197 | 0.237 ± 0.326 | 0.162 | clear |
| 4 | +0.106 ± 0.153 | +0.125 | 0.126 ± 0.207 | 0.015 | clear |
| 5 | -0.506 ± 0.209 | -0.339 | 0.007 ± 0.016 | 0.000 | clear |
| 6 | +0.720 ± 0.422 | +0.744 | 0.241 ± 0.368 | 0.000 | clear |
| 7, person | +0.248 ± 0.175 | +0.239 | 0.231 ± 0.357 | 0.000 | **obstacle** |

"Original" is the Keras DroNet without dropout.

### 3.2 Time per image with the first driver (median of 50)

| Part | Time |
|---|---|
| **Whole image** | **14.01 ms** (slowest 14.70) |
| ARM writes the image into memory | 1.36 ms |
| All layers | 11.72 ms |
| - accelerator, from start to finish | 10.62 ms |
| - of that, waiting for a layer input | 1.77 ms |
| - ARM joins and pools layer 1, partly at the same time | 6.66 ms |
| ARM reads the results | 0.93 ms |

## 4. What failed or is not good enough

### 4.1 The person gets the same collision value as the empty road

Images 6 (empty road) and 7 (person) both show about 0.24. **This is not a hardware error.** There are two separate causes.

**Cause 1: DroNet itself misses this person.** The original network gives 0.00006 for image 7. The same video shows that it reacts once the person is a little closer:

| Frame of the video | Label | DroNet in 8 bits, no dropout |
|---|---|---|
| 180, empty road | clear | 0.0000 |
| 192, person appears | obstacle | 0.0000 |
| 195, image 7 | obstacle | 0.0003 |
| 198 | obstacle | 0.0891 |
| 201 | obstacle | 0.9308 |
| 204 to 225, person fills more of the image | obstacle | 0.996 to 1.000 (every third frame checked) |

**Cause 2: our dropout adds about 0.2 to both images.** Without dropout, both would be 0.000. With whole filters switched off, a few of the 16 samples say "collision", and they pull up the average:

- Image 6: 5 of 16 samples are above 0.5.
- Image 7: 4 of 16 samples are above 0.5.

Dropout of single values, as in DroNet's training, gives 0.000 for image 6 and 0.002 for image 7.

### 4.2 The uncertainty does not do its job

A useful uncertainty is high when the network is wrong and low when it is right. Checked with the integer model in Python on all 1,576 labelled collision images (353 with an obstacle), threshold 0.5:

| | No dropout | Whole filters, 16 samples (our hardware) | Single values, 16 samples (as trained) |
|---|---|---|---|
| Correct decisions | 94.9% | 95.1% | 94.9% |
| Obstacles found | 88.4% | 89.2% | 89.2% |
| False alarms | 3.3% | 3.3% | 3.5% |
| Average collision value, clear road | 0.038 | **0.110** | 0.040 |
| Average spread, clear road | - | **0.178** | 0.017 |
| Average spread, obstacle | - | 0.127 | 0.042 |
| How well the spread finds wrong answers (0.5 = guessing, 1 = perfect) | - | **0.76** | **0.92** |

- **The yes/no decision is not harmed** by our dropout.
- **The spread is harmed.** It is larger on clear roads than in front of obstacles, and it finds wrong answers much less well.
- More samples do not help: 64 samples give the same picture.
- Steering spread is about twice as large as with dropout of single values (0.157 against 0.071, median of 49 images).

### 4.3 The indoor photo

The photo shows a room with a cupboard. The board gave steering +0.193 ± 0.088 and collision 0.226 ± 0.331.

- The collision value is about the same as for the empty road and the person, so it says very little.
- The photo was taken back out of the notebook PDF and run through the integer model. Without dropout, the collision value is 0.03 to 0.05. DroNet therefore sees no danger. The cupboard is some distance away, so this is not proven wrong, but one photo is no proof that it works indoors.
- DroNet was trained on streets. Indoor pictures from the car are needed to judge and to retrain it.

### 4.4 The ARM slows down the accelerator

The accelerator needed 6.63 ms in simulation and 10.62 ms on the board. The main reason is the ARM's work on layer 1. It takes about 0.67 ms per strip, while the accelerator needs only 0.50 ms per strip. So the accelerator has to wait. The notebook and document 04 said that this work adds no time. That was wrong and is corrected. Section 7 describes the fix.

## 5. Not tested yet

- Camera, motors, and the time from camera to motor.
- Real power on the board. 3.6 W for the whole chip is Vivado's estimate.
- Accuracy on the board for a whole data set. The accuracy figures come from the integer model in Python. It gives exactly the board's mean values for the 8 images.
- U-Tagging moving lines to memory, because DroNet's cache lines fit on the chip.
- UMPS, U-Tagging and early exit with the real weights on the board. UMPS and U-Tagging passed in simulation.

## 6. Technical data

| | |
|---|---|
| Network | DroNet, 20 hardware layers (layer 1 in ten strips), last layer Bayesian (B = 1), S = 16 |
| Weights | uzh-rpg/rpg_public_dronet, 8 bits, 16-bit scale and integer bias per filter, 1,638 of 2,048 words per bank |
| Accuracy of the 8-bit conversion, no dropout | Steering RMSE 0.112 (original 0.111); collision 94.1% (original 94.7%). Section 4.2 uses a slightly different image crop, so its 94.9% differs |
| Output scales | Steering 0.0118 per step, collision logit 0.1368 per step |
| Dropout | 50%, one random bit for each of the 128 filters of layer 19, values doubled |
| Hardware | PC = PF = 16, 100 MHz, WNS +1.201 ns, LUT 25.5%, DSP 23.6%, block RAM 58.3%, UltraRAM 53.1% |
| On the ARM | Write the image, join the strips, 3×3 max pooling after layer 1 (hardware has 2×2), sigmoid |
| Images | Udacity HMB_3 (0 to 2), Zurich bicycle set DSCN2571 (3 to 7) |

## 7. The faster driver

Added after the board run above. The Verilog and the bitstream did not change.

| Before | Now |
|---|---|
| Joined and pooled a strip first, then sent the next one | Sends first, and joins when there is nothing more urgent |
| One buffer for all ten strips. PYNQ syncs whole buffers between cache and memory, so each strip synced all ten | One buffer per strip |
| Pooling in numpy | Pooling in C, in `board/bcnn_fast.c` |
| Writing the image in numpy, followed by a sync | Writing the image in C into memory without cache |
| DMA registers through PYNQ's `read` and `write` | Direct access to the same registers |

The driver compiles `bcnn_fast.c` with `gcc` on the board when it is imported. If that is not possible, it says so and uses numpy.

**Checked before the board:**

- C and numpy give the same result as a simple reference, for five map sizes, with and without pooling.
- The C file was also compiled for the processor type of the board and gave the right result in an emulator.
- With the real Verilog in simulation: the full test network is correct in every layer. Mean and variance are exact for all 8 real images, for images 6 and 7 with UMPS and U-Tagging on. Early exit is correct too.

**Result on the board, 31 December (median of 50 images):**

| Part | First driver | Faster driver |
|---|---|---|
| **Whole image** | 14.01 ms (slowest 14.70) | **8.64 ms** (slowest 9.18) |
| ARM writes the image into memory | 1.36 ms | 0.35 ms |
| All layers | 11.72 ms | 7.44 ms |
| - accelerator, from start to finish | 10.62 ms | 7.17 ms |
| - of that, waiting for a layer input | 1.77 ms | 0.57 ms |
| - ARM joins and pools layer 1, partly at the same time | 6.66 ms | 2.30 ms |
| ARM reads the results | 0.93 ms | 0.84 ms |
| Images per second | 71 | 116 |

All layers of the test network PASS, and mean and variance are exact for all 8 real images. The ARM now needs about 0.23 ms per strip, less than the 0.50 ms of the accelerator. The accelerator takes 7.17 ms, against 6.63 ms in simulation. Almost all of the difference is waiting for layer inputs.

3×3 pooling in the Verilog is therefore not needed for speed. It would save at most part of the remaining 0.57 ms of waiting, and the extra rows would cost the accelerator about 0.45 ms.

## 8. Next steps

1. Retrain DroNet with whole-filter dropout, so that the uncertainty becomes useful (section 4.2).
2. Add indoor pictures, first from public datasets.
3. Connect the camera and measure the time from camera to steering value.
