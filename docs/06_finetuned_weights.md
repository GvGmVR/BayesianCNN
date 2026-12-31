# 06. Fine-tuned DroNet weights

31 December 2026. Board run by Claudius with `board/dronet_image.ipynb`, the faster driver, PYNQ image 3.1.1, `bcnn.bit` from commit `5f7fed6` (unchanged), 100 MHz. Weights: `dronet_finetuned.npz`, sha256 `55b416d7…b3aa`.

## 1. Goal

The final goal is a small camera car that drives with DroNet on our own accelerator, and that knows when it is unsure. The goal of this step: replace the published weights with weights that were trained for our whole-filter dropout, and check on the real board that the uncertainty becomes useful.

## 2. Summary

| Question | Answer |
|---|---|
| Does the chip calculate correctly with the new weights? | **Yes.** Mean and variance are exact for all 8 images, and all layers of the test network PASS |
| Is the speed the same? | **Yes.** 8.63 ms per image, 116 images per second without the camera |
| Is the uncertainty better? | **Yes, clearly.** On the board, the collision uncertainty of the empty road (image 6) fell from 0.368 to 0.084 |
| Does it find obstacles as well as before? | **No, slightly worse.** 86.7% instead of 89.8% of the labelled obstacles, at threshold 0.5 |
| Does it see the person in image 7? | **No.** 0.009 ± 0.025, so it is wrong and confident |
| Is it proven indoors? | **No.** One photo without a label is no proof |

## 3. What is achieved

### 3.1 Board results, published against fine-tuned weights

Same images, same random masks, 16 Monte Carlo samples. `exact` is True for all 8 images with both files.

| Image | Steering, published | Steering, fine-tuned | Collision, published | Collision, fine-tuned | True label |
|---|---|---|---|---|---|
| 0 | -0.163 ± 0.127 | -0.063 ± 0.047 | 0.004 ± 0.010 | 0.001 ± 0.003 | no collision label |
| 1 | -0.028 ± 0.044 | +0.045 ± 0.025 | 0.090 ± 0.138 | 0.019 ± 0.019 | no collision label |
| 2 | +0.030 ± 0.041 | +0.042 ± 0.042 | 0.211 ± 0.258 | 0.069 ± 0.024 | no collision label |
| 3 | -0.198 ± 0.261 | -0.127 ± 0.040 | 0.237 ± 0.326 | 0.093 ± 0.037 | clear |
| 4 | +0.106 ± 0.153 | +0.076 ± 0.043 | 0.126 ± 0.207 | 0.046 ± 0.036 | clear |
| 5 | -0.506 ± 0.209 | -0.325 ± 0.163 | 0.007 ± 0.016 | 0.004 ± 0.008 | clear |
| 6 | +0.720 ± 0.422 | +0.704 ± 0.216 | 0.241 ± 0.368 | 0.024 ± 0.084 | clear |
| 7, person | +0.248 ± 0.175 | +0.161 ± 0.092 | 0.231 ± 0.357 | 0.009 ± 0.025 | **obstacle** |

The false collision values of about 0.2 on clear roads are gone. The mean values are now close to the same network without dropout, which is what dropout should do.

### 3.2 Time per image on the board (median of 50)

| Part | First driver | Faster driver, published weights | Faster driver, fine-tuned weights |
|---|---|---|---|
| **Whole image** | 14.01 ms | 8.64 ms | **8.63 ms** (slowest 9.17) |
| ARM writes the image into memory | 1.36 ms | 0.35 ms | 0.35 ms |
| All layers | 11.72 ms | 7.44 ms | 7.44 ms |
| - accelerator, from start to finish | 10.62 ms | 7.17 ms | 7.16 ms |
| - of that, waiting for a layer input | 1.77 ms | 0.57 ms | 0.56 ms |
| - ARM joins and pools layer 1, partly at the same time | 6.66 ms | 2.30 ms | 2.31 ms |
| ARM reads the results | 0.93 ms | 0.84 ms | 0.84 ms |
| Images per second | 71 | 116 | 116 |

### 3.3 Quality on the labelled data sets

8-bit integer model in Python, whole-filter dropout, 16 samples. 1,576 collision images, 353 of them with an obstacle, and 5,279 steering images.

| | Published | Fine-tuned |
|---|---|---|
| Average spread, clear road (lower is better) | 0.170 | **0.040** |
| Average spread, obstacle | 0.123 | 0.083 |
| How well the spread finds wrong answers (0.5 = guessing, 1 = perfect) | 0.77 | **0.87** |
| Correct decisions | **95.1%** | 94.7% |
| Obstacles found | **89.8%** (317) | 86.7% (306) |
| False alarms | 3.4% | **2.9%** |
| Steering error (RMSE) | 0.1163 | **0.1135** |
| Steering spread, median | 0.105 | **0.055** |

The collision part was repeated separately for the fine-tuned weights with a second script and other random masks: spread 0.041 on clear roads, 0.87 for finding wrong answers, 94.5% correct, 85.8% of obstacles found. So the result holds, and one run varies by about one percentage point. The spread is now also larger in front of obstacles than on clear roads. Before, it was the other way round.

## 4. What failed or is not good enough

### 4.1 The person is still missed

The reason is not the hardware. The published DroNet was the teacher in the fine-tune, and it misses this person too. The new network does react when the person comes closer, in the same video (integer model, 4,000 samples):

| Frame | Label | Published weights | Fine-tuned weights |
|---|---|---|---|
| 180, empty road | clear | 0.102 ± 0.237 | 0.016 ± 0.063 |
| 195, image 7 | obstacle | 0.222 ± 0.385 | 0.051 ± 0.116 |
| 198 | obstacle | 0.390 ± 0.422 | 0.170 ± 0.214 |
| 201 | obstacle | 0.651 ± 0.419 | 0.538 ± 0.351 |
| 210 | obstacle | 0.863 ± 0.289 | 0.821 ± 0.202 |
| 225 | obstacle | 0.961 ± 0.080 | 0.942 ± 0.088 |

Both cross 0.5 at frame 201, of the frames checked (every third).

### 4.2 Fewer obstacles found

At the threshold 0.5, the fine-tuned network misses about 11 more of the 353 obstacles. Lowering the threshold gets obstacles back and costs false alarms. No new training is needed for that:

| "Collision" if the value is above | Published: found / false alarms | Fine-tuned: found / false alarms |
|---|---|---|
| 0.5 | 89.2% / 3.3% | 85.8% / 3.0% |
| 0.4 | 91.5% / 4.7% | 87.0% / 3.7% |
| 0.3 | 92.9% / 7.0% | 89.2% / 5.1% |
| 0.2 | 95.2% / 13.7% | 92.4% / 6.6% |

(Second script, one set of random masks.) At equal false alarms of 3.3%, the published weights still find more: 89% against 86%. So the fine-tune did cost some detection. A final threshold should be chosen on images from the car, not on this table.

### 4.3 The indoor photo

Same photo of the room with the cupboard. The board gave steering +0.162 ± 0.049 and collision 0.169 ± 0.080, against +0.168 ± 0.093 and 0.220 ± 0.326 with the published weights.

- The uncertainty is four times smaller, but nobody has labelled this photo, so we cannot say if 0.169 is right.
- The board draws new random masks for every photo, so a repeat gives slightly different values.
- The photo was also taken out of the notebook PDF and run through the integer model. This copy is not identical to the original. It gave 0.28 to 0.36, depending on how it was scaled. The value indoors is therefore sensitive to small changes in the image.

### 4.4 Limits of the training

- The DroNet authors' server did not answer, so their training set was not available. About 15,000 KITTI street photos were used, with the published DroNet's answers as labels. This copies its mistakes and adds no indoor knowledge.
- Only block 3 and the two output layers were trained.
- The labelled test sets were not used for training, but their results were seen when choosing between five versions. The choice is not fully blind.

## 5. Not tested yet

- Camera, motors, and the time from camera to motor.
- Real power on the board. 3.6 W for the whole chip is Vivado's estimate.
- A whole labelled data set on the board. Section 3.3 is from the Python model, which matches the board exactly on the 8 images.
- Labelled indoor images.
- UMPS, U-Tagging and early exit with real weights on the board. UMPS and U-Tagging passed in simulation with the published weights.

## 6. Technical data

| | |
|---|---|
| Network | DroNet, 20 hardware layers (layer 1 in ten strips), last layer Bayesian (B = 1), S = 16, dropout 50% per filter |
| Weight file | Same format, sizes and 8 images as `dronet_real.npz`. The driver and the bitstream did not change |
| Check before the board | All 8 images exact with the real Verilog in simulation, 6.63 ms in the accelerator |
| Hardware | PC = PF = 16, 100 MHz, WNS +1.201 ns, LUT 25.5%, DSP 23.6%, block RAM 58.3%, UltraRAM 53.1% |
| Licence | Fine-tuned weights: **non-commercial use only**, because KITTI is CC BY-NC-SA 3.0. Noted in `board/DRONET_LICENSES.txt` |
| Choose the weights | `WEIGHTS` in step 3 of the notebook |

## 7. Next steps

1. Train with labelled indoor data, which can address sections 4.1 to 4.3.
2. Choose the threshold for stopping on indoor images.
3. Connect the camera and measure the time from camera to steering value.
