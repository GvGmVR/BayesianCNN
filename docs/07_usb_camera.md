# 07. The real camera

31 December 2026. An e-con See3CAM_CU30 on the USB port of the PYNQ-ZU, handled by the ARM. No change to the Verilog, the block design or the bitstream.

**Status:** written and tested with a simulated camera on a computer. Not yet tested with the real camera and the board.

## 1. The way of a picture

| Step | Where | What happens |
|---|---|---|
| 1 | Camera | Exposes the picture and sends it over USB |
| 2 | USB controller of the processor (PS) | Its own DMA writes the data into DDR memory. The FPGA part is not involved |
| 3 | Linux (`uvcvideo`, V4L2) | Collects the data into a complete frame, `/dev/video0` |
| 4 | ARM, OpenCV | Converts the frame to colour pixels |
| 5 | ARM, `prepare_frame()` | Grey, resize to 320×240, 200×200 crop from the middle of the bottom edge |
| 6 | ARM, `run_image()` | Translates each pixel to the 8-bit input value and writes it into the input buffer in DDR |
| 7 | AXI DMA in the FPGA part | Reads the input buffer and streams it into the accelerator's cache |
| 8 | Accelerator, ARM | All layers, 16 samples, then steering, collision and uncertainty |

The camera does not write into block RAM directly. Steps 6 to 8 are the same as in document 05.

## 2. Files

| File | Content |
|---|---|
| `board/bcnn_camera.py` | Lists cameras and modes, reads frames, prepares them, measures the times, draws the live view |
| `board/dronet_camera.ipynb` | Camera check, one picture, live view, times |

## 3. Design choices

- **Same image preparation as DroNet's training.** `prepare_frame()` follows `load_img` in DroNet's `img_utils.py`: first grey, then resize, then crop.
- **640×480 without compression, if the camera has it.** It has the same 4:3 shape as 320×240, so nothing is squashed, and it needs little work. A 16:9 picture is cut to 4:3 first.
- **Full brightness range.** The camera's UYVY format already has a grey channel, but usually with values from 16 to 235. DroNet was trained on 0 to 255. OpenCV's conversion to colour stretches the range, so that conversion is used instead of taking the channel directly.
- **Always the newest picture.** A background thread reads the camera, and older pictures are thrown away. A slow live view therefore cannot build up a delay.
- **Honest delay.** Linux notes the time when the first data of a frame arrives. "Camera to result" starts there. The exposure before that is not included.

## 4. First checks on the board

Cell 1 of the notebook does these checks. In a terminal, the same can be seen with:

| Question | Command |
|---|---|
| Is the camera on the USB bus? | `lsusb` |
| Did Linux make a video device? | `ls /dev/video*` |
| Which modes does it have? | `v4l2-ctl -d /dev/video0 --list-formats-ext` (package `v4l-utils`) |

An older manual of the camera lists 640×480 UYVY at 30 frames per second on USB 2, and larger pictures on USB 3. Newer versions can be faster. The list from the board decides.

## 5. Tests so far

- `prepare_frame()` gives exactly the same pixels as DroNet's own function, for three 4:3 picture sizes.
- The whole notebook ran with a simulated camera of 30 pictures per second and a stand-in for the accelerator. Every picture was processed, and an unplugged camera gives a clear message.
- The Linux structure sizes and call numbers for the mode list were compared with the Linux headers, also for the board's processor type.

## 6. What to expect, and what can go wrong

- The camera's frame rate sets the speed. The network needs 8.6 ms per picture, and a camera with 30 pictures per second gives one every 33 ms.
- The camera's standard lens sees 96° horizontally, according to the maker. This is a wide view, so objects look smaller and further away than with a narrower lens. The effect on DroNet is not known yet.
- The network has not been trained indoors, and it misses people at a distance (document 06). No motor should follow it yet.

## 7. A camera directly on the FPGA part, later

The board also has a MIPI CSI connector (two data lanes) that goes to the FPGA part. This path would need another camera and a new bitstream with a MIPI receiver, colour conversion, a scaler with crop and a video DMA, plus control of the sensor over I2C. The pictures would still go through DDR memory in the usual design. It would take work off the ARM and could remove some delay. It only makes sense if the measured USB delay is too long for the car.
