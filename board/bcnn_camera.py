"""USB camera for the DroNet accelerator (PYNQ, Linux V4L2, OpenCV).

    find_cameras()          what Linux sees on the USB ports
    Camera()                reads frames in the background, keeps the newest one
    prepare_frame(frame)    200 x 200 grey pixels, as in the DroNet training
    process(acc, camera)    newest frame through the accelerator, with all times

A frame goes: camera, USB, Linux driver, DDR memory, ARM (this file), the
input buffer in DDR, AXI DMA, accelerator. bcnn_driver.py does the last three.
"""
import fcntl
import glob
import os
import struct
import threading
import time

import cv2
import numpy as np

WIDTH, HEIGHT = 320, 240             # DroNet resizes every picture to this ...
CROP = 200                           # ... and keeps this square, bottom centre

# Linux V4L2 calls that list what a camera can do (linux/videodev2.h)
QUERYCAP, ENUM_FMT, ENUM_SIZES, ENUM_RATES = 0x80685600, 0xC0405602, 0xC02C564A, 0xC034564B
VIDEO_CAPTURE = 1
FORMATS = ("UYVY", "YUYV", "MJPG")   # that OpenCV can read, uncompressed first


def prepare_frame(frame):
    """Camera picture (height x width x 3, BGR) to the 200 x 200 grey input.

    Same steps and order as img_utils.load_img in DroNet's training code: grey,
    resize to 320 x 240, 200 x 200 crop from the middle of the bottom edge.
    Wider pictures (16:9) are first cut to 4:3, because the resize would squash
    them.
    """
    height, width = frame.shape[:2]
    if width * 3 > height * 4:
        keep = height * 4 // 3
        frame = frame[:, (width - keep) // 2:(width + keep) // 2]
    elif width * 3 < height * 4:
        frame = frame[height - width * 3 // 4:]
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    grey = cv2.resize(grey, (WIDTH, HEIGHT))
    left = (WIDTH - CROP) // 2
    return grey[HEIGHT - CROP:, left:left + CROP]


def _entries(handle, call, size, head):
    """All answers of a V4L2 "enumerate" call. head: bytes to send, with None
    as the place of the 32-bit index."""
    index = 0
    while True:
        data = bytearray(size)
        sent = b"".join(struct.pack("=I", index if h is None else h) for h in head)
        data[:len(sent)] = sent
        try:
            fcntl.ioctl(handle, call, data)
        except OSError:              # no more entries
            return
        yield data
        index += 1


def camera_modes(device):
    """List of (format, width, height, frames per second) of /dev/videoN."""
    modes = []
    with open(device, "rb", buffering=0) as handle:
        capability = bytearray(104)
        fcntl.ioctl(handle, QUERYCAP, capability)
        if not struct.unpack_from("=I", capability, 88)[0] & 1:
            return modes             # an extra node of the camera, without pictures
        for fmt in _entries(handle, ENUM_FMT, 64, (None, VIDEO_CAPTURE)):
            code = struct.unpack_from("=I", fmt, 44)[0]
            name = struct.pack("=I", code).decode("ascii", "replace")
            for size in _entries(handle, ENUM_SIZES, 44, (None, code)):
                kind, width, height = struct.unpack_from("=3I", size, 8)
                if kind != 1:        # only fixed sizes, which is what USB cameras have
                    continue
                rates = []
                for rate in _entries(handle, ENUM_RATES, 52, (None, code, width, height)):
                    kind, top, bottom = struct.unpack_from("=3I", rate, 16)
                    if kind == 1 and top:
                        rates.append(bottom / top)
                modes.append((name, width, height, max(rates, default=0.0)))
    return modes


def _read(path):
    try:
        with open(path) as handle:
            return handle.read().strip()
    except OSError:
        return ""


def find_cameras(show=True):
    """Lists the cameras. Returns [(device, modes)]."""
    cameras = []
    for node in sorted(glob.glob("/sys/class/video4linux/video*"),
                       key=lambda path: int(path.rsplit("video", 1)[1])):
        device = "/dev/" + os.path.basename(node)
        try:
            modes = camera_modes(device)
        except OSError as error:
            print("%s cannot be opened: %s" % (device, error))
            continue
        if not modes:
            continue
        cameras.append((device, modes))
        if show:
            speed = _read(node + "/device/../speed")
            print("%s: %s, USB speed %s Mbit/s" % (device, _read(node + "/name"), speed or "unknown"))
            if speed == "480":
                print("  The camera runs as USB 2, so fewer modes are fast. A USB 3 cable and port give 5000.")
            for mode in modes:
                print("  %s %5d x %-5d %5.1f frames per second" % mode)
    if show and not cameras:
        print("Linux shows no camera. USB devices it does see:")
        for path in sorted(glob.glob("/sys/bus/usb/devices/*/product")):
            print("  %s (%s Mbit/s)" % (_read(path), _read(os.path.dirname(path) + "/speed")))
        print("If the camera is in this list, the video driver is missing (try: modprobe uvcvideo).")
        print("If not, check the cable and use a USB host port, not the port that goes to your computer.")
    return cameras


def choose_mode(modes):
    """The mode that needs the least work and changes the picture the least:
    4:3 before 16:9, 30 frames per second or more, the smallest that is at
    least 320 x 240, uncompressed before MJPG."""
    usable = [m for m in modes if m[0] in FORMATS and m[1] >= WIDTH and m[2] >= HEIGHT]
    if not usable:
        raise RuntimeError("The camera has no mode that this code can use: %s" % (modes,))
    return min(usable, key=lambda m: (m[3] < 29, 3 * m[1] != 4 * m[2], m[1] * m[2],
                                      FORMATS.index(m[0]), -m[3]))


class Camera:
    """Reads the camera in the background, so that the newest frame is always
    ready and old frames never pile up.

    device: "/dev/video0", or None for the first camera.
    mode: (format, width, height, frames per second), or None to choose.
    """

    def __init__(self, device=None, mode=None):
        if device is None or mode is None:
            cameras = dict(find_cameras(show=False))
            if not cameras:
                raise RuntimeError("No camera found. find_cameras() shows what to check.")
            device = device or next(iter(cameras))
            mode = mode or choose_mode(cameras[device])
        self.device = device
        self.capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not self.capture.isOpened():
            raise RuntimeError("%s cannot be opened. Is another notebook still using it?" % device)
        name, width, height, rate = mode
        self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*name))
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if rate:
            self.capture.set(cv2.CAP_PROP_FPS, round(rate))
        code = int(self.capture.get(cv2.CAP_PROP_FOURCC)) & 0xFFFFFFFF
        self.mode = (struct.pack("=I", code).decode("ascii", "replace"),   # what we really got
                     int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                     self.capture.get(cv2.CAP_PROP_FPS))
        self.frames = 0                    # frames read so far
        self.kernel_time = True            # False if the camera gives no usable time
        self._newest = None
        self._used = 0
        self._error = None
        self._stop = False
        self._arrived = threading.Condition()
        self._thread = threading.Thread(target=self._read_frames, daemon=True)
        self._thread.start()

    def _read_frames(self):
        while not self._stop:
            good, frame = self.capture.read()
            ready = time.monotonic()
            # Linux notes when the first data of the frame arrived, on the same clock
            start = self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000 if good else 0
            with self._arrived:
                if good:
                    if not ready - 1 < start <= ready:
                        start, self.kernel_time = ready, False
                    self.frames += 1
                    self._newest = (frame, start, ready)
                elif not self._stop:
                    self._error = "The camera stopped sending frames. Was it unplugged?"
                self._arrived.notify_all()
            if not good:
                return

    def read(self, timeout=5):
        """Waits for a frame that was not returned before. Returns the frame,
        the time its first data arrived and the time it was ready to use."""
        with self._arrived:
            if not self._arrived.wait_for(
                    lambda: self._error or self._stop or self.frames > self._used, timeout):
                raise RuntimeError("No frame for %.0f seconds" % timeout)
            if self._error or self._stop:
                raise RuntimeError(self._error or "The camera is closed")
            self._used = self.frames
            return self._newest

    def close(self):
        """Frees the camera for other programs."""
        self._stop = True
        self._thread.join(timeout=15)      # OpenCV waits up to 10 s for a frame
        if not self._thread.is_alive():
            self.capture.release()
        with self._arrived:
            self._arrived.notify_all()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def process(acc, camera):
    """Runs the newest frame. Returns the result of acc.run_image() plus the
    frame, the network's input and these times in ms:

    transfer_ms   first data of the frame at the board, until it is ready in memory
    pickup_ms     ready, until this function takes it
    crop_ms       grey, resize and crop
    total_ms      driver and accelerator, as in dronet_image.ipynb
    latency_ms    first data of the frame, until the result is there
    """
    frame, start, ready = camera.read()
    t0 = time.monotonic()
    image = prepare_frame(frame)
    t1 = time.monotonic()
    result = acc.run_image(image)
    t2 = time.monotonic()
    result.update(frame=frame, image=image, transfer_ms=1000 * (ready - start),
                  pickup_ms=1000 * (t0 - ready), crop_ms=1000 * (t1 - t0),
                  latency_ms=1000 * (t2 - start))
    return result


def draw(result, warning=0.5):
    """The camera picture with the network's answers, for the live view."""
    frame = result["frame"]
    height, width = frame.shape[:2]
    keep = min(width, height * 4 // 3)
    part = frame[height - keep * 3 // 4:, (width - keep) // 2:(width + keep) // 2]
    view = cv2.resize(part, (640, 480))
    red, green, white = (60, 60, 230), (80, 200, 80), (255, 255, 255)
    cv2.rectangle(view, (120, 80), (519, 479), white, 1)       # what the network sees
    panel = np.zeros((110, 640, 3), np.uint8)

    def bar(y, text, low, high, value, spread, colour):
        left, right = 250, 620
        place = lambda v: int(left + (right - left) * min(max((v - low) / (high - low), 0), 1))
        cv2.putText(panel, text, (10, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, white, 1, cv2.LINE_AA)
        cv2.rectangle(panel, (left, y - 8), (right, y + 8), (70, 70, 70), -1)
        cv2.rectangle(panel, (place(value - spread), y - 8), (place(value + spread), y + 8), (130, 130, 130), -1)
        cv2.line(panel, (place(value), y - 12), (place(value), y + 12), colour, 3)

    # positive steering is to the left, so the bar runs from +1 to -1
    bar(25, "steering %+.2f +- %.2f" % (result["steering"], result["steering_std"]), 1, -1,
        result["steering"], result["steering_std"], green)
    bar(62, "collision %.2f +- %.2f" % (result["collision"], result["collision_std"]), 0, 1,
        result["collision"], result["collision_std"], red if result["collision"] > warning else green)
    cv2.putText(panel, "camera to result %.0f ms" % result["latency_ms"], (10, 98),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, white, 1, cv2.LINE_AA)
    return np.vstack((view, panel))
