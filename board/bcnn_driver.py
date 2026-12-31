"""PYNQ driver for the Bayesian CNN accelerator (bcnn_axi_top).

Works with PYNQ 2.7 and newer. The register map is described at the top of
rtl/axi/bcnn_axi_top.v.

    ol = Overlay("bcnn.bit")
    acc = Accelerator(ol)
    net = np.load("dronet_mini.npz")
    acc.load_network(net)

    result = acc.run_image(image)                    # one image in, answers out
    result = acc.run(net["inputs"], net["seed"])     # test with prepared layer inputs
"""
import ctypes
import os
import subprocess
import time

import numpy as np
from pynq import allocate

CTRL, STATUS, IRQ_STAT, NET_CFG, UAMH_CFG, EXIT_CFG = 0x000, 0x004, 0x00C, 0x010, 0x014, 0x018
STREAM_MODE, WEIGHT_ROW, WREADY, WEIGHT_CNT = 0x01C, 0x020, 0x024, 0x028
IN_CNT, OUT_CNT, SPILL_CNT = 0x02C, 0x030, 0x034
SEED, DESC, DESC_COMMIT, QP_ADDR, QP_SCALE, QP_BIAS = 0x040, 0x050, 0x064, 0x070, 0x074, 0x078
POSITION, SAMPLES, CYCLES, ID, MEAN, VAR, PERF = 0x080, 0x084, 0x098, 0x0FC, 0x100, 0x180, 0x400

CTRL_START, CTRL_CLEAR_WREADY, CTRL_LOAD_SEED, CTRL_FLUSH = 1, 2, 4, 8
BUSY, FINISHED, SAMPLER_READY, EARLY_EXIT = 0x1, 0x2, 0x4, 0x8
OVERFLOWS = 0x700
BEAT = 16         # bytes per stream beat
CLOCK_HZ = 100e6  # clock of the design

# Descriptor fields, first bit and width (see DESC_* in rtl/bcnn_pkg.vh)
FIELDS = {"H_in": (0, 16), "W_in": (16, 16), "H_out": (32, 16), "W_out": (48, 16),
          "C_tiles": (64, 10), "F_tiles": (74, 10), "stride": (92, 3), "pad_t": (95, 3),
          "w_base": (107, 16), "pool": (146, 2), "reuse": (150, 1), "egress": (151, 1)}

# AXI DMA registers of the sending and the receiving channel
SEND, RECV = 0x00, 0x30
DMA_STATUS, DMA_ADDRESS, DMA_LENGTH = 0x04, 0x18, 0x28
DMA_IDLE, DMA_ERRORS = 0x2, 0x70


def _load_fast():
    """Compiles bcnn_fast.c next to this file. Returns None if that fails."""
    source = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bcnn_fast.c")
    library = source[:-2] + ".so"
    try:
        if not os.path.exists(library) or os.path.getmtime(library) < os.path.getmtime(source):
            subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-o", library, source],
                           check=True, stderr=subprocess.PIPE)
        fast = ctypes.CDLL(library)
    except (OSError, subprocess.CalledProcessError) as error:
        print("bcnn_fast.c could not be compiled, so numpy is used and images take longer:",
              getattr(error, "stderr", None) or error)
        return None
    pointer, number = ctypes.c_void_p, ctypes.c_int32
    fast.write_image.argtypes = [pointer, number, pointer, pointer]
    fast.copy_rows.argtypes = fast.pool_rows.argtypes = [pointer, number, number, number, pointer]
    fast.write_image.restype = fast.copy_rows.restype = fast.pool_rows.restype = None
    return fast


FAST = _load_fast()


class Accelerator:
    def __init__(self, overlay, max_output_beats=65536, max_spill_beats=512):
        self.regs = overlay.accel
        self.dma = overlay.dma
        self.dma_spill = overlay.dma_spill
        self.read, self.write = self.regs.read, self.regs.write
        ident = self.read(ID)
        if ident & 0xFFFF != 0x1010:
            raise RuntimeError("Unexpected ID register 0x%08x: wrong bitstream?" % ident)
        self.out_buf = allocate(shape=(max_output_beats, BEAT), dtype=np.uint8)
        self.spill_buf = allocate(shape=(max_spill_beats, BEAT), dtype=np.uint8)

    # ------------------------------------------------------------------ setup
    def load_network(self, net, umps=False, utag=False, early_exit=False,
                     exit_epsilon=60, exit_min_samples=3):
        """Writes descriptors, scales, biases, settings and weights."""
        self._require_idle()
        self.N, self.B, self.S = int(net["N"]), int(net["B"]), int(net["S"])
        self.utag, self.early_exit = utag, early_exit
        for layer, words in enumerate(net["desc"], start=1):
            for k, word in enumerate(words):
                self.write(DESC + 4 * k, int(word))
            self.write(DESC_COMMIT, layer)
        self.write(QP_ADDR, 0)
        for scale, bias in zip(net["scale"], net["bias"]):
            self.write(QP_SCALE, int(scale))
            self.write(QP_BIAS, int(bias))
        self.write(NET_CFG, self.S << 16 | self.B << 8 | self.N)
        self.write(UAMH_CFG, 4 << 24 | 4 << 16 | 16 << 8
                   | int(early_exit) << 2 | int(utag) << 1 | int(umps))
        self.write(EXIT_CFG, exit_min_samples << 16 | exit_epsilon)

        weights = net["weights"]
        self._reset_dma(self.dma)
        self.write(STREAM_MODE, 1)
        self.write(WEIGHT_ROW, 0)
        self.write(CTRL, CTRL_CLEAR_WREADY)
        buf = allocate(shape=weights.shape, dtype=np.uint8)
        try:
            buf[:] = weights
            self.dma.sendchannel.transfer(buf)
            self._wait(lambda: self.read(WEIGHT_CNT) >= len(weights), 5, "loading the weights")
            self.dma.sendchannel.wait()
        finally:
            self._reset_dma(self.dma)
            buf.freebuffer()
        self.write(STREAM_MODE, 0)
        for layer in range(1, self.N + 1):
            self.write(WREADY, layer)
        self.out_scale = net["out_scale"] if "out_scale" in net else None
        self.pixel_codes = None
        if "image_lut" in net:   # channels 0 and 1 of an input beat, as one 16-bit number
            low, high = np.asarray(net["image_lut"]).view(np.uint8).astype("<u2")
            self.pixel_codes = (low | high << 8).astype("<u2")
        host_pool = int(net["host_pool"]) if "host_pool" in net else 0
        self.plan = Plan(net["desc"], self.S, host_pool) if self.B == 1 else None
        if self.plan:
            self._allocate_frame_buffers()

    # -------------------------------------------------------------------- run
    def run(self, inputs, seed, timeout=10):
        """Runs one inference.

        inputs: every layer input in the order the accelerator reads them, as
        beats of 16 bytes. Returns a dict with the layer outputs, their packet
        lengths, mean, variance and cycle counts.
        """
        self._require_idle()
        self._reset_dma(self.dma)
        self._reset_dma(self.dma_spill)
        for k in range(4):
            self.write(SEED + 4 * k, int(seed[k]))
        self.write(IRQ_STAT, 1)
        self.write(CTRL, CTRL_LOAD_SEED | CTRL_FLUSH)
        time.sleep(0.001)  # the sampler needs about 200 clock cycles to refill
        in_buf = allocate(shape=inputs.shape, dtype=np.uint8)
        try:
            in_buf[:] = inputs
            return self._run(in_buf, timeout)
        finally:
            # stop the DMAs before their memory is given back
            self._reset_dma(self.dma)
            self._reset_dma(self.dma_spill)
            in_buf.freebuffer()

    def _run(self, in_buf, timeout):
        send, recv, spill = self.dma.sendchannel, self.dma.recvchannel, self.dma_spill.recvchannel
        packets, offset = [], 0       # finished output packets, bytes received
        resend, spill_bytes = 0, 0    # spilled lines still to be sent back
        recv.transfer(self.out_buf)
        if self.utag:
            spill.transfer(self.spill_buf)
        start = time.perf_counter()
        self.write(CTRL, CTRL_START)
        send.transfer(in_buf)
        while True:
            if recv.idle:  # one packet per layer; the accelerator waits if we are late
                recv.wait()
                packets.append(recv.transferred // BEAT)
                offset += recv.transferred
                recv.transfer(self.out_buf, start=offset)
            if self.utag and not spill_bytes and spill.idle:
                spill.wait()
                spill_bytes = spill.transferred
                resend = self.S - 1   # with B = 1, every later sample needs them again
            if resend and send.idle:
                send.wait()
                send.transfer(self.spill_buf, nbytes=spill_bytes)
                resend -= 1
            if self.read(STATUS) & FINISHED and offset == BEAT * self.read(OUT_CNT):
                break
            self._check(recv, send, spill)
            if time.perf_counter() - start > timeout:
                self._timeout("running the network")
        seconds = time.perf_counter() - start

        status = self.read(STATUS)
        if status & OVERFLOWS:
            raise RuntimeError("Buffer overflow in the accelerator, STATUS = 0x%03x" % status)
        samples = self.read(SAMPLES)
        result = self._statistics()
        result.update({
            "outputs": np.array(self.out_buf[:offset // BEAT]), "packet_beats": packets,
            "samples": samples, "early_exit": bool(status & EARLY_EXIT),
            "spilled_lines": self.read(SPILL_CNT), "total_ms": 1000 * seconds,
        })
        return result

    # -------------------------------------------------- one image, all layers
    def _allocate_frame_buffers(self):
        """One buffer for each kind of data. PYNQ synchronises whole buffers
        between the ARM's cache and the memory, so small ones save time."""
        p = self.plan
        new = lambda beats, cacheable: allocate(shape=(max(beats, 1), BEAT), dtype=np.uint8,
                                                cacheable=cacheable)
        # pixels, one per beat; the C function writes whole beats, which needs no cache
        self.image_buf = new(p.height * p.width, FAST is None)
        self.image_buf[:] = 0
        self.strip_bufs = [new(beats, True) for name, _, beats in p.packets if name.startswith("strip")]
        self.joined_buf = new(p.joined_beats, True)        # layer 1 output as one map
        self.layer_buf = new(p.layer_beats, False)         # other layers: the ARM never reads them
        self.sample_buf = new(self.S, False)               # last layer, one beat per sample
        self.buffers = {"image": self.image_buf, "joined": self.joined_buf,
                        "layers": self.layer_buf, "samples": self.sample_buf}
        self.buffers.update(("strip%d" % k, buf) for k, buf in enumerate(self.strip_bufs))
        self.addresses = {name: buf.physical_address for name, buf in self.buffers.items()}
        # where each row of the layer 1 output is, for each tile
        self.row_address = np.zeros((p.strip_tiles, p.map_rows), dtype=np.uint64)
        for buf, (first, rows) in zip(self.strip_bufs, p.strip_rows):
            row = np.arange(p.strip_tiles * rows).reshape(p.strip_tiles, rows)
            self.row_address[:, first:first + rows] = buf.ctypes.data + row * p.map_columns * BEAT
        self.dma_ready = False

    def run_image(self, image, seed=None, timeout=1, keep_outputs=False):
        """Runs one image through all layers.

        image: height x width. uint8 camera pixels are translated with the
        network's image_lut; int8 values go into channel 0 as they are.
        seed: four 32-bit words to repeat the same random masks. Without it,
        the random generator just continues, which is right for a camera.
        keep_outputs: also return every layer output, to compare with check().
        """
        p = self.plan
        if p is None:
            raise ValueError("run_image needs a network with exactly one Bayesian layer")
        if image.shape != (p.height, p.width):
            raise ValueError("The image must be %d x %d pixels" % (p.height, p.width))
        if image.dtype == np.uint8:
            if self.pixel_codes is None:
                raise ValueError("This network has no image_lut, so it needs an int8 image")
        elif image.dtype != np.int8:
            raise ValueError("The image must be uint8 or int8")
        self._require_idle()
        if not self.dma_ready:
            self._reset_dma(self.dma)
        self.dma_ready = False
        self.write(IRQ_STAT, 1)
        if seed is None:
            self.write(CTRL, CTRL_FLUSH)
        else:
            for k in range(4):
                self.write(SEED + 4 * k, int(seed[k]))
            self.write(CTRL, CTRL_LOAD_SEED | CTRL_FLUSH)
            time.sleep(0.001)

        t0 = time.perf_counter()
        # one pixel per beat, in channels 0 and 1; the other channels stay zero
        pixels = np.ascontiguousarray(image).reshape(-1)
        codes = self.pixel_codes if image.dtype == np.uint8 else np.arange(256, dtype="<u2")
        if FAST:
            FAST.write_image(pixels.ctypes.data, pixels.size, codes.ctypes.data,
                             self.image_buf.ctypes.data)
        else:
            self.image_buf.view("<u2")[:, 0] = codes[pixels.view(np.uint8)]
            self.image_buf.flush()
        t1 = time.perf_counter()
        received, joining = self._run_layers(t1 + timeout)
        t2 = time.perf_counter()

        status = self.read(STATUS)
        if status & OVERFLOWS:
            raise RuntimeError("Buffer overflow in the accelerator, STATUS = 0x%03x" % status)
        samples = received - p.first_sample_packet
        self.dma_ready = samples == self.S   # after an early exit the DMA still waits for a sample
        result = self._statistics()
        values = np.array(self.sample_buf[:samples]).view(np.int8)
        result.update(sample_outputs=values, samples=samples, early_exit=bool(status & EARLY_EXIT))
        if self.out_scale is not None:
            real = values[:, :2].astype(np.float64) * self.out_scale   # int8 cannot hold -(-128)
            steering, collision = real[:, 0], 1 / (1 + np.exp(-real[:, 1]))
            result.update(steering=float(steering.mean()), steering_std=float(steering.std()),
                          collision=float(collision.mean()), collision_std=float(collision.std()))
        t3 = time.perf_counter()
        result.update(prepare_ms=1000 * (t1 - t0), layers_ms=1000 * (t2 - t1),
                      joining_ms=1000 * joining, results_ms=1000 * (t3 - t2),
                      total_ms=1000 * (t3 - t0))
        if keep_outputs:
            result["outputs"] = np.concatenate(self.strip_bufs + [
                self.layer_buf[:p.layer_beats], self.sample_buf[:samples]])
            result["packet_beats"] = [beats for _, _, beats in p.packets[:received]]
        return result

    def _run_layers(self, deadline):
        """Feeds every layer and collects every output. Returns the number of
        packets received and the seconds spent on joining strips."""
        p, regs = self.plan, self.dma.mmio.array     # DMA registers, one element each
        recv_status, recv_length = (RECV + DMA_STATUS) // 4, (RECV + DMA_LENGTH) // 4
        send_status = (SEND + DMA_STATUS) // 4
        received = sent = 0
        ready = 0                 # packets that the next layer may use
        strips_waiting = []       # strips that arrived but are not joined yet
        joining = 0.0
        self._start_dma(regs, RECV, *p.packets[0])
        self.write(CTRL, CTRL_START)
        while received < len(p.packets):
            state = int(regs[recv_status])
            if state & DMA_ERRORS:
                self._dma_failed("receiving", state)
            if state & DMA_IDLE:              # a layer output has arrived
                name, _, beats = p.packets[received]
                if int(regs[recv_length]) != beats * BEAT:
                    self._dma_failed("receiving (wrong length)", state)
                if received < len(p.strip_rows):
                    strips_waiting.append(received)
                else:
                    ready = received + 1
                received += 1
                if received < len(p.packets):
                    self._start_dma(regs, RECV, *p.packets[received])
            state = 0
            if sent < len(p.feeds) and ready >= p.feeds[sent][0]:
                state = int(regs[send_status]) if sent else DMA_IDLE
                if state & DMA_ERRORS:
                    self._dma_failed("sending", state)
            if state & DMA_IDLE:              # the next layer's input is complete
                self._start_dma(regs, SEND, *p.feeds[sent][1:])
                sent += 1
            elif strips_waiting:              # nothing more urgent to do
                t = time.perf_counter()
                strip = strips_waiting.pop(0)
                self._join_strip(strip)
                ready = strip + 1
                joining += time.perf_counter() - t
            if self.early_exit and received > p.first_sample_packet and self.read(STATUS) & EARLY_EXIT:
                if received == p.first_sample_packet + self.read(SAMPLES):
                    break
            if time.perf_counter() > deadline:
                self._timeout("running the image")
        while not self.read(STATUS) & FINISHED:
            if time.perf_counter() > deadline:
                self._timeout("waiting for the result")
        return received, joining

    def _join_strip(self, index):
        """Layer 1 works in strips. A strip arrives as [tile][row][column]; the
        next layer wants all rows of tile 0 first, then all rows of tile 1.
        With host_pool = 3, the 3x3 max pooling with stride 2 is done here too,
        because the accelerator only has 2x2 pooling."""
        p = self.plan
        first, rows = p.strip_rows[index]
        begin, end = first, first + rows
        if p.host_pool:                            # output rows that are complete now
            begin, end = max(0, (first - 1) // 2), pooled(first + rows)
        self.strip_bufs[index].invalidate()
        tile_beats = p.joined_beats // p.strip_tiles
        for tile in range(p.strip_tiles):
            if FAST:
                work = FAST.pool_rows if p.host_pool else FAST.copy_rows
                work(self.row_address[tile].ctypes.data, begin, end, p.map_columns,
                     self.joined_buf.ctypes.data + tile * tile_beats * BEAT)
            else:
                self._join_numpy(tile, begin, end, tile_beats)
        if index == len(p.strip_rows) - 1:
            self.joined_buf.flush()

    def _join_numpy(self, tile, begin, end, tile_beats):
        p = self.plan
        strips = [buf.view(np.ndarray).view(np.int8).reshape(p.strip_tiles, -1, p.map_columns, BEAT)[tile]
                  for buf in self.strip_bufs]
        joined = self.joined_buf.view(np.ndarray).view(np.int8)[tile * tile_beats:(tile + 1) * tile_beats]
        need = range(2 * begin, 2 * end + 1) if p.host_pool else range(begin, end)
        m = np.concatenate([strip[max(need[0] - first, 0):max(need[-1] + 1 - first, 0)]
                            for strip, (first, rows) in zip(strips, p.strip_rows)])
        if p.host_pool:
            m = np.maximum(np.maximum(m[0:-2:2], m[1:-1:2]), m[2::2])
            m = m[:, :2 * pooled(p.map_columns) + 1]
            m = np.maximum(np.maximum(m[:, 0:-2:2], m[:, 1:-1:2]), m[:, 2::2])
        joined.reshape(-1, m.shape[1], BEAT)[begin:end] = m

    def _start_dma(self, regs, channel, name, start, beats):
        address = self.addresses[name] + start * BEAT
        regs[(channel + DMA_ADDRESS) // 4] = address & 0xFFFFFFFF
        regs[(channel + DMA_ADDRESS) // 4 + 1] = address >> 32
        regs[(channel + DMA_LENGTH) // 4] = beats * BEAT

    def _dma_failed(self, what, state):
        raise RuntimeError("DMA error while %s, DMA status 0x%x. Load the overlay again." % (what, state))

    def waiting_ms(self):
        """Time of the last run in which the accelerator waited for the ARM to
        send a layer input: loading time beyond one beat per clock cycle."""
        loading = self.layer_cycles()[:, 0]
        beats = np.array(self.plan.input_beats)
        return float(np.maximum(loading - beats, 0).sum()) * 1000 / CLOCK_HZ

    def _statistics(self):
        cycles = self.read(CYCLES)
        return {
            "mean": np.array([self.read(MEAN + 4 * k) for k in range(4)], dtype="<u4").view("i1"),
            "var": np.array([self.read(VAR + 4 * k) for k in range(8)], dtype="<u4").view("<u2"),
            "cycles": cycles, "accelerator_ms": 1000 * cycles / CLOCK_HZ,
        }

    def layer_cycles(self):
        """Cycle counters of the last run, one row per layer:
        ingress, compute, stall, prefetch."""
        return np.array([[self.read(PERF + 16 * layer + 4 * k) for k in range(4)]
                         for layer in range(1, self.N + 1)])

    # ---------------------------------------------------------------- helpers
    def _reset_dma(self, dma):
        """Stops a DMA, also in the middle of a transfer, and starts it again."""
        first = 0x00 if dma.sendchannel else 0x30
        dma.write(first, 0x4)
        self._wait(lambda: not dma.read(first) & 0x4, 1, "resetting a DMA")
        for channel in (dma.sendchannel, dma.recvchannel):
            if channel:
                channel.start()

    @staticmethod
    def _check(*channels):
        for channel in channels:
            if channel.error:
                channel.wait()  # raises an error that names the cause

    def _require_idle(self):
        if self.read(STATUS) & BUSY:
            raise RuntimeError("The accelerator is still busy. Load the overlay again to reset it.")

    def _wait(self, done, timeout, what):
        end = time.perf_counter() + timeout
        while not done():
            if time.perf_counter() > end:
                self._timeout(what)

    def _timeout(self, what):
        position = self.read(POSITION)
        raise TimeoutError(
            "Timeout while %s: STATUS 0x%03x, layer %d, sample %d, beats in %d, beats out %d, "
            "weight beats %d. Load the overlay again before the next try."
            % (what, self.read(STATUS), position & 0x3F, position >> 8 & 0x7F,
               self.read(IN_CNT), self.read(OUT_CNT), self.read(WEIGHT_CNT)))


def pooled(size):
    """Rows or columns left after 3x3 pooling with stride 2 and no padding."""
    return (size - 3) // 2 + 1


class Plan:
    """Works out from the layer descriptors which data goes where.

    feeds:   (packets needed before, buffer, first beat, beats) per layer input
    packets: (buffer, first beat, beats) per layer output
    """

    def __init__(self, desc, samples, host_pool=0):
        if host_pool not in (0, 3):
            raise ValueError("Only 3x3 pooling is supported on the ARM")
        layers = [self._unpack(words) for words in desc]
        self.host_pool = host_pool
        self.feeds, self.packets, self.strip_rows, self.input_beats = [], [], [], []
        self.width, self.strip_tiles = layers[0]["W_in"], layers[0]["F_tiles"]
        self.map_columns = layers[0]["W_out"] // (2 if layers[0]["pool"] else 1)
        self.height = self.map_rows = self.strip_beats = self.layer_beats = 0
        conv_row = 0             # first convolution row of the current strip
        source = None            # latest complete layer output: (buffer, first beat, beats)
        for number, d in enumerate(layers, start=1):
            half = 2 if d["pool"] else 1
            rows, columns = d["H_out"] // half, d["W_out"] // half
            out_beats = d["F_tiles"] * rows * columns
            in_beats = d["C_tiles"] * d["H_in"] * d["W_in"]
            self.input_beats.append(0 if d["reuse"] else in_beats)
            if d["w_base"] == layers[0]["w_base"]:     # layer 1, possibly in several strips
                first_row = conv_row * d["stride"] - layers[0]["pad_t"] + d["pad_t"]
                self.feeds.append((0, "image", first_row * self.width, in_beats))
                self.height = first_row + d["H_in"]
                self.packets.append(("strip%d" % len(self.strip_rows), 0, out_beats))
                self.strip_rows.append((conv_row // half, rows))
                self.strip_beats += out_beats
                conv_row += d["H_out"]
                self.map_rows += rows
                self.joined_beats = self.strip_beats
                if host_pool:
                    self.joined_beats = self.strip_tiles * pooled(self.map_rows) * pooled(self.map_columns)
                source = ("joined", 0, self.joined_beats)
                continue
            if not d["reuse"]:
                if source[2] != in_beats:
                    raise ValueError("Layer %d does not take the previous layer's output" % number)
                self.feeds.append((len(self.packets),) + source)
            if number == len(layers):
                self.first_sample_packet = len(self.packets)
                self.packets += [("samples", s, 1) for s in range(samples)]
            elif d["egress"]:
                source = ("layers", self.layer_beats, out_beats)
                self.packets.append(source)
                self.layer_beats += out_beats

    @staticmethod
    def _unpack(words):
        value = sum(int(word) << (32 * k) for k, word in enumerate(words))
        return {name: value >> first & ((1 << width) - 1) for name, (first, width) in FIELDS.items()}

    def stored_image(self, net):
        """Takes the test image back out of the prepared layer inputs."""
        image = np.zeros(self.height * self.width, dtype=np.int8)
        position = 0
        for _, name, start, beats in self.feeds:
            if name == "image":
                image[start:start + beats] = net["inputs"][position:position + beats, 0].view(np.int8)
                position += beats
        return image.reshape(self.height, self.width)


def load_photo(path):
    """Reads a picture the way DroNet was trained: grey, 320 x 240 pixels, then
    the 200 x 200 pixels in the middle of the bottom edge."""
    import cv2
    grey = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if grey is None:
        raise FileNotFoundError(path)
    return cv2.resize(grey, (320, 240))[40:240, 60:260]


def check(net, result):
    """Compares a run with the golden data. Returns True if every byte matches."""
    beats = len(result["outputs"])
    s = result["samples"] - 1
    golden_beats = int(net["packet_beats"][net["packet_sample"] <= s + 1].sum())
    tests = {
        "number of output beats": beats == golden_beats,
        "packet lengths": list(net["packet_beats"][:len(result["packet_beats"])]) == result["packet_beats"],
        "layer outputs": beats == golden_beats and np.array_equal(result["outputs"], net["outputs"][:beats]),
        "mean": np.array_equal(result["mean"], net["mean"][s]),
        "variance": np.array_equal(result["var"], net["var"][s]),
    }
    for name, good in tests.items():
        print("%-24s %s" % (name, "PASS" if good else "FAIL"))
    if not tests["layer outputs"]:
        n = min(beats, len(net["outputs"]))
        wrong = np.flatnonzero((result["outputs"][:n] != net["outputs"][:n]).any(axis=1))
        if len(wrong):
            packet = int(np.searchsorted(np.cumsum(net["packet_beats"]), wrong[0], side="right"))
            print("  first wrong beat: %d of %d (layer %d, sample %d); %d beats differ" % (
                wrong[0], n, net["packet_layer"][packet], net["packet_sample"][packet], len(wrong)))
    return all(tests.values())
