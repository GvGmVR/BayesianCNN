"""PYNQ driver for the Bayesian CNN accelerator (bcnn_axi_top).

Works with PYNQ 2.7 and newer. The register map is described at the top of
rtl/axi/bcnn_axi_top.v.

    ol = Overlay("bcnn.bit")
    acc = Accelerator(ol)
    net = np.load("dronet_mini.npz")
    acc.load_network(net)
    result = acc.run(net["inputs"], net["seed"])
"""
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
        self.utag = utag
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
        mean = np.array([self.read(MEAN + 4 * k) for k in range(4)], dtype="<u4").view("i1")
        var = np.array([self.read(VAR + 4 * k) for k in range(8)], dtype="<u4").view("<u2")
        cycles = self.read(CYCLES)
        return {
            "outputs": np.array(self.out_buf[:offset // BEAT]), "packet_beats": packets,
            "mean": mean, "var": var, "samples": samples,
            "early_exit": bool(status & EARLY_EXIT), "spilled_lines": self.read(SPILL_CNT),
            "cycles": cycles, "accelerator_ms": 1000 * cycles / CLOCK_HZ, "total_ms": 1000 * seconds,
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
