"""Packs the output of dronet_golden.py into one .npz file for the board test.

    python scripts/dronet_golden.py --preset mini --out sim/dronet_mini
    python scripts/export_board_data.py sim/dronet_mini board/dronet_mini.npz

board/bcnn_driver.py reads the file. Every array holds bytes in memory order:
byte 0 of a stream beat is channel (or filter) 0.
"""
import re
import sys

import numpy as np


def read_hex(path, dtype, count=None):
    """One row per line; the hex text has the highest element first."""
    with open(path) as f:
        rows = [bytes.fromhex(line.strip())[::-1] for line in f if line.strip()]
    return np.frombuffer(b"".join(rows[:count]), dtype=dtype).reshape(len(rows[:count]), -1)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    ext = ".mem" if "vectors" in src else ".hex"
    with open(src + "/tb_cfg.vh") as f:
        cfg = dict(re.findall(r"`define TB_(\w+) (.+)", f.read()))
    n_in, n_out = int(cfg["N_IN"]), int(cfg["N_OUT"])
    seed = int(cfg["SEED"].split("h")[1], 16)

    qparams = read_hex(src + "/qparams" + ext, np.uint8)  # {scale16, bias32}
    tags = read_hex(src + "/egress_tag" + ext, "<u2", n_out)[:, 0]
    ends = np.append(np.flatnonzero(np.diff(tags)), n_out - 1)  # last beat of each packet
    with open(src + "/result" + ext) as f:                # per sample: mean line, variance line
        result = [bytes.fromhex(line.strip())[::-1] for line in f if line.strip()]

    np.savez_compressed(
        dst,
        name=cfg["NAME"].strip('"'),
        N=int(cfg["N"]), B=int(cfg["B"]), S=int(cfg["S"]),
        seed=np.array([(seed >> (32 * k)) & 0xFFFFFFFF for k in range(4)], dtype=np.uint32),
        desc=read_hex(src + "/desc" + ext, "<u4")[1:],          # line 0 is unused
        bias=qparams[:, :4].copy().view("<u4")[:, 0],
        scale=qparams[:, 4:].copy().view("<u2")[:, 0],
        weights=read_hex(src + "/weights" + ext, np.uint8),
        inputs=read_hex(src + "/dram_in" + ext, np.uint8, n_in),
        outputs=read_hex(src + "/egress" + ext, np.uint8, n_out),
        packet_beats=np.diff(np.append(-1, ends)).astype(np.uint32),
        packet_layer=(tags[ends] & 0xFF).astype(np.uint8),
        packet_sample=(tags[ends] >> 8).astype(np.uint8),
        mean=np.array([np.frombuffer(line, np.int8) for line in result[0::2]]),
        var=np.array([np.frombuffer(line, "<u2") for line in result[1::2]]),
    )


if __name__ == "__main__":
    main()
