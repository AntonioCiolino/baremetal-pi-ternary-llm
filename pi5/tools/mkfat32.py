#!/usr/bin/env python3
"""Card image tool for the Pi 5 SD loader tests (task pi5-sd-loader). FEAT-002 part: raw pattern images.

  mkfat32.py --raw-pattern IMG SIZE     sparse image IMG of SIZE bytes (K/M/G suffix, a power of 2 for QEMU's
                                        sd-card) whose block i holds pattern_word(i, j) in word j
  mkfat32.py --sum LBA COUNT            prints the 32-bit sum of the pattern words of COUNT blocks from LBA

Block i, word j (little endian, 128 words of 512 bytes):
    (i * 0x9E3779B1 + j * 0x85EBCA6B + 0xA5A5A5A5) mod 2^32
Block 0, word 127 keeps its low 16 bits and gets 0xAA55 in the high half, so bytes 510/511 are 0x55 0xAA
(the boot signature the driver looks for when it adopts a controller). Only blocks 0..PATTERN_BLOCKS-1 and
the last PATTERN_TAIL blocks are written; the rest stays a hole (reads as zeros). src/sdtest.S computes the
same function independently and stays inside those ranges.
"""
import sys
import numpy as np

PATTERN_BLOCKS = 16384
PATTERN_TAIL = 64
M = 0xFFFFFFFF


def pattern_blocks(lba, count):
    """Words of blocks lba .. lba+count-1 as a uint32 array of shape (count, 128)."""
    i = (np.arange(lba, lba + count, dtype=np.uint64) & M).astype(np.uint32)
    j = np.arange(128, dtype=np.uint32)
    with np.errstate(over="ignore"):
        w = (i[:, None] * np.uint32(0x9E3779B1) + j[None, :] * np.uint32(0x85EBCA6B) + np.uint32(0xA5A5A5A5)).astype(np.uint32)
    for k in range(count):
        if lba + k == 0:
            w[k, 127] = (int(w[k, 127]) & 0xFFFF) | 0xAA550000
    return w


def pattern_sum(lba, count):
    return int(pattern_blocks(lba, count).astype(np.uint64).sum() & M)


def parse_size(s):
    mult = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}
    if s[-1].upper() in mult:
        return int(s[:-1]) * mult[s[-1].upper()]
    return int(s, 0)


def write_pattern(path, size):
    if size % 512 or size < (PATTERN_BLOCKS + PATTERN_TAIL) * 512 or size & (size - 1):
        sys.exit("SIZE must be a power of two of at least %d bytes" % ((PATTERN_BLOCKS + PATTERN_TAIL) * 512))
    nblocks = size // 512
    with open(path, "wb") as f:
        f.truncate(size)
        f.seek(0)
        step = 2048
        for lba in range(0, PATTERN_BLOCKS, step):
            f.write(pattern_blocks(lba, step).astype("<u4").tobytes())
        f.seek((nblocks - PATTERN_TAIL) * 512)
        f.write(pattern_blocks(nblocks - PATTERN_TAIL, PATTERN_TAIL).astype("<u4").tobytes())


def main(argv):
    if len(argv) == 4 and argv[1] == "--raw-pattern":
        write_pattern(argv[2], parse_size(argv[3]))
    elif len(argv) == 4 and argv[1] == "--sum":
        print("0x%08x" % pattern_sum(int(argv[2], 0), int(argv[3], 0)))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
