#!/usr/bin/env python3
"""Host-side check of the header UART register sequence (src/hdruart.S) against the documented values.
  hdr_regcheck.py KERNEL8.elf      (a PLATFORM=pi5 build)
Reads the table hdr_init_seq ({u64 address, u32 clear, u32 set}, terminated by address 0) from the
ELF and compares every entry with the values written below, which come from the sources listed in
docs/hardware-bringup-pi5.md ("Header UART with the ESP32-S3 bridge", facts table). Also checks the
divisor function's expected values with a python mirror. Any changed address or value fails (exit 1).
Needs llvm-nm and llvm-objdump on PATH."""
import re, struct, subprocess, sys

# --- documented values (source in brackets) -----------------------------------------------------
RP1_CPU = 0x1f00000000        # RP1 bus 0x40000000 is CPU 0x1f_0000_0000 [tnishinaga article, rp1.dtsi ranges, Circle bcm2712.h]
IO_BANK0 = RP1_CPU + 0x000d0000    # RP1 datasheet table 3: io_bank0 0x400d0000
PADS_BANK0 = RP1_CPU + 0x000f0000  # RP1 datasheet table 3: pads_bank0 0x400f0000
FUNCSEL_UART0 = 4             # alt a4: GPIO14 = UART0_TX, GPIO15 = UART0_RX [datasheet table 4, pinctrl-rp1.c, Circle {14,4},{15,4}]
CTRL_MASK = 0x1f | (3 << 12) | (3 << 14) | (3 << 16)   # FUNCSEL[4:0], OUTOVER[13:12], OEOVER[15:14], INOVER[17:16] [pinctrl-rp1.c]
PAD_OD, PAD_IE, PAD_SCHMITT, PAD_PULL_DOWN, PAD_PULL_UP = 1 << 7, 1 << 6, 1 << 1, 1 << 2, 1 << 3
def gpio_ctrl(n): return IO_BANK0 + 8 * n + 4          # GPIOn_STATUS at 8n, GPIOn_CTRL at 8n+4 [datasheet, pinctrl-rp1.c RP1_GPIO_CTRL 4]
def pad(n): return PADS_BANK0 + 4 + 4 * n              # VOLTAGE_SELECT at 0, pad n at 4 + 4n [datasheet, tnishinaga Rp1PadsBank0]
EXPECT = [
    (gpio_ctrl(14), CTRL_MASK, FUNCSEL_UART0),
    (gpio_ctrl(15), CTRL_MASK, FUNCSEL_UART0),
    (pad(14), PAD_OD | PAD_PULL_UP | PAD_PULL_DOWN, PAD_IE | PAD_SCHMITT),                  # TX: no pulls
    (pad(15), PAD_OD | PAD_PULL_DOWN, PAD_IE | PAD_SCHMITT | PAD_PULL_UP),                  # RX: pull-up [rp1.dtsi rp1_uart0_14_15]
]
LITERAL = [(0x1f000d0074, 0x0003f01f, 4), (0x1f000d007c, 0x0003f01f, 4),
           (0x1f000f003c, 0x8c, 0x42), (0x1f000f0040, 0x84, 0x4a)]   # the plan's numbers, independent of the formulas above
BAUD = [(50_000_000, 115200, 27, 8), (48_000_000, 115200, 26, 3), (100_000_000, 115200, 54, 16),
        (54_000_000, 115200, 29, 19), (50_000_000, 9600, 325, 33), (51_596_400, 115200, 28, 0)]

def baud(clk, b):
    d = 16 * b
    i, r = divmod(clk, d)
    f = (r * 64 + d // 2) // d
    if f >= 64:
        i, f = i + 1, 0
    return i, f

def main():
    elf = sys.argv[1]
    bad = []
    assert EXPECT == [(a, c, s) for a, c, s in LITERAL], "script tables disagree"
    nm = subprocess.run(["llvm-nm", elf], capture_output=True, text=True, check=True).stdout
    m = re.search(r"^([0-9a-f]+) \w hdr_init_seq$", nm, re.M)
    if not m:
        print("FAIL: hdr_init_seq not found in", elf)
        return 1
    addr = int(m.group(1), 16)
    dump = subprocess.run(["llvm-objdump", "-s", "-j", ".rodata", elf], capture_output=True, text=True, check=True).stdout
    mem = {}
    for line in dump.splitlines():
        mm = re.match(r"^\s*([0-9a-f]+) ((?:[0-9a-f]{2,8} ?){1,4})", line)
        if mm:
            a = int(mm.group(1), 16)
            data = bytes.fromhex(mm.group(2).replace(" ", ""))
            for k, b in enumerate(data):
                mem[a + k] = b
    def rd(a, n):
        return bytes(mem[a + k] for k in range(n))
    got = []
    p = addr
    while True:
        ad, cl, st = struct.unpack("<QII", rd(p, 16))
        if ad == 0:
            break
        got.append((ad, cl, st))
        p += 16
    if got != EXPECT:
        bad.append("hdr_init_seq differs from the documented sequence")
        for g, e in zip(got + [None] * 4, EXPECT + [None] * 4):
            if g != e:
                print("  got   ", None if g is None else tuple(hex(x) for x in g))
                print("  wanted", None if e is None else tuple(hex(x) for x in e))
    for clk, b, i, f in BAUD:
        if baud(clk, b) != (i, f):
            bad.append(f"baud mirror {clk} {b}: {baud(clk, b)} != {(i, f)}")
    if bad:
        print("FAIL:", "; ".join(bad))
        return 1
    print(f"PASS hdr_init_seq matches the documented register sequence ({len(got)} entries) and the divisor mirror ({len(BAUD)} cases)")
    return 0

if __name__ == "__main__":
    sys.exit(main())
