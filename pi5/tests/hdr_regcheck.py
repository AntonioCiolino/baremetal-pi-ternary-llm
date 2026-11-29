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

# Constants in src/platform.inc and offsets in src/hdruart.S, against the documented map.
CONSTS = {  # name: (value, source)
    "RP1_BASE": (RP1_CPU, "rp1.dtsi ranges, tnishinaga: RP1 bus 0x40000000 = CPU 0x1f00000000"),
    "HDR_UART0_BASE": (RP1_CPU + 0x00030000, "datasheet table 3: uart0 0x40030000"),
    "HDR_IO_BANK0": (IO_BANK0, "datasheet table 3"),
    "HDR_PADS_BANK0": (PADS_BANK0, "datasheet table 3"),
    "HDR_CLK_MAIN": (RP1_CPU + 0x00018000, "datasheet table 3: clocks_main 0x40018000"),
    "HDR_SYSINFO": (RP1_CPU, "datasheet table 3: sysinfo 0x40000000, CHIP_ID at +0"),
    "PCIE_RC_BASE": (0x1000120000, "rpi-6.12.y bcm2712 pcie2 reg"),
}
def srccheck(bad):
    import os
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
    inc = open(os.path.join(src, "platform.inc")).read()
    for name, (want, why) in CONSTS.items():
        m = re.search(r"\.equ\s+%s,\s*(0x[0-9a-fA-F]+)" % name, inc)
        if not m or int(m.group(1), 16) != want:
            bad.append(f"{name} is {m and m.group(1)}, documented {want:#x} ({why})")
    hs = open(os.path.join(src, "hdruart.S")).read()
    if not re.search(r"PCIE_RC_BASE \+ 0x4068\)", hs):
        bad.append("PCIe status register is not PCIE_RC_BASE + 0x4068 (PCIE_MISC_PCIE_STATUS, pcie-brcmstb.c)")
    for off in ("0x54", "0x58"):
        if not re.search(r"HDR_CLK_MAIN \+ %s\)" % off, hs):
            bad.append(f"clk_uart register HDR_CLK_MAIN + {off} not used (CTRL 0x54, DIV_INT 0x58, clk-rp1.c)")
    if "tbnz    w0, #11" not in hs or "tbz     w0, #11" not in hs:
        bad.append("clk_uart ENABLE bit 11 test missing")
    if not re.search(r"mov\s+w1, #0x840", hs):
        bad.append("clk_uart enable value 0x840 (AUXSRC 2 << 5 | ENABLE bit 11) changed")
    # L1 slots (1 GB blocks): RP1 window slot 124, root complex slot 64; mmu.S must map both from the constants.
    if RP1_CPU >> 30 != 124 or 0x1000120000 >> 30 != 64:
        bad.append("L1 slot arithmetic changed")
    mm = open(os.path.join(src, "mmu.S")).read()
    if "D_DEVICE_BLK | RP1_BASE" not in mm or "PCIE_RC_BASE & ~0x3FFFFFFF" not in mm:
        bad.append("mmu.S does not map RP1_BASE and PCIE_RC_BASE as Device blocks")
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
    srccheck(bad)
    dis = subprocess.run(["llvm-objdump", "-d", "--no-show-raw-insn", elf], capture_output=True, text=True, check=True).stdout
    for fn in ("uart_putc", "uart_puts"):
        mt = re.search(r"^[0-9a-f]+ <%s>:\n(.*?)\n\n" % fn, dis, re.M | re.S)
        if mt and re.search(r"ldr\s+x\d+, \[x\d+, #0x18\]", mt.group(1)):
            bad.append(f"{fn}: 64-bit read of the header FR (must be a w-register load)")
    if bad:
        print("FAIL:", "; ".join(bad))
        return 1
    print(f"PASS hdr_init_seq matches the documented register sequence ({len(got)} entries) and the divisor mirror ({len(BAUD)} cases)")
    return 0

if __name__ == "__main__":
    sys.exit(main())
