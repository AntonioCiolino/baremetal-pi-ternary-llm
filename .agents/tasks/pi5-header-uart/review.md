# Header UART (RP1 UART0, pins 8/10) as a second console on the Pi 5

The change adds the RP1 UART0 on the 40-pin header as a second console for the ESP32-S3 bridge. The kernel prints to both UARTs and reads from either. It checks the PCIe link and RP1 before use, and it never touches RP1 after a failed check. Every register address, offset, function number and the clock register layout matches the primary sources I re-fetched. The `pciex4_reset=0` option has only secondary sources, which the docs say. One risk is missing from the docs: the root-complex status read in stage A is not proven safe when the firmware has reset PCIe.

Watch for: (1) the stage A read of the PCIe root-complex status register may hang instead of aborting if firmware leaves the bridge in reset (possible; the Linux driver warns about hangs on shut-down controllers, and the docs do not list it as unverified); (2) a clk_uart left enabled by firmware on an unsupported source gives an assumed 50 MHz, so output can be garbled while the TX-drain check still prints "ok" (likely, flagged `assumed` in the message); (3) the whole feature is unobserved on hardware, and the one outside SD-boot attempt with `pciex4_reset=0` printed nothing (confirmed in the source article).

**Verdict**: APPROVED

## High-level view

The design is a guarded, staged probe. The kernel checks PCIe link status, then does a guarded chip-id read, then programs GPIO, pads, clock and UART0. Any failure leaves the header console off and prints one warning line on the debug UART. Both warning and fan-out code leave the debug UART path unchanged, so a dead RP1 cannot take the existing console down.

Guarded RP1 accesses rely on synchronous aborts caught by two stubs in `vectors.S`. This works under QEMU. Whether a dead PCIe window on a real Pi 5 raises a catchable abort, or a hang or an SError routed to EL3, is unknowable from the code. The design stays out of the window when the link is down, which is the right hedge, but the link-status read itself is an unproven step.

The hardware facts are correct against the datasheet, Linux `pinctrl-rp1.c`, `clk-rp1.c`, `rp1.dtsi`, `bcm2712.dtsi` and `pcie-brcmstb.c`, and Circle. The two weak points are the firmware option `pciex4_reset=0` (forum quote, no official page) and the UART clock the firmware leaves.

Scope is clean. The seven task commits have an empty diff on `zero2w/`. The `zero2w` commits in the range (8e28f7a, bafbcf1, 81cacaf, b0712b9, 25982b5) belong to another session.

<details>
<summary>Issues (6)</summary>

1. **Stage A root-complex read can hang (possible)** — `hdr_init` reads `PCIE_RC_BASE+0x4068` before anything else. If firmware leaves the pcie2 bridge in reset or the clock gated, an AXI access may hang rather than abort (pcie-brcmstb.c lines 412-418 describe timeout or hang on a shut-down controller). Add this to the "Not verified" list in the docs and mention `--no-hdr-uart` as the escape if the Pi 5 stops before the banner.
2. **Wrong UART clock is invisible to the "ok" check (likely)** — if firmware left clk_uart enabled with AUXSRC other than 0 or 2 (for example pll_video), or with DIV_INT that gives an unexpected rate, `hdr_clk_decode` falls back to 50 MHz and prints `assumed`. The CR drain test passes at any baud. Keep the `assumed` text prominent and say in the docs that "ok assumed" with garbage on the bridge means a clock mismatch; consider trying 48 MHz as the first fallback in a follow-up.
3. **Stage C writes after an all-zero or all-ones chip id (possible)** — with id 0 or 0xFFFFFFFF and no abort, stage C read-modify-writes GPIO and pad registers using values read from the same window. If the window is not RP1, a read returning all ones is written back masked. The PID0 check rejects the UART afterwards, so the console stays off; no action beyond awareness.
4. **RX polling and later TX are not individually guarded (confirmed)** — a link drop after boot ends in the fault report (header turned off first) or in an SError that goes to `fault_handler` with the probe inactive. The docs say this. Nothing to change.
5. **`pciex4_reset=0` has no official source (confirmed)** — present in `tnishinaga/pi5_hack` `baremetal/XX_easy_rp1_uart/config.txt` on the `develop` branch (404 on `main`) and quoted from a staff forum post (p=2159255) in the author's article. That config also loads a JTAG kernel; the article says the same RP1 UART code printed nothing when booted from SD. The docs state all of this. Treat the first hardware run as the test.
6. **Client port auto-detection is broad (confirmed, minor)** — `/dev/cu.usbmodem*` also matches other CDC devices; the first sorted match is used. Pass `--port` when more than one is attached.

</details>

<details>
<summary>Details</summary>

## Register, offset and clock verification against primary sources

I re-fetched the RP1 peripherals datasheet (extracted to text), Linux rpi-6.12.y `clk-rp1.c`, `pinctrl-rp1.c`, `rp1.dtsi`, `bcm2712.dtsi`, `bcm2712-rpi-5-b.dts`, `pcie-brcmstb.c`, `mfd/rp1.c`, Circle `serial.cpp` and `bcm2712.h`, and the tnishinaga article and `pi5_hack` config.

Confirmed: RP1 bus 0x40000000 maps to CPU 0x1f_0000_0000 (dtsi ranges, `bcm2712.dtsi` pcie2 ranges, Circle). Datasheet table 3 gives sysinfo 0x40000000, clocks_main 0x40018000, uart0 0x40030000, io_bank0 0x400d0000, pads_bank0 0x400f0000, which match `platform.inc`. IO_BANK0 GPIO14/15 CTRL at 0x74/0x7c with FUNCSEL [4:0], OEOVER [15:14], OUTOVER [13:12], INOVER [17:16] (datasheet and `pinctrl-rp1.c` masks). The datasheet GPIO function table puts UART0_TX/RX in column a4 for GPIO14/15, matching `PIN(14, pwm0, dpi, uart4, i2c3, uart0, ...)` and FUNCSEL 4. Pad registers at 4+4n (0x3c, 0x40); bits SLEWFAST 0, SCHMITT 1, PDE 2, PUE 3, DRIVE 5:4, IE 6, OD 7. Pad reset has OD=1 and IE=0, so clearing OD on TX and setting IE on both is required, and the code does this. TX no pulls and RX pull-up match `rp1_uart0_14_15` in `rp1.dtsi`.

Clock: `CLK_UART_CTRL` 0x54, `DIV_INT` 0x58 relative to the clocks_main base, ENABLE bit 11, AUXSRC mask 0x3e0 shift 5 (`clk-rp1.c`). The aux parent list for clk_uart is index 0 pll_sys_pri_ph (100 MHz in `rp1.dtsi`), 1 pll_video, 2 xosc (50 MHz fixed-clock). clk_uart has no standard parents, so no SRC field write is needed, and 0x840 (ENABLE | AUXSRC 2) is consistent with the driver. The datasheet says "typically 48 MHz" while Circle uses 50 MHz; the kernel reads the register and says so in the message. Baud divisors check out: 50 MHz gives 27/8, 100 MHz gives 54/16.

PCIe: pcie2 at 0x10_0012_0000 with 4 lanes (`bcm2712.dtsi`), `PCIE_MISC_PCIE_STATUS` 0x4068, DL_ACTIVE 0x20, PHYLINKUP 0x10 (`pcie-brcmstb.c`). L1 slot 124 for the RP1 window and slot 64 for the root complex are right, and T0SZ 25 (39-bit) covers both. The chip-id offset is 0 (`mfd/rp1.c`). The kernel compares nothing against `RP1_C0_CHIP_ID`, which is the right call as I did not find the constant either.

Not primary: `pciex4_reset=0` (see issue 5). The wiring (`bridge.py`: TX to pin 10, RX to pin 8, GND to pin 6) matches the docs.

## Failure handling and the stage A risk

Stage A reads the root-complex status, stage B reads the chip id through `hdr_rd32`, and stage C writes only if B did not abort. A link-down result skips RP1 completely, and the warning goes to the debug UART only. The unreachable-window case gets a clean warning only if the CPU delivers a synchronous abort or an SError to EL1. With `SCR_EL3.EA` set, or an AXI hang, nothing in this change can recover. The docs state the SError-to-EL3 limit. They do not state the stage A read could hang, which is why issue 1 is listed. With `HCR_EL2` set to RW only, an SError taken at EL1 reaches the new stub when firmware does not claim it.

Waits are bounded by `HDR_SPIN` everywhere: BUSY wait, the CR drain proof, and the TX FIFO poll in the fan-out. A TX timeout turns the header off and prints on the debug UART. `fault_handler` turns the header off before reporting a fault whose FAR is in the RP1 or root-complex slot, or an SError, so the report does not recurse through the header.

## Console fan-out and the clobber contract

`uart_putc` and `uart_puts` write the debug UART first and the header second, so the debug path is the same as before. `uart_getc` polls the debug UART, then the header. It now clobbers x3 and both callers in `chat.S` (lines 335 and 1669) keep nothing there. `hdr_tx_fail` preserves x4 and x5 for the hex/dec printers that hold values there. Header FR is read with a 32-bit load, as the last fix commit changed.

## Build flag, card prep, client

`HDR=off`, `EXTRA_CFLAGS=-DHDR_OFF` and `--no-hdr-uart` all disable the feature, and the prep script drops the `[hdr]` comment block and `pciex4_reset` from the generated config. `config-pi5.txt` carries the option with an honest source comment. `pi5_client.py` now prefers `usbmodem` over `usbserial` and the doc says both consoles carry the same conversation, so only one terminal at a time. The docs section "Header UART with the ESP32-S3 bridge" exists and lists wiring, expected output, each warning line and the unverified list.

## Earlier pass

A previous review file at this path (overwritten by this pass) requested changes for a 64-bit read of the header FR in `HDR_TX`. Commit f41f65f fixed it: the macro now takes a w-register name and the FR read is `ldr w2, [x1, #0x18]` (seen in the current `boot.S`), with a disassembly check added to `hdr_regcheck.py`. Not re-run here.

## Tests

Recorded results (commit messages): feature commit 248 / 11 / 66 / 111 / 16 PASS; after review fixes `make test-virt` 454 PASS lines, `make test-hdr` 18 including mutations M1-M6; the last commit re-ran `make test-hdr` and `make test-virt`, green. 248+11+66+111+18 = 454, so the steering file counts agree. Covered: identical output on both consoles, input from either, null-read fault reported on both, caught translation-fault recovery, zero id, link down, no second serial, stuck TX, client over the second console, and a register-table check against hand-written source values (`hdr_regcheck.py`). Not tested: a real SError (the stub is reviewed only), real PCIe or RP1 behavior, `pciex4_reset=0`, any hardware at all. The tests cannot show that stage A is safe on silicon.

## Scope

The seven task commits (dee09b1, 3ca4632, 799f82e, b585b9f, f551aed, f41f65f, 00de3cb) have an empty diff on `zero2w/`. Five `zero2w` commits in the range are from another session. The steering file diff includes lines from those sessions and the header UART paragraph.

</details>

<details>
<summary>File map</summary>

New: `pi5/src/hdruart.S` (staged init, guarded accessors, baud and clock helpers, register table), `pi5/tests/run-hdrtests.sh`, `pi5/tests/hdr_regcheck.py`, `pi5/tools/hdr_test.py`.
Changed: `pi5/src/boot.S` (fan-out, `uart_puts_dbg`), `pi5/src/vectors.S` (abort stubs, fault handler header-off), `pi5/src/mmu.S` (RP1 and root-complex Device blocks), `pi5/src/platform.inc` (constants, flags), `pi5/src/main.S` (self-tests), `pi5/Makefile` (`HDR=off`, `test-hdr`), `pi5/boot/config-pi5.txt`, `pi5/scripts/prep-sd-pi5.sh`, `pi5/tests/run-faulttests.sh`, `pi5/tests/run-llmtests.sh`, `pi5/tools/pi5_client.py`, `pi5/docs/*`, `pi5/README.md`, `.kiro/steering/project-context.md`.
Full diff: `git diff 24a8990..HEAD -- pi5 .kiro`.

</details>
