# Header UART (RP1 UART0, pins 8/10) as second console on the Pi 5

The change adds a second console on the 40-pin header UART, which sits inside the RP1 chip behind PCIe, so the ESP32-S3 bridge works on the Pi 5. `uart_putc/puts` write both consoles and `uart_getc` reads either. A new `hdr_init` checks the PCIe link, does a guarded read of the RP1 chip id, then programs GPIO14/15, the pads and UART0. Every RP1 access goes through guarded accessors with abort-recovery stubs, and the kernel falls back to the debug UART alone when RP1 is not usable. All register addresses, offsets, the function number and the clock registers match the primary sources I re-fetched. Nothing about RP1 behaviour on a real board is verified.

Watch for: (1) the header console can switch itself off silently after the success line has been printed, with no warning anywhere (confirmed). (2) `clk_uart` is read but never enabled and the UART reset is not checked, so a gated clock gives exactly that silent failure (likely). (3) Header registers are read unguarded after init, so a link drop later can recurse inside the fault handler (likely).

**Verdict**: NEEDS_CHANGES

## High-level view

Every register address, offset, function number and the clock register layout matches the primary sources I re-fetched (RP1 datasheet and the rpi-6.12.y kernel files). Mapping, divisor math and pad masks are correct.

The abort-recovery design fits the requirement at init time. The link-status gate keeps RP1 untouched when the link is down, the stubs recover from a synchronous abort or an SError raised inside a guarded access, and every wait is bounded. The weak spot is what happens after init. Steady-state output and input touch the header UART directly, and the only diagnostic for a header console that stops working is nothing at all.

The UART clock is the least certain input. The code reads the clock block but takes source rates from Linux device-tree assignments, and it never turns the clock on. The documentation lists this as unverified, which is honest. It does not mention that the code cannot recover from a gated clock.

Scope is clean. The four task commits (`dee09b1`, `3ca4632`, `799f82e`, `b585b9f`) touch no `zero2w/` path. The `zero2w/` diff in the range comes from `8e28f7a`, `bafbcf1` and `81cacaf`, which are other-session commits. Recorded results are green on every suite (`make test` 248, `test-faults` 11, `test-model` 66, `test-llm` 111, `test-hdr` 16, mutations 1-5 detected). I did not re-run them.

<details>
<summary>Issues (7)</summary>

1. **Silent header shutdown** (confirmed, blocking) — `HDR_TX` clears `hdr_base` on a timeout and drops the byte with no message. `hdr_init` prints `... ok` before any transmit is proven. Print a warning on the debug UART when the timeout fires, and confirm in stage C that the transmitter drains (for example, send a byte and wait for FR.BUSY/TXFE) before claiming ok.
2. **clk_uart never enabled, UART0 reset unchecked** (likely) — if firmware leaves `CTRL.ENABLE` clear, `hdr_clk_decode` returns "50 MHz assumed" and the UART has no clock. TX stalls after 32 characters and issue 1 follows. Either enable `clk_uart` (AUXSRC 2 = xosc, DIV_INT 1, ENABLE) or report "clock off" and keep the header off. Also check the RESETS block (`0x4001_4000`), which the code ignores.
3. **Clock rate not measured** (confirmed, non-blocking) — source rates 100 MHz and 50 MHz come from `assigned-clock-rates` in `rp1.dtsi`, which firmware may not apply. The datasheet says "typically 48 MHz". A wrong rate gives garbage at the bridge with an ok line. Read the rate with the RP1 frequency counter, or at least name the assumption in the boot line (it does for the fallback only).
4. **Unguarded steady-state header access** (likely) — `HDR_TX` and `uart_getc` read header FR directly. If RP1 drops after init, the abort goes to `fault_handler`, whose own `uart_puts` hits the header again. The result is a recursive fault and a hang instead of a report. Clear `hdr_base` at the top of `fault_handler`, or print the report on the debug UART first.
5. **Dead `uart_puts_dbg`** (confirmed, low) — no caller. The plan used it for the F1 warning; the code relies on `hdr_base == 0`. Remove it or use it for issue 1.
6. **Register check covers four entries only** (confirmed, low) — `hdr_regcheck.py` does not cover `HDR_UART0_BASE`, `PCIE_RC_BASE + 0x4068`, `HDR_SYSINFO`, the clock offsets `0x54/0x58` or the L1 slots in `mmu.S`. I checked them by hand. Add them to the script so they stay checked.
7. **Docs: stale unverified item, unreachable sources** (confirmed, low) — the unverified list says the pad offset `4+4n` comes from one source. The datasheet's PADS_BANK0 table lists GPIO14 at `0x3c` and GPIO15 at `0x40`, so it can be dropped. `pciex4_reset=0` is still backed only by the quoted forum post, and the plan's `tnishinaga/pi5_hack` `config.txt` path returned 404 for me.

</details>

<details>
<summary>Details</summary>

## Source verification

The datasheet pad table has OD resetting to 1 and IE to 0, so clearing OD on TX and setting IE on both pads is needed, and the code does both. The remaining facts (UART0, IO_BANK0, PADS_BANK0, clocks_main, a4 = UART0 TX/RX, pad pull bits, `ranges`, root complex status bits) match.

The datasheet says "typically 48 MHz". `clk-rp1.c` gives the parents `pll_sys_pri_ph`, `pll_video`, `xosc` in that order, and `rp1.dtsi` assigns `PLL_SYS_PRI_PH` 100 MHz and xosc 50 MHz. The decode matches these facts but reads only the register, not the actual rate.

`PCIE_MISC_PCIE_STATUS` is `0x4068` with PHYLINKUP `0x10` and DL_ACTIVE `0x20` in `pcie-brcmstb.c`. `rp1.c` reads CHIP_ID at offset 0 and compares it to `RP1_C0_CHIP_ID`, whose value I could not locate in the fetched files. The kernel does not compare, which is the right call.

`pciex4_reset=0` is confirmed only as a quotation of a Raspberry Pi staff forum post on tnishinaga's page. The forum post itself returns 403, and several config.txt documentation paths returned 404. The config.txt comment states this accurately. That author's own SD boot printed nothing, so the first hardware run is the real test.

## Silent shutdown of the header console and the clock gap

`hdr_stage_c` ends by reading PeriphID0 and checking for `0x11`. That proves the APB side answers, nothing more. `hdr_init` then sets `hdr_base` and prints the `ok` line. Transmission needs `clk_uart`. If the clock is gated, 32 bytes fill the FIFO, the 33rd waits `HDR_SPIN` reads, and `HDR_TX` stores zero into `hdr_base`. From then on the header stays off and the debug UART shows no sign. On the first hardware attempt this is the most likely outcome next to RP1 being unreachable, and the troubleshooting text tells the user to read the `HDR:` line, which says `ok`.

The fix is small. Enable the clock when `CTRL.ENABLE` is clear, send one byte at the end of stage C and wait for the transmitter to go idle, and call `uart_puts_dbg` with a one-line warning from the timeout path.

## Post-init access and the fault handler

Init is well guarded. After init, `HDR_TX` and `uart_getc` read the header FR with plain loads. A link drop turns them into aborts that do not match `hdr_rd_ld`, so they reach `fault_handler`. The handler switches the MMU off and prints through `uart_puts`, which fans out to the header again and faults again. Setting `hdr_base = 0` first in the handler removes the loop at the price of the header not carrying the exception report in that rare case.

## Tests

The suite covers fan-out, fan-in from either console, a real translation-fault recovery, link-down, zero chip id, the register table, the divisor cases (50, 48, 100, 54 MHz, 9600 baud, the FBRD carry) and five detected mutations. It cannot cover an SError from a dead PCIe link, SCR_EL3.EA routing, the clock state, or any of issues 1, 2 and 4. QEMU's test double never produces a gated clock or a late abort. Not tested: a header console that goes dead after a successful init.

</details>

<details>
<summary>File map</summary>

Full diff: `git diff 24a8990..HEAD -- pi5 .kiro`.

- `pi5/src/hdruart.S` (new): guarded accessors, abort stubs, divisor and clock decode, `hdr_init` stages A-C, register table.
- `pi5/src/boot.S`: console fan-out in `uart_putc/puts/getc`, `hdr_init` call, unused `uart_puts_dbg`.
- `pi5/src/vectors.S`: entries 0x200 and 0x380 go to the stubs.
- `pi5/src/mmu.S`: RP1 window and PCIe root complex mapped Device-nGnRnE.
- `pi5/src/platform.inc`: constants and the `HDR_ENABLED` gate.
- `pi5/src/main.S`: self-test cases for divisor and clock decode.
- `pi5/Makefile`: `HDR=off`, `test-hdr`.
- `pi5/boot/config-pi5.txt`, `pi5/scripts/prep-sd-pi5.sh`: `pciex4_reset=0`, `--no-hdr-uart`.
- `pi5/tools/pi5_client.py`: port order usbmodem then usbserial.
- `pi5/tests/*`, `pi5/tools/hdr_test.py`: header suite, register check, fault case, prep case.
- `pi5/docs/*`, `pi5/README.md`, `.kiro/steering/project-context.md`: section, counts, steering paragraph.

</details>
