# Implementation Plan: Pi 5 header UART (GPIO14/15 via RP1) as a second console

Scope: `pi5/` only (plus `.agents/` records and `.kiro/steering/project-context.md`). Never touch `zero2w/`. Run `git pull --rebase` right before every commit and push. No worktree. Assembly only.

## Verified-facts table

| # | Fact | Value | Source (read this session) | Confidence |
|---|---|---|---|---|
| 1 | Firmware resets the PCIe x4 link (to RP1) before starting the kernel unless told otherwise; `pciex4_reset=0` in config.txt skips the reset, so firmware's RP1 setup survives into a bare-metal kernel | `pciex4_reset=0` | Quote of a Raspberry Pi staff post (forums.raspberrypi.com/viewtopic.php?p=2159255, cited by) https://tnishinaga.hatenablog.com/entry/2024/06/04/012033 ; same line in `tnishinaga/pi5_hack` `baremetal/XX_easy_rp1_uart/config.txt` and `XX_early_uart/config.txt` (raw.githubusercontent.com); also appears in a meta-raspberrypi issue (github.com/agherzan/meta-raspberrypi/issues/1459). The official config.txt doc page was not reachable (403/404), the forum post itself returned 403. | Medium. Option name and purpose are consistent across 3 independent mentions, none is the official doc. |
| 2 | RP1 peripheral window as CPU address | RP1 bus 0x4000_0000 = CPU 0x1f_0000_0000 (RP1 peripheral X at 0x1f_0000_0000 + (X - 0x4000_0000)) | tnishinaga article (mapping table); Linux `rp1.dtsi` (`reg = <0xc0 0x40030000 ...>` for uart0) with `bcm2712-rpi-5-b.dts` `ranges = <0xc0 0x40000000 0x02000000 0x00 0x00000000 0x00 0x00410000>`; `bcm2712.dtsi` pcie2 `ranges <0x02000000 0x0 0x0 0x1f 0x0 ...>`; Circle `include/circle/bcm2712.h` (`ARM_GPIO0_IO_BASE 0x1F000D0000`). | High that the address is right when the link is up and the BAR is placed by firmware. Whether firmware places it there on a bare-metal start: unverified (see risks). |
| 3 | RP1 UART0 base | 0x4003_0000 -> CPU **0x1f_0003_0000**, PL011 (periphid 0x00341011), 0x100 long | RP1 peripherals datasheet (https://datasheets.raspberrypi.com/rp1/rp1-peripherals.pdf, Table 3, text extracted locally); `rp1.dtsi` `serial@30000`; Circle `lib/serial.cpp` `s_BaseAddress[0] = 0x1F00030000UL` | High |
| 4 | IO_BANK0 | 0x400d_0000 -> CPU **0x1f_000d_0000**. GPIOn_STATUS at 8*n, GPIOn_CTRL at 8*n+4 (GPIO14 CTRL 0x1f000d0074, GPIO15 CTRL 0x1f000d007c). CTRL: FUNCSEL [4:0], OUTOVER [13:12], OEOVER [15:14], INOVER [17:16] | datasheet table 3; `pinctrl-rp1.c` (`RP1_GPIO_CTRL 0x0004`, field masks); tnishinaga `rp1_gpio.rs`; Circle `ARM_GPIO0_IO_BASE` | High |
| 5 | PADS_BANK0 | 0x400f_0000 -> CPU **0x1f_000f_0000**. VOLTAGE_SELECT at 0, pad n at 4+4*n (GPIO14 0x3c, GPIO15 0x40). Bits: SLEW 0, SCHMITT 1, PULL [3:2] (bit3 = pull-up), DRIVE [5:4], IE 6, OD 7 | datasheet table 3; `pinctrl-rp1.c` `RP1_PAD_*`; tnishinaga `Rp1PadsBank0`; Circle `ARM_GPIO0_PADS_BASE` | High (offset 4+4n from tnishinaga struct, not cross-checked in pinctrl driver) |
| 6 | UART function for GPIO14/15 | FUNCSEL = **4** (alt a4: GPIO14 = UART0_TX, GPIO15 = UART0_RX) | datasheet Table 4 (a4 row); `pinctrl-rp1.c` `PIN(14, pwm0, dpi, uart4, i2c3, uart0, ...)` (uart0 is 5th = a4); `rp1.dtsi` `rp1_uart0_14_15` (TX bias-disable, RX bias-pull-up); Circle `{14, 4}, {15, 4}` | High |
| 7 | UART0 reference clock | Datasheet: "clk_uart, typically 48 MHz". Circle uses 50,000,000 for RP1 UARTs. tnishinaga computed with 54 MHz. Linux `rp1.dtsi` assigns no rate to RP1_CLK_UART; `clk-rp1.c`: clk_uart is aux-mux only, parents `pll_sys_pri_ph` (aux 0, 100 MHz per dtsi), `pll_video` (1), `xosc` (2, 50 MHz per dtsi `clk_xosc`), max 100 MHz; regs in clocks_main (CPU 0x1f_0001_8000): CTRL +0x54 (ENABLE bit 11, AUXSRC [9:5]), DIV_INT +0x58 | datasheet 2.5.5; Circle `lib/serial.cpp`; `clk-rp1.c`; `rp1.dtsi` | **Unverified which rate the firmware leaves.** Decision: the kernel reads CTRL/DIV_INT and computes the rate (100 MHz/50 MHz source / DIV_INT), falls back to 50 MHz, and prints the rate it used. |
| 8 | RP1 SYSINFO chip id register | RP1 0x4000_0000 -> CPU 0x1f_0000_0000, CHIP_ID at +0, PLATFORM at +4 | Linux `drivers/mfd/rp1.c` (`RP1_SYSINFO_BASE 0x000000`, `SYSINFO_CHIP_ID_OFFSET 0`); datasheet table 3 (`sysinfo 0x40000000`) | High for the address. The expected value (`RP1_C0_CHIP_ID`) was not found in the fetched sources: the kernel does **not** compare against a constant. It treats a caught abort, 0x00000000 or 0xFFFFFFFF as "absent" and prints the value read. |
| 9 | Pi 5 PCIe RC register block (link status) | `pcie2` regs at CPU 0x10_0012_0000 (dtsi `reg = <0x10 0x00120000 0x00 0x9310>`); `PCIE_MISC_PCIE_STATUS` at +0x4068, PHYLINKUP bit 4 (0x10), DL_ACTIVE bit 5 (0x20); link up = both set | Linux `bcm2712.dtsi`; `pcie-brcmstb.c` (`brcm_pcie_link_up`) | High for offsets (same driver family as Circle `bcmpciehostbridge.cpp`). This block lies in a different 1 GiB L1 slot (index 64) than the debug UART (0x1040000000, index 65). |
| 10 | QEMU virt second UART | 0x0900_0000 is UART 0; a second `-serial` creates a PL011 at 0x0904_0000 (`info mtree -f` with two `-serial` shows both; with one `-serial` only 0x09000000). Inside the existing `DEV_BASE 0` 1 GiB Device block. Unassigned reads on virt raise an external abort in QEMU's ARM CPU model (to be confirmed in item 8; a translation-fault address is the guaranteed fallback). | Run locally: QEMU 11.1.3 `info mtree -f` | High for presence; abort behaviour to be confirmed |
| 11 | Existing console routines | `uart_init/puts/putc/getc/put_hex32/put_hex64/put_dec` in `src/boot.S`; `putc` clobbers only x1-x3 (callers `uart_put_hex32/dec` keep values in x4-x6 across it). `uart_getc` called from `chat.S` lines 335 and 1669 only. The fault handler prints with the MMU off through the same routines. | read | High |
| 12 | The reference bring-up on SD card boot did not work for the author | tnishinaga's RP1 UART code worked loaded over SWD but printed nothing when booted from SD with `pciex4_reset=0`; cause unknown to him | tnishinaga article (end) | Evidence of risk. Not explained. See "Top risk" below. |
| 13 | Bridge port on the Mac | `tools/esp32s3-bridge/boot.py` makes the bridge a CircuitPython `usb_cdc.data` port only; macOS names these `/dev/cu.usbmodem*`. `pi5_client.py` only globs `/dev/cu.usbserial-*` today. | read | High (naming of macOS ports: medium, check with `ls /dev/cu.*`) |

Top risk (unverified, cannot be tested here): the firmware may not leave RP1 reachable at 0x1f_0000_0000 even with `pciex4_reset=0` (fact 12). The design below makes that case harmless and visible. The fallback that would fix it (a full bare-metal PCIe RC driver, as Circle's `bcmpciehostbridge.cpp` does) is **out of scope** for this task and goes in the docs as a follow-up.

## RP1-usability decision and how an SError is avoided

The kernel does not assume RP1 works. `hdr_init` (new, core 0, after `uart_init`, before `main`) goes through gated stages. Every access to a non-RAM, non-debug-UART address uses one routine, `hdr_rd32` / `hdr_wr32`, which can be recovered from.

1. Build gates: `-DHDR_OFF` removes all of it (default on for `PLAT_PI5`; default off for `PLAT_VIRT` because plain QEMU has no second UART; `-DHDR_TEST` on virt selects the test double, see tests).
2. Stage A (Pi 5 only): read the RC link status (fact 9). `(status & 0x30) != 0x30` -> failure mode **F1: link down**. The RP1 window is **not touched at all** in F1 (a CPU read to a link-down outbound window ends in a PCIe completion timeout and may become an asynchronous SError that firmware at EL3 may route to a reset; this cannot be made safe). In F1 the warning goes to the debug UART only, and the docs say so.
3. Stage B: guarded read of RP1 CHIP_ID (fact 8). Caught abort, 0, or 0xFFFFFFFF -> failure mode **F2: window not usable**. The kernel then tries a guarded header attempt: the same init sequence (stage C) with every write guarded and every wait bounded; if all complete with no caught abort, the header console is enabled and the warning also appears on the header UART; otherwise the warning goes to the debug UART only. This covers decision (2) of the user without an unbounded access.
4. Stage C (success path): set GPIO14/15 function, pads, read clk_uart, program UART0, enable. Set `hdr_base` (the fan-out switch) only at the end.

How aborts are caught:
- Windows are mapped as Device-nGnRnE, so a load is non-posted and an unreachable window gives a synchronous external abort at the load (precise ELR). `hdr_rd32` is the only place that loads from RP1; its load instruction has a label `hdr_rd_ld`. Writes use `hdr_wr32` (store, then `dsb sy`, `isb`, and a read-back of the same register for registers that read back).
- `vectors.S`: entry 0x200 (current EL, SP_EL1, sync) and 0x380 (current EL, SError) no longer branch straight to `fault_handler`. The 0x200 stub compares `ELR_EL1` with the address of `hdr_rd_ld` / `hdr_wr_st`; on equality it sets `hdr_fault = 1`, advances ELR by 4, `eret`. Any other ELR branches to `fault_handler` unchanged, so real faults keep their current report (checked by the fault tests with `HDR_TEST` built in). The 0x380 stub: if `hdr_probe_active != 0` set `hdr_fault = 1` and `eret` without advancing; else `fault_handler`. The stubs use only x16/x17, which the guarded routines declare dead.
- `hdr_rd32/hdr_wr32` clear DAIF.A (`msr daifclr, #4`) only inside the access, `dsb sy; isb` before masking again, so a pending async abort is taken inside the guarded window. They set `hdr_probe_active` around that window.
- Bounded waits: every poll loop has a counter (`HDR_SPIN` = 100000 reads); on exhaustion the header console is marked dead (`hdr_base = 0`) and the kernel continues on the debug UART.
- Honest limit (goes in the docs): if firmware routes SError to EL3 (`SCR_EL3.EA`) the kernel handler never sees it; that cannot be checked from EL1 and is why F1 skips the access, and why a successful link-up check precedes any RP1 access.
- Under QEMU: the sync-abort catch is tested for real (see tests); the SError stub is reviewed, not run (QEMU virt gives no SError source).

## Console fan-out design (src/boot.S)

State (`.bss`, 8-byte aligned, shared by all cores): `hdr_base` (u64, 0 = header console off; else base of a PL011 that accepts DR/FR access).

- `uart_putc` (w0 = char; clobbers x1-x3 only, as today): write to the debug UART exactly as now, then `ldr x1,=hdr_base; ldr x1,[x1]; cbz x1, done`; poll `FR` bit 5 (TXFF) of `hdr_base` with counter w3 = `HDR_SPIN`; on timeout store 0 into `hdr_base` (address reloaded into x2) and drop the char; else `str w0,[x1]`. The debug UART path is unchanged, so output to it can never depend on RP1.
- `uart_puts` (x0 = string; clobbers x1-x4 today): keep its loop but add the same header write per character inside the loop in x1-x4 (x2 is reused after the debug write; use x4 as counter) so the register contract is unchanged. If that does not fit in x1-x4, make `uart_puts` call `uart_putc` per character, keeping the string pointer in x4 (x3 is clobbered by putc): the contract is checked against all `bl uart_puts` call sites (grep shows uses in main.S, chat.S, vectors.S, llmjob.S etc.; none may keep a live value in x4). Pick whichever passes the full test suite; document the final clobber list in the comment above the routine.
- `uart_getc` (returns w0): loop: debug `FR.RXFE` clear -> read debug `DR`; else if `hdr_base != 0` and header `FR.RXFE` clear -> read header `DR` (mask 0xFF); else `yield` and repeat. Clobbers x1-x3 (today x1-x2): the coder checks `chat.S` lines 335 and 1669 (the only callers) keep nothing live in x3. Break/framing error bits in DR are ignored as today.
- `uart_put_hex32/hex64/dec` unchanged (they go through `uart_putc`).
- `uart_init` unchanged. `hdr_init` is a new routine in new file `src/hdruart.S` (global), called from `_start` after `bl uart_init`; it returns with all registers it uses saved in the callee-saved set `main` does not care about (nothing is live across the call but sp).
- Both consoles are equals: no "primary". Interleaved input from both is accepted as it arrives; there is no locking beyond the existing single-reader model.
- Warnings: `hdr_init` prints through `uart_puts` (fan-out already on if stage C succeeded) and, for F1, with a separate `uart_puts_dbg` entry that writes to the debug UART only. Message lines (exact text used by tests and docs):
  - `HDR: RP1 chip_id=0x........ uart clk=...Hz 115200 8N1 ok`
  - `HDR: RP1 link down (pcie status=0x........); header UART off. config.txt needs pciex4_reset=0`
  - `HDR: RP1 not usable (chip_id=0x........ or access aborted); header UART off`
  - `HDR: off (build)` is not printed when `HDR_OFF` (no change in output at all)

## Register sequence (stage C), RP1 addresses are CPU addresses (fact 2)

Table `hdr_init_seq` in `.rodata` of `src/hdruart.S`, entries `{u64 addr, u32 clear_mask, u32 set_mask}`, applied as `new = (old & ~clear) | set`, terminated by addr 0. Pi 5 values:
1. GPIO14 CTRL `0x1f000d0074`: clear `0x0001f01f`... exactly: clear FUNCSEL 0x1f | OUTOVER 0x3000 | OEOVER 0xc000 | INOVER 0x30000 = `0x0003f01f`, set `4`.
2. GPIO15 CTRL `0x1f000d007c`: same.
3. Pad GPIO14 `0x1f000f003c`: clear OD (bit 7) and pull bits (`0x8c`), set IE (bit 6) | SCHMITT (bit 1) = `0x42` (IE kept set, as the Linux pinctrl default). Value pair: clear `0x8c`, set `0x42`.
4. Pad GPIO15 `0x1f000f0040`: clear OD and pull-down (`0x84`), set IE | SCHMITT | PULLUP (`0x4a`) (Linux dtsi: RX `bias-pull-up`).
5. clk_uart is read, not written: `CTRL 0x1f00018054`, `DIV_INT 0x1f00018058` (`hdr_clk_rate`: source by AUXSRC [9:5]: 0 -> 100,000,000, 2 -> 50,000,000, others -> 50,000,000 and the message says `assumed`; rate = source / max(DIV_INT,1); ENABLE bit 11 clear -> 50,000,000 assumed). Build override `-DHDR_UART_CLK=N` skips the readback.
6. UART0 `0x1f00030000` (PL011 offsets as `src/boot.S`): `CR=0`; bounded wait `FR.BUSY` (bit 3) clear; `ICR=0x7FF`; `IMSC=0`; `IBRD`/`FBRD` from `hdr_baud_calc(clk, 115200)`; `LCRH=0x70`; `CR=0x301`.

`hdr_baud_calc` (pure function, w0 = clock Hz, w1 = baud; returns w0 = IBRD, w1 = FBRD): `div64 = round(clk * 4 / baud)` computed as `IBRD = clk / (16*baud)`, `FBRD = round((clk % (16*baud)) * 64 / (16*baud))`; if FBRD reaches 64, IBRD += 1, FBRD = 0. Expected: 50 MHz -> (27, 8); 48 MHz -> (26, 3); 100 MHz -> (54, 16); 54 MHz -> (29, 19). The coder re-checks all four with python before writing the test.

## Test design

All tests run on QEMU virt. New build flags: `-DHDR_OFF`, `-DHDR_TEST` (virt only: header console = QEMU's second PL011 at 0x09040000; stage A skipped, stage B guarded-reads its PeriphID0 at +0xFE0 (value 0x11), stage C skips pads/clock and uses 50 MHz), `-DHDR_TEST_BAD` (stage B reads `0x1_0000_0000`, unmapped, guaranteed translation fault = caught sync abort), `-DHDR_MUTATE=1|2|3`.

1. **Self-test cases** in `src/main.S` (run in every build, new PASS lines): `hdr_baud_calc` for 50 MHz, 48 MHz, 100 MHz at 115200 and one other baud; the `FBRD == 64` carry case; `hdr_clk_rate` decode of synthetic CTRL/DIV_INT values (a pure helper taking the two register values in w0/w1, no MMIO). Update the documented PASS counts (236 -> new total; the coder reads the new total from the run).
2. **Fan-out / fan-in under QEMU** (`tests/run-hdrtests.sh`, `make test-hdr`, added to `test-virt`; helper `tools/hdr_test.py`): kernel built with `-DHDR_TEST`, QEMU `-serial file:A -serial file:B`.
   - H1: boot self-test: A and B both contain the banner, `HDR: RP1 chip_id=... ok` line and `SELFTEST PASS`; A and B tails equal after the `HDR:` line.
   - H2: skip path: `-DHDR_TEST_BAD`, one `-serial`: boots, prints `HDR: RP1 not usable`, then `SELFTEST PASS` (proves the guarded read recovers from a real synchronous abort and the kernel carries on). A second case runs `-DHDR_TEST` with a single `-serial` (no second UART): the coder reports whether QEMU raises an abort there; the test accepts either `HDR: ... ok`-less boot with `SELFTEST PASS` or the skip line, and fails only on a hang or `EXCEPTION`.
   - H3: input from either: kernel `-DHDR_TEST -DLLM_JOB`-style tiny-model chat as in `tools/chat_test.py` (copy its launcher; QEMU `-serial` chardevs on sockets): send `/clear` on UART 0, then on UART 1, each time expect `ctx=0/N` on **both** outputs; then a prompt line typed on UART 1 gets its reply on both.
   - H4: real faults still reported with the probe stubs present: `tests/run-faulttests.sh` gets one more case (`null_read` built with `-DHDR_TEST`, two serials) expecting the unchanged `EXCEPTION esr=96000007 ...` line on both serials.
   - H5: `-DHDR_OFF` virt build: `make test` output is byte-identical in the PASS/banner part to before (the existing suites run the default virt build, which has the header off; they must all stay green: `make test`, `test-faults` 10, `test-model` 66, `test-llm` 110, all plus the new counts).
3. **Host-side register-sequence check** `tests/hdr_regcheck.py` (called from `run-hdrtests.sh`): reads `hdr_init_seq` from `build-pi5/kernel8.elf` (built `PLATFORM=pi5`, `llvm-nm` for the symbol, `llvm-objdump -s` for the bytes) and compares every entry with a table written in the script from the documented values (facts 2-6 with source comments), and checks `hdr_baud_calc` expectations by running the python mirror on the same inputs as the QEMU self-test. A change to any address or value fails the check.
4. **Mutation checks** in the existing style (built per-case, must be detected, `PASS ... detected` lines):
   - `HDR_MUTATE=1`: FBRD rounding removed -> self-test baud case FAILs.
   - `HDR_MUTATE=2`: `uart_putc` skips the header (or only the debug UART) -> H1 detects A != B.
   - `HDR_MUTATE=3`: `uart_getc` ignores the header UART -> H3 detects no reply to UART 1 input.
   - `HDR_MUTATE=4`: `hdr_init_seq` GPIO14 FUNCSEL 4 -> 5 -> `hdr_regcheck.py` fails (run against the pi5 build).
   - `HDR_MUTATE=5`: sync-abort stub advances ELR by 0 (would loop) is not run; instead `5` makes the stub never match, expecting H2 to report `EXCEPTION` (proves H2 actually exercises the recovery).
5. Not testable here (goes in the docs "Unverified" list): fact 1 (firmware keeps RP1 up), the BAR placement, UART clock, SError routing, pin electrical levels.

## Ordered steps

- [ ] 1. Add platform constants and flags. In `src/platform.inc` define for `PLAT_PI5`: `RP1_BASE 0x1f00000000`, `PCIE_RC_BASE 0x1000120000`, `HDR_UART0_BASE`, `HDR_IO_BANK0`, `HDR_PADS_BANK0`, `HDR_CLK_MAIN`; for `PLAT_VIRT`: `HDR_UART0_BASE 0x09040000`. Add `HDR_ENABLED` logic: on unless `HDR_OFF`; for virt only with `HDR_TEST` or `HDR_TEST_BAD`. `Makefile`: nothing needed except documenting `EXTRA_CFLAGS=-DHDR_OFF` (add a `HDR=off` make variable that appends `-DHDR_OFF`) and `print-consts` unaffected (`linker/consts.S` read; do not add symbols that change `tests/platform.sh` output).
  Files: `src/platform.inc`, `Makefile`.
  Verify: `make PLATFORM=pi5 && make PLATFORM=virt` build; `make test` still 236 PASS + SELFTEST PASS.

- [ ] 2. Map the RP1 window and RC register block in `src/mmu.S` (Pi 5 and `HDR_ENABLED` only): two more 1 GiB Device blocks in L1 (`D_DEVICE_BLK | RP1_BASE` at index 124, `D_DEVICE_BLK | 0x1000000000` at index 64), same code as the existing `DEV_BASE` entry. Update the header comment table. Virt needs no change (0x09040000 lies in the existing Device block).
  Files: `src/mmu.S`.
  Verify: `make test-faults` (10 still pass, in particular `unmapped_gap`), `make PLATFORM=pi5` builds.

- [ ] 3. Create `src/hdruart.S`: `hdr_rd32`, `hdr_wr32` (guarded accessors with labels `hdr_rd_ld`, `hdr_wr_st`, `hdr_probe_active`, `hdr_fault`), `hdr_baud_calc`, `hdr_clk_decode`, `hdr_init_seq` table, `hdr_init` (stages A-C with messages), mutation hooks. Add the guard stubs in `src/vectors.S` for entries 0x200 and 0x380 as designed (others unchanged).
  Files: `src/hdruart.S` (new, picked up by `$(wildcard src/*.S)`), `src/vectors.S`.
  Verify: `make PLATFORM=virt` and `PLATFORM=pi5` build; `make test-faults` 10 pass (stubs forward every non-probe fault).

- [ ] 4. Fan-out in `src/boot.S`: `hdr_base` in `.bss`, `uart_putc`, `uart_puts`, `uart_getc` as designed; call `hdr_init` after `bl uart_init` in `_start` (guarded by `HDR_ENABLED`); add `uart_puts_dbg`. Check `chat.S` call sites of `uart_getc` and all `uart_puts` callers for live x3/x4.
  Files: `src/boot.S`.
  Verify: `make test` (236 PASS, banner and output unchanged with the header off), `make test-llm` 110.

- [ ] 5. Self-test cases in `src/main.S` for `hdr_baud_calc`, the carry case and `hdr_clk_decode`. Update PASS-count mentions (README.md, docs/testing-notes.md, docs/results.md if they carry the 236 figure; grep first).
  Files: `src/main.S`, docs.
  Verify: `make test` shows the new count, all PASS.

- [ ] 6. Test harness: `tests/run-hdrtests.sh` (H1-H4 and mutations 1-3, 5), `tools/hdr_test.py` (two-serial launcher, modelled on `tools/chat_test.py` and the `Qemu` class of `tools/fim_test.py`), `tests/hdr_regcheck.py` + mutation 4, extra case in `tests/run-faulttests.sh`, `make test-hdr`, add to `test-virt`. Confirm the H2 "single serial with -DHDR_TEST" behaviour and record it in the docs.
  Files: `tests/run-hdrtests.sh`, `tools/hdr_test.py`, `tests/hdr_regcheck.py`, `tests/run-faulttests.sh`, `Makefile`.
  Verify: `make test-hdr` all PASS; `make test-virt` all four old suites plus hdr green (`make test` 236+new, `test-faults` 10+1, `test-model` 66, `test-llm` 110).

- [ ] 7. Firmware config and card prep: add `pciex4_reset=0` with a comment (what it does, source, that it is needed only for the header UART) to `boot/config-pi5.txt`; `scripts/prep-sd-pi5.sh`: new option `--no-hdr-uart` (adds `-DHDR_OFF` to EXTRA_CFLAGS and drops the `pciex4_reset` line from the generated config, using the same `sed` mechanism that already removes the `initramfs` lines), print the line in the final config listing; usage comment updated. Extend the `g_prep` dry-run test in `tests/run-llmtests.sh` (line ~635) to assert the generated config has `pciex4_reset=0` and the `--no-hdr-uart` variant does not.
  Files: `boot/config-pi5.txt`, `scripts/prep-sd-pi5.sh`, `tests/run-llmtests.sh`.
  Verify: `scripts/prep-sd-pi5.sh /tmp/x --dry-run --no-model` prints the config with the line; `make test-llm` still passes with the extended prep case.

- [ ] 8. Host client: `tools/pi5_client.py` default port discovery tries `/dev/cu.usbmodem*` then `/dev/cu.usbserial-*` (bridge shows as CDC data port), error text and docstring mention the bridge; no protocol change (115200, 64-byte paced chunks already match the bridge). Verify by `tools/fim_test.py --client` (QEMU socket path unchanged) and a unit check of the glob order with a monkeypatched `glob.glob`.
  Files: `tools/pi5_client.py`.
  Verify: `tools/fim_test.py --client` as in `tests/run-llmtests.sh --fim` (existing group `fim` stays green).

- [ ] 9. Docs. `docs/hardware-bringup-pi5.md`: new section "Header UART with the ESP32-S3 bridge": wiring (S3 GND -> pin 6, S3 D6/TX -> pin 10 (Pi RX, GPIO15), S3 D7/RX -> pin 8 (Pi TX, GPIO14); swap TX/RX if silent; 3.3 V), flashing note (`tools/esp32s3-bridge/`), `ls /dev/cu.*` then `screen /dev/cu.usbmodem* 115200`, expected output (firmware lines are on the debug UART only; banner, `NEON OK`, `HDR: RP1 chip_id=0x... uart clk=... ok`, `SMP cores=4`, ...), the F1/F2 warnings and what each means, "no output at all on pins 8/10 after power-on with TX/RX tried both ways most likely means RP1 was not reachable: check `pciex4_reset=0` is in the card's `config.txt`, update the EEPROM, then try `--no-hdr-uart`-free rebuild; connect the 3-pin debug UART once to read the `HDR:` line", the honest limits (F1 prints on the debug UART only, SError routing), facts table sources, and the follow-up (own PCIe RC driver). Replace the sentence in "Serial wiring" that says the header UART is not supported; add the new unverified items to "Unverified assumptions"; troubleshooting rows. Also update `docs/architecture.md`, `docs/commands.md` (console paragraph), `pi5/README.md`, `docs/testing-notes.md` (new suite and counts), `docs/results.md` if it lists counts. Steering `.kiro/steering/project-context.md`: add a paragraph "pi5 header UART (task pi5-header-uart, QEMU only)" with the design, flags, counts, unverified list; update the Layout counts.
  Files: the docs above, `.kiro/steering/project-context.md`.
  Verify: `make test-virt` and `make test-hdr` still green (docs-only change; counts quoted in docs equal the measured ones).

- [ ] 10. Final run and publish: `make test-virt`, `make test-hdr`, `make PLATFORM=pi5` (kernel size noted in docs), `git status` shows only `pi5/`, `.agents/`, `.kiro/steering/`. Write `.agents/tasks/pi5-header-uart/` review notes if the workflow asks. `git pull --rebase`, commit, `git pull --rebase` again, push.
  Verify: `git log -1 --stat` lists no `zero2w/` path.

## User commands (go into the final report and the doc section)

```
cd /Users/antoniociolino/baremetal-pi-ternary-llm/pi5
git pull --rebase
FD=/Volumes/FastDisk/ai/bitnet-baremetal
scripts/prep-sd-pi5.sh /Volumes/BOOT --no-model          # stage 1: banner + self-test, header UART on, pciex4_reset=0 in config.txt
# later: scripts/prep-sd-pi5.sh /Volumes/BOOT            # default model
ls /dev/cu.*                                             # the S3 bridge shows up as /dev/cu.usbmodem*
screen /dev/cu.usbmodemXXXX 115200                       # Ctrl-A K Y quits
# client over the bridge:
$FD/venv/bin/python tools/pi5_client.py --port /dev/cu.usbmodemXXXX chat 'hello'
```
Wiring: S3 GND -> Pi pin 6, S3 D6/TX -> Pi pin 10, S3 D7/RX -> Pi pin 8; swap pins 8/10 if silent.

## File list

New: `src/hdruart.S`, `tests/run-hdrtests.sh`, `tests/hdr_regcheck.py`, `tools/hdr_test.py`.
Modified: `src/platform.inc`, `src/mmu.S`, `src/vectors.S`, `src/boot.S`, `src/main.S`, `Makefile`, `boot/config-pi5.txt`, `scripts/prep-sd-pi5.sh`, `tests/run-faulttests.sh`, `tests/run-llmtests.sh` (prep case), `tools/pi5_client.py`, `docs/hardware-bringup-pi5.md`, `docs/architecture.md`, `docs/commands.md`, `docs/testing-notes.md`, `docs/results.md` (if counts), `README.md` (pi5), `../.kiro/steering/project-context.md`.

## Unverified items (final list)

1. Firmware leaves RP1 reachable at 0x1f_0000_0000 with `pciex4_reset=0` (forum quote only; the one SD-boot attempt found, tnishinaga's, printed nothing and is unexplained).
2. RP1 UART reference clock actually left by firmware (48/50/100 MHz candidates); handled by readback, not confirmed.
3. SError routing at EL1 on this firmware (EL3 `SCR_EL3.EA`); sync-abort recovery is tested only on QEMU.
4. Pad register field semantics for TX/RX (pad offset 4+4n verified from one source only).
5. RP1 chip id constant (not compared).
6. QEMU single-serial `-DHDR_TEST` behaviour (confirm in step 6).
7. Pin electrical behaviour and bridge TX/RX orientation.
