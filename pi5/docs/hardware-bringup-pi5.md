# Hardware bring-up: Raspberry Pi 5 (unverified)
**Nothing in this guide has been run on a Pi 5.** The Pi 5 code is tested only under QEMU (`virt`
machine, Cortex-A76 CPU, `make test-virt`), because QEMU 11.1.3 has no raspi5 machine. Every
statement about the real board is a reading of documentation or a device tree, and is repeated in
"Unverified assumptions" at the end. Zero 2 W bring-up is in [hardware-bringup.md](hardware-bringup.md).

Sources read when this was written (fetched as data, none of it run):
- config.txt options `kernel`, `arm_64bit`, `initramfs`, `uart_2ndstage`:
  `documentation/asciidoc/computers/config_txt/boot.adoc` in github.com/raspberrypi/documentation
  (the same text as raspberrypi.com/documentation/computers/config_txt.html, which refused the fetch
  with HTTP 403). It says the Pi 5 firmware loads `kernel_2712.img` by default and falls back to
  `kernel8.img`, that `initramfs` takes a file and an address with no `=`, that several
  comma-separated files are concatenated in memory, and that `uart_2ndstage=1` enables debug
  logging to the UART.
- Board overview (`computers/sbcs/sbc-models.adoc`): a dedicated 3-pin JST header for UART debug
  between the two micro-HDMI ports; its datasheet is RP-008189-DS (pip.raspberrypi.com). The pin
  order was not read.
- Device tree (`bcm2712.dtsi`, `bcm2712-rpi.dtsi`, `bcm2712-rpi-5-b.dts`, branch rpi-6.12.y of
  github.com/raspberrypi/linux): the debug UART is `uart10`, an `arm,pl011` at `serial@7d001000`
  inside `soc@107c000000` whose `ranges` map child address 0 to 0x10_0000_0000, so the bus address
  is 0x10_7d00_1000. That equals `UART_BASE` in `src/platform.inc`. The DTS marks `uart10` as the
  console UART. The four CPUs have `reg` 0x000, 0x100, 0x200, 0x300 (MPIDR Aff1 = core number, equals
  `PSCI_AFF_SHIFT 8`), `enable-method = "psci"`, and the `psci` node uses `method = "smc"` (equals
  `PSCI_CALL`). No constant in `src/platform.inc` had to change.
- Firmware files: github.com/raspberrypi/firmware, branch stable, `boot/` holds
  `bcm2712-rpi-5-b.dtb`, the file `scripts/prep-sd-pi5.sh` downloads.

## What you need
- Raspberry Pi 5, 8 GB (the default build uses 8128 MB; on a 4 GB board use `--ram-mb 3072`).
- The official 27 W USB-C supply. Four A76 cores at full load draw more than a weak supply gives.
- micro SD card with one FAT32 partition (MBR). `scripts/prep-sd-pi5.sh` never formats or partitions.
- A 3.3 V USB-to-UART adapter, the Raspberry Pi Debug Probe, or the ESP32 bridge in `hardware/` and
  `tools/esp32s3-bridge/`. Do not use 5 V levels.
- A cable for the 3-pin debug header. The connector is JST-SH (1.0 mm pitch), not JST-PH (2.0 mm, does not fit). Easiest: the Raspberry Pi Debug Probe, which plugs in with its own cable and shows up on the Mac as USB serial, so no ESP32 bridge is needed. USB serial straight from the board is GitHub issue #1.
- Current EEPROM firmware (update with Raspberry Pi Imager, Misc utility images, Bootloader), since
  `uart_2ndstage`, `kernel=` and the 2712 kernel lookup are firmware features.

## Serial wiring (3.3 V, no level shifter)
Console: the dedicated debug UART, not the GPIO header.
| Bridge | Pi 5 debug header |
|---|---|
| GND | GND |
| bridge RX | Pi TX |
| bridge TX | Pi RX |
Pin order on the 3-pin header: not read here; take it from the datasheet RP-008189-DS or the labels
on the board. Crossing TX and RX is the usual first mistake (it was on the Zero 2 W). The 40-pin header
UART (GPIO14/15, behind the RP1 chip on PCIe) is a second console of this build, equal to the debug
UART; see "Header UART with the ESP32-S3 bridge" below.
Terminal on the Mac: `screen /dev/cu.usbmodem* 115200` (Debug Probe, ESP32-C6) or
`screen /dev/cu.usbserial* 115200`. 115200 8N1, no flow control. Quit `screen` with Ctrl-A K Y.
The kernel does not set the baud rate on the Pi 5 (it does not know the UART clock); it relies on the
firmware's setup with `uart_2ndstage=1` (unverified).

## Header UART with the ESP32-S3 bridge
QEMU only so far: the kernel (`src/hdruart.S`, console fan-out in `src/boot.S`) also drives UART0 inside the RP1 I/O chip on the 40-pin header, so the ESP32-S3 USB-serial bridge works as on the Zero 2 W. Both consoles are equal: everything is printed on both, input is accepted from either (do not type on both at once). The kernel never depends on it: with RP1 unreachable the header console stays off and the debug UART works as before.

Wiring (3.3 V, no level shifter; the same as `tools/esp32s3-bridge/bridge.py`):
| XIAO ESP32-S3 | Pi 5 40-pin header |
|---|---|
| GND | pin 6 (GND) |
| D6 / TX (GPIO43) | pin 10 (GPIO15, Pi RX) |
| D7 / RX (GPIO44) | pin 8 (GPIO14, Pi TX) |
If the terminal stays silent, swap the two data wires (pins 8 and 10 on the bridge side) and power-cycle the Pi.

Card and terminal:
```
cd /Users/antoniociolino/baremetal-pi-ternary-llm/pi5
scripts/prep-sd-pi5.sh /Volumes/BOOT --no-model     # header UART on, config.txt gets pciex4_reset=0
ls /dev/cu.*                                         # the bridge is /dev/cu.usbmodem* (CircuitPython data port)
screen /dev/cu.usbmodemXXXX 115200                   # Ctrl-A K Y quits
```
Flash the bridge first if needed (`tools/esp32s3-bridge/`, CircuitPython `boot.py` + `bridge.py`). `scripts/prep-sd-pi5.sh ... --no-hdr-uart` builds without the header console (`-DHDR_OFF`, same as `make HDR=off`) and leaves `pciex4_reset=0` out of `config.txt`. The host client works over the bridge: `$FD/venv/bin/python tools/pi5_client.py --port /dev/cu.usbmodemXXXX chat 'hello'` (default port: `$PI5_PORT`, else the first `/dev/cu.usbmodem*`, else `/dev/cu.usbserial-*`).

Expected output on the bridge (the firmware's own log is on the debug UART only):
```
HDR: RP1 chip_id=0x........ uart clk=50000000Hz 115200 8N1 ok
Hello from bare-metal Pi 5
NEON OK
SMP cores=4
...
SELFTEST PASS
```
The `HDR:` line is printed first, on both consoles. The clock may differ; `assumed` follows it when the rate could not be decoded from the RP1 clock block, `clk_uart was off, enabled by kernel` when the firmware left the clock gated (the kernel then sets xosc, DIV_INT 1), and `(source rate from devicetree, not measured)` always on hardware: the rate comes from the register decode and Linux's device tree, not from a frequency counter. If the line says `ok` but the bridge shows garbage, the real rate differs from the one printed. Before the line is printed the kernel sends one CR on the header UART and waits for the transmitter to drain, so a gated clock or a UART in reset gives `not usable`, not a false `ok`. Warnings (debug UART always; header UART only where stated):
| Line | Meaning | On the header UART? |
|---|---|---|
| `HDR: RP1 link down (pcie status=0x........); header UART off. config.txt needs pciex4_reset=0` | PCIe link status (root complex register 0x10_0012_4068) lacks PHYLINKUP|DL_ACTIVE (0x30). The RP1 window is not touched at all. | No: nothing can be written to RP1 safely. |
| `HDR: RP1 not usable (chip_id=0x........ or access aborted); header UART off` | The RP1 chip id read aborted, returned 0 or 0xFFFFFFFF, or the UART setup failed. If the read aborted nothing else is written to RP1. | No. |
| `HDR: RP1 chip_id=0x........ looks wrong but the UART answers; header UART on` | Chip id 0 or 0xFFFFFFFF without an abort, but the UART was programmed and answers as a PL011: header console on. | Yes. |
| `HDR: header UART transmit timed out; header UART off` | After a successful start the header TX FIFO stayed full for `HDR_SPIN` polls (for example the RP1 link dropped). The header console is switched off and the byte dropped. | No. |
A fault whose address is in the RP1 window or the PCIe root complex block (or an SError) switches the header console off before the `EXCEPTION` report is printed, so the report cannot fault again through the header; it then appears on the debug UART only. Header RX polls are not guarded individually: a link drop there ends in that fault report.
If the debug UART is not connected, the link-down, not-usable and timeout cases give no visible warning anywhere (the header console is off or unsafe in all of them).

No output at all on pins 8/10 after power-on, with TX and RX tried both ways: most likely RP1 was not reachable, so the header console stayed off. Check that the card's `config.txt` contains `pciex4_reset=0` (a card made with `--no-hdr-uart` does not), update the EEPROM (Raspberry Pi Imager, Misc utility images, Bootloader) and try again. Then connect the 3-pin debug UART once (see Serial wiring) and read the `HDR:` line: it names the case. Also check that the bridge is not at another baud rate (115200 8N1) and GND is on pin 6.

What the kernel does (facts used; confidence in brackets, none was observed on a Pi 5):
1. `pciex4_reset=0` in config.txt makes the firmware skip resetting the PCIe link, so RP1 stays set up. [medium: a Raspberry Pi staff forum post quoted at tnishinaga.hatenablog.com/entry/2024/06/04/012033 and used in tnishinaga/pi5_hack `baremetal/XX_easy_rp1_uart/config.txt`; the official config.txt page does not list the option; the author's own SD-card boot with this option printed nothing, cause unknown]
2. RP1 bus address 0x4000_0000 is CPU address 0x1f_0000_0000 [high: `rp1.dtsi`/`bcm2712-rpi-5-b.dts` ranges, Circle `bcm2712.h`]. `mmu.S` maps that 1 GiB (L1 slot 124) and the PCIe root complex block 0x10_0000_0000 (slot 64) as Device-nGnRnE.
3. UART0 (PL011) at RP1 0x4003_0000 (CPU 0x1f_0003_0000), IO_BANK0 0x400d_0000 (GPIOn CTRL at 8n+4), PADS_BANK0 0x400f_0000 (pad n at 4+4n) [high: RP1 peripherals datasheet table 3, `pinctrl-rp1.c`, Circle].
4. GPIO14/15 function a4 (FUNCSEL 4) = UART0 TX/RX [high: datasheet table 4, `pinctrl-rp1.c`, `rp1.dtsi` `rp1_uart0_14_15`, Circle]; pads: TX no pulls, RX pull-up, input enable and Schmitt on.
5. UART clock `clk_uart` (datasheet: "typically 48 MHz"; Circle uses 50 MHz): the kernel reads the clock block (CPU 0x1f_0001_8000, CTRL +0x54, DIV_INT +0x58, `clk-rp1.c`), computes the rate from the source (100 MHz PLL or 50 MHz xosc per `rp1.dtsi`) and falls back to 50 MHz ("assumed"); it prints the rate used. IBRD/FBRD follow from it (50 MHz: 27/8, 48 MHz: 26/3, 100 MHz: 54/16). [unverified which rate the firmware leaves]
6. Link status: `pcie2` registers at 0x10_0012_0000, `PCIE_MISC_PCIE_STATUS` +0x4068, bits 4 (PHYLINKUP) and 5 (DL_ACTIVE) [high: `bcm2712.dtsi`, `pcie-brcmstb.c`].
The register sequence is the table `hdr_init_seq` in `src/hdruart.S`; `tests/hdr_regcheck.py` compares it with the documented values.

How RP1 failures are survived: every access to RP1 or the root complex goes through `hdr_rd32`/`hdr_wr32`. They unmask SError only around the access, the window is Device-nGnRnE (a load is not posted), and `vectors.S` sends an abort at those instructions (synchronous), or any SError while the access is active, to a stub that records it and continues. All other exceptions go to the fault handler unchanged. Every poll is bounded (`HDR_SPIN` = 100000 reads), a timeout while printing switches the header console off. Honest limits: if the firmware routes SError to EL3 (`SCR_EL3.EA`) the kernel never sees it (the link-down check before any RP1 access exists for that reason); the caught-abort path is tested only on QEMU; with the header console on, a pulled bridge wire only drops header output after a timeout.

Not verified (to report back): whether the first check, the read of the PCIe root complex status register (0x10_0012_4068), can hang instead of aborting when the firmware leaves the PCIe bridge in reset (Linux `pcie-brcmstb.c` warns that a shut-down controller can hang on access; with only the header UART connected a hang and a header console that stayed off look the same: silence); whether the firmware leaves RP1 reachable at 0x1f_0000_0000 with `pciex4_reset=0`, the UART clock, SError routing, the pad register fields (offsets 4+4n confirmed by the datasheet PADS_BANK0 table, GPIO14 0x3c, GPIO15 0x40; the bit meanings are from the datasheet but untried on a board), the measured UART clock (the kernel decodes it and enables `clk_uart` if gated), the RP1 RESETS block (not checked; the TX drain test would catch UART0 held in reset), `pciex4_reset=0` (only a quoted Raspberry Pi staff forum post on tnishinaga's page; the pi5_hack config.txt, `baremetal/XX_easy_rp1_uart/config.txt` on its develop branch, contains `pciex4_reset=0` with the forum link; the official config.txt page does not list the option), the RP1 chip id value (not compared), and the pin levels and TX/RX orientation of the bridge. Follow-up if RP1 is not reachable: a PCIe root complex driver in the kernel (as Circle's `bcmpciehostbridge.cpp`), out of scope here.

Tests (QEMU virt, `make test-hdr`, `tests/run-hdrtests.sh`): header console = QEMU's second PL011 (`-DHDR_TEST`): identical output on both, input from either, a null-read fault reported on both, RP1-absent paths (`-DHDR_TEST_BAD` real translation fault the stub recovers from, `-DHDR_TEST_ZERO`, `-DHDR_TEST_DOWN`; with `-DHDR_TEST` and no second serial QEMU returns 0 for the unassigned address, no abort), `tools/pi5_client.py` over the second console, the register table check and mutations `-DHDR_MUTATE=1..5`.

## LED stage diagnostic (no console needed)
`scripts/prep-sd-pi5.sh /Volumes/BOOT --no-model --led-diag` builds with `-DLED_DIAG` (`src/leddiag.S`): the
green ACT LED (GPIO 9 of the BCM2712 always-on GPIO block, not behind PCIe) goes off for 1 s, then blinks
a count at each boot stage, with 1 s gaps: 1 kernel entered, 2 MMU on, 3 about to read the PCIe link
status, 4 link up, 5 RP1 chip id read returned, 6 header UART programmed, 7 self-test done, then a fast
continuous blink. Link down or unusable RP1 skips to 7 (1 2 3 7, or 1 2 3 4 5 7). A hang shows its last
count and then nothing. Pi 5 only (QEMU virt has no such GPIO). Unverified on hardware.

## Preparing the card
```
FD=/Volumes/FastDisk/ai/bitnet-baremetal
scripts/prep-sd-pi5.sh /Volumes/BOOT --no-model                            # stage 1: banner, self-test
scripts/prep-sd-pi5.sh /Volumes/BOOT --model $FD/Falcon-E-1B-Instruct.bin # stage 2: ternary instruct
scripts/prep-sd-pi5.sh /Volumes/BOOT                                       # stage 3: TinyLlama (default)
```
The script builds `PLATFORM=pi5` into `build/sd-pi5`, downloads the DTB once (`build/firmware-pi5`),
and writes `kernel8.img`, `config.txt`, `bcm2712-rpi-5-b.dtb` and `model.bin`. It copies no
`bootcode.bin`, `start*.elf` or `fixup*.dat`: the Pi 5 firmware is in its SPI EEPROM. Options:
`--split 256` (model in pieces, one `initramfs` line, 80 character limit), `--ram-mb N` (default
8128, rebuilds with `-DRAM_MB_SET=N`; 3072 on a 4 GB board), `--single-core`, `--dry-run`.
The `initramfs` address in `config.txt` is `MODEL_BASE` from `make PLATFORM=pi5 print-consts`
(`0x00800000`). `boot/config-pi5.txt` is the template: `arm_64bit=1`, `kernel=kernel8.img` (so the
firmware does not look for `kernel_2712.img`), `disable_commandline_tags=1`, `uart_2ndstage=1`.

## Stages
### 1. Banner only (`--no-model`)
Expected, taken from the QEMU virt run (on the real board RAM is not zeroed, so `MODEL none` will
probably read `MODEL invalid`, as on the Zero 2 W):
```
Hello from bare-metal Pi 5
NEON OK
SMP cores=4
MODEL none
PASS ... (221 lines)
SELFTEST PASS
```
The Pi 5 build prints no `RESET rsts` line and has no UART register check, so the self-test has one
PASS line fewer than on the Zero 2 W (virt 221, Zero 2 W 222).
- `SMP cores=1 (cores 1-3 did not start, running on core 0)`: PSCI `CPU_ON` failed. The engine still
  runs on one core. Report it.
- `EXCEPTION esr=... far=... elr=...`: copy the whole line.
### 2. Falcon-E-1B-Instruct (ternary instruct, 453 MiB)
```
> /time
> What is the capital of France?
The capital of France is Paris.
```
Expected before the prompt: `MODEL ok size=...`, `ctx=0/2048`. Under QEMU virt this model gave
greedy 3/6 against the fp32 reference and a two-turn chat PASS (docs/results.md).
### 3. TinyLlama-1.1B-Chat (conventional int8, 1,103,322,496 bytes)
The same prompt loop with the zephyr chat template. Under QEMU virt: tokenizer 39/39, greedy 3/6
(near ties from int8 rounding), two-turn chat PASS. Its layers are int8 with float activations
(`int8_matvec_f32`). A 1.05 GiB `initramfs` file is larger than anything loaded on the Zero 2 W
(453 MiB); use `--split 256` if the firmware refuses it.
### 4. Timing: `/bench` and `/time`
`/time` prints per reply: `time: prompt P tok A ms, reply G tok B ms, T.t tok/s, prompt U.u tok/s`
(the prompt goes through the batched `engine_prefill`). `/bench` prints read MB/s and the
`ternary sdot` and `i4 sdot` kernel rows (L1 and DRAM, 1 and 4 cores). Under QEMU these rows only
compare the kernels with each other; the board numbers are the ones that count. Fill in:
| model | cores | prompt tok | prompt ms | reply tok | reply ms | tok/s |
|---|---|---|---|---|---|---|
| Falcon-E-1B-Instruct | 4 | | | | | |
| TinyLlama-1.1B-Chat | 4 | | | | | |
| TinyLlama-1.1B-Chat | 1 (`--single-core`) | | | | | |
QEMU virt speeds (Falcon-E-1B about 1.55 tok/s, TinyLlama 0.56 tok/s, bitnet about 4.5 tok/s) are
emulation on the Mac and say nothing about the Pi.
Commands that differ: `/reboot N` ignores N and does a PSCI `SYSTEM_RESET`. `/model` on the Pi 5
switches between models resident on one card (stage 5), not partitions.
### 5. Coder + chat on one card (Qwen2.5-Coder-7B + Qwen3-4B-Instruct-2507, 6264 MiB)
```
FD=/Volumes/FastDisk/ai/bitnet-baremetal
scripts/prep-sd-pi5.sh /Volumes/BOOT --model $FD/Qwen2.5-Coder-7B.bin --model $FD/Qwen3-4B-Instruct-2507.bin
```
This writes `m0.bin` (coder, 4,294,967,296 bytes) and `m1.bin` (chat, 2,273,312,768 bytes) and one line
`initramfs m0.bin,m1.bin 0x00800000` in `config.txt`. Expected at boot (as under QEMU virt): `MODEL ok`
lines, `ctx=0/4096`. Then on the board:
```
> /bench                              (kernel rows: ternary sdot, i4 sdot; note the 4-core DRAM rows)
> /model                              0 coder (active) ctx=0/4096, 1 chat ctx=0/4096
> /model chat
> /time
> What is the capital of France?
> /model coder
```
From the Mac, with the board's serial port (115200 8N1):
```
PY=/Volumes/FastDisk/ai/bitnet-baremetal/venv/bin/python
$PY tools/pi5_client.py --port /dev/cu.usbserial-XXXX --model coder complete src/foo.py --line 12 --col 9 --max 64
```
Run `/bench` before and after a long `/fim` to see whether the board throttles. Other layouts: Falcon-Coder-3B
(ternary, `coder`) + Qwen3-4B-Instruct-2507 (2940 MiB), or the small pair Qwen2.5-Coder-1.5B + Qwen3-1.7B (1772 MiB)
if the firmware refuses the 6.4 GB chain. Fill in:
| model | prompt tok | prompt ms | reply tok | reply ms | tok/s |
|---|---|---|---|---|---|
| Qwen2.5-Coder-7B (`/fim`) | | | | | |
| Qwen3-4B-Instruct-2507 | | | | | |
| Falcon-Coder-3B | | | | | |
Unverified for this stage: the firmware loading a 6.4 GB `initramfs` chain with no gap between files; `sdot`
on the real A76 (same integers as under QEMU, speed unknown); UART paste pacing of `tools/pi5_client.py`
(64-byte chunks, about 5.5 ms each at 115200; if characters go missing, raise the delay).

## Troubleshooting
| Symptom | Likely cause and next step |
|---|---|
| No output at all on the header pins 8/10 | Swap TX and RX once; then see "Header UART with the ESP32-S3 bridge": most likely RP1 was not reachable (`pciex4_reset=0` in config.txt, EEPROM); read the `HDR:` line on the debug UART. |
| No output at all | Swap TX and RX; check GND; terminal at 115200. Look for the firmware's own log (`uart_2ndstage=1`): no log either points at the wires or the debug header, not our kernel. Update the EEPROM with Raspberry Pi Imager if the firmware ignores `uart_2ndstage` or `kernel=`. |
| Firmware log, no banner | The kernel did not start or the UART base is wrong. Copy the last firmware lines. |
| Garbage characters | Baud or UART clock differs from the firmware setup. Report the exact bytes. |
| Hangs after `NEON OK` or before `SMP` | Try `--single-core`; if that boots, build with `-DSMP_SPIN` (EXTRA_CFLAGS) and report. |
| `SMP cores=1` | PSCI `CPU_ON` via `smc` failed; the code runs on core 0. Try `-DPSCI_HVC` and report. |
| `MODEL invalid` with a model on the card | The firmware did not load it. Check the file size, retry with `--split 256`, report the limit. |
| Reset during a long reply | Power or heat. Use the 27 W supply, add cooling, try `--single-core`. |
| `EXCEPTION ...` line | Copy it whole; `elr` names the instruction. |

## SD model loader
Why: the Pi 5 firmware's `initramfs` loaded only the 221 MB file (a 2.27 GB file and the 6.6 GB chain were skipped, limit probably about 740 MB). The kernel therefore has its own SD driver (`src/sdhci.S`), FAT32 reader (`src/fat32.S`) and loader (`src/loader.S`): the firmware loads only the kernel and one small model; every other model is read from the card into RAM when `/model` asks for it. All of it is tested under QEMU only (virt + `sdhci-pci`), nothing is verified on a Pi 5.

Card layout (one MBR with one FAT32 partition, `scripts/prep-sd-pi5-card.sh`):
```
kernel8.img  config.txt  bcm2712-rpi-5-b.dtb  bitnet_b1_58-large.bin (initramfs, 221 MB, slot 0)
MODELS/CODER7B.BIN .B01 .B02 .B03   Qwen2.5-Coder-7B in 1 GiB pieces (8.3 upper-case names)
MODELS/CHAT4B.BIN .B01 .B02         Qwen3-4B-Instruct-2507
MODELS/...                          the other models (at most 16 files in /MODELS)
MODELS/MODELS.TXT                   `STEM [NAME]` per line, order = /model order, `boot=NAME`, `#` comments
```
Prepare: format the card with one MBR FAT32 partition and mount it (the script never formats), then
```
scripts/prep-sd-pi5-card.sh /dev/diskN --dry-run          # plan and final tree, writes nothing
scripts/prep-sd-pi5-card.sh /dev/diskN                    # default model list, asks for "yes"
scripts/prep-sd-pi5-card.sh /dev/diskN --model coder7b:Qwen2.5-Coder-7B --model chat4b:Qwen3-4B-Instruct-2507
```
It refuses anything diskutil does not report as removable Secure Digital media, calls `prep-sd-pi5.sh` for the kernel, `config.txt`, DTB and the bitnet `initramfs`, copies each model (a file over 1 GiB as 1 GiB pieces), writes `MODELS.TXT` and compares a shasum of the re-read pieces with each source. `scripts/prep-sd-pi5-multi.sh` (one partition per set, `/reboot N`) is legacy.

What to expect on the UART:
- after the self-test and `model_scan`: `SD: ...` only on a problem (`SD: no controller`, `SD: init failed rc N`, `fat: <reason>`, `card: no MODELS directory`, `card: STEM incomplete`, `card: more than 16 files ...`). Any of these leaves the initramfs path unchanged, so the board still boots into bitnet.
- `/model` lists every model: initramfs and card models, resident or still on the card.
- `/model NAME` on a card model prints `card: loading NAME 4096 MiB`, then `10%` .. `100%` and ` ok S.S s`, `model: NAME` and `ctx=`. When RAM is short it first prints `evicted NAME` (the least recently used card model that is not active; initramfs models are never evicted); `no room for NAME` changes nothing.
- `/mem` prints `mem free X MiB largest Y MiB` and one `free|rsv|slot N 0xS-0xE` line per run.

If `SD: init failed rc N` appears, please paste the line and `/mem`. `rc`: 1 no controller, 2 no card, 3 reset timeout, 4 clock, 5 command timeout, 6 inhibit/busy timeout, 7 command/data error, 8 ACMD41 timeout, 9 CMD8 mismatch, 10 request outside the card, 11 not initialised, 12 bad CSD. The register dump `sd_diag` (`src/sdhci.S`) exists but no UART command calls it yet: a follow-up if init fails and the rc is not enough.

Unverified on the board (all of this came from the device tree, the Linux driver and QEMU):
1. The controller base 0x10_00ff_f000 (`sdio1`, `mmc@fff000` under `soc@107c000000`) and the Brcm config block at +0x400, with the card-detect override (`SDCD_N_TEST_EN`, as `sdhci_brcmstb_cfginit_2712`).
2. `sd_init` first adopts the firmware's state (clock on, card present, LBA 0 reads with 0x55AA); whether that works, or the full init (reset, 3.3 V, 400 kHz, CMD0/8/ACMD41/2/3/7, ACMD6, 25 MHz) is needed, is unobserved. The 1.8 V state the firmware may leave the card in is not handled (no voltage switching, no CMD6 high speed).
3. The Brcm SDHCI clock registers, base clock value and divisor behaviour.
4. Speed: reads are PIO, one 32-bit register access at a time. QEMU's emulated PIO ran about 1.5 MiB/s, which says nothing about the board. If loading a 4 GiB model is too slow, ADMA2/SDMA is the follow-up; please report the `ok S.S s` times.
5. The ranges the firmware reserves: the kernel honours the DTB's `/memory`, `/reserved-memory`, memreserve and initrd range and invents no other guard. What `/mem` prints on the board is unobserved.
6. Firmware loading only a 221 MB initramfs file is the measured part (2026-11-29); everything about the card path is not.

## Unverified assumptions
All of these come from documents, device trees or QEMU. None was observed on a Pi 5.
1. The debug UART PL011 is at 0x10_7d00_1000 and the firmware leaves it at 115200 baud.
2. The 3-pin header pin order and the Debug Probe cable fit.
3. MPIDR Aff1 holds the core number (device tree `reg`), so the PSCI target of core n is `n << 8`.
4. PSCI `CPU_ON` via `smc` works from EL1 (the kernel drops from EL2 itself; QEMU virt accepted `smc`).
5. The firmware starts the kernel at EL2 at 0x80000 with the MMU off and loads `initramfs` at 0x00800000.
6. `RAM_MB` 8128 is safe on an 8 GB board (the top 64 MB stay unmapped in case the firmware keeps data there). If the board crashes once the heap is in use, retry with `--ram-mb 3072`, the earlier default.
7. The firmware loads a 1.05 GiB `initramfs` file, or several files concatenated. With several models (`prep-sd-pi5.sh --model a.bin --model b.bin`) the kernel relies on the firmware placing the files back to back with no gap, each zero padded to a 2 MiB multiple by the script; if the second model is not found (`/model` lists one entry) or `MODEL invalid at slot 1` appears, that is the first thing to check. The model window is now `RAM_MB - 1024` MiB (7104 MiB), the last 1 GiB holds all KV caches and scratch; unverified on hardware.
8. `ldaxr` + `wfe` / `sev` wakes the cores correctly (worked on QEMU; `-DSMP_SPIN` is the fallback).
9. Four A76 cores at full load do not throttle badly without a heatsink or fan.
10. The firmware wants `bcm2712-rpi-5-b.dtb` on the card even though the kernel ignores the tree.
11. The firmware loads a 6.6 GB chain (`m0.bin,m1.bin`, 7B coder + 4B chat) into RAM below the 7104 MiB window.
12. `sdot` (Armv8.2 dot product) runs on the real A76 as under QEMU; only QEMU has produced the integers so far.
13. The UART keeps up with a pasted `/fim` block at 115200 with the client's pacing.

14. The header UART (section "Header UART with the ESP32-S3 bridge"): `pciex4_reset=0` leaves RP1 reachable at 0x1f_0000_0000, the UART clock, SError routing, pad fields, pin levels. Nothing about it was observed on a Pi 5.
15. Memory map (`/mem`, src/memmap.S, task pi5-sd-loader FEAT-001, QEMU only): the kernel treats everything outside the firmware DTB's `/memory` ranges, the memreserve block, `/reserved-memory` children with a `reg`, the DTB blob itself and the `/chosen` initrd range as unusable, and takes slot arenas from the rest in 2 MiB granules. Whether the Pi 5 firmware DTB lists its own reservations that way, and what `/mem` prints on the board (free MiB, the `rsv` runs), is unobserved. Please report the output of `/mem` after boot.
16. SD model loader (task pi5-sd-loader, QEMU only): the controller address, adopt versus full init, 1.8 V state, Brcm clock quirk, PIO speed and the firmware reservations are listed in the section "SD model loader". Please report `SD:` lines, the load times and `/mem`.
## What to report back
The first 30 lines of serial output (with the firmware log if `uart_2ndstage` printed one), the
`SMP cores=` line, `SELFTEST PASS` or the first failing line, the `MODEL ok` line, one `/time` line
per model, the board's RAM size and the EEPROM version.

## First hardware boot (header UART, ESP32-S3 bridge) - results
Board: Pi 5 8 GB, 27 W supply, NVMe HAT unplugged (BOOT_ORDER 0xf146 tries NVMe first), XIAO ESP32-S3
bridge on header pins 6/8/10 (D7 on pin 8, D6 on pin 10), 115200 8N1. Output on the bridge:
`HDR: RP1 chip_id=0xffffffff looks wrong but the UART answers; header UART on`, then `Hello from
bare-metal Pi 5`, `NEON OK`, `SMP cores=4`, `MODEL invalid` (no model on the card; RAM is not zeroed),
248 PASS lines and `SELFTEST PASS`. Verified on hardware: boot at EL2 and the drop to EL1, MMU, PSCI
CPU_ON for cores 1-3, NEON and the A76 dot-product kernels (self-test), the RP1 header UART at 115200.
How it was found (no debug UART; LED stage blinks and ESP32 pulse timing, see the diagnostics above):
- `pciex4_reset=0` keeps the PCIe link to RP1 up (PHYLINKUP and DL_ACTIVE set) but, on an SD-card boot,
  RP1 does not answer at CPU 0x1f_0000_0000: writes vanish and reads return all ones (the UART flag
  register then reads BUSY forever). tnishinaga's pi5_hack reports the same for an SD-card boot.
- Fix: `src/rp1pcie.S` (`rp1_pcie_setup`, called by hdr_init after the link check) sets up what Circle
  sets up itself: outbound window 0 (CPU 0x1f_0000_0000 -> PCIe bus address 0), the root complex as a
  bridge (buses 1/1, command), and RP1's BAR0 (0) and BAR2 (0x400000) and command register.
- Second fix on the way: wait for PL011 idle before disabling it, then flush the FIFOs.
- Still odd: the RP1 chip id read (SYSINFO at RP1 0x40000000) returns 0xffffffff although the UART at
  0x40030000 answers; harmless, the UART check decides.
Diagnostic builds kept for later bring-up: `--led-diag` (ACT LED stage blinks, `U` probe),
`--pin-test` (GPIO14/15 override toggle), `--hdr-diag` (software serial 9600 on GPIO14).

## Multi-set card: all models, /model across sets
`scripts/prep-sd-pi5-multi.sh /dev/diskN` ERASES the card (refuses anything that is not removable SD media)
and writes three FAT32 partitions, each a full boot partition whose models are loaded together:
| Partition (`/reboot` N) | Models (slot names) | Size |
|---|---|---|
| 1 (0, cold boot) | coder7b (Qwen2.5-Coder-7B), chat4b (Qwen3-4B-Instruct-2507) | ~6.6 GB |
| 2 (2) | coder15, chat17 (Qwen3-1.7B), coder05, coder05i (Qwen2.5-Coder-0.5B base / instruct) | ~2.6 GB |
| 3 (3) | falconcoder, falcon3b, falcon1b, bitnet, trilm560, trilm830, tinyllama | ~4.0 GB |
Names live in the kernel, not in the model files: each partition's kernel is built with a generated
`sets.inc` (`slot_names` for its own models in load order, `set_tab` {name, partition} for the rest;
`-DHAVE_SETS -DSET_CURRENT=N`, `prep-sd-pi5.sh --sets-inc F --set-current N`). `/model` lists the loaded
models and `other sets (/model NAME reboots into it): ...[N]`; `/model NAME` switches instantly within
the set and otherwise prints `in another set, rebooting: NAME` and does `/reboot N`. On the Pi 5
`/reboot N` writes N into the BCM2712 power-manager PM_RSTS partition field (CPU 0x10_7d20_0000, same
registers as the BCM2835) and fires the watchdog; if the board still runs 250 ms later it falls back to
PSCI SYSTEM_RESET. Tested under QEMU virt (listing, cross-set reboot); on hardware unverified: the PM
watchdog reset, the bootloader booting partition N, and loading the 6.6 GB set.

## First model on the board (2026-11-29)
bitnet_b1_58-large (221 MB) via `initramfs s.bin 0x00800000`: `DTB at 0x000000002efec500 initrd
0x0000000000800000-000000000dc00000`, `MODEL ok`, prompt. `/time`: `The capital of France is` ->
` Paris.` at 27.4 tok/s (prompt 55.3 tok/s); `Raspberry Pi computers are` -> ` a great way to get
started with electronics.` at 27.3 tok/s (prompt 56.0 tok/s). Zero 2 W: 2.4 tok/s for the same model.
**initramfs size limit:** a 2.27 GB file (Qwen3-4B) and the 6.6 GB chain were not loaded at all (no
initrd in /chosen, `MODEL invalid`, and no extra boot time). The 221 MB file loads. The firmware's DTB
sits at 0x2efec500 (about 750 MB), so the usable initramfs is probably below that, about 740 MB
(not yet measured). Larger models need the kernel to load them itself (SD card driver, or NVMe #3).
`disable_commandline_tags=1` was removed for this test; with it /chosen had no initrd either.
16. SD driver (src/sdhci.S, task pi5-sd-loader FEAT-002, QEMU `sdhci-pci` only, not yet called at boot): nothing about it is verified on a Pi 5. Unobserved: that the SD controller (sdio1, `brcm,bcm2712-sdhci`) answers at CPU 0x1000fff000 with its Broadcom config block at 0x1000fff400 (taken from the rpi-6.12.y device tree), that the config write (SDCD_N_TEST_EN set, TEST_LEV clear) is enough for the card to show as present, that adopting the firmware's running controller works (CMD7 with RCA 0, CMD3, CMD9, CMD7, LBA 0 ending in 0x55AA) and what the full path (3.3 V, 400 kHz, ACMD41, 4-bit, 25 MHz) does when the firmware has left the slot in 1.8 V mode, and the base clock reported in the capabilities register. A failure prints `SD: no controller` (probe) or returns a code (see the header of src/sdhci.S); `sd_diag` prints the key registers and will be reachable through the later `/sd` command. Since FEAT-004 the driver IS called at every boot (item 17); build with `EXTRA_CFLAGS=-DSD_OFF` to skip it if a board aborts at the first access.
17. Card model loader (src/loader.S, task pi5-sd-loader FEAT-004, QEMU `sdhci-pci` only): nothing about it is verified on a Pi 5. After `model_scan` the kernel calls `sd_init`, `fat_mount` and scans `/MODELS` on the card's first FAT32 partition: `STEM.BIN` (a model, or piece 0), `STEM.B01` ... (further pieces, every piece but the last a multiple of 2 MiB, sum of sizes = header H_TOTAL, or up to 2 MiB more for files padded by `pack_model.py --pad-2mb`), optional `MODELS.TXT` (`STEM [NAME]`, `#` comments, `boot=NAME`). Models found there are listed by `/model` as `N NAME card M MiB` and read into free 2 MiB granules the first time `/model N|NAME` asks for them (`card: loading NAME M MiB 10% ... 100% ok S.S s`, then the usual `model: NAME` / `ctx=` lines). When memory is short the least recently used card model that is neither active nor initramfs is evicted (`evicted NAME`, listed as `card` again, its conversation is lost); `no room for NAME` means nothing was changed. Unobserved on the board: everything in item 16, the PIO read speed (QEMU's emulated PIO does about 1.5 to 3 MiB/s; a 4.29 GB model would take a long time at that rate, the board's rate is what `/model` will show in the `ok S.S s` figure), that the firmware leaves a card the kernel can read after it boots from it, and the load of a 4.29 GB model into memory the firmware DTB declares free. Messages to report: `SD: init failed rc N` (see the header of src/sdhci.S for the codes), any `fat: ...` line, `card: STEM incomplete | bad piece size | invalid | read error`, `card: no MODELS directory`. `/mem` shows where card models and arenas sit.

## SD model loader on the board (2026-11-30)
Card: `scripts/prep-sd-pi5-card.sh` (one FAT32 partition, bitnet as initramfs, 12 models in /MODELS in
1 GiB pieces). The SD driver, FAT32 reader and /MODELS scan work on the Pi 5. `/mem`: 7750 MiB free,
firmware reservations found at 0x2ee00000-0x2f000000 (around the DTB) and 0x3fc00000-0x40000000 (top of
the first GiB); the loader stays out of them. Loads read at about 23 MB/s (PIO):
| Model | Load | Reply speed | Output |
|---|---|---|---|
| Qwen2.5-Coder-1.5B (coder15) | 36.4 s (838 MiB) | 6.1 tok/s, prompt 20.5 | `"""Return the nth value in the Fibonacci sequence` |
| Qwen2.5-Coder-7B 4-bit (coder7b) | 178.3 s (4096 MiB) | 1.3 tok/s, prompt 5.2 | `if n == 1` |
| Qwen3-4B-Instruct-2507 4-bit (chat4b) | 98.6 s (2168 MiB) | 2.3 tok/s, prompt 9.9 | `The capital of France is Paris.` |
7B coder and 4B chat resident together; `/model 1` switched back in 1.2 s with the conversation kept;
loading chat4b evicted the least recently used card model (coder15). Speeds match the memory-bound
estimate (about 6 GB/s of weights per token, from bitnet's 27.3 tok/s).
Fixed after this run: card models are named after their stem in lower case (MODELS.TXT NAME still
overrides; header names are not used), so `/model coder15` works; 32 model slots (was 8). `/time` is
global; it is a toggle, so a second `/time` after a switch turns it off.
