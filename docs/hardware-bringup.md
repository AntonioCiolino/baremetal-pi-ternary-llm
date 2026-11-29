# Hardware bring-up: Pi Zero 2 W

Stage 1 (banner and self-test), bitnet_b1_58-large and Falcon-E-1B-Instruct have run on a real Pi
Zero 2 W (2026-11-28). This document gives the steps in the order that isolates problems, then the
findings. Still pending: the `/bench` numbers and the `/reboot 2` partition test (last section).

## What you need
- Raspberry Pi Zero 2 W with the 40-pin header soldered (a WH works as is).
- micro SD card (2 GB or more; the largest model is 453 MB), formatted with one FAT32 partition
  (MBR). Raspberry Pi Imager ("Erase") or Disk Utility (MS-DOS (FAT), Master Boot Record) both do
  this. `scripts/prep-sd.sh` never formats or partitions.
- 5 V supply, 2 A or more, on the Pi's PWR IN micro USB port. All four cores run NEON flat out.
- A USB-to-UART bridge at **3.3 V**: the ESP32-C6 sketch below, or any CP2102 / FTDI / CH340 3.3 V
  adapter. Three female jumper wires.

## Serial wiring (3.3 V on both sides, no level shifter)
| Bridge | Pi Zero 2 W header |
|---|---|
| GND | pin 6 (GND) |
| bridge TX (ESP32-C6: GPIO16 in the sketch) | pin 10 (GPIO15, Pi RX) |
| bridge RX (ESP32-C6: GPIO17 in the sketch) | pin 8 (GPIO14, Pi TX) |

Do not connect 5V or 3V3 between the boards. The Pi's GPIO pins are not 5 V tolerant.

ESP32-C6 bridge: flash `hardware/esp32c6-uart-bridge/esp32c6-uart-bridge.ino` with the Arduino IDE
(ESP32 core 3.x, "USB CDC On Boot: Enabled"). Check the pin numbers against your board. Before
connecting the Pi, short GPIO16 to GPIO17 and type in the terminal: the characters must echo.

Terminal on the Mac: `screen /dev/cu.usbmodem* 115200` (ESP32-C6) or `screen /dev/cu.usbserial* 115200`
(CP2102/FTDI). Quit screen with Ctrl-A then K. A WebSerial page works too. 115200 8N1, no flow control.

## Preparing the card
```
scripts/prep-sd.sh /Volumes/BOOT --no-model                 # stage 1: banner and self-test
scripts/prep-sd.sh /Volumes/BOOT --model $FD/bitnet_b1_58-large.bin   # stage 2
scripts/prep-sd.sh /Volumes/BOOT                            # stage 3: Falcon-E-1B-Instruct (default)
```
(`FD=/Volumes/FastDisk/ai/bitnet-baremetal`.) The script downloads the firmware once (cached in
`build/firmware`), builds `kernel8.img` (4 cores by default), writes `config.txt` and copies the model.
It copies both firmware pairs, because `gpu_mem=16` makes the firmware use the cut-down
`start_cd.elf` / `fixup_cd.dat` (Raspberry Pi config.txt documentation, `start_file`). Options:
`--split 128` (model in 128 MB pieces), `--gpu-mem 32`, `--single-core`, `--debug-fw`, `--dry-run`.

## Stages
### 1. Banner only (`--no-model`)
Expected on the serial terminal within a few seconds of power-on:
```
Hello from bare-metal Pi Zero 2 W
NEON OK
RESET rsts=0x........
SMP cores=4
MODEL invalid
PASS ... (211 lines)
SELFTEST PASS
```
- `MODEL invalid` is normal here: real RAM is not zeroed, so the bytes at 0x00800000 are garbage
  (QEMU zeroes RAM and prints `MODEL none`). Verified on hardware 2026-11-28: 210 PASS, SELFTEST PASS.
- Nothing at all: swap the TX/RX wires, check GND, check the terminal is at 115200. Then
  `--debug-fw`: the firmware prints its own boot log (which files it loads) on the same UART before
  our kernel starts. No firmware log either means the card or the firmware files are the problem.
- Firmware log but no banner: the kernel did not start or the UART setup differs on hardware
  (`uart_init` assumes the firmware's default 48 MHz UART clock). Note the last firmware lines.
- `SMP cores=1 (cores 1-3 did not start, running on core 0)`: the secondary start-up (spin table at
  0xe0/0xe8/0xf0) did not work. The engine still runs, on one core. Report it.
- `EXCEPTION esr=... far=... elr=...`: copy the whole line; it names the faulting instruction.
- No boot with `gpu_mem=16`: retry with `--gpu-mem 32`.

### 2. BitNet large (221 MB, continuation model)
Expected after the self-test: `MODEL ok size=...`, `ctx=0/2048`, then the `> ` prompt.
```
> /time
> The capital of France is
 Paris.
```
- `MODEL invalid` (or `MODEL none`) although the file is on the card: on hardware a file the
  firmware did not load shows as `invalid` (RAM is not zeroed). Check the file size on the card
  first; if it matches, the firmware did not load it. Retry with
  `--split 128` (several files, concatenated by the firmware). If that also fails, the total size is
  the limit: report it (the fallback is building with `-DMODEL_LINKED`).
  A truncated or stale-format file also gives `invalid`; repack with the current tools/pack_model.py.

### 3. Falcon-E-1B-Instruct (453 MB, instruct model)
Verified on hardware 2026-11-28: the firmware loaded the 474,718,784-byte file with one
`initramfs Falcon-E-1B-Instruct.bin 0x00800000` line (no split needed), `MODEL ok size=000000001c4ba240`,
`ctx=0/2048`, and Falcon answered over the serial console (slowly).
```
> /time
> What is the capital of France?
The capital of France is Paris.
```
With `--gpu-mem 32` the heap is 16 MB smaller and the engine shortens the context by itself
(`ENGINE ctx clamped`).

### 4. Timing
`/time` prints after each reply: `time: prompt P tok A ms, reply G tok B ms, T.t tok/s`, measured with
the ARM generic timer on the board. Four cores is the default; a `--single-core` card gives the
comparison. Record:

| model | cores | prompt tok | prompt ms | reply tok | reply ms | tok/s |
|---|---|---|---|---|---|---|
| bitnet_b1_58-large | 4 | | | | | |
| bitnet_b1_58-large | 1 | | | | | |
| Falcon-E-1B-Instruct | 4 | | | | | |

QEMU numbers (5.1 tok/s BitNet, about 2 tok/s Falcon on 4 cores) are emulation speed on the Mac and
say nothing about the Pi.

## Verified and pending
Verified on hardware: boot path (EL2 to EL1, MMU, caches, W^X), cores 1-3, `gpu_mem=16`, a 453 MiB
`initramfs` file, UART TX and RX, the watchdog reset behind `/reboot` (plain), timing for two models.
Pending: `/bench` results, `/reboot N` with `[partition=N]`, TriLM models, sampling with `/temp`.

## Findings from the first hardware runs (2026-11-28)
- Serial bridge: XIAO ESP32-S3 Sense with CircuitPython, files in `tools/esp32s3-bridge/`
  (`boot.py` turns off the REPL port, HID and MIDI; the ESP32-S3 has too few USB endpoints for two
  serial ports plus the drive). The first wiring was silent until TX and RX were swapped.
- The kernel prints only at boot: start `screen` (or a capture) before powering the Pi, or
  power-cycle after a wiring change. With a LiPo SHIM, power-cycle with its switch or battery.
- Slow keyboard echo (fixed in `boot.S`): `uart_getc` sleeps in `wfi` until the UART interrupt.
  Only RXIM was enabled; the real PL011 raises it only at the FIFO trigger level (half full, about
  8 bytes), so single keystrokes waited tens of seconds (`/time` took about 45 s). RTIM (receive
  timeout) is now enabled as well, so every keystroke wakes the core. QEMU raises RXIM per byte,
  so the QEMU tests could not catch it.
- Commands are matched exactly. Trailing spaces are now stripped from every line, so `/time ` works.
  Arrow keys send escape sequences; the editor drops ESC but keeps `[` and the letter, so use
  Backspace only.
- `screen`: exit with Ctrl-A K Y. Ctrl-A X locks the session; if the port stays busy, `pkill screen`.
- Card layout that worked: all packed models on the 32 GB card under their own names; switch with
  the `initramfs` line in `config.txt` and reboot.
- First timing on hardware (Falcon-E-1B-Instruct, 4 cores, gpu_mem=16, RTIM fix): boot to prompt
  27 s (mostly the firmware reading 453 MiB from SD). `What is the capital of France?` ->
  `The capital of France is Paris.`, `time: prompt 53 tok 45135 ms, reply 8 tok 6852 ms, 1.1 tok/s`
  (QEMU: 0.94 tok/s). Prompt tokens cost about the same as reply tokens (fed one at a time).
- Power: on a low LiPo SHIM battery the board reset back to `SELFTEST PASS` during long replies
  (no `EXCEPTION` line, so a hardware reset, most likely a brownout). On a 5 V USB power bank the
  same 70-token reply finished. Measured draw: about 0.5 A while the prompt is fed, 0.3 A while
  generating, 0.1 A idle at the prompt (cores in `wfi`). Run long tests from USB power, or a
  charged battery. Woodchuck prompt on USB: `prompt 65 tok 33362 ms, reply 70 tok 52890 ms, 1.3 tok/s`.

## Hardware checks added after the first runs
- `RESET rsts=0x........` (after `NEON OK`): the raw BCM2835 PM_RSTS reset status, read at boot.
  Calibrate once: note the value after a cold power-on, then type `/reboot` and note the value
  after the watchdog reset. A later unexplained reboot that shows the cold-power-on value was a
  power loss or brownout, not the watchdog. (QEMU prints 0x00001000.) The bit meanings have not
  been checked against hardware, so compare values rather than decoding bits.
- Keyboard echo latency: with the Pi idle at `> ` and screen closed, run
  `tools/hw_echo_test.py` (standard library only). It types `abcdef` one key at a time, times each
  echo, erases the line with backspace, and passes if every echo is under 250 ms. The RXIM-only
  bug gave tens of seconds. Under QEMU, `make test` checks the register instead
  (`PASS uart_imsc_rxim_rtim`; building with `-DUART_MUTATE_RTIM` makes it fail).
- Fewer cores on battery (future, not built): only 4 cores or `-DSINGLE_CORE` exist today; a
  2-core mode would need a change in `smp.S`. Measure the current draw first: fewer cores also
  means a longer reply, so it may not save energy per answer.
- bitnet_b1_58-large on hardware (4 cores, USB power): boot to prompt 14 s (Falcon 27 s).
  `The capital of France is` -> ` Paris.`, `time: prompt 5 tok 2007 ms, reply 2 tok 805 ms, 2.4 tok/s`
  (about 2x Falcon, in line with half the file size: every token reads all weights).
- Longer Falcon answers: the instruct cap is now 1024 tokens (was 256). Falcon decides the length
  itself; ask for detail with a system prompt, e.g.
  `/system You are a creative assistant for a tabletop role-playing game master. Write vivid, detailed descriptions and give several options when asked.`
  Host probe (`tools/falcon_length_probe.py`, venv in docs/model-notes.md): default prompt 81-236
  tokens, this prompt 177-514. At about 1.1 tok/s a 500-token answer takes about 7-8 minutes, and
  a few long turns fill the 2048-token context (then `ctx full, reset`). `/system` resets at boot.
- Choosing the model without editing the card (not built): `config.txt` supports GPIO filters
  (`[gpio17=1]` ... `initramfs X.bin 0x00800000` ... `[all]`), so a switch on a spare GPIO could
  pick the model at power-on. A `/reboot`-to-model command would need the `[partition=N]` filter,
  which the docs show for config.txt only on Pi 5 onwards; untested on the Zero 2 W.

## Pending experiments: /bench and /reboot N (hardware results pending)
- `/bench` prints MB/s for plain reads of the model file (1 and 4 cores), `ternary_dot_packed2` on
  L1-resident weights (kernel compute ceiling, 1 and 4 cores) and `ternary_dot_packed2` streaming
  the model file (1 and 4 cores). A token reads roughly the whole model once, so
  tok/s <= (ternary DRAM 4 cores MB/s) / (model MB). If ternary DRAM is far below read 4 cores,
  the kernel is the limit and a faster kernel helps every model; if they are close, memory is.
  Falcon today: 474.7 MB per token at 1.1 tok/s, about 520 MB/s. QEMU numbers mean nothing.
- `/reboot N` (N = 0..62) writes N into the PM_RSTS partition field (bits 0, 2, 4, 6, 8, 10, as
  Linux `reboot N`) before the watchdog reset. Experiment: add to config.txt after the default line
      initramfs Falcon-E-1B-Instruct.bin 0x00800000
      [partition=2]
      initramfs bitnet_b1_58-large.bin 0x00800000
      [all]
  then `/reboot 2`. Read the `RESET rsts=` line and the `MODEL cfg` line of the new boot:
  bitnet's cfg (H=1536) means the filter works and `/model` can be built on one config.txt. Falcon
  again means the filter is ignored; then rsts tells whether the bits even survived (bit 2 set).
  If the board does not boot at all, the firmware tried to boot partition 2: power-cycle (power-on
  clears PM_RSTS), and the fallback is one FAT partition per model.
