# Hardware bring-up: Pi Zero 2 W

Stage 1 (banner and self-test), bitnet_b1_58-large and Falcon-E-1B-Instruct have run on a real Pi
Zero 2 W (2026-11-28). This document gives the steps in the order that isolates problems, then the
findings. Results of `/bench`, `/reboot N` and the multi-partition `/model` card are in the last section.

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

### Flipper Zero as the bridge (verified 2026-11-29)
The stock Flipper firmware already has the bridge: GPIO > USB-UART Bridge. Nothing to flash, so this is wiring only.
| Flipper header | Pi Zero 2 W header |
|---|---|
| pin 8 or 18 (GND) | pin 6 (GND) |
| pin 13 (TX) | pin 10 (GPIO15, Pi RX) |
| pin 14 (RX) | pin 8 (GPIO14, Pi TX) |
In the app choose the USART channel on pins 13/14, set 115200 (check the default baud) and set USB Channel to 1.
Channel 1 adds a second port (`..._Ranlora3` here) and leaves the Flipper CLI on the first (`..._Ranlora1`). Do not connect the
Flipper's 5V or 3V3 pins; power the Pi from its own USB supply (low battery power caused brownout resets).
Result: `hw_echo_test.py` PASS, max and median 0.8 ms, Pi at the `falcon> ` prompt. The user also ran a typed
session in `screen` and it works. Not yet tried: long replies, stress runs or pastes. On the Mac the bridge port is the higher-numbered `/dev/cu.usbmodemflip_*`: `screen /dev/cu.usbmodemflip_* 115200`, or set `PI5_PORT` for
`tools/pi5_client.py`. To check a new setup, short pins 13 and 14 and check the echo, then run `tools/hw_echo_test.py`
for latency. Meant for typed prompts and streamed replies. Large pastes (the Pi 5 `/fim`) are untested because
the app's buffer is small. Use the ESP32 bridge for those.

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

## Development loop: serial boot (no card swaps)
Card kernels from `prep-sd.sh` contain a small boot stub (`src/sboot.S`, leave it out with
`--no-serial-boot`). At power-on or `/reboot` it prints `SBOOT?` and listens on the UART for 1.5 s.
If nothing arrives (`SBOOT none`), the card kernel boots as usual, so the board runs alone. If the
Mac sends a kernel, the stub writes it over the card kernel in RAM, checks its CRC-32, prints
`SBOOT OK` and starts it. The card is not changed, and the models stay on the card (the firmware
loads them before any kernel runs).
```
scripts/pi-run.sh                      # build, /reboot, send, then terminal (quit: Ctrl-])
scripts/pi-run.sh --partition 2        # multi-model card: reboot into partition 2 (bitnet)
scripts/pi-run.sh -- -DSINGLE_CORE     # extra build flags after --
```
One-time install of the stub on an existing card, without rewriting the models: mount each boot
partition and run `scripts/prep-sd.sh /Volumes/<PARTITION> --kernel-only` (copies only
`kernel8.img`, 43 KB). Timing: the reboot reloads the model file first (14 s for bitnet, 27 s for
Falcon), then the transfer takes about 4 s at 115200 baud. A bad CRC or a gap of 2 s inside the
transfer prints `SBOOT bad crc` / `SBOOT timeout` and resets the board, which listens again.
`make test-sboot` checks all four cases under QEMU. Real-hardware behaviour of the stub is
unverified (it uses the same UART, timer and watchdog code that already works on the board).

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

## USB console (CDC-ACM) over the micro-USB port
**Nothing in this section is verified on hardware yet.** The code (`src/usbcdc.S`, `src/usbdesc.S`) passes the QEMU descriptor, register-table and self-test checks (`make test-usb`), but QEMU cannot emulate the DWC2 in device mode. Background and sources: [usb-gadget-findings.md](usb-gadget-findings.md).

What it does: the Zero 2 W's data micro-USB port (marked USB, not PWR) shows up on the Mac as a second serial port, `/dev/cu.usbmodemZERO2W01*`, next to the bridge. Output goes to both consoles; input is accepted from either. The PL011 console (GPIO14/15 bridge) is unchanged and works with no USB host attached. The USB side is connected after `SELFTEST PASS`, so enumeration starts when the prompt loop does. A closed terminal or unplugged cable never slows the PL011 console (a full USB output buffer drops bytes). With no model, `chat_main` returns at once and USB is not serviced.

Steps (the bridge stays on `/dev/cu.usbmodem8DB3AD3ABCC81`, 115200, and shows the `USB:` diagnostics):
1. Install the kernel. Card with firmware and model already on it: `scripts/prep-sd.sh /Volumes/BOOT --kernel-only` (USB is on by default; add `--no-usb` for a kernel without it; on a multi-model card repeat per boot partition). Without swapping the card, if it already has the serial boot stub: `scripts/pi-run.sh --port /dev/cu.usbmodem8DB3AD3ABCC81` (quit with Ctrl-]); the kernel runs until the next reset.
2. Power the Zero from the PWR port first, bridge on GPIO14/15, then connect a data-capable micro-USB cable from the port marked USB to the Mac.
3. On the bridge terminal wait for `SELFTEST PASS` and `USB: device mode ok, waiting for host`. Then `ls /dev/cu.usbmodem*` shows a second port `/dev/cu.usbmodemZERO2W01*`, and `system_profiler SPUSBDataType` lists the device (`1209:0001`).
4. `screen /dev/cu.usbmodemZERO2W01* 115200`. It shows the end of the boot output and the prompt (`falcon> ` on the default card). Type `/help`, `/usb`, then a Falcon chat turn. Quit `screen` with Ctrl-A then K. Optional check without `screen`: `tools/usb_console_test.py` (sends `/help`, expects a reply).
5. **Done check:** `screen` shows the banner tail and the prompt over USB, the Falcon turn answers, and the `/usb` counters rise.
6. Unplug the USB cable and replug: the port reappears, `screen` again shows the prompt, and `/usb` shows a new reset count. Also close and reopen `screen` (DTR drops and rises). The PL011 console must keep working throughout (type on the bridge).
7. Single-cable power test, last: remove the PWR cable and run from the USB port only. Watch `/clock` for `throttled` under-voltage bits. Use a data-capable cable and a Mac port that supplies 0.5 A.

If nothing enumerates: run `/usb` on the bridge terminal (state, GINTSTS, DSTS, GOTGCTL, and the reason when the driver is off), read the `USB:` lines on the PL011, and see the VBUS fallback (`GOTGCTL.BVALOEN|BVALOVAL`) in usb-gadget-findings.md. A build made with `--no-usb` answers `/usb` with `usb: disabled in this build (-DUSB_OFF)`.
## Verified and pending
Verified on hardware: boot path (EL2 to EL1, MMU, caches, W^X), cores 1-3, `gpu_mem=16`, a 453 MiB
`initramfs` file, UART TX and RX, the watchdog reset behind `/reboot` (plain), timing for two models.
Also verified: `/bench` (kernel-bound), `/reboot N` boots partition N of the card. `/model bitnet` (partition 2) works. The fourth volume of a `prep-sd-multi.sh` card is logical partition 5 (diskutil makes MBR slot 4 an extended partition; macOS shows it as diskNs5), so `/model trilm830` is `/reboot 5`; `/reboot 4` boots the empty extended slot and the LED blinks (found 2026-11-29). Pending: TriLM models on the board, sampling with `/temp`.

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

## /bench, /reboot N and /model (hardware results 2026-11-28)
- `/bench` with Falcon loaded: reads 2274 MB/s (1 core) / 2141 MB/s (4 cores); ternary kernel
  239 / 956 MB/s with weights in L1 and 236 / 947 MB/s streaming the model. The kernel, not memory,
  limits generation (details in docs/results.md).
- Plain `/reboot` works on the board (watchdog reset, Falcon comes back).
- `/reboot 2` with a `[partition=2]` section in a single-partition card's config.txt hangs with the
  green LED blinking: the firmware does not apply the config.txt filter, it tries to boot partition 2
  of the card. Power-cycle to recover (power-on clears PM_RSTS).
- Kernel update for all four partitions without erasing: `scripts/prep-sd-multi.sh --kernel-only`.
- So `/model` uses one FAT32 partition per model. `scripts/prep-sd-multi.sh /dev/diskN` ERASES the
  card (refuses anything that is not removable SD media) and writes partition 1 Falcon (default),
  2 bitnet, 3 TriLM 560M, 4 TriLM 830M, each a full prep-sd.sh boot partition. `/model` lists them,
  `/model bitnet` = `/reboot 2`. The table is `model_tab` in src/helper.S; keep both in sync.
  Booting partitions 2-4 by `/model` is not yet confirmed on the board.

## Overclocking (prep-sd.sh clock options, 2026-11-29)
The engine is memory-bound since the v4 kernel (ternary stream about 1850 MB/s = memory read rate),
so the ARM clock alone helps only the head, attention and the rest (about 20% of a token). The
memory side depends on `core_freq` (L2 and memory bus) and `sdram_freq`. Steps, each checked with
`/clock` (now shows ARM, core and SDRAM clocks and the core voltage), `/bench`, `SELFTEST PASS`
and a known greedy answer ("What is the capital of France?"):
1. `scripts/prep-sd-multi.sh --kernel-only --overclock 1200` (no extra voltage; force_turbo=1 is kept,
   which does not set the warranty bit without over_voltage).
2. Add `--core-freq 450`, then 500; then `--sdram-freq 500`. Keep a step only when `/bench`
   `ternary DRAM 4 cores` rises and the self-test still passes.
3. 1400 MHz only with a heatsink: `--overclock 1400 --over-voltage 6`. Then force_turbo is left out
   (force_turbo=1 with over_voltage > 0 sets the permanent warranty bit); the *_min settings hold
   the clocks.
If the board does not boot, put the card in the Mac and run
`scripts/prep-sd-multi.sh --kernel-only --stock-clocks` (or `--no-throttle` for the previous setup).
Every config change keeps a dated backup in `build/card-config-backup/`.

## Stress test and stability (2026-11-29, research log)
Where this was done: Pi Zero 2 W on USB power, no heatsink or fan, open air, ESP32-S3 bridge, Falcon-E-1B,
`/temp 1.0`, clocks 1100 MHz CPU / 450 core, force_turbo, no over_voltage.
- Test 1, `sdram_freq=550`: an unprompted long generation (about 650 tokens, then more turns) ran at
  57.9 C with `throttled 0x00000000`, then FAULTED mid-reply:
  `EXCEPTION esr=02000000 far=a000024023f81c16 elr=0000000000087280 core=0`.
  `elr` is a `ushr v22.16b, v20.16b, #4` inside `ternary_dot_packed2_pf512` (`llvm-objdump` on
  `build/kernel8.elf`): a plain NEON shift that cannot fault. ESR EC=0 (unknown/undefined) with a valid
  instruction, junk FAR, no throttle flags. Diagnosis: marginal overclock (memory/fetch corruption), not a
  kernel bug and not thermal. Same class as the earlier 1200 MHz fault. The `/clock` flags only cover
  under-voltage, frequency cap, throttling and the soft temp limit, so they cannot show a RAM-timing fault.
- Change: `sdram_freq` and `sdram_freq_min` 550 -> 500 in `config.txt` on all four partitions of the card.
- Test 2, `sdram_freq=500`, `tools/hw_stress.py` (long prompts back to back, `/clock` after each turn,
  CSV + raw log, stops on EXCEPTION / SELFTEST FAIL / reset banner / stalled reply). Stopped by the user
  after 2 turns, about 8 minutes, NO fault:
  | elapsed | turn | temp | ARM | throttled | ctx |
  |---|---|---|---|---|---|
  | 170 s | 1 | 77.9 C | 1100 | 0x00000000 | 1012/2048 |
  | 463 s | 2 | 81.6 C | 1100 | 0x00020002 | 1911/2048 |
  After the pause: 65.5 C, 1100 MHz, `0x00020000`.
- Findings: without a heatsink the board reaches the 80 C soft limit within 2 turns (about 8 minutes of
  continuous generation) and the firmware caps the clock; it keeps running. Output stayed fluent and
  on topic (facts wrong, normal for a 1B model at temp 1.0), no sign of corruption.
- NOT proven: that 500 MHz fixed the fault. 8 minutes is short against the first run, and the clock cap
  lowers the load. Next: a run of at least 30 minutes, then a `/temp 0` comparison of a fixed prompt with
  the host reference to catch silent corruption. If it faults again: `sdram_freq=400` (stock) or
  `over_voltage=1`.
- Tool gotchas: `/time` is a toggle (the script flips it, so tok/s columns can be empty); the `/time` and
  `prof:` lines print after `ctx=`, so the end-of-reply pattern is `ctx=P/N ... falcon> `.
