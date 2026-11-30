# Switching a Pi 5 between SD card and NVMe

Goal: keep both the SD card (bare-metal kernel, or a second Raspberry Pi OS) and the NVMe drive (Raspberry Pi OS) installed, and pick which one boots without touching hardware.

`raspi-config` can only set a persistent boot order (Advanced Options, Boot Order). It has no one-shot mode. `scripts/pi5-bootsel` uses the bootloader's `tryboot` feature for that.

## How it works

The Pi 5 firmware lives in the SPI EEPROM. Its `BOOT_ORDER` is read right to left: `1` SD, `6` NVMe, `4` USB, `f` start over. `0xf461` tries SD, then NVMe, then USB. A `[tryboot]` section in the same config applies for one boot only, after `sudo reboot '0 tryboot'`.

`pi5-bootsel default X` writes:

```
[all]
BOOT_ORDER=<X first>
[tryboot]
BOOT_ORDER=<the other device first>
```

- `pi5-bootsel next <other>` reboots once into the other device.
- Any later reboot, power cycle, or a bare-metal `/reboot` (PSCI SYSTEM_RESET) lands on the default device again.
- If the chosen device has nothing bootable, the firmware falls through to the next one in the order.

## Recommended setup

Make **NVMe the default** and use `tryboot` for the SD card. Debian on the NVMe is then always reachable, including after a bare-metal run, because the bare-metal kernel cannot run `reboot '0 tryboot'` itself.

```
pi5-bootsel default nvme      # stage the EEPROM change
sudo reboot                   # applied at this boot
pi5-bootsel status

pi5-bootsel next sd           # boot the SD card once (bare-metal test)
# bare-metal /reboot or a power cycle -> back to NVMe

pi5-bootsel next nvme         # from an SD Raspberry Pi OS: boot NVMe once
```

If the SD card holds a Raspberry Pi OS you want as the usual system, use `pi5-bootsel default sd` instead. `next nvme` then boots NVMe once.

## Commands

| Command | Effect |
|---|---|
| `pi5-bootsel status` | Running device, default order, tryboot order, pending EEPROM update |
| `pi5-bootsel next sd\|nvme` | Reboot once into that device (plain reboot if it is already the default) |
| `pi5-bootsel default sd\|nvme` | Persistent default; stages an EEPROM update that is flashed at the next reboot |
| `-y` | Skip confirmation prompts |
| `--dry-run` | Print the new config or reboot command without doing it |

`next` refuses while an EEPROM update is pending, and refuses when `[tryboot]` does not put the requested device first. It prints the `default` command that fixes it.

## Where the script lives

- Source of truth: this repo, `pi5/scripts/pi5-bootsel` (with this document).
- Installed copies: `/usr/local/sbin/pi5-bootsel` on the NVMe root and on the SD card root. When the Pi runs from SD the NVMe root is mounted at `/mnt/nvme`.
- Install or update from the Mac: `scp pi5/scripts/pi5-bootsel aipisd:/tmp/ && ssh aipisd 'sudo install -m 755 /tmp/pi5-bootsel /usr/local/sbin/ && sudo install -m 755 /tmp/pi5-bootsel /mnt/nvme/usr/local/sbin/'` (run while booted from SD with the NVMe mounted at `/mnt/nvme`).

## Notes and limits

- It runs only under Raspberry Pi OS. A card prepared by `prep-sd-pi5.sh` has no Linux, so use `pi5-bootsel next sd` from the NVMe system to enter bare-metal, and a reset to come back.
- With the SD card first in the order, a bootable SD wins over the NVMe. With NVMe first, a bootable NVMe wins over a bare-metal SD card; this is why plain `BOOT_ORDER` changes are not enough for this project and `tryboot` is used.
- Writing the EEPROM config is a small flash write. Use `default` rarely; `next` writes nothing.
- Hardware-verified so far: `status` and `--dry-run` output on the Pi. The first real `default` and `next` run is still to be confirmed.
