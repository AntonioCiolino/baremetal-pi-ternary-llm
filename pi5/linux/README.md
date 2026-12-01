# Pi 5 code-completion appliance (Linux + llama.cpp)

This is the finished, usable form of the Pi 5 project. The Pi 5 boots a minimal Linux from the SD
card and runs `llama-server` (llama.cpp) with a Qwen2.5-Coder model. Kiro (or any VS Code-style
editor with the llama.vscode extension) on the Mac asks it for code completions over Wi-Fi.

Why Linux and not the bare-metal kernel: on the same board and model, stock llama.cpp decodes at
12.9 tok/s against our bare-metal engine's 6.1 tok/s, and Linux brings NVMe, Wi-Fi and USB for free.
The comparison and the decision are in [Results](#measured-results-2026-11-30). The bare-metal
kernel in `../` is kept as it is.

## Quick reference

| What | Command or value |
|---|---|
| Log in | `ssh aipisd` (alias in `~/.ssh/config`: host `aipi-sd.local`, user `admin`, key `~/.ssh/id_ed25519_raspi`) |
| Server address | `http://aipi-sd.local:8012` (llama.cpp router: `/infill` for completion, `/v1/chat/completions` for chat, web chat UI at `/`; every request names its model) |
| Is it up? | `curl http://aipi-sd.local:8012/health` gives `{"status":"ok"}` |
| List models (`*` = loaded) | `ssh aipisd llm-model` |
| Load / unload a model | `ssh aipisd llm-model 0.5b` / `llm-model -u 0.5b` (any unique part of the name; about 2-5 s). Not needed for normal use: a request that names a model loads it |
| Phone or browser chat | `http://aipi-sd.local:8012` in Safari, pick an **instruct** model in the UI (see [Router mode](#router-mode-several-models-on-one-port)) |
| Server log | `ssh aipisd journalctl -u llama-server -f` |
| Restart the server | `ssh aipisd sudo systemctl restart llama-server` |
| Temperature / throttling | `ssh aipisd 'vcgencmd measure_temp; vcgencmd get_throttled'` (`0x0` = fine) |
| Shut down | `ssh aipisd sudo poweroff` (wait for the green LED to stop, then unplug) |

## Hardware and boot

- The board is the user's Pi 5 8 GB "AIPi" with its NVMe HAT. Since 2026-12-01 (evening) its
  bootloader boots **this SD appliance by default** (`BOOT_ORDER=0xf461`), so a power-on with the
  card in gives the completion server with no login, also on a machine with no network (USB-C
  link). The NVMe OS with DM Pal is one boot away when asked for (`[tryboot]`, `BOOT_ORDER=0xf416`).
  Both systems have [pi5-bootsel](pi5-bootsel) in `/usr/local/bin/`:
  - `ssh aipisd sudo pi5-bootsel next nvme` reboots once into the NVMe OS (hostname `AIPi`, ssh
    alias `raspi`: DM Pal, DiceTray, Ollama); the next reboot or power cycle returns to the SD.
  - Card out: the bootloader falls back to the NVMe OS.
  - `pi5-bootsel status` shows the orders; `pi5-bootsel default sd|nvme` changes the default.
    Change it from the SD system: the NVMe OS (Debian 12) carries an older bootloader image, and
    `rpi-eeprom-config --apply` there refuses with "Bootloader downgrade refused" (do not force it).
  - Both boot partitions need `tryboot.txt` (a copy of their `config.txt`): on a tryboot boot the
    firmware reads that file instead of `config.txt`. Without it the SD boot did not come up.
    Keep the two files the same when you edit one (card: `bootfs`; NVMe: `/boot/firmware`).
- Shut down with `sudo poweroff` or a short press of the power button (clean shutdown; holding
  the button forces power off). Wait for the green LED to stop before unplugging: the SD system
  mounts the NVMe root read-write, and a power cut while it runs can leave the NVMe OS's root
  filesystem dirty (once seen: the next NVMe boot went read-only and SSH reset every connection;
  a clean power cycle fixed it, `fsck -f` found nothing).
- **NVMe dropped off the bus (2026-12-01, SD system, CanaKit supply, twice).** The kernel logged
  `nvme nvme0: controller is down; will reset: CSTS=0xffffffff`, the reset failed (`Disabling
  device after reset failure: -19`), and ext4 on the NVMe shut down with an aborted journal.
  `llama-server` then fails with `Input/output error` because its binary lives on the NVMe. The
  first time was while large models were loading, the second about a minute after boot. After
  each, a reboot brought the drive back and `fsck.ext4 -f -n` found no errors (the journal
  replay recovered). The NVMe OS's `cmdline.txt` already had
  `nvme_core.default_ps_max_latency_us=0`, the card's did not; the card now has it plus
  `pcie_aspm=off` (the kernel's own suggestion; backup `cmdline.txt.bak-nvme-ps` on the card).
  The second drop happened WITH those settings, so they are not proven to help. After a later
  power cycle, all five large models loaded and ran with no drop. Cause not found; suspects not
  yet excluded: the ground link to the Mac through the debug-UART bridge (the XIAO was on the Mac
  for both drops), the drive or HAT, and the kernel's third suggestion `pcie_port_pm=off` (not
  tried). If it happens: `sudo dmesg | grep -i nvme`, reboot, then `fsck -n` before writing.
- Power and USB: the Mac's USB-C cable powers the board (3 A, 5.1 V, no throttle flags) and gives
  a USB network link: the Mac shows "Raspberry Pi USB Gadget" (`en11`), the Pi has `usb0` with a
  link-local address, and Avahi publishes `aipi-sd.local` on it. Tested 2026-12-01 with the Pi's
  Wi-Fi off: `aipi-sd.local` resolved to the USB address, `ssh aipisd`, `/health` and `/infill`
  (12.7 tok/s) worked over the cable. Use this on a machine with no network.
- **5 GHz Wi-Fi does not connect while the Pi runs from the Mac's USB-C** (seen three times, also
  after a clean reboot, on two access points: association, then `CONN_FAILED` / `reason=3
  locally_generated`, i.e. the WPA handshake fails). On the normal power supply 5 GHz comes up at
  once, and on the Mac's cable **2.4 GHz connects at once** (channel 11, same cable, same power,
  USB link active). So it is neither too little power nor the USB link blocking the network stack;
  something disturbs the 5 GHz radio while the Mac cable is attached (cause not found). Since
  2026-12-01 the Wi-Fi profile allows both bands (`802-11-wireless.band` empty, was `a`), so the
  Pi falls back to 2.4 GHz on the Mac's cable. 2.4 GHz has higher latency (17-192 ms ping in the
  test); power saving stays off. Wi-Fi is also flaky on the CanaKit supply: on some boots it
  never connects (the console's login banner shows `My IP address is 127.0.1.1`), and a power
  cycle fixes it. The debug-connector console (bootloader log, login prompt) shows how far a
  boot got when the Pi does not answer on the network.
- Wi-Fi: "Urban Paradise", both bands (was 5 GHz only until 2026-12-01, see below), power saving
  off (with power saving on, the editor's connections timed out). The profile was copied from the
  NVMe install.
- The fan is held at full speed (`fan-max.service`). Long 7B runs still reach 82 C and hit the soft
  temperature limit; a better heatsink would help.
- No serial console is needed, but both are wired up for debugging (115200):
  - Header pins 8/10 (GPIO14/15): the card has `dtparam=uart0=on` in `config.txt`/`tryboot.txt`
    and `console=ttyAMA0,115200` in `cmdline.txt`, so the full Linux boot log and a login prompt
    appear there. `enable_uart=1` alone does not enable this UART on a Pi 5 (the line stays low and
    a bridge reads a stream of `0x00`).
  - The 3-pin debug connector (JST-SH, GND in the middle, `ttyAMA10` in Linux): bootloader log
    (`BOOT_UART=1`) and the NVMe OS's console.

The SD system is Raspberry Pi OS Lite (Debian 13 "trixie", 64-bit, image 2026-11-30), headless,
about 256 MB of RAM in use at idle. The NVMe is mounted at `/mnt/nvme` (`nofail` in `/etc/fstab`);
everything for the LLM lives in `/mnt/nvme/srv/llm` (`~/llm` links there):

| Path on the Pi | What |
|---|---|
| `~/llm/llama.cpp/` | llama.cpp source and build (commit `559afe3`, `-DGGML_NATIVE=ON`), binaries in `build/bin/` |
| `~/llm/models/` | the GGUF models below |
| `/mnt/nvme/home/admin/bitnet/models/` | older GGUFs from the NVMe install, including `qwen2.5-coder-7b-Q4_K_M.gguf` (7B Instruct) |
| `/etc/systemd/system/llama-server.service` | the router server ([copy](llama-server.service)); the old single-model unit is next to it as `.single-model.bak` |
| `~/llm/router.ini` | router presets: loads the base coder at boot ([copy](router.ini)) |
| `/usr/local/bin/llm-model` | lists, loads and unloads models ([copy](llm-model)) |

## Using it from Kiro

1. Kiro has the **llama-vscode** extension (`ggml-org.llama-vscode`, from Open VSX). To reinstall:
   `kiro --install-extension ggml-org.llama-vscode`.
2. Kiro user settings (`~/Library/Application Support/Kiro/User/settings.json`; a backup from before
   is `settings.json.bak-llama`):

   ```json
   "llama-vscode.endpoint": "http://aipi-sd.local:8012",
   "llama-vscode.auto": true,
   "llama-vscode.n_predict": 128,
   "llama-vscode.t_max_predict_ms": 10000,
   "llama-vscode.t_max_prompt_ms": 10000,
   "llama-vscode.max_parallel_completions": 1,
   "llama-vscode.ring_n_chunks": 0,
   "llama-vscode.rag_enabled": false,
   "llama-vscode.health_check_compl_enabled": true,
   "llama-vscode.ai_model": "Qwen2.5-Coder-1.5B.Q4_0"
   ```

   `ai_model` is required since the server runs in router mode: the extension then sends
   `"model"` with its completion `/infill` requests; without it the server answers
   `400 model name is missing from the request`.

   `ring_n_chunks` is 0 (was 4) because of a bug in llama-vscode 0.0.80: its extra-context prep
   request (`FIM_PREP` in the extension's log) never sends the model name, so the router rejects
   it and the next completion has to process all the extra context itself (3,177 prompt tokens,
   71 s in one test). With 0 the extension sends only the current file and no prep requests.
   Draft bug report: [llama-vscode-issue.md](llama-vscode-issue.md); set it back to 4 once fixed.
   Completions also slow down while a chat runs on the same Pi (they share the 4 cores).

   The extension's defaults assume a desktop GPU (3 parallel requests, 500 ms per suggestion). On
   the Pi that gives empty suggestions, so keep `max_parallel_completions` at 1 and the time limits
   high.
3. Reload the window after changing settings (Cmd+Shift+P, "Developer: Reload Window").
4. Type, or put the cursor on an empty line inside a function and pause. Grey text appears after
   1-4 s. **Tab** accepts all, **Shift+Tab** the first line, **Ctrl+L** asks for a suggestion now.
5. If nothing appears: check `/health` (above), then the extension's log in the Output panel.
6. **Local only:** Kiro has its own cloud tab completion (`"kiroAgent.enableTabAutocomplete"`). It
   is set to `false` (2026-12-01) so every suggestion comes from the Pi; with it on, its fast cloud
   suggestions hide llama.vscode's and you cannot tell which one you see. To confirm a suggestion
   came from the Pi, watch `ssh aipisd journalctl -u llama-server -f` while typing: each one logs
   `prompt eval time` and `eval time` lines (an `eval time` of 1-2 tokens means an empty reply).
   `t_max_prompt_ms` is 10000 (was 3000): when the Pi is hot or busy, a 250-token prompt took
   4.6-6.3 s, the server stopped at the 3 s limit and returned 1-2 tokens, so no suggestion showed.

The completion model is chosen by `llama-vscode.ai_model` in Kiro (a model name from
`llm-model`, i.e. a file name without `.gguf`); change it and reload the window to try another one.
Ignore the model menu in llama.vscode's status bar: it starts models on the Mac.

## Router mode (several models on one port)

Since 2026-12-01 `llama-server` runs as a router (`--models-dir ~/llm/models --models-max 2`): every
`.gguf` in `~/llm/models/` is listed by `/v1/models` and in the web UI, and the first request that
names a model starts it (about 2-5 s). At most two models are loaded; loading a third stops the one
used longest ago. The base coder is loaded at boot (`load-on-startup` in [router.ini](router.ini)),
so Kiro and a chat model can stay loaded together (about 1 GB of RAM each; they share the 4 cores,
so a chat and a completion at the same moment both run slower).

- Phone or browser: open `http://aipi-sd.local:8012` (or `http://192.168.5.111:8012`), pick
  `qwen2.5-coder-1.5b-instruct-q4_0` in the model menu. The base model does not know when a chat
  turn ends and keeps writing until its token limit. OpenAI-compatible apps: base URL
  `http://aipi-sd.local:8012/v1`, any API key, model name as listed.
- API clients must send `"model"` in POST bodies (`?model=` on `GET /props`); `/health` needs none.
- Measured through the router (2026-12-01): base coder `/infill` 12.8 tok/s, instruct chat
  12.7 tok/s, the same as the single-model server.
- Known llama.cpp behaviour: a model being unloaded still counts against `--models-max` until its
  process exits; a load right after an unload then also evicts the least recently used model.
  `llm-model -u` waits for the exit to avoid this.
- Back to one model: `sudo cp /etc/systemd/system/llama-server.service.single-model.bak
  /etc/systemd/system/llama-server.service` (and `/usr/local/bin/llm-model.single-model.bak`), then
  `sudo systemctl daemon-reload && sudo systemctl restart llama-server`, and remove `ai_model` in Kiro.
- Same rule as before: no authentication; LAN or Tailscale only, never a port forward.

## Models

| File in `~/llm/models/` | Use | Speed on the Pi |
|---|---|---|
| `Qwen2.5-Coder-1.5B.Q4_0.gguf` (base, **default**) | Kiro completion (fill in the middle); loops in chat | 12.9 tok/s reply, 110 tok/s prompt; a function body in about 3 s |
| `qwen2.5-coder-1.5b-instruct-q4_0.gguf` | chat (phone, browser, `/v1/chat/completions`) | same |
| `qwen2.5-coder-0.5b-instruct-q4_k_m.gguf` | fastest, weaker answers; also the draft model for the 7B | 27.2 / 79 tok/s |

Kept out of the router's list in `~/llm/models-extra/` (format comparison from 2026-11-30, the same
1.5B instruct model; move a file back into `models/` and restart `llama-server` to use it):

| File in `~/llm/models-extra/` | Why kept | Speed on the Pi |
|---|---|---|
| `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` | the usual "slightly better quality" 4-bit format, for quality comparisons | 11.8 / 62 tok/s |
| `Qwen2.5-Coder-1.5B-Instruct-IQ4_XS.gguf` | smallest 4-bit format (reference for a custom 4.25-bit kernel) | 13.4 / 39 tok/s |

Q4_0 is the choice for chat on this board: same reply speed, about twice the prompt speed of the
other two. The router reads `models/` only at startup; restart it after adding or moving files.

Larger chat models that stay where they are on the NVMe, listed through [router.ini](router.ini)
entries with a `model = /path` line (nothing copied). Measured 2026-12-01, one short chat each, on
the CanaKit supply; the first call includes loading:

| Router name | File | Load | Reply |
|---|---|---|---|
| `qwen2.5-coder-7b-instruct-q4_k_m` | `~/bitnet/models/qwen2.5-coder-7b-Q4_K_M.gguf` (4.7 GB) | 40 s | 2.5 tok/s |
| `qwen2.5-3b-q4_k_m` | `~/bitnet/models/qwen2.5-3b-Q4_K_M.gguf` (1.9 GB) | 14 s | 6.0 tok/s |
| `bitcpm-8b-tq2_0` | `~/bitnet/models/bitcpm-8b-tq2_0.gguf` (2.4 GB, ternary TQ2_0) | 13 s | 5.4 tok/s |
| `phi-4-mini-instruct-q4_k_m` | `~/bitnet/models/phi-4-mini-instruct-Q4_K_M.gguf` (2.5 GB) | 23 s | 4.3 tok/s |
| `nemotron-3-nano-4b` | Ollama's GGUF blob `sha256-527db2...` (2.8 GB) | 14 s | 3.1-3.8 tok/s |

All five answered a one-line Python question correctly (Nemotron gave the list values, not the
expression). One Nemotron load took 15 minutes, the first run after an NVMe drop-out; a retest
with an empty page cache loaded in 14 s, so that was not the model. Not listed: `nomic-embed-text` (an embedding
model, no chat) and the BitNet/Falcon `i2_s`/`tl1` builds (they need Microsoft's BitNet fork, not
mainline llama.cpp). Ollama's `phi4-mini` is the same model as the Phi-4-mini file above.
With `--models-max 2`, loading one of these can stop the base coder; Kiro's next request
reloads it (a few seconds). The board reached 77 C and touched the soft temperature limit
during the 7B test.

For completion use a **base** model: the instruct models stop early and gave very short suggestions.
There is no base 0.5B on the card yet.

### Adding a model

GGUF files from Hugging Face go in `~/llm/models/`; download on the Pi itself (it has more free space
than the Mac's FastDisk), restart the server so the router sees the file, then `llm-model` lists it:

```
ssh aipisd 'cd ~/llm/models && curl -fL -O https://huggingface.co/QuantFactory/Qwen2.5-Coder-1.5B-GGUF/resolve/main/Qwen2.5-Coder-1.5B.Q4_0.gguf'
ssh aipisd 'sudo systemctl restart llama-server; sleep 5; llm-model'
```

Some repositories (bartowski, the official Qwen GGUF repos) refuse downloads without a Hugging Face
login; QuantFactory and mradermacher worked. Prefer Q4_0 on this board: llama.cpp repacks it for the
A76's dot-product instructions, and its prompt processing is 2-3x faster than Q4_K_M or IQ4_XS.

### Writing a whole file with the 7B

The 7B is too slow for as-you-type completion but can write a file while you wait. With the 0.5B as
a draft model (speculative decoding, 8 tokens per guess) it runs at 3.2 tok/s, so about 3 minutes
for 500 tokens. Stop the completion server first; the two would share the same four cores.

```
ssh aipisd
sudo systemctl stop llama-server
cd ~/llm; export LD_LIBRARY_PATH=$PWD/llama.cpp/build/bin
llama.cpp/build/bin/llama-server -m /mnt/nvme/home/admin/bitnet/models/qwen2.5-coder-7b-Q4_K_M.gguf \
    -md models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf --spec-type draft-simple \
    --spec-draft-n-max 8 --spec-draft-n-min 0 --host 0.0.0.0 --port 8012 -t 4 -c 4096
# Ctrl+C when done, then:  sudo systemctl start llama-server
```

Send it a chat request (`/v1/chat/completions`) from the Mac, or point any OpenAI-compatible client
at `http://aipi-sd.local:8012/v1`. `--spec-type draft-simple` is required: without it this llama.cpp
build loads the draft model and never uses it.

## Measured results (2026-11-30)

All on the Pi 5 8 GB, 4 threads, 2.4 GHz, fan at full speed, SD Linux idle.

**Memory bandwidth** (`bench/rd.c`, NEON loads over 1 GiB): 13.8 GB/s on 1 thread, 13.0 GB/s on
4 threads; interleaving the threads' blocks did not help. The bare-metal kernel's `/bench` showed
13.9 GB/s on 1 core but only 7.4 GB/s on 4: its four-core read pattern loses about half the
bandwidth (cause not found; the extra `/bench` rows in `../src/bench.S` were added to test this and
have not been run on the board).

**Qwen2.5-Coder-1.5B, llama.cpp vs the bare-metal engine:**

| Engine | Weights | Reply tok/s | Prompt tok/s |
|---|---|---|---|
| bare-metal asm (this repo, `../`) | 4-bit group 64, 878 MB | 6.1 | not measured |
| llama.cpp | Q4_0, 1,011 MiB | 12.9 | 110 |
| llama.cpp | Q4_K_M, 1.04 GiB | 11.8 | 62 |
| llama.cpp | IQ4_XS, 849 MiB | 13.4 | 39 |

llama.cpp reads at the memory limit on Q4_0 (about 13.7 GB/s). A 4.25-bit format with a kernel
that also reached the limit would give at most about 15.5 tok/s (+20%); IQ4_XS, the stock format of
that size, gained only 4% and lost two thirds of the prompt speed. Decision (user): not worth a
custom llama.cpp kernel for now; stock llama.cpp is fast enough for completion.

**Qwen2.5-Coder-7B-Instruct, one 512-token "write todo.py" request (greedy):**

| Machine | Setup | Reply tok/s | Time |
|---|---|---|---|
| Pi 5 | plain (Q4_K_M) | 2.35 | 224 s |
| Pi 5 | 0.5B draft, 8 tokens | **3.22** (65% of drafts accepted) | 166 s |
| Pi 5 | 0.5B draft, 16 tokens | 2.58 (50%) | 206 s |
| Pi 5 | n-gram drafting (`ngram-mod`) | 2.19 (16%) | 240 s |
| Mac M2 Pro 16 GB, LM Studio, MLX 4-bit | plain | **52.8** | 10 s |
| Mac M2 Pro, LM Studio | 0.5B draft | 52.6 | 10 s |

The Pi's 7B prompt rate is about 11 tok/s, so a 3,000-token code context takes about 5 minutes
before the first output token. Every 7B run on the Pi hit the soft temperature limit
(`throttled=0xe0008`, 82 C). LM Studio refuses a draft model while the model is loaded with more
than one parallel slot ("not supported for batched MLX models"): load with `--parallel 1`.

Scripts: [bench/spec-bench.sh](bench/spec-bench.sh) (Pi), [bench/lms-bench.py](bench/lms-bench.py)
(Mac, LM Studio on :1234), [bench/rd.c](bench/rd.c) (`gcc -O2 -mcpu=native -pthread rd.c -o rd`,
`./rd THREADS [BLOCK]`).

## Rebuilding the card from scratch

1. Download Raspberry Pi OS Lite arm64 and decompress it (FastDisk:
   `/Volumes/FastDisk/ai/pi-linux/raspios-lite.img` is the 2026-11-30 image).
2. Mount the image (`hdiutil attach -imagekey diskimage-class=CRawDiskImage -nobrowse IMG`) and edit
   its `bootfs`:
   - `user-data` from [card/user-data](card/user-data), with your real public key
     (`cat ~/.ssh/id_ed25519_raspi.pub`);
   - `network-config` from [card/network-config](card/network-config);
   - `config.txt`: append `[pi5]`, `dtoverlay=dwc2,dr_mode=peripheral`, `[all]` (USB-C network);
   - `cmdline.txt`: add `modules-load=dwc2,g_ether` after `rootwait`, and at the end
     `nvme_core.default_ps_max_latency_us=0 pcie_aspm=off` (see "NVMe dropped off the bus").
3. Write it: `diskutil list` (find the SD card, e.g. `disk9`, Secure Digital, about 32 GB), then
   `diskutil unmountDisk /dev/diskN && sudo dd if=IMG of=/dev/rdiskN bs=4m && diskutil eject /dev/diskN`.
4. Boot the Pi with the Mac's USB-C cable and wait about 90 s; `ssh aipisd` works over the USB link.
5. Wi-Fi: copy the NetworkManager profile from the NVMe install (`sudo mount -o ro /dev/nvme0n1p2
   /mnt/nvme`, then install `/mnt/nvme/etc/NetworkManager/system-connections/<SSID>.nmconnection`
   with mode 600, `nmcli con reload`, `nmcli con up`) and turn power saving off
   (`nmcli con modify <SSID> 802-11-wireless.powersave 2`). [add-wifi.sh](add-wifi.sh) is the other
   way: it writes the password into the card's `network-config` from the Mac (typed, hidden).
   cloud-init applies `network-config` only on a first boot, so the script also changes `instance_id`.
6. NVMe and tools: add `/dev/nvme0n1p2 /mnt/nvme ext4 defaults,noatime,nofail 0 2` to `/etc/fstab`,
   `sudo apt-get install -y build-essential cmake git ccache libcurl4-openssl-dev`, then in
   `/mnt/nvme/srv/llm`: `git clone --depth 1 https://github.com/ggml-org/llama.cpp`,
   `cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF`,
   `cmake --build build -j4 --target llama-server llama-bench llama-cli` (about 8 minutes).
7. Services: [install-services.sh](install-services.sh) installs `fan-max`, `llama-server` (router
   mode, from [llama-server.service](llama-server.service)), `~/llm/router.ini` and `llm-model`.
8. Boot order (once per board, already done on the AIPi): install [pi5-bootsel](pi5-bootsel) in
   `/usr/local/bin/` on both systems, copy `config.txt` to `tryboot.txt` on both boot partitions,
   then on the SD system `sudo pi5-bootsel default sd` and reboot (SD first, NVMe for one boot via
   `pi5-bootsel next nvme`).

## Security

`llama-server` has no authentication and listens on all interfaces: anyone on the home network can
use it. Add `--api-key KEY` to the service (and `llama-vscode.api_key` in Kiro) before taking the Pi
onto another network. The `admin` account has no password (SSH key only) and passwordless sudo.

## Ideas not done

- A custom 4.25-bit weight type in llama.cpp using `../src/dotprod.S` (up to about +20% decode).
- The base Qwen2.5-Coder-0.5B for faster completion.
- A 7B "write the file" service next to the completion server, or on a separate machine: an 8 GB M1
  Mac (about 68 GB/s) should run the 7B at roughly 12-15 tok/s (estimate, not measured).
- Splitting one model over several machines (llama.cpp RPC, exo): over Wi-Fi it would be slower
  than one M1.
