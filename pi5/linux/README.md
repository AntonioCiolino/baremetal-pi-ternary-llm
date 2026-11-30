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
| Server address | `http://aipi-sd.local:8012` (llama.cpp HTTP API, `/infill` for completion, `/v1/chat/completions` for chat) |
| Is it up? | `curl http://aipi-sd.local:8012/health` gives `{"status":"ok"}` |
| List models (`*` = running) | `ssh aipisd llm-model` |
| Switch model | `ssh aipisd llm-model 0.5b` (any unique part of the file name; takes 5-10 s) |
| Back to the default | `ssh aipisd llm-model 1.5B.Q4_0` |
| Server log | `ssh aipisd journalctl -u llama-server -f` |
| Restart the server | `ssh aipisd sudo systemctl restart llama-server` |
| Temperature / throttling | `ssh aipisd 'vcgencmd measure_temp; vcgencmd get_throttled'` (`0x0` = fine) |
| Shut down | `ssh aipisd sudo poweroff` (wait for the green LED to stop, then unplug) |

## Hardware and boot

- The board is the user's Pi 5 8 GB "AIPi" with its NVMe HAT. Its bootloader boots the **SD card
  first** (`BOOT_ORDER=0xf461`, set 2026-11-30 with `rpi-eeprom-config`).
  - **SD card in:** boots this appliance (hostname `aipi-sd`).
  - **SD card out:** boots the old Raspberry Pi OS on the NVMe (hostname `AIPi`, ssh alias `raspi`)
    with DM Pal, DiceTray and Ollama, exactly as before.
- Power: the Mac's USB-C cable is enough for this load (the Pi boots with a 3 A limit on its own
  USB-A ports). The same cable also gives a USB network link (`usb0`, link-local), but the editor
  uses Wi-Fi: `aipi-sd.local` resolves to the Wi-Fi address.
- Wi-Fi: "Urban Paradise", 5 GHz only, power saving off (with power saving on, the editor's
  connections timed out). The profile was copied from the NVMe install.
- The fan is held at full speed (`fan-max.service`). Long 7B runs still reach 82 C and hit the soft
  temperature limit; a better heatsink would help.
- No serial console is needed. The header UART still carries the kernel console at 115200 if you
  want to watch a boot.

The SD system is Raspberry Pi OS Lite (Debian 13 "trixie", 64-bit, image 2026-11-30), headless,
about 256 MB of RAM in use at idle. The NVMe is mounted at `/mnt/nvme` (`nofail` in `/etc/fstab`);
everything for the LLM lives in `/mnt/nvme/srv/llm` (`~/llm` links there):

| Path on the Pi | What |
|---|---|
| `~/llm/llama.cpp/` | llama.cpp source and build (commit `559afe3`, `-DGGML_NATIVE=ON`), binaries in `build/bin/` |
| `~/llm/models/` | the GGUF models below |
| `/mnt/nvme/home/admin/bitnet/models/` | older GGUFs from the NVMe install, including `qwen2.5-coder-7b-Q4_K_M.gguf` (7B Instruct) |
| `/etc/systemd/system/llama-server.service` | the server ([copy](llama-server.service)) |
| `/usr/local/bin/llm-model` | the model switcher ([copy](llm-model)) |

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
   "llama-vscode.t_max_prompt_ms": 3000,
   "llama-vscode.max_parallel_completions": 1,
   "llama-vscode.ring_n_chunks": 4,
   "llama-vscode.rag_enabled": false,
   "llama-vscode.health_check_compl_enabled": true
   ```

   The extension's defaults assume a desktop GPU (3 parallel requests, 500 ms per suggestion). On
   the Pi that gives empty suggestions, so keep `max_parallel_completions` at 1 and the time limits
   high.
3. Reload the window after changing settings (Cmd+Shift+P, "Developer: Reload Window").
4. Type, or put the cursor on an empty line inside a function and pause. Grey text appears after
   1-4 s. **Tab** accepts all, **Shift+Tab** the first line, **Ctrl+L** asks for a suggestion now.
5. If nothing appears: check `/health` (above), then the extension's log in the Output panel. Kiro's
   own inline suggestions can hide llama.vscode's; turn them off to test.

The model is chosen on the Pi, not in the editor. After `llm-model`, the next suggestion comes from
the new model; nothing changes in Kiro. Ignore the model menu in llama.vscode's status bar: it starts
models on the Mac.

## Models

| File in `~/llm/models/` | Use | Speed on the Pi |
|---|---|---|
| `Qwen2.5-Coder-1.5B.Q4_0.gguf` (base, **default**) | completion (fill in the middle) | 12.9 tok/s reply, 110 tok/s prompt; a function body in about 3 s |
| `qwen2.5-coder-1.5b-instruct-q4_0.gguf` | chat-style requests | same |
| `qwen2.5-coder-1.5b-instruct-q4_k_m.gguf` | chat, slightly better quality | 11.8 / 62 tok/s |
| `Qwen2.5-Coder-1.5B-Instruct-IQ4_XS.gguf` | test file (smallest 4-bit) | 13.4 / 39 tok/s |
| `qwen2.5-coder-0.5b-instruct-q4_k_m.gguf` | fastest; also the draft model for the 7B | 27.2 / 79 tok/s |

For completion use a **base** model: the instruct models stop early and gave very short suggestions.
There is no base 0.5B on the card yet.

### Adding a model

GGUF files from Hugging Face go in `~/llm/models/`; download on the Pi itself (it has more free space
than the Mac's FastDisk), then switch:

```
ssh aipisd 'cd ~/llm/models && curl -fL -O https://huggingface.co/QuantFactory/Qwen2.5-Coder-1.5B-GGUF/resolve/main/Qwen2.5-Coder-1.5B.Q4_0.gguf'
ssh aipisd llm-model NEWNAME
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
   - `cmdline.txt`: add `modules-load=dwc2,g_ether` after `rootwait`.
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
7. Services: [install-services.sh](install-services.sh) installs `fan-max` and `llama-server`;
   copy [llm-model](llm-model) to `/usr/local/bin/`.
8. Boot order (once per board, already done on the AIPi): `sudo rpi-eeprom-config > /tmp/b.conf`, set
   `BOOT_ORDER=0xf461`, `sudo rpi-eeprom-config --apply /tmp/b.conf`, reboot.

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
