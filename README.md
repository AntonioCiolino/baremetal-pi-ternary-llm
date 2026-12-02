# Bare-metal LLMs on Raspberry Pi boards

Small kernels in AArch64 assembly that boot a Raspberry Pi straight from the SD card and run a
language model on the serial console. There is no operating system, no C and no libc. The Pi's
firmware loads the kernel and a model file; the kernel runs a self-test and then answers prompts
typed over the UART.

Each board has its own directory with its own code, tests, scripts and documentation. They share
no files, so work on one board cannot change the other.

| Directory | Board | Models | Status |
|---|---|---|---|
| [`zero2w/`](zero2w/README.md) | Raspberry Pi Zero 2 W (4x Cortex-A53, 512 MB) | ternary (1.58-bit): Falcon-E-1B-Instruct, bitnet_b1_58-large, TriLM 560M / 830M | runs on real hardware: Falcon 1.1 tok/s, bitnet 2.4 tok/s |
| [`pi5/`](pi5/README.md) | Raspberry Pi 5, 8 GB (4x Cortex-A76) | ternary, int8 and 4-bit Qwen models | closed: the kernel runs on the board (bitnet 27 tok/s, Qwen2.5-Coder-1.5B 6.1 tok/s); the usable result is a Linux + llama.cpp code-completion appliance, see [`pi5/linux/README.md`](pi5/linux/README.md) |

Deployment is by SD card for both boards: `zero2w/scripts/prep-sd.sh` (or `prep-sd-multi.sh` for
one partition per model and `/model`), and `pi5/scripts/prep-sd-pi5.sh`. Each script builds its
own board's kernel. Model files are not in git.

## Editor completion (llama-vscode)

The Zero 2 W can complete code in Kiro or VS Code through the llama-vscode extension. The editor speaks HTTP and the Zero is serial-only (it shows up as a USB CDC serial port), so a small host-side bridge, `zero2w/tools/zero_complete_server.py`, serves llama.cpp's `/health`, `/v1/models`, `/infill` and `/completion` on `http://127.0.0.1:8013` and turns each request into a `/paste` block on the console. It needs only Python 3 (standard library). The model runs on the board; Ollama is not involved.

**Offline machine:** `zero2w/scripts/prep-sd.sh` (and so `prep-sd-multi.sh`) copies `zero_complete_server.py` and a plain-text `README.txt` with these steps into the root of the SD card's boot partition, beside `kernel8.img` and `config.txt`. The firmware ignores both files. Copy the script from the card to the computer.

Run it with the Zero plugged into its USB data port and booted (about 30 s):

```
python3 zero2w/tools/zero_complete_server.py                      # macOS, finds /dev/cu.usbmodemZERO2W01*
python3 zero_complete_server.py --port /dev/ttyACM0               # Linux if auto-detect fails (needs dialout group)
```

Editor settings:

```
"llama-vscode.endpoint": "http://127.0.0.1:8013",
"llama-vscode.max_parallel_completions": 1,
"llama-vscode.t_max_predict_ms": 60000,
"llama-vscode.t_max_prompt_ms": 60000,
"llama-vscode.ring_n_chunks": 0
```

Expect about 14-20 s per suggestion. Details: [zero2w/docs/commands.md](zero2w/docs/commands.md), section "Editor completion".

To build or test, work inside one directory, for example `cd zero2w && ./build.sh test`.

`pi5/` builds only the Pi 5 kernel (`make`) and its emulator twin for tests (`make test` runs QEMU
`virt` with a Cortex-A76); it has no Zero 2 W code.

Full article at Medium: https://medium.com/dungeonsanddms/from-sinclair-assembly-to-an-llm-on-a-raspberry-pi-zero-7b0dfb5e43ad

