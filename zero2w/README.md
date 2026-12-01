# A ternary LLM on a bare-metal Raspberry Pi Zero 2 W

A language model that runs on a $15 Raspberry Pi Zero 2 W with no operating system: no Linux, no C, no
libc, no libm. The kernel is about 38 KB of hand-written AArch64 assembly. It boots from the SD card,
loads a model file the firmware placed in RAM, and answers questions over a serial console.

```
ctx=0/2048
> What is the capital of France?
The capital of France is Paris.
ctx=24/2048
> And of Italy?
The capital of Italy is Rome.
ctx=46/2048
```

This project has two parts. **Part 1** is for anyone who wants to know what it is and try it. **Part 2**
is for engineers and lists the technical components, each with a link to its document.

---

# Part 1: Overview

## What this is

A Raspberry Pi Zero 2 W is a 512 MB computer the size of a stick of gum. This project turns it into a
single-purpose machine that does one thing: run a language model. When power comes on, the Pi's firmware
loads our kernel and a model file from the SD card. The kernel sets up the processor, runs a self-test,
and starts a prompt on the serial port. You type a line, the model answers.

Nothing sits between the model and the hardware. Every instruction that runs is in this repository.

## Why it is interesting

- **Ternary models make it fit.** In a ternary ("1.58-bit") model every weight is -1, 0 or +1. A 0.7
  billion parameter model packs into about 220 MB, and the large matrix products need no multiplications:
  the code adds or subtracts, depending on the weight's sign.
- **512 MB is the whole machine.** The model, its attention cache and the code share 496 MB. Every byte
  is accounted for (see [docs/size-report.md](docs/size-report.md)).
- **No operating system means nothing is hidden.** Boot, page tables, the four processor cores, the math
  library, the tokenizer and the sampler are all ours, so it is clear where time and memory go.

## What it does on real hardware

Measured on a Pi Zero 2 W (November 2026), four cores, over a serial bridge:

| Model | Type | File size | Boot to prompt | Speed |
|---|---|---|---|---|
| bitnet_b1_58-large (0.7B) | continuation | 221 MB | 14 s | 2.4 tokens/s |
| Falcon-E-1B-Instruct (1B) | instruct (chat) | 475 MB | 27 s | 1.1 to 1.3 tokens/s |

Falcon answers "What is the capital of France?" with "The capital of France is Paris." A 70-token reply
takes about a minute. Most of the boot time is the firmware reading the model from the SD card.

A *continuation* model continues text ("The capital of Italy is" gives " Rome."). It does not follow
instructions. An *instruct* model answers questions and keeps a conversation going.

Limits, stated plainly:

- The models are small (0.7B to 1B parameters). Falcon handles simple questions and short code, but it
  does not reliably recall a personal fact from an earlier turn.
- It is slow. A token needs the whole model read from memory, and the Zero 2 W's memory is the limit.
- On a weak battery the board resets during long replies. Use a 5 V supply that can give 2 A.
- Two hardware experiments are still pending: the `/bench` speed numbers and the `/reboot 2` partition
  test. See [docs/hardware-bringup.md](docs/hardware-bringup.md).

## How to try it

You need a Pi Zero 2 W with the header soldered, a micro SD card, a 5 V supply, and a 3.3 V USB-to-UART
adapter (wiring: pin 6 GND, pin 8 to the adapter's RX, pin 10 to its TX, 115200 8N1).

**Without a Pi**, on a Mac, you can run it under QEMU:

```
brew install qemu llvm lld
make test                          # boot and self-test: SELFTEST PASS
scripts/run-chat.sh MODEL.bin      # talk to a packed model (quit: Ctrl-A then X)
```

**On the board:**

```
scripts/prep-sd.sh /Volumes/BOOT --no-model     # first: banner and self-test only
scripts/prep-sd.sh /Volumes/BOOT                # Falcon-E-1B-Instruct (default model)
```
Development without swapping the card: `scripts/pi-run.sh` builds the kernel, reboots the board and
sends the kernel over the serial cable (the card kernel listens 1.5 s at boot, then boots itself if
nothing comes), then stays connected as the terminal.

Model files are not in the repository. Build them from the Hugging Face checkpoints with
`tools/pack_model.py` ([docs/model-notes.md](docs/model-notes.md)). Each model keeps its own license
(Falcon-E: TII Falcon LLM license). Wiring, expected output and fixes for common problems:
[docs/hardware-bringup.md](docs/hardware-bringup.md).

**Console commands** (type `/help` on the board to list them): `/help`, `/context`, `/clear`, `/time`,
`/system`, `/temp`, `/topk`, `/seed`, `/bench`, `/reboot [N]`. Any other line goes to the model.
Details: [docs/commands.md](docs/commands.md).

## Editor completion (llama-vscode)

The Zero 2 W can complete code in Kiro or VS Code through the llama-vscode extension. The editor speaks HTTP and the Zero is serial-only (it shows up as a USB CDC serial port), so a small host-side bridge, `tools/zero_complete_server.py`, serves llama.cpp's `/health`, `/v1/models`, `/infill` and `/completion` on `http://127.0.0.1:8013` and turns each request into a `/paste` block on the console. It needs only Python 3 (standard library). The model runs on the board; Ollama is not involved.

**Offline machine:** `scripts/prep-sd.sh` (and so `prep-sd-multi.sh`) copies `zero_complete_server.py` and a plain-text `README.txt` with these steps into the root of the SD card's boot partition, beside `kernel8.img` and `config.txt`. The firmware ignores both files. Copy the script from the card to the computer.

Run it with the Zero plugged into its USB data port and booted (about 30 s):

```
python3 tools/zero_complete_server.py                      # macOS, finds /dev/cu.usbmodemZERO2W01*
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

Expect about 14-20 s per suggestion. Details: [docs/commands.md](docs/commands.md), section "Editor completion".

---

# Part 2: Technical components

## Source layout

```
 SD card (FAT):  bootcode.bin start*.elf fixup*.dat  config.txt  kernel8.img  model.bin (221-475 MB)
                 GPU firmware loads kernel8.img at 0x80000 and model.bin at 0x00800000

 src/boot.S       EL2 -> EL1, NEON, wake cores 1-3, stacks, PL011 UART
 src/mmu.S        identity map, caches, W^X, guard pages, model mapped read-only
 src/vectors.S    exception vectors with ESR, FAR, ELR reports
 src/smp.S        four-core dispatch with mailbox wake-ups
 src/ternary.S    ternary dot-product kernels (NEON, no multiply)
 src/matvec.S     ternary, int8 and int4 matrix-vector kernels, activation quantiser
 src/fmath.S      expf, softmax, SiLU, RMSNorm (no libm)
 src/model.S      model header and tensor table validation (format v2)
 src/engine.S     generic transformer forward pass, int8 KV cache, RoPE, attention
 src/tokenizer.S  SentencePiece, byte-level BPE, Falcon pre-tokenizer
 src/chat.S       prompt loop and sampling
 src/helper.S     console command table (/help, /bench, /reboot)
 src/bench.S      /bench
 src/main.S, llmtests.S, faulttest.S, llmjob.S   self-tests and test modes
```

## Components and documents

| Component | Document |
|---|---|
| Boot, MMU, caches, exception vectors, SMP | [docs/architecture.md](docs/architecture.md) |
| Ternary and quantised kernels, math library | [docs/architecture.md](docs/architecture.md) |
| Engine and KV cache | [docs/architecture.md](docs/architecture.md), [docs/model-notes.md](docs/model-notes.md) |
| Tokenizer | [docs/architecture.md](docs/architecture.md), [docs/model-notes.md](docs/model-notes.md) section 8 |
| Model file format v2 | [docs/model-format.md](docs/model-format.md) |
| Prompt loop, sampling and commands | [docs/commands.md](docs/commands.md) |
| Memory budgets and kernel size | [docs/size-report.md](docs/size-report.md) |
| Tests | [docs/testing-notes.md](docs/testing-notes.md) |
| Hardware bring-up and findings | [docs/hardware-bringup.md](docs/hardware-bringup.md) |
| Stress test, thermal and stability research (2026-11-29) | [docs/hardware-bringup.md](docs/hardware-bringup.md) section "Stress test and stability" |
| USB CDC-ACM console (micro-USB port, `/usb`, `-DUSB_OFF`; unverified on hardware) | [docs/usb-gadget-findings.md](docs/usb-gadget-findings.md), [docs/hardware-bringup.md](docs/hardware-bringup.md) section "USB console", `src/usbdesc.S`, `src/usbcdc.S`, `src/usbtests.S` |
| Measured results | [docs/results.md](docs/results.md) |
| QEMU and GDB | [docs/debugging.md](docs/debugging.md) |

## Key design points

- **Models.** One engine reads every dimension from the model file. Supported: bitnet_b1_58-large,
  TriLM 560M and 830M (continuation), Falcon-E-1B-Instruct (instruct, INT4 embedding and head).
- **Four cores.** Each matrix-vector product is split by fixed row ranges, so results are bit-identical
  to the single-core build (`-DSINGLE_CORE`). If cores 1-3 do not start, core 0 runs all shares.
- **int8 KV cache.** One scale per token and KV head. Host perplexity on wikitext-2: 13.1670 against
  13.1715 for fp32.
- **Hardening.** W^X (WXN set), unmapped null page and stack guard pages, and a fault report instead of
  a silent hang.
- **Model delivery.** Default: a separate file loaded by the firmware (`initramfs model.bin
  0x00800000`). Alternative: `-DMODEL_LINKED` embeds it through `.incbin`.
- **Host tools.** llama.cpp and bitnet.cpp are used on the Mac only, for conversion and reference
  output. They never run on the Pi.

## Build and test (Mac)

```
brew install qemu llvm lld
make                 # build/kernel8.img (38,548 bytes)
make test            # 478 PASS lines + SELFTEST PASS
make test-faults     # 11 PASS: forbidden accesses must fault, gpu_mem matches RAM_END
make test-model      # 51 PASS: model file validation
make test-llm        # 70 PASS in about 5 s: engine, tokenizer, prompt loop on tiny models
make test-llm-real   # slow tier: the real packed models (minutes)
make test-sboot      # serial boot stub under QEMU (seconds)
make test-usb        # USB console descriptors, register table, mutants (QEMU has no DWC2 device mode)
```

## Related work and credits

- [PiTorch](https://masonjwang.com/projects/pitorch): LLM inference and training on a cluster of bare-metal
  Pi Zeros (C, with the VideoCore GPU). It showed that the firmware can load the model with `initramfs`.
- [llm.asm](https://github.com/alesha-pro/llm.asm): Qwen3-0.6B in pure x86-64 assembly, including a
  bare-metal variant. Design reference only; no code is shared.
- [BitNet b1.58](https://arxiv.org/abs/2402.17764) (Microsoft) and its open reproductions,
  [TriLM / Spectra](https://huggingface.co/SpectraSuite), and [Falcon-Edge](https://huggingface.co/tiiuae)
  (TII) for the ternary models. Weights are not in this repository.
