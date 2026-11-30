# Bare-metal LLMs on a Raspberry Pi 5

The Raspberry Pi 5 version of the project: a kernel in AArch64 assembly, with no operating system and
no C, that boots the Pi 5 from the SD card and runs a language model on the serial console. It runs
ternary (1.58-bit) models, conventional int8 models and 4-bit Qwen models (a code-completion model
and an instruct model on one card).

**Status: closed (2026-11-30).** The bare-metal kernel runs on a real Pi 5 (self-test, header UART,
SD model loader; bitnet 27.3 tok/s, Qwen2.5-Coder-1.5B 6.1 tok/s, 7B 1.3 tok/s). Stock llama.cpp on
Linux runs the same 1.5B at 12.9 tok/s, so the usable result is a **Linux code-completion appliance**:
**[linux/README.md](linux/README.md) explains how to use it, switch models and rebuild the card.**
The kernel below is kept as it is and is no longer developed. The Zero 2 W version is in
[`../zero2w`](../zero2w/README.md). The two directories share no files.

This README has two parts. **Part 1** is for anyone who wants to know what it is and try it. **Part 2**
is for engineers.

---

# Part 1: Overview

## What this is

A Raspberry Pi 5 has four Cortex-A76 cores and, on the board this targets, 8 GB of RAM. When power
comes on, the Pi's firmware (in its EEPROM) loads our kernel and a model file from the SD card. The
kernel sets up the processor, runs a self-test and starts a prompt on the serial console. You type a
line, the model answers. Every instruction that runs is in this directory.

## Why a second board

The Zero 2 W holds at most a 464 MiB model and is limited by how fast its cores can run the ternary
kernel. The Pi 5 has 16 times the RAM and much faster cores, so it can hold larger models and
conventional (non-ternary) ones. The default build maps 8128 MB of RAM and allows model files up to
7104 MiB (RAM minus 1 GiB), leaving 1 GiB for the attention caches, scratch and tokenizer work areas of all loaded models. Several model files can sit on one card (chat and coder, up to 8): the kernel finds them back to back and `/model` switches between them, each keeping its own context.

## What it runs (under the emulator)

| Model | Type | Weights | File size |
|---|---|---|---|
| bitnet_b1_58-large (0.7B) | ternary, continuation | 1.58-bit | 221 MB |
| TriLM 560M / 830M | ternary, continuation | 1.58-bit | 242 / 328 MB |
| Falcon-E-1B-Instruct | ternary, instruct | 1.58-bit, INT4 head | 475 MB |
| Falcon-E-3B-Instruct | ternary, instruct | 1.58-bit | 808 MB |
| TinyLlama-1.1B-Chat | conventional, instruct | int8 | 1.10 GB |
| Qwen2.5-Coder-7B (base, FIM) | conventional, code completion | 4-bit (group 64) | 4.29 GB |
| Qwen3-4B-Instruct-2507 | conventional, instruct | 4-bit (group 64) | 2.27 GB |
| Qwen2.5-Coder-1.5B / 0.5B (base, FIM) | conventional, code completion | 4-bit | 879 / 287 MB |
| Qwen3-1.7B | conventional, instruct | 4-bit | 979 MB |
| Falcon-Coder-3B (community fine-tune) | ternary, instruct (code) | 1.58-bit, INT4 head | 810 MB |

The first six match a host reference under QEMU (greedy tokens, tokenizer, two-turn chat; misses are near
ties). The Qwen files match `tools/ref_engine.py` on the same packed 4-bit weights, and their tokenizer
matches the Hugging Face ids. Speeds under the emulator say nothing about the real board.

4-bit weights cost a little accuracy, not context length: the attention cache is int8 either way. On 20
code prompts the 7B coder's packed weights pick the same next token as the bf16 checkpoint at 90% of
positions, and the bf16 choice is in the packed top 5 at 99.8% (`tools/qwen_probe.py`, docs/model-notes.md section 16).

### Card layouts

Several files share one card and `/model` switches between them (they must fit together in 7104 MiB):

| Layout | Files | Total |
|---|---|---|
| Large pair | `coder` Qwen2.5-Coder-7B + `chat` Qwen3-4B-Instruct-2507 | 6264 MiB |
| Ternary coder | `coder` Falcon-Coder-3B + `chat` Qwen3-4B-Instruct-2507 (or Falcon-E-3B-Instruct) | 2940 MiB |
| Small pair | `coder` Qwen2.5-Coder-1.5B + `chat` Qwen3-1.7B | 1772 MiB |

```
scripts/prep-sd-pi5.sh /Volumes/BOOT --model Qwen2.5-Coder-7B.bin --model Qwen3-4B-Instruct-2507.bin
```

### Card models (SD loader)
The firmware loads only the kernel and one small model (`initramfs`, bitnet 221 MB). The kernel has its own SD driver and FAT32 reader and loads the other models from `/MODELS` when `/model NAME` asks (4 GiB models in 1 GiB pieces, least-recently-used eviction, `/mem` shows the map). `scripts/prep-sd-pi5-card.sh /dev/diskN --dry-run` prints the plan and the card tree. QEMU only, nothing verified on a Pi 5: docs/hardware-bringup-pi5.md, section "SD model loader".
## How to try it

You need a Pi 5 (8 GB; on a 4 GB board use `--ram-mb 3072`), a micro SD card, the 27 W USB-C supply,
and a 3.3 V serial adapter on the 3-pin debug header (the Raspberry Pi Debug Probe, or the ESP32 bridge
in `tools/esp32s3-bridge` with a JST-SH cable). 115200 8N1.

**Without a Pi**, on a Mac:

```
brew install qemu llvm lld
make test                                    # the Pi 5 code on QEMU virt: SELFTEST PASS
scripts/run-qemu-pi5.sh MODEL.bin            # talk to a packed model in the emulator
```

**On the board:**

```
scripts/prep-sd-pi5.sh /Volumes/BOOT --no-model    # first: banner and self-test only
scripts/prep-sd-pi5.sh /Volumes/BOOT --model FILE  # with a model
```

Then follow [docs/hardware-bringup-pi5.md](docs/hardware-bringup-pi5.md): wiring, expected output and
the list of assumptions that only the real board can confirm.

**Console commands** (`/help` lists them): `/help`, `/context`, `/clear`, `/time`, `/system`, `/temp`,
`/topk`, `/seed`, `/bench`, `/reboot`, `/model`, `/fim` ... `/end`, `/fimmax`. `tools/pi5_client.py` sends a
file and cursor position from the Mac and prints the completion. Any other line goes to the model.

---

# Part 2: Technical components

## Targets

`make` builds `build-pi5/kernel8.img` for the real board (`PLATFORM=pi5`). The tests build the same
code as `PLATFORM=virt` for QEMU's generic `virt` machine with a Cortex-A76, because QEMU has no Pi 5
machine. The two differ only in constants in `src/platform.inc`: RAM base (0 on the Pi 5, 0x40000000 on
virt), UART base (the Pi 5 debug PL011 at 0x107d001000, unverified; 0x09000000 on virt) and the MPIDR
field that holds the core number.

## Source layout

```
 src/platform.inc  board constants: RAM, UART, model window (8128 MB, 7104 MiB by default)
 src/boot.S        EL2 -> EL1, NEON, PSCI CPU_ON for cores 1-3, stacks, PL011 UART (polled)
 src/mmu.S         identity map over up to 8 GB (one L2 table per GB), caches, W^X, guard pages
 src/vectors.S     exception vectors with ESR, FAR, ELR reports
 src/smp.S         four-core dispatch (ldaxr + wfe/sev)
 src/ternary.S     ternary dot-product kernels (tbl + sdot, Cortex-A76 dot product)
 src/dotprod.S     4-bit layers: group-64 activation quantiser, INT4 x int8 sdot kernels, batched jobs
 src/matvec.S      ternary, int8 and int4 matrix-vector kernels, int8 x float matvec
 src/fmath.S       expf, softmax, SiLU, RMSNorm (no libm)
 src/model.S       model header and tensor table validation (format v2)
 src/engine.S      transformer forward pass, batched prefill, int8 KV cache, RoPE, attention
 src/tokenizer.S   SentencePiece, byte-level BPE, Falcon and Qwen pre-tokenizers
 src/chat.S        prompt loop, sampling, /model slots, /fim
 src/helper.S      console commands (/help, /bench, /reboot = PSCI SYSTEM_RESET)
 src/bench.S       /bench
 src/main.S, llmtests.S, faulttest.S, llmjob.S   self-tests and test modes
```

## Documents

| Component | Document |
|---|---|
| Pi 5 bring-up and unverified assumptions | [docs/hardware-bringup-pi5.md](docs/hardware-bringup-pi5.md) |
| Boot, MMU, SMP, kernels, engine, tokenizer | [docs/architecture.md](docs/architecture.md) |
| Model file format v2 | [docs/model-format.md](docs/model-format.md) |
| Models and how they were packed | [docs/model-notes.md](docs/model-notes.md) |
| Prompt loop, sampling and commands | [docs/commands.md](docs/commands.md) |
| Tests | [docs/testing-notes.md](docs/testing-notes.md) |
| QEMU and GDB | [docs/debugging.md](docs/debugging.md) |

These documents came over from the shared tree. Where they describe Zero 2 W details (spin table,
mailboxes, `gpu_mem`, `/model` partitions, Zero measurements), those parts are history; the Zero 2 W
is documented in `../zero2w`.

## Build and test (Mac)

```
brew install qemu llvm lld
make                 # build-pi5/kernel8.img (48,316 bytes), the SD-card kernel
make test            # QEMU virt self-test: 248 PASS lines + SELFTEST PASS
make test-faults     # 11 PASS: forbidden accesses must fault (incl. one with the header-UART stubs)
make test-hdr        # 16 PASS: header UART console (second PL011 as test double), RP1-absent paths, mutations
make test-model      # 66 PASS: model file validation
make test-llm        # 111 PASS: engine, tokenizer, prompt loop on tiny models
make test-llm-real   # slow tier: the real packed models that are present (hours with the Qwen files)
tests/run-llmtests.sh --multi-real   # 7B coder + 4B chat resident together, greedy vs ref_engine, /model
tests/run-llmtests.sh --fim-real     # one FIM completion through tools/pi5_client.py on the 7B coder
make test-virt       # all six suites (adds make test-sd: SD driver, FAT32, loader, memory map)
```

## Credits

[BitNet b1.58](https://arxiv.org/abs/2402.17764) (Microsoft), [TriLM / Spectra](https://huggingface.co/SpectraSuite),
[Falcon-Edge](https://huggingface.co/tiiuae) (TII), [TinyLlama](https://huggingface.co/TinyLlama),
[Qwen](https://huggingface.co/Qwen) (Alibaba Cloud) and Falcon-Coder-3B (anthonylee991) for the models. Weights are not in this repository; each keeps its own license.
