# A ternary LLM on a bare-metal Raspberry Pi Zero 2 W

A language model running on a $15 Raspberry Pi Zero 2 W with **no operating system**: no Linux, no C,
no libc, no libm. The kernel is about 37 KB of hand-written AArch64 assembly. It boots straight from the
SD card, sets up the MMU and all four Cortex-A53 cores, loads a ternary (1.58-bit) model file that the
firmware placed in RAM, and runs a prompt loop over the serial port.

```
ctx=0/2048
> What is the capital of France?
The capital of France is Paris.
ctx=24/2048
> And of Italy?
The capital of Italy is Rome.
ctx=46/2048
```
*(Falcon-E-1B-Instruct, under QEMU `raspi3b`. See [Status](#status): nothing has run on the real board yet.)*

## Why
- **Ternary models make it possible.** In a ternary model ("BitNet b1.58") every weight is -1, 0 or +1,
  so a 0.7B-parameter model packs into about 170 MB at 2 bits per weight, and the big matrix products
  need no multiplications: the kernels add or subtract activations according to the weight's sign.
- **512 MB is the whole machine.** The Zero 2 W has 512 MB shared with the GPU. Without an operating
  system the model, its KV cache and the code get 496 MB, and every byte of that budget is accounted for.
- **Bare metal shows where the time and memory go.** Every instruction that runs is ours: boot,
  page tables, cache setup, multi-core dispatch, the float math library, tokenizer and sampler.

## What it does today
- **Four models run through one generic engine**, which reads every dimension from the model file:

  | Model | Kind | Packed file | Greedy match vs. fp32 reference (QEMU) |
  |---|---|---|---|
  | [bitnet_b1_58-large](https://huggingface.co/1bitLLM/bitnet_b1_58-large) (0.7B) | continuation | 221 MB | 6/6 |
  | [TriLM 560M](https://huggingface.co/SpectraSuite/TriLM_560M_Unpacked) | continuation | 242 MB | 5/6 |
  | [TriLM 830M](https://huggingface.co/SpectraSuite/TriLM_830M_Unpacked) | continuation | 328 MB | 5/6 |
  | [Falcon-E-1B-Instruct](https://huggingface.co/tiiuae/Falcon-E-1B-Instruct) | instruct (chat) | 475 MB | 3/6, misses are near ties |

  A *continuation* model continues text ("The capital of Italy is" gives " Rome."). It does not follow
  instructions; it suits prompts built by a program. The *instruct* model answers questions and keeps a
  multi-turn conversation.
- **Prompt loop** on the serial console with `/help`, `/clear`, `/context`, `/system`, `/time`, `/temp`, `/topk`, `/seed`, `/bench` and `/reboot [N]`. Greedy by default; `/temp 0.8` turns on top-k sampling (k 40, `/topk N`), `/seed N` makes a reply repeatable.
  Continuation models get a repetition penalty and stop after one sentence. The instruct model gets its
  chat template and a system prompt, and stops at its end-of-turn token.
- **All four cores** split every matrix-vector product by fixed row ranges, so results are bit-identical to
  the single-core build. If the other cores do not start, the kernel says so and continues on core 0.
- **int8 KV cache.** Measured on the host: no measurable perplexity cost against fp32 (13.1670 vs 13.1715
  on wikitext-2). The cache for a 2048-token context fits next to every model above.
- **Hardening:** W^X page permissions, unmapped null page and stack guard pages, full fault reports
  (`EXCEPTION esr= far= elr=`) instead of silent hangs.

## How it works
```
 SD card (FAT):  bootcode.bin start*.elf fixup*.dat  config.txt  kernel8.img (37 KB)  model.bin (221-475 MB)
                       GPU firmware loads kernel8.img at 0x80000 and model.bin at 0x00800000
 kernel8.img:    boot.S    EL2 -> EL1, NEON, wake cores 1-3, stacks
                 mmu.S     identity map, caches, W^X, guard pages, model mapped read-only
                 model.S   validate the model header and tensor table (format v2)
                 engine.S  generic transformer forward pass, int8 KV cache, RoPE, attention, SwiGLU
                 matvec.S / ternary.S   ternary and int8/int4 matrix-vector kernels (NEON)
                 fmath.S   expf, softmax, SiLU, RMSNorm (no libm)
                 smp.S     four-core dispatch with mailbox wake-ups
                 tokenizer.S  SentencePiece, byte-level BPE, Falcon pre-tokenizer
                 chat.S / helper.S   prompt loop and console commands over the PL011 UART
```
The model file is built on a Mac from the original Hugging Face checkpoints by `tools/pack_model.py`:
ternary weights at 2 bits, int8 or int4 embedding and head, norms, a precomputed RoPE table, the
tokenizer and, for instruct models, the chat template and a default system prompt. Swapping models means
replacing `model.bin` on the card. Details: [docs/architecture.md](docs/architecture.md),
[docs/model-format.md](docs/model-format.md).

## Status
- **Everything above is verified under QEMU `raspi3b` only.** Real-hardware bring-up is the next step:
  [docs/hardware-bringup.md](docs/hardware-bringup.md).
- **Unverified on hardware:** the boot path, the secondary-core start-up, `gpu_mem=16`, whether the
  firmware loads a 221-475 MB `initramfs` file (fallback: split files, or a linked model), and every
  speed figure. QEMU speeds (BitNet 5.1 tok/s, Falcon about 2 tok/s on 4 cores) are emulation speed
  on a Mac and say nothing about the Pi.
- **Model quality is that of 0.7B-1B models.** Falcon answers simple questions (and wrote a correct prime
  generator when asked), but it will not recall a personal fact from an earlier turn
  ([docs/model-notes.md](docs/model-notes.md) has the tests).

## Quick start (Mac)
```
brew install qemu llvm lld
make                      # build/kernel8.img
make test                 # boot + self-test under QEMU (SELFTEST PASS, SMP cores=4)
make test-faults          # negative tests: every forbidden access must fault
make test-model           # model file validation
make test-llm             # engine, tokenizer and prompt loop on tiny models (seconds)
make test-llm-real        # slow tier: the real packed models (minutes)
scripts/run-chat.sh MODEL.bin    # talk to a model under QEMU (quit: Ctrl-A then X)
```
Building the model files needs the Python tools in `tools/` (numpy, torch, transformers, safetensors) and
the Hugging Face checkpoints; see [docs/model-notes.md](docs/model-notes.md).

### On the real board
```
scripts/prep-sd.sh /Volumes/BOOT --no-model     # stage 1: banner and self-test only
scripts/prep-sd.sh /Volumes/BOOT                # Falcon-E-1B-Instruct (default model)
```
Serial console: a 3.3 V USB-to-UART bridge on header pins 6 (GND), 8 (GPIO14, Pi TX) and 10 (GPIO15,
Pi RX) at 115200 8N1. An ESP32-C6 sketch for this is in `hardware/esp32c6-uart-bridge/`. Full steps,
expected output and fallbacks: [docs/hardware-bringup.md](docs/hardware-bringup.md).

## Documentation
| File | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | kernels, memory map, MMU, model file, engine, tokenizer, prompt loop |
| [docs/hardware-bringup.md](docs/hardware-bringup.md) | SD card, serial wiring, staged first boots, timing table |
| [docs/model-format.md](docs/model-format.md) | model file format v2 |
| [docs/model-notes.md](docs/model-notes.md) | how each model was built and verified, results, experiments |
| [docs/size-report.md](docs/size-report.md) | kernel size, memory budgets per model |
| [docs/testing-notes.md](docs/testing-notes.md) | test tiers, which check to use when, timings |
| [docs/debugging.md](docs/debugging.md) | QEMU and GDB |

## Numbers
- Kernel: 38,164 bytes (`build/kernel8.img`, includes the 211-case self-test), about 8,000 lines of assembly.
- Tests: `make test` 211 PASS lines, `make test-faults` 11, `make test-model` 51, `make test-llm` 53 checks
  in about 5 s, `make test-llm-real` all four real models in about 6 minutes.

## Related work and credits
- [PiTorch](https://masonjwang.com/projects/pitorch): LLM inference and training on a cluster of bare-metal
  Pi Zeros (C, with the VideoCore GPU). It showed that the firmware can load the model with `initramfs`.
- [llm.asm](https://github.com/alesha-pro/llm.asm): Qwen3-0.6B in pure x86-64 assembly, including a
  bare-metal variant. Design reference only; no code is shared.
- [BitNet b1.58](https://arxiv.org/abs/2402.17764) (Microsoft) and its open reproductions,
  [TriLM / Spectra](https://huggingface.co/SpectraSuite), and [Falcon-Edge](https://huggingface.co/tiiuae)
  (TII) for the ternary models. The model weights are not in this repository; each model's own license
  applies (Falcon-E: TII Falcon LLM license).
