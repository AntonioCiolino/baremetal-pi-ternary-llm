# A ternary LLM in assembly on a Raspberry Pi Zero 2 W, and what comes next

I wrote a small kernel in AArch64 assembly that runs a language model on a Raspberry Pi Zero 2 W. There is no operating system, no C, no libc and no libm. The kernel is about 38 KB. The Pi's firmware loads it from the SD card together with a model file, the kernel runs a self-test, and then it offers a prompt on the serial port. You type a line and the model answers.

## How it works

The Zero 2 W has four Cortex-A53 cores and 512 MB of RAM. The model, its attention cache and the code all share about 496 MB, because 16 MB goes to the GPU.

The models are ternary, also called 1.58-bit: every weight is -1, 0 or +1. A 0.7 billion parameter model packs into about 220 MB. The large matrix products need no multiplications. The code adds or subtracts depending on the weight. The kernels use plain NEON.

Everything else is also assembly: boot, page tables, the four cores, the math routines, the tokenizer, the sampler and the prompt loop. The model is a separate file on the SD card, which the firmware places in RAM through an `initramfs` line in `config.txt`.

## What I measured on real hardware

These runs are from 2026-11-28, on four cores, over a serial bridge.

| Model | File | Boot to prompt | Reply speed |
|---|---|---|---|
| bitnet_b1_58-large (0.7B, continuation) | 221 MB | 14 s | 2.4 tokens/s |
| Falcon-E-1B-Instruct (instruct) | 453 MiB | 27 s | 1.1 tokens/s |

Falcon was loaded from a single 453 MiB `initramfs` file, with no splitting. It answers "What is the capital of France?" with "The capital of France is Paris." The self-test printed 210 PASS and `SELFTEST PASS` on the board. Under QEMU it prints 211 PASS. I did not investigate the one-line difference.

Prompt tokens cost about as much as reply tokens, because they are fed one at a time. A 53-token prompt took about 45 seconds.

## What real hardware found that QEMU did not

**The UART receive bug.** Keystrokes arrived tens of seconds late. The prompt waits for input with `wfi` and a UART interrupt. I had enabled only the receive interrupt, and the real PL011 raises it only when its FIFO is half full. A slow typist never fills it. QEMU raises it on every byte, so the emulator hid the problem. The fix was to enable the receive-timeout interrupt as well. A self-test now checks that register value, and a deliberately broken build makes the check fail.

**Brownout.** On a low LiPo battery the board reset during long replies. There was no exception message, so it looked like a power drop rather than a crash. On a 5 V USB supply it did not happen. The boot log now prints the raw reset-status register so the two cases can be told apart.

## Limits

- The models are small and slow. A 1B model at about one token per second is a demonstration, not a tool.
- The board's compute is the bottleneck, not its memory. A `/bench` command measured it: plain reads reach about 2.2 GB/s, but the ternary kernel processes 947 MB/s of packed weights on four cores, the same from cache as from RAM. A faster kernel is the next lever on this board.
- Agreement with the fp32 reference is imperfect. On six greedy prompts, bitnet matches 6 of 6 and Falcon matches 3 of 6. The misses I checked are near ties in the logits.
- Falcon does not reliably recall a personal fact from an earlier turn.

## Direction: Raspberry Pi 5

The same kernel now has a second target, the Raspberry Pi 5 (four Cortex-A76 cores, 3 GB of RAM used by default in the build). The goal is the same: put in the card, boot to a serial prompt on a larger model. It also adds support for a conventional model next to the ternary ones. The first is TinyLlama-1.1B-Chat with int8 weights and float activations. A ternary Falcon-E-3B-Instruct of 771 MiB also fits, which the Zero 2 W cannot hold.

QEMU has no Raspberry Pi 5 machine. I ran the Pi 5 code on QEMU's generic `virt` machine with a Cortex-A76 instead. There, the self-test and fault tests pass, and the six real models pass their tokenizer, greedy-output and two-turn conversation checks. Greedy agreement with the reference is 3 of 6 for TinyLlama and 4 of 6 for Falcon-E-3B. The misses I examined are near ties, partly from int8 rounding. The UART address and core wake-up method come from the Pi 5 device tree, not from a board.

**The Pi 5 part is untested on hardware.** I still have to run it on a real Pi 5. The bring-up document lists ten assumptions I have not verified, such as the console UART and how the firmware places the model. QEMU speeds say nothing about the board, so I report no Pi 5 speed.

## Code

Source, documentation and the test suites are on GitHub: github.com/AntonioCiolino/baremetal-pi-ternary-llm. The Pi 5 work is on the `raspi5` branch. The model weights are not in the repository, and Falcon's weights are under the TII Falcon LLM License.
