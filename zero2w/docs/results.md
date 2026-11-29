# Measured results
All figures are from this repository's runs. QEMU figures are emulation speed on a Mac and say nothing
about the Pi. Commands to reproduce: [testing-notes.md](testing-notes.md). Hardware method:
[hardware-bringup.md](hardware-bringup.md).

## Real hardware: Pi Zero 2 W, 2026-11-28
Four cores, `gpu_mem=16`, serial console at 115200.
| Model | File | Boot to prompt | Reply speed | Example |
|---|---|---|---|---|
| bitnet_b1_58-large | 221 MB | 14 s | 2.4 tok/s | `prompt 5 tok 2007 ms, reply 2 tok 805 ms` |
| Falcon-E-1B-Instruct | 453 MiB (474,718,784 bytes) | 27 s | 1.1 tok/s (1.3 on USB power) | `prompt 53 tok 45135 ms, reply 8 tok 6852 ms` |
- Stage 1: banner, `NEON OK`, `SMP cores=4`, 210 PASS and `SELFTEST PASS` (QEMU prints 211 PASS; the one-line
  difference on hardware was not investigated).
- Prompt tokens cost about as much as reply tokens (fed one at a time).
- Draw: about 0.5 A while the prompt is fed, 0.3 A while generating, 0.1 A idle. A low LiPo battery
  caused resets during long replies; a 5 V USB supply did not.
- Falcon reads 474.7 MB per token at 1.1 tok/s, about 520 MB/s. `/bench` on the board (2026-11-28):

| Measurement (`/bench`, Falcon loaded, 4 cores build) | 1 core | 4 cores |
|---|---|---|
| plain NEON reads of the model file | 2274 MB/s | 2141 MB/s |
| `ternary_dot_packed2`, weights in L1 | 239 MB/s | 956 MB/s |
| `ternary_dot_packed2`, streaming the model | 236 MB/s | 947 MB/s |

  The kernel is the limit, not memory: it runs at the same speed from L1 and from DRAM, and one
  core already saturates the memory bus at about 2.2 GB/s. The engine reaches about 55% of the
  kernel's 4-core rate (the rest is attention, the INT4 head, activation quantisation and core
  sync). A faster ternary kernel would help every model; the memory ceiling (2.1 GB/s / model
  size) is about 4.5 tok/s for Falcon and 9.7 tok/s for bitnet before other work is counted.
- Ternary kernel v2 (2026-11-29, `src/ternary.S`): masks with `cmtst` straight from the packed byte
  and 16-bit `sadalp` sums widened every 16 groups, about 26 NEON operations per 64 weights instead
  of about 40. Bit-identical results (self-test 211/211, four real models unchanged in the slow
  tier). Expected about 1.4x on the kernel line of `/bench` if the kernel stays compute-bound;
  **not yet measured on the board**. `/bench` now prints the old kernel (`ternary v1 L1`) next to
  the new one, and `/time` adds a profile line (`prof: forward F ms = ternary A + attention B +
  head C + rest D, outside forward E ms`) to show where the rest of the token time goes.
- Hardware fixes found: `uart_getc` needs RTIM as well as RXIM; trailing spaces are stripped.

## Test suites (Mac, QEMU raspi3b)
| Suite | Result |
|---|---|
| `make test` | 211 PASS, `SELFTEST PASS` |
| `make test-faults` | 11 PASS (10 forbidden accesses plus the `gpu_mem` check) |
| `make test-model` | 51 PASS |
| `make test-llm` | 53 PASS in about 5 s |
| `make test-llm-real` | four real models, about 6 minutes |

## Model quality against the fp32 reference (QEMU, 6 greedy prompts)
| Model | Match | QEMU speed |
|---|---|---|
| bitnet_b1_58-large | 6/6 | 1.73 tok/s |
| TriLM 560M | 5/6 (near tie from int8 embedding and head) | 0.29 tok/s |
| TriLM 830M | 5/6 | 0.19 tok/s |
| Falcon-E-1B-Instruct | 3/6 (near ties) | 0.94 tok/s |
Tokenizer: equal to the Hugging Face ids on every prompt (39/39 for the first two models, Falcon 74/74).

## Size
- `build/kernel8.img` 38,548 bytes (text 38,424), about 8,400 lines of assembly. The default build has no
  model inside.
- Packed models: bitnet 221,424,960 bytes, TriLM 560M 242,288,832, TriLM 830M 327,863,488, Falcon
  474,718,592. Budgets: [size-report.md](size-report.md).
- int8 KV cache: wikitext-2 perplexity 13.1670 against 13.1715 for fp32.
