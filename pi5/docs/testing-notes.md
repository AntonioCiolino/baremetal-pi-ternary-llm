# Testing
Which check to run for which change, then why the QEMU tests were slow and what was done about it.

Status: stage A done (test speed, task test-speed-4core FEAT-001); items 1 to 4 below are implemented, item 5
(four cores) is stage B. Nothing here changes what is tested; it removes repeated work.

## How to test a change (rules, read before running anything)
The user has asked twice not to wait on slow tests. Pick the fastest check that answers the
question, and never boot QEMU with a real model to answer a question QEMU is not needed for.

| Question | Use | Time |
|---|---|---|
| Does the kernel code (prompt loop, commands, template, engine) do what the simulation says? | `make test-llm` (tiny models, QEMU, all groups in parallel); add a tiny-model case to `tests/run-llmtests.sh` for new behaviour | seconds |
| What does the model answer, refuse or remember? (model behaviour, prompts, system prompts) | the host, not QEMU: the bf16 HF checkpoint with transformers, or `llama-completion` in the local BitNet build | seconds |
| Does a real packed file still load and match? | `make test-llm-real` (slow tier), once, at the end of a change | minutes |
| Does it feel right interactively? | the user runs `scripts/run-chat.sh MODEL.bin` themselves | user's call |

Rules:
- Do not drive `scripts/run-chat.sh`, `tools/chat_drive.py` or `--chat` on a real model to try
  prompts. A real model under QEMU runs at about 2 tok/s plus a 453 MB load per boot, so every
  trial costs a minute or more. The engine already matches the host reference, so model behaviour
  is the same on the host, where a trial takes seconds.
- For a kernel feature, test with tiny models (`tools/gen_tiny_model.py` variants, e.g.
  `tiny-instruct`) and a mutation kernel that must fail. Real models only in the slow tier.
- Repacking a model on the host (tools/pack_model.py) takes about 25 s; verify the packed file on
  the host (tools/modelfile.py read_model: tensors, tokenizer, template), not by booting it.
- Output must stream: run Python with `-u` and write to a log file (`nohup ... > log &`, then read
  the log), or use `grep --line-buffered`. A pipe into `grep`/`tail` holds the output until the
  process exits, so a running job looks hung. Use the Mac GPU (`mps`, fp16) for HF model probes.
- Never wait with long fixed sleeps; poll the process. Stop and report instead of retrying a slow
  run.
- Interactive checks on real models are the user's sign-off; give them the command.

## Why the tests are slow (observed during the Falcon run)
Every test case boots a fresh `qemu-system-aarch64 -M raspi3b`. Each boot:
1. copies the whole model file into emulated RAM with QEMU's loader device (Falcon-E-1B-Instruct is
   453 MB, read from FastDisk on every boot);
2. runs the full kernel self-test (175+ checks) before reaching the model;
3. runs `engine_init` and then inference at emulation speed (Falcon about 0.94 tok/s, TriLM 830M about
   0.19 tok/s under QEMU TCG on the M2 Pro). A chat turn is about 20 prompt tokens plus up to 48 reply
   tokens, so a minute or more per turn. This is the main cost.

That is multiplied by:
- one boot per kernel variant (normal, `-DCHAT_NOSTOP`, `-DCHAT_NOPEN`, no-template, mutation builds);
- the default `make test-llm` also running tokenizer checks on every real model, which loads each large
  file (221 to 453 MB) even though no inference is done.

The prompt loop also polls the UART in a busy loop, so an idle QEMU uses a full host core (seen: a
`run-chat.sh` QEMU at 94% CPU while possibly waiting for input). On the real Pi that is wasted power and
heat.

## Plan (user decision)
1. Tiers. Default `make test-llm` uses tiny models only (seconds). Real-model tokenizer, greedy and chat
   checks move to an explicit slow tier (for example `make test-llm-real`). Mutation checks run on tiny
   models only, where they detect the same faults.
2. A build flag that skips the self-test in LLM and chat test kernels. `make test` still runs the full
   self-test.
3. More work per boot: one boot per model that runs all tokenizer prompts and all chat turns, instead of
   one boot per check or per kernel variant where a runtime switch can replace a build variant.
4. Idle properly: wait for UART input with `wfe`/interrupts instead of a busy poll.
5. Four cores (the same run): QEMU can run emulated cores on separate host threads (MTTCG), so the
   4-core engine should also speed up emulation. Unmeasured; record the measured speedup.
6. Keep comparing against `tools/ref_engine.py` on the host for most checks (it reproduces the engine to
   about 6e-6 on early layers); QEMU confirms a few cases on each real model.

Measure before and after: wall time of `make test-llm` and of the slow tier, per suite.

## Stage A results (QEMU only, M2 Mac, measured with nothing else running)
What changed:
- `-DNO_SELFTEST` (src/main.S): test kernels print `SELFTEST SKIPPED` and enter the prompt loop. `make test` and the default kernel are unchanged (209 PASS + SELFTEST PASS).
- Idle UART wait (src/boot.S `uart_getc`): `uart_init` unmasks UART RXIM and `ENABLE_IRQS_2` bit 25, PSTATE.I stays masked, and `uart_getc` sleeps in `wfi`. QEMU raspi3b wakes on the pending masked IRQ, so the timer fallback was not needed. Idle QEMU at the prompt: 99.5% host CPU before, 0.0% after (`ps`, 3 samples); a typed turn still gets its reply. Real hardware: unverified (the wake-on-pending-masked-IRQ rule is architectural, the UART/interrupt-controller wiring is as documented for the BCM2835).
- Runtime chat caps: with `-DCHAT_TRACE` the kernel reads `maxgen`/`maxgen_i` from a `CHATCFG1` block at RAM_END-0x10000 (tools/chat_test.py writes it; absent magic = compile-time defaults). One `build/chat-t` kernel replaces chat8, chat16, chat24, chat8-i12 and chat-i24. Mutation kernels stay separate builds (`-DCHAT_NOPEN`, `-DCHAT_NOSTOP`, `-DCHAT_NOTMPL`, `-DTOK_MUTATE`, `-DENGINE_MUTATE=n`).
- `tests/run-llmtests.sh`: kernels build in parallel, independent groups run as background QEMU jobs and print in a fixed order, per-name job files, no-model check polls instead of `sleep 8`. The default tier is tiny models only. `--slow` (`make test-llm-real`, optional model names) runs per real model ONE LLM_JOB boot (tokenizer records plus the 6 greedy sequences, `tools/llm_test.py slow-job`), then the real chat turns; up to 3 models in parallel; SKIP if a file is missing. Greedy has a documented minimum match count per model (bitnet 6/6, TriLM 560M 5/6, TriLM 830M 5/6, Falcon 3/6, the known near ties); fewer fails. `--tok`, `--real`, `--chat` still work.
Before and after (wall time):
| What | Before (40e2e9f) | After |
|---|---|---|
| `make test-llm` default | 32 s (warm file cache; included the 4 real-model tokenizer boots and `sleep 8`) | 4 s with a cold kernel build, 3 s warm |
| `make test` | 2 s | 0 s (cached build) |
| `make test-faults` | 13 s | 4 s |
| `make test-model` | 11 s | 7 s |
| idle QEMU at the prompt | 99.5% CPU | 0.0% |
| `make test-llm-real -- bitnet_b1_58-large` (tokenizer 39/39, greedy 6/6, 3 chat turns + NOSTOP mutation) | n/a (separate `--tok`, `--real`, `--chat` runs) | 200 s |
Stage D: `make test-llm-real` ran all four models on 4 cores in 364 s wall (3 QEMUs at once): bitnet tokenizer 39/39, greedy 6/6, chat PASS incl. sentence-stop mutation; TriLM 560M 39/39, greedy 5/6 (quick brown fox), chat PASS incl. mutation; TriLM 830M 39/39, greedy 5/6 (France), chat PASS (mutation SKIP, rule does not change the reply); Falcon 74/74, greedy 3/6, chat PASS with one NEARTIE margin 0.0426. Logs: `/Volumes/FastDisk/ai/bitnet-baremetal/logs/slow-*.txt`. Every minimum match count held, so none needs revisiting; Falcon stays at 3.
Coverage table (every check at 40e2e9f, tier now):
| Check | Tier |
|---|---|
| tiny engine variants base, gqa, untied, nosubln, odd, oddf, int4, int4odd | default |
| model_switch, ctx_clamp | default |
| tokenizer tiny-base, tiny-nosubln, tiny-falcon and their TOK_MUTATE detections | default |
| engine mutations 1, 2, 3 | default |
| chat tiny-base, tiny-nosubln, tiny-smallctx reset, tiny-odd penalty, NOPEN mutation | default |
| chat tiny-instruct, tiny-instructsmall reset, NOTMPL mutation, no-model skip | default |
| chat cap (tiny-instruct, `--maxgen-i 3`), CAPNOSTOP mutation, tie-margin replay selftest | default |
| tokenizer bitnet_b1_58-large, TriLM_560M, TriLM_830M (39/39), Falcon-E-1B-Instruct (74/74) | slow (`--slow`, also `--tok`) |
| `--real` greedy on each real model | slow (`--slow`, also `--real`) |
| `--chat` real turns, sentence-stop mutation (continuation models) | slow (`--slow`, also `--chat`) |
| tokenizer and greedy on TinyLlama-1.1B-Chat (39/39) and Falcon-E-3B-Instruct (74/74) | slow, `PLATFORM=virt` only |
## SD loader tests (task pi5-sd-loader, QEMU virt + sdhci-pci)
`make test-sd` = `tests/run-sdtests.sh` (all groups, 64 PASS lines, 0 FAIL): `--mem` 19 (DTB memory map, allocator, mmu_set_ro/rw, mutation), `--sd` 7 (SDHCI driver on 256 MiB and 4 GiB pattern images, no card, no controller, mutations), `--fat` 24 (FAT32 reader on tools/mkfat32.py images, mtools cross-check when installed, FAT16 and damaged images, mutation), `--loader` 14 (tools/card_test.py with tiny models: card vs initramfs, split pieces, eviction, DTB reservation, no card, two mutations). `make test-virt` now includes it; the whole suite is a few minutes. `tests/run-sdtests.sh --real` (slow, started by hand, log to /Volumes/FastDisk/ai/bitnet-baremetal/logs): bitnet from the card and Qwen2.5-Coder-7B + Qwen3-4B from an 8 GiB image, equal to their initramfs runs; it took 4439 s under QEMU (emulated PIO, host swapping) and says nothing about the board. `scripts/prep-sd-pi5-card.sh /dev/diskN --dry-run` needs a real SD card to get past the media check (a non-existent disk is refused, nothing written).
## Pi 5 code under QEMU virt (slow tiers)
The Pi 5 code runs under `qemu-system-aarch64 -M virt,virtualization=on -cpu cortex-a76 -smp 4 -m 8G`
(`tests/platform.sh`). Set `PLATFORM=virt` in front of any test script; unset means the Zero 2 W.
- `make test-virt`: self-test, faults, model and tiny-model engine checks on virt. On virt the
  tiny-model groups run at most 4 at a time (`GROUPS_PAR`, 0 = all at once, the Zero 2 W default):
  with every group at once the 4-vCPU QEMUs, whose `wfe` waits spin under TCG, slowed a 5 ms job to
  about 30 s and the 20 s job limit failed; capped, the suite takes about 8 s.
- `PLATFORM=virt tests/run-llmtests.sh --slow [NAMES]`: every real model present on FastDisk, up to
  3 at a time (about 24 minutes for all six on an M2). Model list and documented minimum greedy
  matches: bitnet_b1_58-large 6, TriLM_560M 5, TriLM_830M 5, Falcon-E-1B-Instruct 3,
  TinyLlama-1.1B-Chat 3, Falcon-E-3B-Instruct 4. One name runs one model (TinyLlama alone: 8 minutes).
- `PLATFORM=virt tests/run-llmtests.sh --chat MODEL.bin`: two real turns with the chat template on an
  instruct model.
- `PLATFORM=virt tests/run-llmtests.sh --tok` / `--real MODEL.bin REF.txt`: tokenizer or greedy only.
- SD preparation check (no hardware): `scripts/prep-sd-pi5.sh DIR --no-model` into an empty folder must yield `kernel8.img`, `config.txt` and `bcm2712-rpi-5-b.dtb`; its `initramfs` address must equal `MODEL_BASE` in `make PLATFORM=pi5 print-consts`.
- Files larger than the platform's MODEL_MAX (464 MiB on the Zero 2 W, 7104 MiB on virt/pi5 with the default 8128 MB) print
  SKIP. So TinyLlama-1.1B-Chat and Falcon-E-3B-Instruct only run with `PLATFORM=virt`.
- Qwen files (FEAT-005 of pi5-qwen-coder): `--slow` also runs Qwen2.5-Coder-7B, Qwen3-4B-Instruct-2507, Qwen2.5-Coder-1.5B, Qwen3-1.7B and Qwen2.5-Coder-0.5B when the file and `tests/ref/<model>-greedy.txt` exist (SKIP otherwise): tokenizer vs the HF ids (tests/ref/tokenizer-Qwen2.5-Coder.txt / -Qwen3.txt, 45 prompts) and greedy vs `tools/ref_engine.py` on the packed file (`tools/ref_packed_greedy.py`; documented minimums 7B 5, 4B 5, 1.5B 5, 1.7B 5, 0.5B 3: the integer matmuls are the same, but attention, softmax and norms sum floats in another order, and the misses are near ties of 0.03-0.19 logits, mostly on the whitespace-tail prompts; the 0.5B runs 16 tokens and has the flattest logits); the FIM base models skip the chat turns. `tests/run-llmtests.sh --multi-real` loads the 7B coder and 4B chat as one chain (greedy of both, `/model` session); `--fim-real` runs one completion through `tools/pi5_client.py`.
- Files over 1 GiB go to QEMU in 1 GiB pieces (`tools/qemu_load.py`, cache on FastDisk; macOS `read()` refuses more than 2 GiB at once).
- Memory: `tools/ref_engine.py` caches unpacked INT4 codes at one byte per weight (7.6 GB for the 7B). Run one large reference at a time and not next to an 8 GB QEMU, or the Mac swaps (observed: 28 GB swap, reference at 2% CPU). `REF_I4_NOCACHE=1` unpacks per use instead (little memory, much slower).
- Host references: `tools/ref_hf.py --model HF_DIR [--kind llama] greedy --prompts tools/ref_prompts.txt -n 16`
  (`--kind llama` = plain float Llama, used for TinyLlama) and `tools/ref_tokenizer.py hf tokenizer.json
  tests/ref/tokenizer-prompts.txt OUT`. Falcon-E-3B uses the same tokenizer.json as Falcon-E-1B (same
  md5), so its tokenizer reference is a copy.
## 4 cores (stage B, QEMU only)
Cores 1-3 wake from the spin table (0xe0/0xe8/0xf0, written by core 0 with the MMU off), drop to EL1 like core 0, set SMPEN (CPUECTLR_EL1 bit 6; raspberrypi/tools `armstub8.S` already sets it, boot.S repeats it), get their own 64 KB stack with an unmapped guard page, and turn on the MMU with core 0's tables. `src/smp.S` splits each matvec (`tmv_job`, `tmvf_job`), the INT8/INT4 head (`head_job`) and attention over heads (`attn_job`, one score buffer per core) into four fixed contiguous row ranges (`smp_range`: ceil(n/4), multiple of 16 when n >= 64). `engine_argmax`, norms, RoPE and the KV store stay on core 0. `-DSINGLE_CORE` runs the same four shares one after another on core 0, so results are bit-identical by construction and the tests check it.

Wake mechanism: the waits use `wfi` plus ARM-local mailbox interrupts. PSTATE.I stays masked, so no handler runs. Workers wait on their mailbox 0, and core 0 waits on its mailbox 1, which each worker sets before counting itself done. The first version used `wfe`/`sev`. It hung in roughly 1 of 8 parallel QEMU runs: core 0 stayed in `wfe` with done == 3 in memory. It also kept the host threads busy, and `make test-llm` went from 3 s to 63 s with timeouts. With mailboxes plus `wfi`, `make test-llm` takes 5 s with no failures and no hangs.

Header UART (pi5, task pi5-header-uart): `make test-hdr` (`tests/run-hdrtests.sh`, 16 PASS, about 25 s) builds the kernel with the header console on QEMU virt's second PL011 (`-DHDR_TEST`, two `-serial`) and checks identical output on both (H1), the failure paths (`-DHDR_TEST_BAD` a real translation fault recovered by the vector stub, `-DHDR_TEST_ZERO`, `-DHDR_TEST_DOWN`, no second serial; H2), input from either console with a tiny model (H3, `tools/hdr_test.py`), the unchanged fault report on both consoles (H4, also in `make test-faults`), the `pi5_client.py` chat over the second console (H6), the register table against the documented values (H5, `tests/hdr_regcheck.py` on the pi5 build) and mutations `-DHDR_MUTATE=1..5`. `make test` adds 12 `hdr_baud_*` / `hdr_clk_*` cases. Counts since then: `make test` 248, `make test-faults` 11, `make test-llm` 111 (prep case for `--no-hdr-uart`), `make test-model` 66. Not testable here: RP1 itself (see the bring-up doc).

Tests: `make test` adds `smp_run_add_1000_four_shares` (210 PASS; 211 since `uart_imsc_rxim_rtim`; 222 since the 11 `int8_matvec_f32` cases (221 on `PLATFORM=virt`), the PL011 RXIM|RTIM register check, mutation `-DUART_MUTATE_RTIM`). `make test-faults` adds a core 1 stack overflow and a core 3 null read, and every fault line ends with `core=N` (10 PASS + gpu_mem). `make test-llm` reruns every tiny engine job, the model switch and the ctx clamp on `build/llm-1c` and requires byte-identical UART output apart from `LLM time` (`PASS smp 1c==4c ...`). It also requires four non-zero `LLM smp rows=` counters, and the `-DSMP_MUTATE` kernel must fail both the reference check and the 1c/4c check.

QEMU speed, bitnet_b1_58-large, prompt 'The capital of France is', 16 tokens (21 forwards), M2 Mac, nothing else running, QEMU 11.1.3:
| kernel | QEMU accel | time | tok/s (forwards/s) |
|---|---|---|---|
| `-DSINGLE_CORE` | default | 12,007 ms | 1.75 |
| 4 cores | default | 4,111 ms | 5.11 |
| 4 cores | `-accel tcg,thread=multi` | 4,057 ms | 5.18 |
| 4 cores | `-accel tcg,thread=single` | 16,896 ms | 1.24 |

The default is multi-threaded TCG (one host thread per vCPU), which is where the speedup comes from. With `thread=single` all four vCPUs share one host thread, so 4 cores run slower than 1. All four runs produce the same greedy tokens (matching the fp32 reference, 16/16) and the same logit sum `c7eebcc1`. These are QEMU numbers only. Real Pi Zero 2 W speed, SMPEN and spin-table behaviour are untested on hardware.

## TODO (deferred by user decision, falcon-e-1b-instruct converge pass)
Slow real-model checks were run in stage D (see section above).

## Prompt-loop fixes (stage C)

- Instruct cap: when an instruct reply reaches `CHAT_MAXGEN_I` without a stop, `src/chat.S` (label `75:`) now feeds the stop id (`<|im_end|>`, when the model has one) and lists it in `CHAT gen`, so the context ends as after a natural stop; the next turn's template separator supplies the newline. `-DCHAT_CAPNOSTOP` restores the old behaviour (mutation). Test: tiny-instruct with `--maxgen-i 3` (3 turns, each gen = 3 tokens + stop) plus the mutation kernel, which must disagree. Continuation models are unchanged.
- Near ties on real models: `tools/chat_test.py --tie-margin M` (default 0 = exact, used by every tiny check) replays the kernel's own tokens through `ref_engine`. A kernel token is accepted if it is the reference argmax (after the 1.1 repetition penalty), or if the reference top-2 logit gap is below M and the token is the runner-up; the replay then continues from the kernel's token. Each tolerated divergence prints `NEARTIE turn T step S margin X`. Stop rules (eos, stop id, sentence stop, cap) are re-evaluated on the kernel's tokens; a reply that ends or continues where the rules say otherwise fails unless the same tie rule covers it. `tests/run-llmtests.sh --chat` and the slow tier pass `--tie-margin ${CHAT_TIE_MARGIN:-0.1}` for real models only. `chat_test.py selftest-tie` (host only, in the default tier) checks a synthetic divergence of 0.04: accepted with M=0.1, rejected with M=0.
- Choice of M = 0.1 logits: tiny models show max |logit error| 2e-6 to 1.5e-5 against `ref_engine` (logits to ~75), and on Falcon the observed kernel-vs-simulation flip had a gap of 0.042 (so the engine deviated by at least 0.021 there); Falcon layer sums agree to 1.9e-3..1.9e-2 in late layers. 0.1 is 2.4x the largest gap seen to flip. A direct per-logit maximum deviation on a real model was not measured in this stage; if the first real run (stage D) shows a flip above 0.1, raise `CHAT_TIE_MARGIN` only with that measurement.

## Sampling (/temp, /topk, /seed)
Sampled replies cannot be simulated exactly (the kernel's expf differs from numpy in the last bits),
so `tools/chat_test.py --replay` replays the kernel's own tokens through the reference and requires
each sampled token to be in the reference top-k of the penalised logits (greedy turns stay exact).
`--expect-same i,j` (same seed and context repeat) and `--expect-varied i,j,...` (seeds differ) cover
the generator. Use tiny-int4 for variety: its top-2 logit gaps are about 0.1, while tiny-base's are
about 50, so no temperature up to 2 changes its choice. Mutation: `-DSAMP_MUTATE` samples the k
least likely tokens and must fail the top-k replay.
