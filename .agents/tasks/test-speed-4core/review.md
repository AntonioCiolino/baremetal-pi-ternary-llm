# Tiered fast QEMU tests, four-core engine, prompt-loop cap fix, slow-tier run

Stages A to D are committed locally (9 commits, `origin/main..HEAD`, nothing pushed). The recorded evidence covers each item of the user's done check. The previous pass's blockers (no stage D, empty slow logs, no Falcon transcript, stale docs) are resolved in commits ced00c6 and 5e8a24d.

Watch for: (1) FEAT-004.json still reads `pending` with empty findings, so the stage D evidence lives only in the commit message and docs (confirmed, bookkeeping only); (2) everything is QEMU-only, with SMPEN, spin-table wake-up, the wfi idle wait and UART RX unverified on hardware (confirmed, already documented); (3) Falcon greedy is 3/6 against fp32, unchanged from before (confirmed, documented near ties).

**Verdict**: APPROVED

## High-level view

The default `make test-llm` was already 32 s warm at 40e2e9f, not minutes. Stage A drops the real-model boots and the self-test from the default tier (now 3 to 4 s), moves real models to `make test-llm-real` (one boot per model), and replaces busy-polling at the prompt with a `wfi` wait (idle QEMU 99.5% to 0.0% CPU). The coverage table maps every earlier check to a tier.

Cores 1 to 3 are split by fixed contiguous row ranges, so results match `-DSINGLE_CORE` by construction. The tests compare 1-core and 4-core UART output byte for byte on all tiny jobs, and a partition mutation is detected. The first `wfe` wake-up hung about 1 run in 8 and was replaced with `wfi` plus ARM-local mailboxes. Bitnet on QEMU goes from 1.75 to 5.11 tok/s and Falcon from 0.95 to about 2.0 tok/s.

The instruct cap fix feeds `<|im_end|>` when a reply hits the cap, with a tiny-model test and a mutation. Real-model chat replays the kernel's tokens through `ref_engine` with a 0.1-logit tie tolerance. The real Falcon run tolerated one tie (margin 0.0426), so no flip above 0.1 occurred. Tiny checks stay exact.

<details>
<summary>Issues (3)</summary>

1. **FEAT-004 not closed (confirmed)** — FEAT-004.json is `pending` with empty findings. Copy the stage D results (364 s slow tier, final counts) into it.
2. **Tie margin only exercised once on a real model (likely)** — M=0.1 held for one flip at 0.0426 and no per-logit deviation was measured on a real model. Measure before raising `CHAT_TIE_MARGIN` if a later run flips above 0.1.
3. **Hardware gaps (confirmed, documented)** — SMPEN, spin-table wake, the wfi mailbox wait and the UART RX interrupt wake are QEMU-only. Check them at first hardware bring-up.

</details>

<details>
<summary>Details</summary>

### Done-check evidence

Final-tree suites from the stage D commit: `make test` 210 PASS + SELFTEST PASS, `make test-faults` 10 PASS + gpu_mem, `make test-model` 51 PASS, default `make test-llm` 44 PASS. Default `make test-llm` went from 32 s to 3 to 4 s. The slow tier ran all four real models in 364 s: bitnet 6/6 greedy, TriLM 560M 5/6, TriLM 830M 5/6, Falcon 3/6, with tokenizer and chat checks passing. Every documented minimum held. Falcon on 1 core versus 4 cores gives a byte-identical engine log apart from `LLM time`, with four equal row counters. The `scripts/run-chat.sh` Falcon transcript was reproduced (ctx 24/46/0/70) and is in docs/model-notes.md section 11. Idle QEMU is at 0.0% CPU.

### Mechanism and gaps

The SMP shares are built so correctness does not depend on timing, and the mailbox wait was chosen after a measured hang. The 1c versus 4c identity is verified on tiny jobs, one bitnet run and a Falcon slow job. Real-hardware behaviour of the secondary-core wake and the interrupt-driven waits is unverified. Continuation-model rules are untouched (the cap change is gated on instruct models and the stop id).

### Coverage

The coverage table in docs/testing-notes.md maps each check at 40e2e9f to the default or slow tier. Real-model tokenizer and greedy checks now run only in the slow tier, which has been run once and passed.

</details>

<details>
<summary>File map</summary>

Full diff: `git diff 40e2e9f`.

- src/boot.S, linker/link.ld, src/mmu.S, src/vectors.S: secondary-core wake, stacks, per-core fault output
- src/smp.S, src/engine.S, src/matvec.S: four-way work split
- src/chat.S: stop-id feed at the cap, runtime caps, wfi UART wait
- src/main.S: NO_SELFTEST
- src/faulttest.S, src/llmtests.S, src/llmjob.S: new tests
- tests/run-llmtests.sh, tests/run-faulttests.sh, tools/chat_test.py, tools/llm_test.py: tiers, 1c/4c comparison, tie-margin replay
- README.md, docs/*, .kiro/steering/project-context.md: counts, tiers, results
- .agents/tasks/test-speed-4core: plan, features, review

</details>
