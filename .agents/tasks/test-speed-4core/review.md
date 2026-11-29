# Test-speed and 4-core work: stages A-C landed, stage D (slow tier, Falcon transcript, final docs) not done

Stages A (tiered fast tests), B (four cores, bit-identical) and C (cap stop-feed, near-tie replay) are committed locally and their evidence is credible. Stage D is missing: FEAT-004 is `pending`, no commit follows stage C, and the slow-tier logs under `/Volumes/FastDisk/ai/bitnet-baremetal/logs/slow-*.txt` (19:01) hold only a `SELFTEST PASS` line each and no results. No process is running. Four of the user's done-check items therefore have no evidence.

Watch for: (1) slow tier never run on 4 cores for any real model (confirmed); (2) no Falcon `scripts/run-chat.sh` transcript (confirmed); (3) the near-tie margin 0.1 has not been exercised on the real Falcon replay (confirmed); (4) README, size-report and project-context are stale (confirmed).

**Verdict**: NEEDS_CHANGES

## High-level view

The default `make test-llm` was already only 32 s warm at 40e2e9f. Stage A removes the real-model boots and the self-test, and is now 3-4 s. The slow tier is a separate `make test-llm-real` that boots each real model once.

Four cores split the matvecs, the head and attention into fixed contiguous row ranges, so results match the serial path by construction. Every tiny engine job is run with `-DSINGLE_CORE` and compared byte for byte, and a partition mutation is detected. Measured on QEMU, bitnet goes from 1.75 to 5.11 tok/s. The `wfe` wake-up hung about 1 run in 8, so it was replaced with `wfi` and ARM-local mailboxes.

The prompt-loop fix feeds the stop id when an instruct reply hits the cap. It is covered by a tiny-model test and a mutation. Real-model chat checks replay the kernel's tokens through `ref_engine` with a 0.1-logit near-tie tolerance, and the tiny checks stay exact.

The remaining work is the real-model evidence and the documentation. That is the part the user is actually waiting on.

<details>
<summary>Issues (7)</summary>

1. **Slow tier not run on 4 cores (confirmed)** — FEAT-001 ran only bitnet (single-model, pre-SMP kernel, 200 s). Run `make test-llm-real` for all four models (TriLM 560M/830M `--real`, bitnet `--chat`, Falcon `--chat`). Record pass or an explained failure, with wall times.
2. **Slow-tier logs are empty (confirmed)** — the four `slow-*.txt` files at 19:01 have only `SELFTEST PASS`. The run was interrupted or crashed. Rerun and keep the logs.
3. **No Falcon run-chat transcript (confirmed)** — the done check requires a short `scripts/run-chat.sh Falcon-E-1B-Instruct.bin` transcript. Add one to docs/model-notes.md section 11.
4. **Near-tie margin untested on a real model (confirmed)** — M=0.1 is justified only from a 0.042 flip and tiny-model error, and no per-logit deviation was measured on Falcon. The first real replay must show whether any flip exceeds 0.1. If one does, measure before raising the margin.
5. **Docs stale (confirmed)** — README.md, docs/size-report.md (kernel size, E_SC x4 scratch) and `.kiro/steering/project-context.md` (counts are now 210/10/51/44, 4 cores by default, tiers, wfi idle) are not updated. Update them.
6. **Final suite counts not recorded after C on a clean tree (likely)** — FEAT-003 lists the counts, but FEAT-004's final run is absent. Rerun the four fast suites once at the end and record the counts and times.
7. **Coverage table vs the done check (likely)** — the table says nothing dropped. Real-model tokenizer and greedy checks now exist only in the slow tier, so they have no coverage until item 1 is done.

</details>

<details>
<summary>Details</summary>

## Four-core engine and bit-identical check

Results are bit-identical by construction because the row partition is fixed and `-DSINGLE_CORE` runs the same four shares serially. The tests back this up with 10 `smp 1c==4c` comparisons of whole UART output, a four-nonzero-counter check and a `SMP_MUTATE` kernel that must fail both checks. The only real-model identity evidence is the single bitnet run in FEAT-002 (same tokens and logit sum `c7eebcc1` for 1c and 4c). Stage D should repeat this on Falcon, where the INT4 head and GQA paths run on real shapes.

Hardware risk, all unverified and recorded as such: SMPEN on cores 1-3, the spin table at 0xe0-0xf0, and the mailbox plus `wfi` wake-up on real silicon. The `wfi` wake with PSTATE.I masked is architectural, but the real Pi stub and firmware behaviour is untested. Cores wake from the spin table with the MMU off and take core 0's tables, so a firmware that does not park cores there would break the boot.

## Tiering and coverage

The coverage table covers every check from 40e2e9f. The four real-model tokenizer lines moved from default to slow, and the default PASS set is the baseline minus those four. Real-model greedy now has per-model minimum match counts (bitnet 6, TriLM 560M 5, TriLM 830M 5, Falcon 3). These match the documented near ties, but Falcon 3/6 is a low floor and should be revisited once the engine's 4-core run shows the actual count.

## Prompt loop

Continuation-model rules are untouched: the cap stop-feed applies only to instruct models, and the penalty, sentence stop and `/clear` code paths are not in the C diff. The tiny continuation chat checks, including the NOPEN mutation, remain exact. The CAPNOSTOP mutation proves the new test detects the old behaviour.

</details>

<details>
<summary>File map</summary>

Source: boot.S, smp.S, mmu.S, vectors.S, engine.S, matvec.S, chat.S, main.S, link.ld (cores, SMP split, stop feed, NO_SELFTEST). Tests: run-llmtests.sh, chat_test.py, llm_test.py, llmtests.S, faulttest.S, run-faulttests.sh, llmjob.S. Docs: testing-notes.md, task files under .agents/tasks/test-speed-4core. Full diff: `git diff 40e2e9f`.

</details>
