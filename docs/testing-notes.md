# Testing notes: why the QEMU tests are slow, and the plan to fix it

Status: plan, decided by the user. To be done in the 4-core engine run, which comes after the
Falcon-E-1B-Instruct run. Nothing here changes what is tested; it removes repeated work.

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

## TODO (deferred by user decision, falcon-e-1b-instruct converge pass)
Slow real-model checks not rerun in this pass, pending the QEMU test-speed rework: TriLM 560M/830M `--real` (expect 5/6 each), bitnet `--real` (6/6) and `--chat`, Falcon `--real` and long `--chat`. Run them after the tiered test process lands.
