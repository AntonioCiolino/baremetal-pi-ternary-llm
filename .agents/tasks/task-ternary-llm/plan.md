# Implementation Plan

Work in place on main, commit locally after each verified item, never push. Env: `export PATH=/opt/homebrew/bin:/opt/homebrew/opt/llvm/bin:$PATH`. Large artifacts in /Volumes/FastDisk/ai/bitnet-baremetal/. Full detail is in features/FEAT-001..006.json and context.json (same directory).

Step 0 (dual model delivery) is already committed (bb76049): `make test` passes (SELFTEST PASS), `make test-faults` passes (8 PASS lines incl. gpu_mem check), `make test-model` passes 7/7. Nothing to redo.

New requirement: the engine is generic. No model dimensions are assembly constants. The header (v2, extended from 64 bytes) and tensor table carry layers, hidden, ffn, heads, kv heads, head dim, vocab, ctx, rope theta, norm eps, tied/untied, sub-LN flag, activation bits, tokenizer kind. KV cache and scratch are carved at runtime from the heap above 0x10800000. `model_load(base)` / `model_unload()` reset KV, position and sampler. Runtime switching without reboot is out of scope. Options: reboot with another model.bin (supported), or several small models loaded at boot at different offsets with a pointer switch (design note only).

- [ ] 1. FEAT-001 Host bring-up: download bitnet_b1_58-large and TriLM_560M_Unpacked to FastDisk, convert and run in the local BitNet build, capture greedy tokens, layer-0 dumps, perplexity; write docs/model-notes.md from the source code (BitLinear order, quantisation, rounding, RoPE, tokenizer).
      Files: docs/model-notes.md, tools/ref_prompts.txt, tests/ref/*.txt
      Verify: `make test && make test-faults && make test-model` stay green; reference files exist.

- [ ] 2. FEAT-002 Header v2 + tensor table in src/model.inc, model.S (validation, model_load/model_unload), tools/pack_model.py, tools/gen_tiny_model.py, tools/ref_engine.py, docs/model-format.md; update tests/run-modeltests.sh. Depends on 1.
      Files: src/model.inc, src/model.S, src/main.S, tests/run-modeltests.sh, tools/*, docs/model-format.md
      Verify: `make test-model` passes with new invalid-table cases; packed real model and tiny model print `MODEL ok`.

- [ ] 3. FEAT-003 ternary_matvec, quantize_act, int8_matvec (src/matvec.S) and float library (src/fmath.S: rmsnorm, expf, softmax, silu, argmax); tests in src/llmtests.S with mutation checks. Independent of 2.
      Verify: `make test` SELFTEST PASS with new PASS lines; each mutation fails it.

- [ ] 4. FEAT-004 Engine (src/engine.S): runtime-sized KV/scratch, forward pass, greedy sampler, model switch test, `make test-llm`; check on tiny variants, then bitnet_b1_58-large vs reference, then TriLM_560M with the same binary. Depends on 1, 2, 3.
      Verify: `make test-llm`; `tests/run-llmtests.sh --real`.

- [ ] 5. FEAT-005 Tokenizer in assembly (src/tokenizer.S), encode and decode, both vocab kinds, tested against host tokenizer. Depends on 2, 4.
      Verify: `make test-llm` tokenizer cases pass.

- [ ] 6. FEAT-006 UART prompt loop (src/chat.S), persistent KV with ctx=X/N status and reset, docs (README, steering). Depends on 4, 5.
      Verify: all four make targets pass.

- [ ] 7. Final convergence review and size report (docs/size-report.md): kernel8.img size, text/rodata/data/bss from `llvm-size build/kernel8.elf`, model-less build, vs the 24 KB x86 reference.

## Digest

Verified today (before any FEAT): `make test` ends SELFTEST PASS; `make test-faults` shows unmapped_gap, write_model and gpu_mem PASS; `make test-model` 7 PASS (file_none/good/badmagic/badsize/badver, linked_good/badmagic). Git is clean apart from untracked models/ (gitignored). `python3` has no torch; BitNet build/bin has llama-cli, llama-eval-callback, llama-bench. FastDisk dir /Volumes/FastDisk/ai/bitnet-baremetal exists and is empty; /Volumes/FastDisk/ai/hf-cache exists.

| File | Block | Test |
|---|---|---|
| src/model.inc | `.equ MODEL_VERSION 1`, `MODEL_HDR_SIZE 64`, MODEL_BASE 0x00800000, MODEL_MAX 0x10000000 (extend to v2) | tests/run-modeltests.sh |
| src/model.S | `model_locate` (w0 status, x1 base, x2 size, clobbers x3-x5), `model_report` | make test-model |
| src/ternary.S | `ternary_dot_i8`, `ternary_dot_packed2` (x0 act, x1 w, x2 nblocks) | make test (guard and mutation cases) |
| src/main.S | `main` calls `model_report`, runs the case table, prints SELFTEST verdict | make test |
| src/mmu.S | maps .model/MODEL_BASE window RO, heap RW above 0x10800000, to RAM_END 0x1F000000 | make test-faults |
| Makefile | `SRCS := $(wildcard src/*.S)`, targets test, test-faults, test-model; add test-llm | n/a |
| new: src/matvec.S, fmath.S, engine.S, tokenizer.S, chat.S, llmtests.S; tools/*.py; tests/run-llmtests.sh | see FEAT files | make test, make test-llm |
