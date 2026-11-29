# Implementation Plan: Raspberry Pi 5 port (branch raspi5)

Worktree: /Users/antoniociolino/baremetal-pi-ternary-llm/.worktrees/raspi5 (all paths below are relative to it; use absolute paths in commands). The "DECISIONS CONFIRMED" step output carried no decision text, so the decisions below come from the task brief and the repo. Full detail per item is in `features/FEAT-00N.json` next to this file; `context.json` is the shared orientation.

## Decisions (made here, with reasons)
- **Emulator: QEMU `virt` with `-cpu cortex-a76`.** QEMU 11.1.3 (installed) has no raspi5 machine (`-M help`: raspi0..4b, virt, sbsa-ref). `virt` runs the real Pi 5 core (A76, `-smp 4`, `virtualization=on` so the kernel enters at EL2 like the Pi firmware does). It has RAM at 0x40000000 and a PL011 at 0x09000000, so RAM base and UART base become platform constants. Load the ELF with `-kernel`.
- **Three platforms from one source tree:** `PLATFORM=zero2w` (default, unchanged), `pi5` (real image), `virt` (identical Pi 5 code, QEMU constants). Differences between `pi5` and `virt` are limited to constants in `src/platform.inc` (RAM_BASE, UART base, MPIDR core id); this is what lets QEMU results stand in for hardware.
- **Console on Pi 5: the dedicated 3-pin debug UART (PL011, 0x107d001000, unverified).** The GPIO-header UART sits behind the RP1 chip on PCIe and is out of scope. The kernel does not write baud divisors on Pi 5 (clock unknown); the firmware sets them with `uart_2ndstage=1`.
- **Secondary cores via PSCI `CPU_ON`** (no spin table, no ARM-local mailboxes on BCM2712). Idle waits use `ldaxr`+`wfe`/`sev` (no GIC); `-DSMP_SPIN` is the fallback. A53-only `CPUECTLR_EL1.SMPEN` access is skipped (would UNDEF on A76). UART read polls with `yield`.
- **Conventional LLM = int8 weights, float activations** (new `int8_matvec_f32`), format gets INT8 layer tensors with per-row scales (`act_bits 0`). Why not W8A8: per-token absmax activation quantisation hurts non-BitNet models; the float-activation path already exists (TriLM) and needs no `sdot`, so the Zero 2 W also runs it. Target model: **TinyLlama-1.1B-Chat-v1.0** (Llama arch, GQA 32/4, SentencePiece = tokenizer kind 0 already supported, about 1.1 GB packed, untied head). Ternary models for the check: Falcon-E-1B-Instruct and bitnet_b1_58-large (both already packed on FastDisk). Falcon-E-3B-Instruct is a stretch.
- **Memory:** `RAM_MB` default 3072 on pi5/virt (safe on a 4 GB board; `--ram-mb` in the SD script), MODEL_MAX 1.5 GiB, MMU gets one L2 table per GB, IPS=40-bit for the peripheral block at 0x10_4000_0000.
- **Shell tests parameterised by `PLATFORM`** through `tests/platform.sh` and `make print-consts` instead of copies of the scripts; unset = today's behaviour.
- **Hardware stays unverified.** Every hardware statement in the guide goes under "Unverified assumptions".

## Items (restructured into FEATs; run in this order)
- [ ] 1. FEAT-001 Platform layer, Pi 5 boot/MMU/UART/SMP, QEMU virt test target.
      Files: Makefile, linker/link.ld, src/platform.inc (new), src/boot.S, src/mmu.S, src/smp.S, src/main.S, src/helper.S, src/model.inc, src/faulttest.S, tests/platform.sh (new), tests/run-{selftest,faulttests,modeltests,llmtests}.sh, tools/chat_test.py, scripts/run-qemu-pi5.sh (new).
      Verify: `./build.sh test && make test-faults && make test-model && make test-llm` (Zero 2 W: 211 PASS, 11 faults + gpu_mem, 51, 53 unchanged) and `make test-virt` (self-test, faults, model, tiny llm on QEMU virt).
- [ ] 2. FEAT-002 Conventional int8 model support (depends on 1 for the virt test target).
      Files: src/matvec.S, src/engine.S, src/llmtests.S, tools/modelfile.py, tools/ref_engine.py, tools/gen_tiny_model.py, tools/pack_model.py, tests/run-llmtests.sh, docs/model-format.md, docs/model-notes.md.
      Verify: `make test-llm` and `make test-virt` pass with the new llama variants and the new mutation check failing as intended; `ref_engine.py` on packed TinyLlama matches HF greedy start.
- [ ] 3. FEAT-003 Real-model checks on the Pi 5 code under QEMU virt (depends on 1, 2).
      Files: tests/ref/TinyLlama-1.1B-Chat-*.txt (new), tests/run-llmtests.sh, docs/results.md, docs/testing-notes.md.
      Verify: `PLATFORM=virt tests/run-llmtests.sh --slow` and `--chat` for Falcon-E-1B-Instruct (ternary) and TinyLlama (conventional): greedy ids and tokenizer ids match the host references.
- [ ] 4. FEAT-004 SD-prep script, config, bring-up guide with serial wiring, README, steering update (depends on 1; uses 2, 3 results).
      Files: scripts/prep-sd-pi5.sh, boot/config-pi5.txt, docs/hardware-bringup-pi5.md, README.md, docs/{architecture,commands,testing-notes}.md, .kiro/steering/project-context.md.
      Verify: `scripts/prep-sd-pi5.sh <tmpdir> --no-model` produces kernel8.img/config.txt/DTB; all five suites still pass.
- [ ] 5. Convergence loop (fixer + semantic reviewer, max 2 iterations): full build and tests across FEATs, fix seams, verdict file `.agents/tasks/raspi5-port/verdict.json`.
- [ ] 6. Push branch `raspi5` (`git push -u origin raspi5`; the branch currently tracks origin/main, so set upstream explicitly). No merge into main.
- [ ] 7. Part C: plain LinkedIn article (Zero 2 W bare-metal ternary LLM, real-hardware results, Pi 5 direction), written to `.agents/tasks/raspi5-port/linkedin-article.md`.

## Digest
Verified today on the branch (base 28a8b1e): `./build.sh test` SELFTEST PASS, `make test-model` PASS, `make test-llm` PASS (6.5 s), `make test-faults` PASS. Build: `./build.sh` / `make` (clang `--target=aarch64-none-elf -mcpu=cortex-a53`, ld.lld, llvm-objcopy; `-mcpu=cortex-a76` assembles). QEMU: `/opt/homebrew/bin/qemu-system-aarch64` 11.1.3, `cortex-a76` listed as a CPU, no raspi5.

| File | Block to change | Covered by |
|---|---|---|
| Makefile | CFLAGS/`-mcpu`, `BUILD ?= build`, new `PLATFORM`, `print-consts`, `test-virt` | all suites |
| linker/link.ld | `. = 0x80000;`, `__data_end <= 0x200000` ASSERT, bss/stack 2 MB block | link map unchanged for zero2w; test-virt |
| src/boot.S | `PERI_BASE`/UART equs, `smpen` macro, `_start` core check and spin-table wake (0xe0..), `secondary_entry`, `uart_init` (GPIO + IMSC + IRQ enable), `uart_getc` (wfi) | test, test-virt, faults (per-core) |
| src/mmu.S | `PERI_START`/`LOCAL_START`, `TCR_VAL`, `mmu_init` L1/L2 fill loop (one L2 for 1 GB), model window, `heap_start` | test-faults, test-model, test-virt |
| src/smp.S | `LOCAL_BASE` mailbox wake in `smp_run`, `smp_worker`, `smp_settle` | `make test` (smp cases), 1c==4c in test-llm |
| src/main.S | banner, `RESET rsts` read of 0x3F100020, IMSC check at 0x3F201038 (the 211th PASS) | selftest count |
| src/helper.S | `PM_BASE` watchdog `/reboot` | manual/QEMU only |
| src/model.inc | `RAM_END`, `GPU_MEM_MB`, `MODEL_BASE`, `MODEL_MAX` | model + faults tests |
| src/faulttest.S | 0x1E000000, 0x1F000000, 0x00800000 | test-faults |
| src/matvec.S | new `int8_matvec_f32` + `i8mvf_job` next to `ternary_matvec_f32`/`tmvf_job` | src/llmtests.S cases, test-llm |
| src/engine.S | `chk` (type check per role), `bitlin` (dispatch on `T_TYPE`), `ENGINE_MUTATE` hook | test-llm tiny llama variants |
| tools/modelfile.py, ref_engine.py, gen_tiny_model.py, pack_model.py | int8 layer tensors, `llama` variants, `--quant int8 --arch llama --instruct zephyr` | tools/llm_test.py via test-llm; ref_engine on TinyLlama.bin |
| tests/run-*.sh, tools/chat_test.py | `-M raspi3b`, `build/`, 0x00800000, 0x1EFF0000 → `tests/platform.sh` + `make print-consts` | all |
| scripts/prep-sd-pi5.sh, boot/config-pi5.txt, docs/hardware-bringup-pi5.md | new | dry-run into a temp dir |
| .kiro/steering/project-context.md | Pi 5 status, layout, commands | read-through |
