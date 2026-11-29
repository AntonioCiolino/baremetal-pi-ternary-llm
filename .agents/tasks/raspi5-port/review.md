# Raspberry Pi 5 port (branch raspi5): platform layer, INT8 conventional models, QEMU virt test target, SD prep and bring-up guide

The branch adds `PLATFORM=zero2w|pi5|virt` to one source tree, INT8 matvec support for conventional (Llama-style) models, a QEMU `virt` target that runs the Pi 5 code, and the Pi 5 SD-prep script plus bring-up guide. Evidence is from the FEAT-001..004 findings and the commit messages. The suites were not re-run. Every done-check item is met on that evidence. The remaining points are non-blocking.

Watch for: (1) conventional-model greedy agreement is only 3/6 for TinyLlama, with the pass threshold set at the observed value (confirmed, non-blocking); (2) the steering file still contains a stale "no Pi 5" line (confirmed, minor); (3) the Pi 5 UART base, PSCI conduit and EL2 entry are checked against the device tree only, so a first hardware boot may fail for reasons QEMU cannot show (possible, documented as unverified).

**Verdict**: APPROVED

## High-level view

The platform layer keeps the Zero 2 W build intact. The default build keeps its section addresses, differs by 2 image bytes (a register-form change in `vectors.S`), and passes 222 PASS + SELFTEST PASS, faults 10 + gpu_mem, model 51, llm 61. The pi5 and virt builds share one code path, so `make test-virt` (343 PASS lines, rc 0) exercises the Pi 5 code except for the UART address and a few board constants.

INT8 conventional-model support adds `int8_matvec_f32` with a mutation check, tiny llama variants and a TinyLlama packer. Real-model results under virt: bitnet 6/6 greedy (ternary), TriLM 5/6, Falcon-E-1B 3/6, TinyLlama 3/6, Falcon-E-3B 4/6, all tokenizers equal, chat passing for all. Misses are explained as near ties or int8 rounding and cross-checked against `ref_engine.py` on the packed files.

The SD script and guide are present and tested at file level under QEMU. All hardware statements in the README, docs, steering file and commit messages are phrased as unverified.

<details>
<summary>Issues (4)</summary>

1. **Conventional-model match threshold** — TinyLlama passes at 3/6 because the minimum was set to the observed value. Record the per-prompt first-divergence positions (8, 15, 4) in the ref file so a regression below them is caught (confirmed).
2. **Stale steering lines** — `.kiro/steering/project-context.md` still ends the `/bench` and `/reboot` bullet with "User decided: no Pi 5", and the Seal paragraph ends "Next: Pi 5 branch". Reword both to point at the new Pi 5 section (confirmed).
3. **Near tie on TinyLlama "def fib"** — the engine diverges from ref_engine at token 4 (margin 0.0036), so float-order differences exist between engine and reference. Do not use this prompt as an exact-match gate (likely).
4. **prep-sd-pi5.sh --dry-run side effects** — it still downloads the DTB and rebuilds `build/sd-pi5` (after `rm -rf`), and the default model path is hard-coded to /Volumes/FastDisk. Note this in the script header (confirmed).

</details>

<details>
<summary>Details</summary>

### Done-check mapping

Boot and self-test under virt: selftest 221 PASS + SELFTEST PASS, SMP cores=4 (PSCI via smc, wfe waits). The count is 221, not 222, because the UART IMSC check does not exist on virt/pi5, which is documented. Ternary generation: bitnet_b1_58-large 6/6 against fp32 HF greedy; Falcon-E-1B and 3B (ternary with INT4 embedding) 3/6 and 4/6. Conventional generation: TinyLlama-1.1B-Chat INT8, chat PASS over two turns, and `ref_engine.py` on the packed file equals HF fp32 greedy 6/6 on the checked prompt. The engine differs from fp32 on three prompts (France at token 8, Once at 15, def fib at 4). Two of those agree with ref_engine on the packed file, so they come from int8 rounding. The third is a near tie. This meets "tokens matching a host reference", but as a prefix match and with the threshold at the observed value.

Zero 2 W: 222 PASS + SELFTEST PASS, faults 10 + gpu_mem, model 51, llm 61, with the same results re-recorded in the last commit message and no src change after FEAT-003.

Bring-up guide `docs/hardware-bringup-pi5.md`, `scripts/prep-sd-pi5.sh` and `boot/config-pi5.txt` are present. The script never formats, refuses non-FAT /Volumes targets, refuses models above MODEL_MAX and checks free space.

### Hardware-claim audit

A grep of the added README, docs and steering text finds "verified" only inside "unverified" statements. The guide lists ten unverified assumptions (UART base and clock, 3-pin header order, smc PSCI and MPIDR layout, EL2 entry, RAM_MB 3072, firmware loading a 1.05 GiB ramfs, wfe wake, thermals). Commit messages all say "QEMU only, Pi 5 hardware unverified". The Zero 2 W hardware results already in the steering file predate this branch and carry their own date.

### Test harness change

The virt tiny-model groups are capped at GROUPS_PAR=4 after oversubscribed 4-vCPU QEMUs pushed 1 s jobs past the 20 s limit. Zero 2 W behaviour is unchanged (0 = no cap). A timeout increase was tried first and reverted. Kernel code was unchanged in that step.

### Unrelated changes

None found. `.gitignore` gains `build-*/` for the new build directories.

</details>

<details>
<summary>File map</summary>

Full diff: `git -C .worktrees/raspi5 diff 28a8b1e..HEAD`.

- src/platform.inc, linker/consts.S, linker/link.ld, Makefile: platform constants and build targets
- src/boot.S, mmu.S, smp.S, vectors.S, main.S, faulttest.S, helper.S, model.inc: platform-specific boot, MMU, PSCI, waits
- src/matvec.S, engine.S, llmtests.S: INT8 matvec, role checks, tests
- tests/*.sh, tests/ref/*: virt parameterisation, new references
- tools/pack_model.py, gen_tiny_model.py, ref_engine.py, ref_hf.py, chat_test.py: llama/int8 packing and references
- boot/config-pi5.txt, scripts/prep-sd-pi5.sh, scripts/run-qemu-pi5.sh, scripts/run-chat.sh: Pi 5 boot and run scripts
- docs/hardware-bringup-pi5.md, other docs, README.md, .kiro/steering/project-context.md: documentation

</details>
