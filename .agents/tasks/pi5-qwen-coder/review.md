# Qwen2/Qwen3 4-bit engine, A76 sdot kernels, multi-model chain and /fim for pi5

The pi5 work adds Qwen2.5 and Qwen3 support (biases, per-head q/k norm, tokenizer kind 3), INT4 group-64 layers with int8 activations on `sdot`, batched prefill, a multi-model chain with `/model` switching, and `/fim` code completion with a host client. Qwen2.5-Coder-7B and Qwen3-4B-Instruct-2507 were packed and run together under QEMU virt. Both findings from the previous pass are fixed in f03c8be. No blocking concern remains.
Watch for: real-model greedy match is 5/6 per model, with every miss a float near tie (likely, accepted); real hardware is unverified (stated in docs).
**Verdict**: APPROVED

## High-level view
The task's seven commits (2e55b9b to f03c8be) touch only `pi5/`, `.agents/` and `.kiro/steering/`. The roughly 35 zero2w files in the range diff come from separate zero2w commits, so zero2w is untouched by this task. HEAD equals origin/main, and the tree has no tracked changes.

4-bit layers use an exact integer scheme mirrored in `ref_engine.py` (tiny-model logit error 0). The real-model gap is float ordering in attention, softmax and norms. Kernel self-tests have mutations (`DOT_MUTATE=1|2`), and slot switching (`SLOT_MUTATE`) and FIM (`FIM_MUTATE`) have their own. Tokenizer equals HF on 45/45 Qwen prompts and 74/74 Falcon-Coder-3B. The 7B and 4B ran as one 6264 MiB chain: `/model` session 8/8, greedy 5/6 each, and a FIM completion through `pi5_client.py` equal to the reference for 6 tokens. Existing suites pass at 236 / 10 / 66 / 110.

<details>
<summary>Issues (2)</summary>

1. **Greedy 5/6 per real model (likely, non-blocking)** — minimums were set to observed values (0.5B lowered to 3). Engine top-2 margins at each miss are now recorded in model-notes (0.03-0.31 logits of 11-23). Treat the 0.5B minimum as a regression floor, not a match claim.
2. **Hardware unverified (informational)** — firmware loading a 6.4 GB initramfs chain with no gap, sdot speed and UART paste pacing are listed as unverified. Keep that wording.

</details>

<details>
<summary>Details</summary>

### Near-tie evidence
Misses all fall on whitespace-tail prompts. For each miss the reference token is the engine's runner-up (margins 0.03-0.31). On the 7B and 4B the engine and `ref_engine` break the tie in opposite directions, which fits float-order differences and not a quantisation bug. The doc update after f03c8be changed docs only, and the suites were not re-run, which is consistent with the diff.

### Steering and docs
The steering Layout bullet now shows 236/10/66/110 and 53,120 bytes, and the old raspi5 heading and counts are marked history. README, hardware bring-up (new card layout), commands, model-format and model-notes were updated.

</details>

<details>
<summary>File map</summary>

Task changes are in `pi5/src` (engine, dotprod, tokenizer, chat, model, mmu), `pi5/tools` (packer, ref engine, fim/multi tests, client), `pi5/tests`, `pi5/docs`, `pi5/README.md`, `.agents/tasks/pi5-qwen-coder` and `.kiro/steering/project-context.md`. Full diff: `git diff f20ec7e...HEAD -- pi5`.

</details>
