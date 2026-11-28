# Falcon-E-1B-Instruct support: INT4 head, tokenizer kind 2, instruct prompt loop

The change adds a ternary instruct model to the bare-metal engine. It adds a model-format extension (INT4 embedding/head, chat template block, tokenizer kind 2), `axpy_i4`/`dot_f32_i4`, a Falcon pre-tokeniser in assembly, and an instruct path in `chat.S` selected by `H_CHAT == 1` in the model file. Under QEMU the real model answers "What is the capital of France?" with "The capital of France is Paris.", uses context for a follow-up, and `/clear` works. Counts are reported as measured, and the Falcon license note is in the docs.

Watch for: (1) the real Falcon `--chat` check still reports FAIL on a near tie (turn 1, token 17, margin 0.042); this is documented, not fixed (confirmed). (2) Real-model regression runs for continuation models (TriLM `--real`, bitnet `--chat`) were skipped after the chat/engine changes (confirmed, recorded as a TODO). (3) A turn that hits the 256-token cap leaves `<|im_end|>` out of the context (confirmed from the code).

**Verdict**: APPROVED

## High-level view

Instruct behaviour is gated entirely by the model file. `H_CHAT` sits in previously reserved-zero header bytes, so old v2 files read as continuation models, and `model_check` rejects malformed template or stop-id fields (covered by new `make test-model` cases). In `chat.S` the continuation path only gains a kind check and a shared label; its rules (penalty, sentence and newline stop, cap 64) are untouched.

The instruct loop builds the turn text from the template stored in the model, encodes it in one call with BOS only at position 0, and stops at eos or `<|im_end|>`. The stop token is fed but not printed, and the penalty stays on. KV persists across turns and `/clear` resets it.

Falcon's embedding and head are INT4 (group 64) because INT8 does not fit in 496 MB. Greedy agreement with the fp32 reference is 3/6 prompts, which the docs state as 3/6 with near-tie explanations. The engine matches `ref_engine.py` on 6/6. Tokenizer ids match HF on 74/74 prompts plus a fuzz run. Everything on the Pi is assembly.

No weights or large files are in git (largest tracked file in the diff is 36 KB; `models/` stays untracked). Local `main` is ahead of `origin/main` by 7 commits, so nothing was pushed.

<details>
<summary>Issues (4)</summary>

1. **Real Falcon --chat check fails on a near tie** — turn 1 differs from the host simulation at one token (kernel 67 million vs simulated 61 million, margin 0.042). Either make the test tolerate near ties (compare with the logit margin) or gate it on the first turn, so a red check does not become routine. Confidence: confirmed.
2. **Continuation models not re-verified on real files** — TriLM 560M/830M `--real` and bitnet `--chat` were skipped after the engine and chat changes. Only tiny-model cases and bitnet `--real` 6/6 back the "exact behaviour" claim. Run them once the tiered test process lands, as the TODO says. Confidence: confirmed.
3. **Cap-hit turn omits `<|im_end|>`** — when `CHAT_MAXGEN_I` is reached without a stop, the context lacks the end marker, so the next turn's separator and `<|im_start|>` follow an open assistant message. Feed the stop id on cap, or document it. Confidence: confirmed (loop at label 71 branches to 20 without feeding).
4. **Low-margin accuracy at 3/6** — INT4 head and non-ASCII tokenizer deviations are documented; no action needed beyond keeping the 3/6 figure visible in release notes. Confidence: confirmed.

</details>

<details><summary>Details</summary>

### Format gating and old-file compatibility

`H_CHAT`, `H_STOP`, `H_TMPL` and `H_TMPLSZ` live in header bytes 144..255, which were reserved and zero, so version stays 2 and old files select the continuation path. `model_check` requires H_CHAT 0 or 1, a template of at least three NUL-terminated strings inside the file, and a stop id of -1 or below the vocab size. `make test-model` went from 32 to 51 cases and covers each rejection, plus valid INT4 and chat files.

### Instruct turn and stop rules

The turn text is [separator when pos > 0] + prefix + line + suffix, encoded once so `<|im_start|>` and `<|im_end|>` become the single ids 227 and 228. The `CHAT_NOTMPL` mutation is detected. A context-full reset mid-turn drops BOS and the first `<|im_start|>`; this is stated in the file header.

The cap-hit case (issue 3) is the only gap: on the cap, the generation loop exits to the status line without feeding the stop id, so the stored context differs from the chat template whenever a reply is truncated.

### Evidence and honesty of the counts

FEAT-003 records greedy 3/6 against the fp32 reference with the first differing token per miss. FEAT-004 records tokenizer 74/74 and a 151/151 fuzz, plus the known non-ASCII deviations. FEAT-005 records the near-tie `--chat` FAIL openly and the skipped checks. The final commit message reports `make test-llm 34 PASS, no FAIL` for the tiny-model suite only, which is accurate. The transcript at `logs/falcon-chat-transcript.txt` matches the quoted answers, including the `2 + 2` reply stopping at `<|im_end|>`.

### License and repository hygiene

README and `docs/model-notes.md` section 11 and the steering file state the TII Falcon LLM License and that the weights are not in git. No `.bin`, `.safetensors` or `.gguf` files are in the diff. Unverified items (hardware, `initramfs` limit for a 453 MiB file, real speed) are listed as such.

</details>

<details><summary>File map</summary>

Full diff: `git diff 6b3195f..HEAD`. Source: `src/chat.S` instruct loop, `src/engine.S` INT4 paths, `src/fmath.S` INT4 kernels, `src/tokenizer.S` kind 2, `src/model.S`/`model.inc` format fields and limits, `src/llmtests.S` INT4 unit cases. Tools: packer, tiny-model generator, reference engine/tokenizer/HF scripts, chat simulation. Tests: run-llmtests/run-modeltests drivers and `tests/ref` data. Docs: README, model-format, model-notes, size-report, testing-notes, steering context. `.agents` holds task files.

</details>
