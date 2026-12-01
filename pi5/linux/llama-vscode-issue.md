# Draft issue for ggml-org/llama.vscode (not filed yet)

File at https://github.com/ggml-org/llama.vscode/issues. Once it is fixed, set
`llama-vscode.ring_n_chunks` back to 4 in Kiro (see README.md, "Using it from Kiro").

---

**Title:** FIM prep request (`updateExtraContext`) does not send the model name, fails against a llama-server router

**Version:** llama-vscode 0.0.80 (Open VSX, universal), llama.cpp `llama-server` commit 559afe3 in
router mode (`--models-dir ... --models-max 2`), Linux arm64 (Raspberry Pi 5).

**Setup:** `llama-vscode.endpoint` points at a llama-server started in router mode, and
`llama-vscode.ai_model` is set to the completion model's name. In router mode every POST must name
its model (`"model"` in the JSON body); otherwise the server answers
`400 model name is missing from the request`.

**What happens:** completions work: the normal `/infill` request carries `"model"`. The ring-buffer
prep request does not, and fails every time. From the extension's log:

```
API, FIM_PREP_POST_REQUEST, http://host:8012/infill | model=Qwen2.5-Coder-1.5B.Q4_0 | chunks=4
API, FIM_PREP_POST_ERROR, http://host:8012/infill | model=Qwen2.5-Coder-1.5B.Q4_0 | error=model name is missing from the request
API, FIM_POST_RESPONSE, http://host:8012/infill | has_content=true
```

The log line even prints the model name, but the payload does not include it. Because the extra
context is never pre-cached, the next completion has to process it itself (here 3,177 prompt
tokens, about 30-70 s on a small CPU-only box instead of a few seconds).

**Cause** (in `dist/extension.js` of 0.0.80): `updateExtraContext` calls
`createRequestPayload(true, "", "", chunks, "", model, undefined)`. `createRequestPayload` adds
`...(model.trim() != "" && {model})` only in its `false` branch (the completion payload); the
`true` branch (the prep payload, `n_predict: 0`, `t_max_predict_ms: 1`) never adds `model`.

**Suggested fix:** add the same spread to the prep branch, e.g.

```js
...(modelName.trim() !== "" && { model: modelName })
```

so both payloads carry the model name when one is configured. Single-model servers ignore the
field, so this should be safe for existing setups.

**Workaround:** `llama-vscode.ring_n_chunks: 0` (disables the extra context and the prep
requests).
