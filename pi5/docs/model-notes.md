# Model notes: how the two target models compute

Status tags: **[V]** verified by running code or reading the cited source in this session,
**[U]** unverified. Sources: `modeling_bitnet.py`, `utils_quant.py` and `config.json` of
`1bitLLM/bitnet_b1_58-large`; `config.json` of `SpectraSuite/TriLM_560M_Unpacked`;
BitNet build sources `utils/convert-hf-to-gguf-bitnet.py`, `src/ggml-bitnet-mad.cpp`,
`3rdparty/llama.cpp/src/models/bitnet.cpp`, `ggml/src/ggml-cpu/quants.c`.
Host reference: `tools/ref_hf.py` (hand-written fp32 forward from the safetensors).

## 1. bitnet_b1_58-large (BitnetForCausalLM, 0.7B)

Hyperparameters [V] (config.json): 24 layers, hidden 1536, ffn 4096, 16 heads, 16 kv heads
(MHA), head_dim 96 (hidden/heads), vocab 32002, ctx 2048, rope_theta 10000, rms_norm_eps 1e-5,
tie_word_embeddings true, input_bits 8, weight_bits 1, no biases, hidden_act silu.
Checkpoint is **latent fp32** (not ternary): 290 tensors, e.g. `q_proj.weight` has ~26k unique values.

Layer (modeling_bitnet.py `BitnetDecoderLayer`) [V]:
```
h = x + o_proj( inner_attn_ln( attention( BitLinear q,k,v ( input_layernorm(x) ) ) ) )
x = h + down_proj( ffn_layernorm( silu(gate_proj(n)) * up_proj(n) ) ),  n = post_attention_layernorm(h)
```
- RMSNorm is outside BitLinear. Sub-LN: `inner_attn_ln` (size hidden) before `o_proj`,
  `ffn_layernorm` (size ffn) before `down_proj`. GGUF names: `attn_sub_norm`, `ffn_sub_norm`.
- RMSNorm: `w * x * rsqrt(mean(x^2) + eps)` in fp32, eps 1e-5, weight multiplied after normalising.
- Activation function: SiLU, `silu(gate) * up` (gate first). Final: `model.norm`, then logits = norm(x) @ embed^T (tied).
- Attention: scores / sqrt(head_dim=96), causal softmax in fp32, no attention bias.
- RoPE: rotate_half, i.e. split halves (NEOX style): pair (i, i+head_dim/2), `x*cos + rotate_half(x)*sin`,
  `inv_freq = theta^(-2i/head_dim)`, applied to full head_dim (rotary_pct 1) [V].
  llama.cpp uses `GGML_ROPE_TYPE_NEOX` for this arch [V], matching.
- BitLinear (utils_quant.py) [V]:
  - weight: `s = 1/clamp(mean(|W|), 1e-5)` (one scalar per tensor), `Wq = clamp(round(W*s), -1, 1)`, effective weight `Wq/s`. torch `round` = half-even.
  - activation: per token (row) absmax, `Qp=127, Qn=-128`, `s = Qp/clamp(max|x|, 1e-5)`, `xq = clamp(round(x*s), Qn, Qp)/s`.
  - output = `(xq_int @ Wq^T) / s_act * mean|W|`. Only the ternary x int8 products are multiply-free.
- llama.cpp int8 activation path (`quantize_row_i8_s`) [V]: `s = 127/amax` (1 if amax==0), `roundf` (half **away** from zero, FCVTAS), clamp [-128,127]. Differs from torch half-even only on exact .5 ties; our engine should copy the llama.cpp rule (FCVTAS) and note the tie behaviour.
- **Trap, verified**: the BitNet build's `bitnet-b1.58` arch (what `convert-hf-to-gguf-bitnet.py` writes for `BitnetForCausalLM`) runs the FFN as **ReLU^2** (`LLM_FFN_RELU_SQR`, it targets BitNet-2B-4T). The 1bitLLM model uses SiLU gate*up. A GGUF written with arch `bitnet-b1.58` runs but outputs garbage ("The capital of France is1The TheThe..."). Fix: write arch `bitnet` (same tensors incl. sub norms, SiLU graph). See commands below.
- Tokenizer [V]: SentencePiece (Llama), `tokenizer.model` + `tokenizer.json`, vocab 32000 + `<pad>`=32000 + `</line>`=32001 (added_tokens.json), BOS=1 added at start, EOS=2, unk=0. `llama-tokenize` of "The capital of France is" = `[1, 450, 7483, 310, 3444, 338]`, identical to HF.
- Scale quirk [V]: GGUF I2_S holds one fp32 scale per tensor = `mean|W|` (checked layer 0, all 7 tensors, equal to 7 digits); codes verified bit-exact against `clamp(round(W/mean|W|))`.

## 2. TriLM_560M_Unpacked (LlamaForCausalLM, 560M)

Hyperparameters [V]: 24 layers, hidden 1280, ffn 3072, 20 heads, 20 kv heads, head_dim 64, vocab 50304, ctx 2048, rope_theta 10000, rms_norm_eps 1e-5, **untied** head (`lm_head.weight` separate), fp16 safetensors, no biases.
- Plain Llama layer [V]: `x = x + o_proj(attn(q,k,v(input_layernorm(x))))`, `x = x + down(silu(gate(n)) * up(n))`, `n = post_attention_layernorm(x)`. **No sub-LN, no activation quantisation** (activations stay fp16/fp32; the matmuls are fp16 GEMMs with ternary*scale weights).
- RoPE: Llama rotate_half (split halves), theta 10000 [V per config; HF Llama code, matched by llama.cpp output].
- Ternary storage [V]: every one of the 168 linear tensors contains exactly {-s, 0, +s} with **one scale per tensor** (`tools/verify_ternary.py hf`, 0 violations). Zero fraction ~0.29-0.34. Scale is fp16-precision (e.g. layer 0 down_proj s=0.164673). Embedding and lm_head are plain fp16 (not ternary).
- Tokenizer [V]: GPT-NeoX BPE (`tokenizer_class GPTNeoXTokenizer`, tokenizer.json), vocab 50304, BOS=EOS=unk=`<|endoftext|>` (id 0), `add_bos_token` false: **no BOS is prepended** (ids for "The capital of France is" = `[510, 5347, 273, 6181, 310]`, same in llama.cpp).
- Consequence for the Pi engine: TriLM was trained with fp activations. Running it with the int8 activation quantiser is a numerical deviation. In llama.cpp the `TQ2_0` type does exactly that (q8_K activations, per-256 block) and still matches fp16 greedy output on 5 of 6 prompts and perplexity (below), so int8 activations are acceptable but not bit-exact to the fp model [V].

## 3. GGUF builds (host builder, outputs on FastDisk)

All under `/Volumes/FastDisk/ai/bitnet-baremetal/` (never in git). Env for every command:
```
B=/Volumes/FastDisk/ai/bitnet-baremetal
BN=/Users/antoniociolino/bitnet/BitNet
export PYTHONPATH=$BN/3rdparty/llama.cpp/gguf-py:$BN/utils     # system python has no gguf; utils for `convert`
```
venv: `$B/venv` (python 3.12, torch, transformers, numpy, safetensors, sentencepiece, gguf, pyarrow). HF downloads: `$B/hf/<model>/`. Perplexity text: `$B/data/wiki.test.raw` (wikitext-2-raw-v1 test).

1. bitnet_b1_58-large, I2_S, SiLU graph (**use this one**): `$B/gguf/bitnet_b1_58-large-i2_s.gguf` (270 MB: 168 I2_S tensors, F16 embedding, F32 norms)
   ```
   sed 's/MODEL_ARCH.BITNET_B158/MODEL_ARCH.BITNET/' $BN/utils/convert-hf-to-gguf-bitnet.py > $B/tools/convert-bitnet-silu.py
   cd $BN/utils && $B/venv/bin/python $B/tools/convert-bitnet-silu.py $B/hf/bitnet_b1_58-large --outtype i2_s --outfile $B/gguf/bitnet_b1_58-large-i2_s.gguf
   ```
   The stock converter output (ReLU^2 arch, wrong for this model) is kept as `bitnet_b1_58-large-relu2-WRONG-i2_s.gguf` for the record.
2. TriLM_560M: the BitNet converter's Llama path writes only F16 (no I2_S), so: F16 GGUF, then ternary with `llama-quantize` (TQ2_0, 2.06 bpw, 256-weight blocks, fp16 scale per block):
   ```
   cd $BN/utils && $B/venv/bin/python convert-hf-to-gguf-bitnet.py $B/hf/TriLM_560M_Unpacked --outtype f16 --outfile $B/gguf/TriLM_560M-f16.gguf
   $BN/build/bin/llama-quantize --token-embedding-type f16 --output-tensor-type f16 $B/gguf/TriLM_560M-f16.gguf $B/gguf/TriLM_560M-tq2_0.gguf TQ2_0
   ```
   Result `TriLM_560M-tq2_0.gguf` (373 MB: 168 TQ2_0, 2 F16, 49 F32). Without the two type flags the embedding becomes Q4_K/Q6_K. `llama-quantize` has no I2_S target. `tools/verify_ternary.py gguf` shows all TQ2_0 block scales identical within a tensor (all-zero blocks have scale 0) [V]. The FEAT-002 packer can instead take the ternary tensors directly from the HF safetensors (`{-s,0,s}`, fp16) if TQ2_0 decoding is unwanted.
3. Check: `python tools/verify_ternary.py gguf|hf FILE` (needs PYTHONPATH above).

Run commands (all with `$BN/build/bin`): `llama-completion -m F -p P -n 16 --temp 0 -s 1 -no-cnv -t 4 --no-display-prompt` (llama-cli is interactive; llama-completion is the non-interactive tool in this build; do not pass `--log-disable`, it also silences the output), `llama-eval-callback -m F -p P -n 1`, `llama-perplexity -m F -f $B/data/wiki.test.raw -c 512 --chunks 50 -t 6`, `llama-tokenize -m F -p P --ids`.

## 4. Reference numbers

Greedy 16 tokens, 6 prompts (`tools/ref_prompts.txt`), files `tests/ref/<model>-greedy.txt` (ids from `tools/ref_hf.py`, plus llama.cpp text and match flag):
- bitnet-large: llama.cpp I2_S matches the fp32 reference on 5/6 prompts. "The quick brown fox": ref ` jumps over the lazy dog.`, llama ` jumps down from the tree` (diverges at token 3, a near tie; cause unverified, suspected the int8 kernel vs fp32 dequant, or torch half-even rounding).
- TriLM: llama.cpp TQ2_0 matches the fp32 reference on 5/6 (prompt 5 differs: fp ` trots.`, TQ2_0 ` jumps out of the shadows`). The f16 GGUF matches all 6.
- Perplexity, wikitext-2 test, ctx 512, first 50 chunks, `llama-perplexity` (second half of each window scored): bitnet-large I2_S **11.7585 +/- 0.277**; TriLM F16 and TQ2_0 both **20.0416 +/- 0.509** (identical to 4 digits, unexplained, unverified). The fp32 `tools/ref_hf.py ppl` on the first 20 chunks gives 13.167 (bitnet-large) and 20.137 (TriLM) against llama.cpp running values 13.173 and 20.132 at chunk 20, so both agree within 0.05%. The ref_hf windows are a close approximation of llama-perplexity's, not identical.
- Layer-0 dumps (not committed): `$B/dumps/{large,trilm}-evalcb.txt` (llama-eval-callback, all layers, prompt "The capital of France is") and `$B/dumps/{large,trilm}-hf-layer0.npz` (ref_hf, per-op for layer 0, plus logits). Layer-0 op sums agree to ~0.3% (attn_norm -16.3230 vs -16.3230, Vcur 191.8025 vs 191.8026, attn_out -25.846 vs -25.820, l_out -79.169 vs -79.353). llama's `Qcur`/`Kcur` are pre-RoPE, ref_hf's are post-RoPE, so those two sums do not compare.

## 5. Notes for the engine (FEAT-002 onward)
- I2_S layout [V, bit-exact]: per tensor `n/4` bytes then fp32 scale then padding to 32 bytes; 128-weight blocks of 32 bytes, byte j of a block holds weights `j, j+32, j+64, j+96` at bit shifts 6,4,2,0; codes 0=-1, 1=0, 2=+1. Ours: 00=0, 01=+1, 11=-1 (repack required).
- The GGUF tensor shapes are reversed vs HF (`attn_q {1536,1536}`, `ffn_gate {1536,4096}` = in,out); HF rows = output features.
- Header facts the generic engine must carry: sub-LN flag, activation (silu both), act bits (8 vs fp), tied flag, tokenizer kind (sentencepiece vs gpt-neox BPE), BOS flag, head_dim (96 vs 64), vocab (32002 vs 50304).
## 6. Engine primitives (FEAT-003, `src/matvec.S`, `src/fmath.S`) [V under QEMU]
- Activation quantiser `quantize_act`: `s = 127 / max(absmax, 1e-5)`, `round half away from zero` (FCVTAS, the llama.cpp rule and `tools/ref_engine.py`), saturate to [-128, 127]. The earlier plan text said round-half-even (frintn/fcvtns); FCVTAS was chosen to match section 1 and ref_engine. Differs from torch only on exact .5 ties. Returned scale is the multiplier (x_q = round(x * s)); `ternary_matvec` computes `float(dot) * (wscale / s)`.
- `ternary_matvec` stride: `ceil(ceil(nblocks/4)*16 / 64) * 64`; only `ceil(nblocks/4)*16` bytes of each row are read. `int8_matvec`: `float(dot) * rowscale[r] / s`, int32 accumulation with smull/sadalp, scalar tail, reads exactly `cols` bytes per row.
- Float library tolerances (tested against host double results rounded to f32): expf rel <= 2e-7 on [-87.3, 88], 0 below -87.3; silu, softmax, rmsnorm <= 4e-7; dot_f32 <= 1e-6 on positive data; vec_mul/add/scale exact. rmsnorm uses fsqrt + fdiv. RoPE stays a host table (no sincos in assembly).

## KV cache precision experiment (host, fp32 reference)
`tools/ref_hf.py ppl --kvq N` quantises K (after RoPE) and V to N bits per token and per head (absmax, round half away from zero) and dequantises before attention, simulating an N-bit KV cache. Wikitext-2 test, second half of each window scored, same windows for every row. Logs: `$B/logs/kvq/`.

| model | window | chunks | fp32 KV | int8 KV | int4 KV |
|---|---|---|---|---|---|
| bitnet_b1_58-large | 512 | 20 | 13.1670 | 13.1715 (+0.03%) | 13.2229 (+0.4%) |
| TriLM 560M | 512 | 20 | 20.1369 | 20.1338 (-0.02%) | 20.3250 (+0.9%) |
| bitnet_b1_58-large | 2048 | 3 | 11.9997 | 12.0070 (+0.06%) | not run |

Conclusion: an int8 KV cache costs no measurable perplexity (differences are within noise, 3 to 20 chunks only); int4 costs 0.4 to 0.9%. Design decision for the engine: int8 K and V with one scale per token and head. Memory: BitNet large 73.7 KB/token (151 MB at 2048), TriLM 61.4 KB/token (126 MB at 2048). Not checked: greedy-token agreement with int8 KV, and the effect of the int8 Q.K product (queries stay fp in this experiment).
## 7. Engine results (FEAT-004, `src/engine.S`) [V under QEMU only]
Setup: one kernel built with `-DLLM_JOB` (`build/llm/kernel8.img`, 22,597 bytes) runs every model; QEMU 11.1.3 `-M raspi3b` (TCG) on an Apple M2 Pro host, model at `MODEL_BASE` via the loader device, job file at `RAM_END - 64 KB`. Commands: `make test-llm`; `tests/run-llmtests.sh --real` (bitnet) and `tests/run-llmtests.sh --real $B/TriLM_560M.bin tests/ref/TriLM_560M-greedy.txt`. UART logs: `$B/logs/engine-<model>.txt`.
- KV cache: int8 K (after RoPE) and V, one scale `127/max(absmax, 1e-5)` per token and kv head (quantize_act). Scores are `(q_f32 . k_int8) / s_k / sqrt(head_dim)` (float query, int8 key converted exactly; no int8 x int8 Q.K product), output `sum_t (p_t / s_v) * v_int8`. `tools/ref_engine.py` simulates exactly this (`--kvq 8`, default).
- Greedy tokens, 6 fixed prompts x 16 tokens, against the fp32 HF reference (`tests/ref/*-greedy.txt`):
  - bitnet_b1_58-large: **6/6 identical**, including "The quick brown fox" where llama.cpp I2_S diverges.
  - TriLM 560M: **5/6**. "The quick brown fox" diverges at generated token 1: engine 85, reference 1641 (near tie). `tools/ref_engine.py` on the same packed file gives 85 too (18.567 vs 18.483), with int8 KV and with fp32 KV (18.576 vs 18.532), so the engine is not the cause and neither is the KV cache: the int8 per-row embedding/head of the packed file (the HF model has fp16 embedding and head) moves this near tie. llama.cpp TQ2_0 also diverges on this prompt.
- Layer-0 check (first prompt, `LLM l=0` lines, sum and sum of squares of x after layer 0 per position): against `tools/ref_engine.py` on the same file the sum of squares agrees within 3.5e-7 (bitnet) and 7.0e-7 (TriLM) relative. Against the fp32 HF dumps (`$B/dumps/*-hf-layer0.npz`, `l_out-0`) within 0.05% to 0.75% (bitnet) and 0.08% to 0.47% (TriLM); that gap is the int8 embedding rows and fp32 latent weights in the HF reference, not the engine.
- Tiny models (`make test-llm`): max |top-5 logit error| 2e-6 to 1.5e-5 against ref_engine with logits up to ~75 (tolerance 1e-4 * max|logit|). The RoPE-pairing and dropped-residual mutations are detected.
- Speed under QEMU (TCG, not the Pi): bitnet_b1_58-large **1.73 tok/s** (int8 activations, ternary_matvec), TriLM 560M **0.29 tok/s** (float activations, `ternary_matvec_f32` with 16-lane masks, and a 50304 x 1280 float head). **Real-hardware speed is unmeasured.**
- Memory (QEMU run, header ctx 2048 fits, no clamp):

| model | file | heap start | heap free | KV bytes/token | KV at 2048 | scratch | heap high-water |
|---|---|---|---|---|---|---|---|
| bitnet_b1_58-large | 221,296,896 | 0x0DC00000 | 276 MiB | 76,800 | 157,286,400 | 229,440 | 157,515,840 |
| TriLM 560M | 241,487,552 | 0x0F000000 | 256 MiB | 65,280 | 133,693,440 | 283,136 | 133,976,576 |

  KV bytes/token = n_layers x (2 x kv_dim + 8 x n_kv_heads): bitnet 24 x (3072 + 128), TriLM 24 x (2560 + 160). The context clamp (`ENGINE ctx clamped`) is implemented but no test exercises it (a model that does not fit needs a RoPE table of ctx x head_dim x 4 bytes, too large for a quick test).
- Embedding/head int8 vs 4-bit decision data: int8 with per-row scale costs bitnet nothing on the greedy check (6/6) and flips one near tie on TriLM (5/6). Sizes at int8: bitnet tied embedding 49.2 MB; TriLM embedding + head 128.8 MB (4-bit would halve these). 4-bit was not built or measured; given the TriLM near tie at int8, keep int8 unless memory forces otherwise.
## 8. Tokenizer (FEAT-005, `src/tokenizer.S`) [V under QEMU]
- API: `tok_encode(text, len, out, max, flags)` (flags bit0 = prepend BOS when the header has one), `tok_decode(id, out, cap)`, `tok_decode_seq(ids, n, out, cap)`. Work memory is the `TOK_WORK` area `engine_init` carves from the heap (16384-byte texts since FEAT-004, 590 KB per slot arena). Code size 3,936 bytes of text.
- SentencePiece (bitnet_b1_58-large): per segment (text between added tokens) prepend U+2581, spaces to U+2581, UTF-8 characters, byte fallback `<0xNN>` for characters not in the vocabulary, greedy highest-score pair merge (leftmost on ties) by binary search of the concatenation. Every non-empty segment gets its own dummy prefix (HF does the same: `a</s>b` gives `[1, 263, 2, 289]`), the empty string gives `[1]`. Decode drops one leading space (HF decoder Strip).
- Byte-level BPE (TriLM, GPT-NeoX): added tokens first (the 23 runs of 2..24 spaces make `"hello  world"` = `[25521, 50276, 10186]`, the second space token swallowing the space before `world`), then the GPT-2 regex `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+` as a hand-written scanner, then lowest-rank pair merging (rank table keyed by token ids, binary search). TriLM has no BOS (`bos -1`).
- **Deviations**: \p{L}, \p{N}, \s exact only for ASCII. Beyond ASCII the scanner uses a range table (`cls_tab`: Latin-1 symbols and punctuation, U+0300-036F, U+2000-2BFF, CJK punctuation, private use, emoji U+1F000-1FAFF, some digits and spaces) and counts everything else as a letter, so rare scripts' punctuation/digits can split differently from the real Unicode categories. NFC normalisation (TriLM tokenizer.json) is not done; input must be NFC. Invalid UTF-8 is treated as single "other" bytes. `<pad>`/`</line>` and the `[PADnnnnn]` tokens of TriLM never come from text except literally. Merge priority uses GGUF scores (SentencePiece) rather than tokenizer.json merge ranks; all prompts agree.
- Test: `tests/ref/tokenizer-prompts.txt` (39 prompts: empty, one and several spaces, 30 spaces, unicode, emoji, digits, newlines, a 50-character word, contractions, specials as literals, Greek/Cyrillic/CJK). HF `tokenizers` ids for both real tokenizers are in `tests/ref/tokenizer-<model>.txt` (`tools/ref_tokenizer.py hf`). `tools/ref_tokenizer.py check` shows the independent Python implementation on the blob equal to HF on all 39 prompts for both models; it generates the expected ids for the tiny vocabularies (tiny-base = SentencePiece with 41 pieces and byte fallback, tiny-nosubln = BPE with 25 merges, two added space tokens). `tests/run-llmtests.sh` runs the QEMU kernel on each, compares ids and `decode(encode(x)) == x` (prompts holding special-token literals compare ids only).
- Result: 39/39 prompts identical to HF for bitnet_b1_58-large and TriLM_560M (ids and round trip), and for both tiny vocabularies. Mutation `-DTOK_MUTATE` (merge priority reversed) is detected on both tiny vocabularies. `tests/run-llmtests.sh --tok` runs only the tokenizer on the real models.
## 9. Prompt loop (FEAT-006, `src/chat.S`) [V under QEMU]
- Model kinds: bitnet_b1_58-large and TriLM 560M/830M are continuation (base) models; the loop does not make them chat models. Instruct models (Falcon-E-1B-Instruct, section 11) take the template path of the loop (header `H_CHAT` 1).
- Behaviour: see README "Prompt loop". Per turn: encode (BOS only at position 0), feed the prompt tokens, greedy generation (cap 64, or `-DCHAT_MAXGEN`) with the reply rules, eos not printed or fed, other tokens decoded with `tok_decode` (no leading-space strip, unlike `tok_decode_seq`) and fed back. Reset rule: at `pos == ctx` print `ctx full, reset`, `engine_init`, continue at position 0 (the rest of the prompt or the pending generated token survives, older context is lost). `engine_init` is the reset because `engine_reset` leaves the engine not ready.
- Reply rules: before every argmax a repetition penalty of 1.1 is applied to each distinct token among the last 64 context tokens (logit / 1.1 if positive, logit * 1.1 otherwise, llama.cpp's rule); the reply stops after the first sentence (once a printed token ends in `.`, `!` or `?`, a following token that starts with a space ends the reply) or at a newline once text has been printed, and the stopping token is neither printed nor fed; 64 tokens (`CHAT_MAXGEN`) remain a hard cap; eos ends the reply. `/clear` on its own line empties the context (KV cache, position, penalty history) and prints `context cleared` and `ctx=0/N`. Experiment flags: `-DCHAT_NOPEN` (no penalty), `-DCHAT_NOSTOP` (no sentence stop). Added after FEAT-006 at the user's request (commits 9f74365, 4198ca9, fc87c00).
- Test results (QEMU, as first built, plain greedy; current tests compare against the `tools/chat_test.py` simulation with the rules above): tiny-base (SentencePiece) and tiny-nosubln (BPE, float activations) two turns each, tiny-smallctx (ctx 24) four turns with one reset, model-less kernel skips the loop: prompt ids, generated ids, printed bytes and `ctx=P/N` all equal the host simulation. Real models, one turn of 4 tokens each, greedy ids equal `tools/ref_engine.py` on the packed file: bitnet_b1_58-large `The capital of France is` -> ` Paris. It is` (ctx=10/2048, about 20 s wall including the 221 MB load), TriLM_560M (ctx=9/2048, about 40 s).
- Not verified: real hardware (UART RX, 115200 baud assumes the 48 MHz UART clock), terminals that send CR LF (the LF gives one empty line, which is skipped), characters above 126 in the input (ignored, so UTF-8 input cannot be typed), line editing beyond Backspace/DEL. The PL011 FIFO is polled with no flow control; text pasted faster than a turn is consumed may overflow the 16-byte FIFO on hardware (QEMU applies back-pressure).

## 10. TriLM 830M (third check model) [V under QEMU only]
- Llama, 24 layers, hidden 1536, MLP 4096, 24 heads MHA (head_dim 64), vocab 50304, untied head, ctx 2048, same tokenizer as the 560M (ids identical on all 39 prompts). Packed file 327,863,488 bytes. HF fp32 vs llama.cpp F16/TQ2_0 greedy 6/6; wikitext-2 ctx 512 ppl 17.54 (50 chunks, llama.cpp), 17.78 (fp32 HF, 20 chunks).
- The generic engine ran it with no code change; only `MODEL_MAX` rose from 256 MB to 336 MB (src/model.inc; `faulttest` 4 now executes at 0x1C000000). Engine greedy 5/6 vs the fp32 reference, the miss a near tie from the int8 embedding/head (ref_engine agrees with the engine). Memory numbers: docs/size-report.md. ctx 2048 fits with 21.5 MB to spare, so int8 embedding/head stays.
- Clamp path tested: `make test-llm` case `ctx_clamp` loads tiny-bigctx (ctx 16384) at 0x1EC00000 with 2 MB of heap; the engine prints `ENGINE ctx clamped`, picks ctx 5871 (largest that fits, within 448 bytes of RAM_END), and the tokens and logits match the reference.
- Viable in-between choice: yes under QEMU (fits at full ctx; 0.19 tok/s vs 0.29 for the 560M). Unverified: real hardware, firmware `initramfs` size limit for a 313 MiB file (likely above the limit seen for ~170-250 MB; fallback is the linked mode), real speed.
## 11. Falcon-E-1B-Instruct (instruct model) [V under QEMU only]
- Model: `tiiuae/Falcon-E-1B-Instruct` (Llama architecture with BitNet quantisation, revision `main` is the packed checkpoint, `bfloat16` the dequantised ground truth). 24 layers, hidden 2048, MLP 9216, 16 heads with 2 kv heads, head_dim 128, vocab 32768, rope_theta 1e6, eps 1e-5, untied embedding and head, bos 1 in the config but the chat template renders no BOS, eos 11 (`<|end_of_text|>`), stop id 228 (`<|im_end|>`). License: TII Falcon LLM License (see the license link on https://huggingface.co/tiiuae/Falcon-E-1B-Instruct). The weights are not redistributed in git; only the packer and tests are.
- BitLinear facts (FEAT-001, measured): per-tensor weight scale, effective weight = code / `weight_scale` (stored scale s = 1/weight_scale, 5.03..63.0); the packed U8 weight holds 4 codes per byte with code = field - 1, field i = output row i x (out/4) + r, so the packer reorders rows. codes x scale equal the bf16 revision on all 168 tensors (max deviation 4.6e-4). Activations: int8 per token, scale 127 / max(|x|, 1e-5), round half to even, clamp [-128, 127]; the engine and `ref_engine` round half away from zero (kept; ties in float are rare). No sub-norms and no norm inside BitLinear. Embedding and `lm_head` are bf16.
- INT4 embedding and head (group 64): int8 would need a file of about 530 MB, more than the 496 MB of RAM. Study on the host (teacher-forced vs fp32): group 64 chat mismatches 0 0 0 2 1 over 5 answers, perplexity 11.2186 to 11.2764 (+0.058; int8 +0.035, group 32 +0.051, group 128 +0.047), max logit delta 1.77. All remaining mismatches are near ties after the first sentence. Format: `docs/model-format.md` (TT_INT4, `T_GROUP`).
- Repetition penalty: kept at 1.1 for instruct (FEAT-001). It changed 2 of 5 answers, only after the first sentence (`2 + 2` no longer ends by itself); no answer got worse. Template tokens are in the 64-token history.
- Tokenizer (kind 2): the Falcon pre-tokeniser is not the GPT-2 regex (punctuation split, a letter/number regex, single digits, then byte-level). Ids equal HF on 74/74 prompts plus a 151-string fuzz; deviations as for kinds 0/1 (non-ASCII letters all count as lower case, U+0300-036F as symbols, no NFC; header of `src/tokenizer.S`). `<|im_start|>`/`<|im_end|>` are control tokens (decode to nothing).
- Prompt loop for instruct models: see README "Prompt loop" and the header of `src/chat.S`. Template text is stored in the model file (`H_TMPL`), not in the code.
- Engine results (QEMU, 0.94 to 0.95 tok/s): greedy vs the fp32 HF reference 3/6 identical (France, def fib, quick brown fox); misses 'Once upon a time' (first diff at token 4, margin 0.15 logits), '1 + 1 =' (token 5, 0.35), 'Water boils at' (token 11, 0.13). `ref_engine` on the packed file equals the engine on 6/6 prompts, so the misses come from quantisation (the INT4 embedding/head was not isolated from activation and KV quantisation). Layer-wise the engine matches `ref_engine` to 5.8e-6 relative sum of squares through layer 10 and 1.9e-3 to 1.9e-2 from layer 11 to 23 (float order and a single int8 flip), yet the greedy ids agree.
- Chat check (`tests/run-llmtests.sh --chat Falcon-E-1B-Instruct.bin`): two turns 'What is the capital of France?' and 'What is its population?', 24 tokens max. Turn 0 equals the host simulation (16 prompt ids = the HF template ids, 7 reply ids + the stop id = `tests/ref/Falcon-E-1B-Instruct-chat-pen.txt`). Turn 1 differs from the simulation in one token: at generated token 17 the kernel picks id 546 (digit '7') and the simulation 540 ('1'); the simulated logits are 17.345 against 17.302 (margin 0.042, a near tie), all other 20 ids identical. Kernel reply: `As of 2023, the population of France is approximately 67 million people.` Context from turn 0 was used (it answered about France).
- Interactive transcript (`scripts/run-chat.sh Falcon-E-1B-Instruct.bin` through a pty, default build, `/Volumes/FastDisk/ai/bitnet-baremetal/logs/falcon-chat-transcript.txt`):
```
ctx=0/2048
> What is the capital of France?
The capital of France is Paris.
ctx=24/2048
> And of Italy?
The capital of Italy is Rome.
ctx=46/2048
> /clear
context cleared
ctx=0/2048
> What is 2 + 2?
The sum of 2 and 2 is **4**. This is a basic arithmetic operation where you add the two numbers together.

\[
2 + 2 = 4
\]

So, the answer is **4**.
ctx=70/2048
```
- Re-run on the 4-core kernel (stage D, `scripts/run-chat.sh Falcon-E-1B-Instruct.bin` driven over pipes, same four lines): the transcript above is reproduced exactly (answers, `ctx=24/46/0/70`). Reply times under QEMU: 8 s, 7 s, 23 s for the 2 + 2 answer. Idle at the `> ` prompt QEMU used 0.0% host CPU (two `ps` samples).
- Slow tier on 4 cores (`make test-llm-real`, 364 s wall for all four models, three at a time): Falcon greedy 3/6 (same three prompts as before: 'Once upon a time', '1 + 1 =', 'Water boils at' differ), tokenizer 74/74, chat two turns PASS with one `NEARTIE turn 1 step 16 margin 0.0426` (the known 0.042 tie), so the 0.1 margin tolerated only that tie and no flip above 0.1 occurred. 1 core vs 4 cores on the real Falcon model: the engine log of the slow job is byte-identical apart from `LLM time` (`tools/llm_test.py same-output`), four equal row counters of 18,899,104. Speed under QEMU: 0.95 tok/s on 1 core (20.1 to 21.1 s for 20 forwards), about 2.0 tok/s on 4 cores (9.3 to 10.7 s).
  The first answer's ids equal the HF reference (with and without penalty). The `2 + 2` answer equals `Falcon-E-1B-Instruct-chat-pen.txt` text for all 48 reference tokens and then stops at `<|im_end|>`. 'And of Italy?' is answered with the earlier turn in context.
- Memory: docs/size-report.md. 8.8 MiB of heap remain at ctx 2048; the ctx could be reduced (header ctx) if a larger scratch is ever needed.
- Traps found: the Falcon packed checkpoint stores rows interleaved (see above); chat template has no BOS although the config has bos 1; eos list is [11, 228] and 228 must stop the reply and be kept in the context; the default build directory can hold stale objects after restoring a source with `cp` (use `make clean`).
- Not verified: real hardware; firmware `initramfs` limit for a 453 MiB file (likely above the limit, fallbacks: linked mode or a smaller model); real tokens per second; `gpu_mem=16` with this memory use; UART RX.
- (Superseded by the stage D slow-tier run above, all four models.) After FEAT-005 the `--real` greedy check and the `--chat` continuation check were re-run only for bitnet (6/6) and Falcon (3/6), and `--tok` for all four models. TriLM 560M and 830M `--real` (expected 5/6 each) and the bitnet `--chat` run were skipped at the user's request; `src/engine.S` and the tokenizer were not changed in this FEAT, and the continuation chat cases in `make test-llm` passed on the new `chat.S`.

## 11. Candidate: Oxen.ai instruct fine-tune of bitnet_b1_58-large (host test only, not packed)
- Source: `imi2/oxenai_1bitLLM_bitnet_b1_58-large-instruct-v2-gguf` (third-party GGUF repack, Sept 2024; README points to oxen.ai/ox/BitNet `bitnet_b1_58-large-instruct_v2`). 728M params, GGUF arch `bitnet`, ctx 2048, TQ2_0 file 275,069,632 B, no chat template in the GGUF, license not stated. Same architecture as bitnet_b1_58-large, so it should pack and run in the engine with little or no change (not tried).
- Prompt format found by probing: `Person: <question>\nBessie:`; the model ends answers with the ox emoji (U+1F402) and then repeats it, so that is the stop marker.
- Greedy answers in the local BitNet build (llama-completion, --temp 0), 10 questions: correct 5/10 (capital of France, capital of Italy, Romeo and Juliet, largest planet, bees make honey); wrong 5/10 (repeats "Name the three primary colors", "2 + 2 is the same as 3 + 3", "Say hello in English" then rambles, "A spider has 2 legs", tavern name "'Tavern'"). Falcon-E-1B-Instruct answered all five shared questions correctly.
- Verdict: it does answer in a chat-like format at about half Falcon's memory, but at about half the accuracy on simple questions. Not adopted.
## 12. Conventional models: INT8 weights, float activations (FEAT-002 of the Pi 5 port) [V under QEMU, tiny models]
- Design: layer matmul tensors of a non-ternary model are INT8 with one f32 scale per row (`max|row|/127`, the same packing as the embedding). The activations stay float (`act_bits 0`, the path TriLM already uses). `int8_matvec_f32` in `src/matvec.S` computes `out[r] = rscale[r] * sum_i w[r,i] * x[i]`: it widens 16 weights at a time (`sxtl`, `scvtf`) and accumulates with `fmla` in four vector accumulators. It needs no dot-product instructions, so the Cortex-A53 of the Zero 2 W and the Cortex-A76 of the Pi 5 run the same code. It reads exactly `cols` weights and `cols` floats per row (scalar tail), so nothing past the row is touched (guard-page tests).
- Why not W8A8: per-token absmax quantisation of the activations to int8 is part of BitNet training. A model trained without it loses accuracy when its activations are quantised, and outliers in the activations make that worse. Keeping the activations float costs memory bandwidth for the weights only (1 byte per weight against 0.25 for ternary) and avoids the accuracy question. Speed, not accuracy, is the price: a 1.1B model reads about 1 GB per token, against 0.45 GB for Falcon-E-1B.
- Accuracy expectation: per-row int8 weights are close to lossless for this size. Host check: `tools/ref_engine.py` on the packed TinyLlama file gives the same 6 greedy tokens as the HF fp32 model for the prompt `<s> The capital of France is` (`Paris.\n\n2.`). Engine on TinyLlama under QEMU: FEAT-003. The KV cache is still int8 (docs above), which is the only other approximation.
- Target model: `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (Llama architecture, 22 layers, hidden 2048, ffn 5632, 32 heads with 4 kv heads, head_dim 64, vocab 32000, untied, rope_theta 10000). Packed with `--quant int8 --arch llama --instruct zephyr`: 1,103,322,496 bytes (1052 MiB). It does not fit the Zero 2 W (MODEL_MAX 464 MiB), it fits the Pi 5 build (MODEL_MAX 1.5 GiB). `model_check` accepts it on QEMU virt.
- Tokenizer: the packer read `tokenizer.model` with sentencepiece (`--spm`) because the local llama.cpp `convert_hf_to_gguf.py` does not run with its own `gguf-py` (missing `Keys.General.DATASETS`, `GGUFWriter.add_version`). The pieces, scores and token types are the ones the GGUF converter would write. The `--gguf` route stays supported in the packer but was not used for this file.
- Zephyr chat template (stored in the model file): user turn `<|user|>\n` + text + `</s>\n<|assistant|>\n`, separator `\n`, system turn `<|system|>\n` + prompt + `</s>\n`, stop id = eos (2).
- Tests: tiny variants `llama`, `llamaodd` (cols % 16 == 0, not % 64) and `llamainst` in `tools/gen_tiny_model.py`; engine job against `ref_engine` (top-5 within 1e-4 x max|ref|), 1-core equals 4-core, chat loop incl. the zephyr template; `-DENGINE_MUTATE=4` (row scales read one row late) and `-DSMP_MUTATE` on the INT8 job must fail; 11 unit cases of `int8_matvec_f32` in `src/llmtests.S`, exact against an integer reference.
## 13. Qwen architecture and tokenizer (FEAT-001 of pi5-qwen-coder) [V under QEMU, tiny models and the Qwen2.5-Coder-0.5B-Instruct tokenizer]
- Engine: `FLAG_QKVBIAS` adds the f32 biases to q, k and v after the projection (Qwen2.5); `FLAG_QKNORM` applies an RMSNorm with a shared head_dim weight to every q head and kv head before RoPE (Qwen3, `n_heads * head_dim` may differ from hidden; the q dim must be a multiple of 16). The per-layer tensor pointer table is 32 roles wide. `-DENGINE_MUTATE=5` (no bias) and `=6` (no qk-norm) fail the tiny `qwen2` and `qwen3` jobs.
- Tokenizer kind 3: the Qwen2 regex `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+` in `qwen_pretoken`, classes from the shared `tk_cls` table (exact for ASCII, a small range table beyond). `tools/ref_tokenizer.py` mirrors it with the `regex` module and equals HF `tokenizers` on all 45 prompts of `tests/ref/tokenizer-prompts-qwen.txt` for the Qwen2.5-Coder-0.5B file; the assembly equals the HF ids on the same file under QEMU (`tests/run-llmtests.sh --tok FILE tests/ref/tokenizer-Qwen2.5-Coder.txt`). Qwen2.5-Coder-7B-Instruct and Qwen3-4B give identical ids (same vocabulary and pre-tokenizer), so `tests/ref/tokenizer-Qwen3.txt` is a copy. Known deviations, none seen on the prompt set (code, digits, contractions, tabs, CRLF, FIM and ChatML literals, accents, CJK, emoji, Arabic): HF applies an NFC normaliser (input must already be NFC), and non-ASCII classes outside the small table count as letters.
- Packer: `pack_model.py --arch qwen2|qwen3 [--layers int8|int4g64] [--embed int4g64|int8] [--instruct chatml | --fim] [--name N] [--ctx 4096] [--pad-2mb]`. Reads sharded safetensors one tensor at a time. The tokenizer has 151,665 entries, the embedding 151,936 rows: the rest are `<|unused_N|>` filler. Check on Qwen2.5-Coder-0.5B-Instruct (INT8 layers, INT4 embedding, tied, 424 MiB): `ref_engine.py` on the packed file gives the same top-2 as HF fp32 on a code prompt (logit correlation 0.9915). 4-bit layer files set `FLAG_QACT`; the engine runs them since FEAT-002 (section 14).
## 14. 4-bit layers, sdot kernels and batched prefill (FEAT-002 of pi5-qwen-coder) [V under QEMU, tiny models]
- Format: `FLAG_QACT` (flags bit5) with act_bits 0. Every layer matmul tensor is TT_INT4, group 64 along the row (scale = max|group|/7, codes -7..7, `pack_model.py --layers int4g64`), cols a multiple of 64 (`engine_init` fails with 1 otherwise; tiny-i4bad has hidden 80). The INT4 head uses the same kernel when its group is 64 and hidden is a multiple of 64 (Qwen); otherwise (Falcon, group-16/32 tiny files) it stays on `dot_f32_i4`. Falcon (act_bits 8, ternary layers) and TinyLlama (INT8 layers, float activations) run exactly the code they ran before, apart from the ternary kernel rewrite, which gives the same integers.
- Activations (`quantize_act_g64`, src/dotprod.S): per token and group of 64, amax = max(max|x|, 1e-20), inv = 127/amax, q = clamp(round-half-even(x * inv)) (`fcvtns`), scale = amax/127. Quantised once per sublayer input (`prep_act`) and shared by q/k/v and by gate/up.
- Dot (`i4_dot_g64`): weights unpacked with `shl #4; sshr #4` (low nibble) and `sshr #4` (high nibble), activations split into even and odd elements with `ld2`, four `sdot` per group. Lane j of the int32x4 holds elements 32c + 8j .. 32c + 8j + 7 of both 32-element chunks c. Per group `acc[j] += float(lane j) * (a_scale * w_scale)` with separate fmul and fadd, result `(acc0 + acc1) + (acc2 + acc3)`. `tools/ref_engine.py` (`quant_g64`, `i4_dot_g64`) does the same arithmetic in the same order, so tiny-qwen2i4 matches with logit error 0. Accuracy cost: RTN 4-bit weights and 8-bit group activations cost a little accuracy, not context length (the KV cache is int8 either way); the host probe on the 7B coder is a later FEAT.
- Ternary kernels on the A76: `ternary_dot_i8` builds {-1, 0, +1} with cmgt/cmlt and one `sdot` per 16 bytes; `ternary_dot_packed2` expands 2-bit codes with `tbl` from {0, +1, 0, -1} (reserved code 10 stays 0) and `sdot`. Same API, same integers, same read bounds; the 121 kernel cases in main.S pass unchanged. i8mm is not used (the A76 lacks it).
- Batched prefill: `engine_prefill(tokens, n, pos0)` runs chunks of PF_B = 8 tokens. Per layer: norms and activation quantisation per token, then one batched matmul per tensor (`i4mm_job` for INT4 layers and `tmm_job` for ternary act_bits-8 layers: each weight group is loaded once for all tokens of the chunk; float-activation layers call the single-vector kernel per token), then per token in order bias, q/k-norm, RoPE, KV store and attention (`attn_job`, causal over the cache). The result equals `engine_forward` token by token bit for bit (test: lengths 1, 7, 8, 9, 17 on six tiny models, 4 cores and -DSINGLE_CORE). The prompt loop feeds every turn text through it; generation stays per token. Scratch: PF_B x (hidden, max dim, q, k, v, att, tmp, ffn x 2) floats plus the int8 vectors and their scales, carved in `engine_init`.
- Tests: self-test 15 cases (`t_dotprod` in src/llmtests.S: quantiser random/ties/zero group/guard, i4 dot random/extremes/guard/ngroups 0, i4 mm nb 1/3/8 and ternary mm equal single calls); `make test-llm` engine-qwen2i4, engine-llamai4 (ref and 1c == 4c), prefill (six models), i4bad, `-DDOT_MUTATE=1` (ternary udot, i4 high nibble dropped: self-test fails) and `=2` (prefill positions off by one: prefill check fails).
- /bench rows `ternary sdot` and `i4 sdot` (L1 and DRAM, 1 and 4 cores). Under QEMU virt on the M2 (emulation, says nothing about the Pi; only relative to each other): ternary sdot L1 260 / 1040 MB/s, i4 sdot L1 370 / 778 MB/s, DRAM 247 / 882 and 355 / 720 MB/s (packed weight bytes, 1 / 4 cores). Real Pi 5 numbers: unverified, run `/bench` on the board.
## 15. Packed Qwen and Falcon-Coder files (FEAT-005 of pi5-qwen-coder) [V under QEMU only, not on a Pi 5]
Provenance, read from each Hugging Face model card and repository when downloaded (2026-11-29). Weights are not in git; files are on `/Volumes/FastDisk/ai/bitnet-baremetal/`, and the HF downloads were deleted after packing (only the config and tokenizer files remain under `hf/`).

| File | Source repo | Maker | Licence (model card) | Released | Packer flags | Bytes (padded) |
|---|---|---|---|---|---|---|
| `Qwen2.5-Coder-7B.bin` (`coder`) | Qwen/Qwen2.5-Coder-7B (base) | Alibaba Cloud, Qwen team | Apache 2.0 | Sep 2024 (repo 2024-09-16) | `--arch qwen2 --layers int4g64 --fim --name coder --pad-2mb` | 4,294,967,296 |
| `Qwen3-4B-Instruct-2507.bin` (`chat`) | Qwen/Qwen3-4B-Instruct-2507 | Alibaba Cloud, Qwen team | Apache 2.0 | Jul/Aug 2025 (repo 2025-08-05) | `--arch qwen3 --layers int4g64 --instruct chatml --name chat --pad-2mb` | 2,273,312,768 |
| `Qwen2.5-Coder-1.5B.bin` (`coder`) | Qwen/Qwen2.5-Coder-1.5B (base) | Alibaba Cloud, Qwen team | Apache 2.0 | Sep 2024 (repo 2024-09-18) | as the 7B | 878,706,688 |
| `Qwen2.5-Coder-0.5B.bin` (`coder05`) | Qwen/Qwen2.5-Coder-0.5B (base) | Alibaba Cloud, Qwen team | Apache 2.0 | Nov 2024 (repo 2024-11-08) | as the 7B, `--name coder05` | 287,309,824 |
| `Qwen3-1.7B.bin` (`chat`) | Qwen/Qwen3-1.7B | Alibaba Cloud, Qwen team | Apache 2.0 | Apr 2025 (repo 2025-04-27) | as the 4B | 979,369,984 |
| `Falcon-Coder-3B.bin` (`coder`) | anthonylee991/falcon-coder-3b | community fine-tune (onebitllms) of tiiuae/Falcon-E-3B-Instruct | card says Apache 2.0; the base model is under the TII Falcon licence, so treat it as TII Falcon licence terms | repo 2026-07-03 | `latents_to_falcon.py`, then `--quant falcon --instruct chatml --system '' --ctx 4096 --name coder --pad-2mb` | 809,500,672 |

- Qwen2.5-Coder-3B is under the Qwen Research licence (non-commercial); it is packed only if the user agrees.
- The Qwen files use ctx 4096 (packer default). KV per token: 7B 28 layers x 2 x 4 kv heads x 128 = 28,672 B (115.5 MiB at 4096); Qwen3-4B 36 x 2 x 8 x 128 = 73,728 B (288 MiB at 4096).
- Falcon-Coder-3B ships BF16 latent weights. `tools/latents_to_falcon.py` applies the training rule (per matrix s = mean|W|, code = clip(round(W/s), -1, 1)), the same as `~/bitnet/BitNet-tl1/work/falcon-coder/ternarize_latents.py`, and writes the Falcon-E packed layout directly, so no 6 GB ternary bf16 copy is needed. Zero fraction 39.9% (min 32.2%, max 54.3%), inside the 35-42% band of correctly packed BitNet models; the TQ1_0/TQ2_0 uploads had 90-93%. `tools/ternary_probe.py --modes tern+a8` on the latents answers all six check questions sensibly (Paris; red, blue, yellow; 4; Shakespeare; 8 legs). Its tokenizer.json equals Falcon-E-3B-Instruct's (same md5), so `tests/ref/tokenizer-Falcon-Coder-3B.txt` is a copy.
- QEMU loads files over 2 GiB in 1 GiB pieces (`tools/qemu_load.py`): QEMU's loader reads a file with one `read()`, which macOS rejects above 2 GiB. The pieces are cached in `/Volumes/FastDisk/ai/bitnet-baremetal/qemu-pieces` (`tools/qemu_load.py --clean` deletes them). The firmware on the board has no such limit as far as known (unverified for a 6.4 GB chain).
## 16. 4-bit accuracy (host probe, `tools/qwen_probe.py`)
Packed weights (RTN, group 64, scale = max|group|/7) against the checkpoint's bf16 weights, both run in fp32 on the host, 20 code prompts (Python, C, JS, Go, Rust, SQL, shell, HTML), 626 positions. Activations stay float, so this is the weight quantisation only; the kernel's int8 activations are checked exactly by `tools/ref_engine.py`.

| Model | Top-1 agreement | bf16 top-1 in packed top-5 | Last position equal | Mean KL (nats) |
|---|---|---|---|---|
| Qwen2.5-Coder-7B | 90.42% | 99.84% | 19/20 | 0.038 |
| Qwen3-4B-Instruct-2507 | 91.85% | 99.20% | 18/20 | 0.127 |
| Qwen3-1.7B | 88.50% | 96.49% | 16/20 | 0.171 |
| Qwen2.5-Coder-1.5B | 86.10% | 96.65% | 18/20 | 0.224 |
| Qwen2.5-Coder-0.5B | 82.59% | 95.69% | 16/20 | 0.429 |

4-bit costs a little accuracy, not context length: the KV cache is int8 regardless of the weight format, and the context is set by the header (4096) and the 1 GiB above the model window. Larger models lose less (the 7B's KL is a tenth of the 0.5B's). Most top-1 differences are near ties where the bf16 choice stays in the top 5.

Engine top-2 margin at each greedy miss (measured with the kernel itself under QEMU virt: a job feeds prompt + the reference tokens before the miss and prints the engine's top-5 logits, `LLM top5`; logs `margin-<model>.txt` on FastDisk). Miss = first token where the engine differs from `ref_engine.py` on the packed file:
| Model | Prompt, position | Engine top-1 vs the reference's token (engine logits) | Engine margin |
|---|---|---|---|
| Qwen2.5-Coder-7B | 4, token 4 | 17693 (16.535) vs 1752 (16.466) | 0.069 (ref_engine: 0.027 the other way) |
| Qwen3-4B-Instruct-2507 | 5, token 5 | 6388 (11.614) vs 671 (11.585) | 0.030 (ref_engine: 0.19) |
| Qwen2.5-Coder-1.5B | 5, token 7 | 671 (21.709) vs 198 (21.520) | 0.190 |
| Qwen3-1.7B | 5, token 4 | 198 (23.256) vs 271 (23.213) | 0.043 |
| Qwen2.5-Coder-0.5B | 1, token 11 | 624 (21.102) vs 13 (21.047) | 0.055 |
| Qwen2.5-Coder-0.5B | 4, token 15 | 13 (18.556) vs 624 (18.252) | 0.305 |
| Qwen2.5-Coder-0.5B | 5, token 5 | 495 (16.506) vs 753 (16.290) | 0.216 |
In every case the reference's token is the engine's runner-up, and the gap is 0.03-0.31 logits on logits of 11-23 (0.1%-1.7%). The engine's own margin on the 7B (0.069) and 4B (0.030) differs from the reference's, which is the float-order effect itself: both sides see a near tie, they break it differently. The 0.5B's gaps are larger than the 0.04-0.18 quoted before, so its minimum of 3 stays a statement about a flat model, not only about ties.
