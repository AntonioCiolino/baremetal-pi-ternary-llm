# User notes (read before FEAT-001 and FEAT-002; later features follow the file format)

The local BitNet build is the model BUILDER, not only a reference runner. We build the
ternary model with it, then convert the result into our own `model.bin` for the Pi.

Pipeline (host side only, never runs on the Pi):
1. HF checkpoint (1bitLLM/bitnet_b1_58-large, later SpectraSuite/TriLM_560M_Unpacked)
   -> GGUF with the BitNet build's own conversion and quantization (setup_env.py,
   utils/convert-*.py, llama-quantize; I2_S for BitNet, TQ2_0 or the converter's ternary
   type for TriLM). It must produce a GGUF that really holds ternary weights and run
   correctly in llama-cli, llama-eval-callback and llama-perplexity first.
2. GGUF -> our model.bin (FEAT-002 packer). Read the GGUF with the gguf-py reader in
   /Users/antoniociolino/bitnet/BitNet/3rdparty/llama.cpp/gguf-py (system python has no
   `gguf` module; use PYTHONPATH). The GGUF supplies hyperparameters, tokenizer
   vocab/merges, norm weights, embedding, ternary weights and scales.
3. model.bin is used by the assembly engine and checked against the GGUF reference.

Known layout facts (read from /Users/antoniociolino/bitnet/BitNet/src/ggml-bitnet-mad.cpp,
quantize_i2_s; verify against the real file, do not trust this note blindly):
- I2_S code values: 0 = -1, 1 = 0, 2 = +1. Ours (src/ternary.S): 00 = 0, 01 = +1, 11 = -1.
- I2_S groups 128 weights into 32 bytes; byte (i%32) of a 128-block holds weights
  i%32 + 32*k in bit positions 6,4,2,0 for k = 0..3. Ours: 64 weights per 16 bytes in
  four 16-weight blocks, weight i of block k in bits [2k+1:2k] of byte i.
- I2_S stores ONE float scale per tensor after the data (n/4 bytes of data, then the
  float; the tensor is padded to 32 bytes). The quantizer takes the first nonzero weight
  magnitude as the scale, so it is only valid if the source weights are already exactly
  ternary times one scale. The converter must CHECK that every tensor really contains
  only {-s, 0, +s} and fail loudly otherwise.
- The BitNet build at /Users/antoniociolino/bitnet/BitNet is Release, I2_S works
  (llama-bench on models/ggml-model-i2_s.gguf: 74 tok/s tg on the Mac, BLAS backend),
  BITNET_ARM_TL1 is OFF there; /Users/antoniociolino/bitnet/BitNet-tl1 has TL1 ON. Its
  Mac kernel uses sdot (vdotq_s32) and needs DOTPROD; the Cortex-A53 has no sdot, so the
  Pi kernel stays our mask-based one. Same integer results, so the Mac build is a valid
  numerical reference.
- Not yet verified: that bitnet_b1_58-large and TriLM convert and run in this build. If a
  conversion fails, record the blocker and fall back to the model's own PyTorch reference
  code (transformers) for reference numbers; llm.asm (github.com/alesha-pro/llm.asm) is
  an algorithm reference only (x86, Qwen3 Q8_0).
- Multiplies are not zero everywhere: only the ternary weight x activation products are
  multiply-free. Scales, activation quantisation, norms, RoPE, attention (Q.K and P.V),
  SwiGLU gate product, and an int8 embedding/head need multiplies (A53: smlal, no sdot).

## KV cache: int8, decided with measurements (added after FEAT-003)
Decision: store K (after RoPE) and V as int8 with one scale per token and per head
(absmax, round half away from zero). Do not build an fp16 KV cache.
Proof (host fp32 reference, tools/ref_hf.py ppl --kvq N, committed a61d97c; table and
logs in docs/model-notes.md and /Volumes/FastDisk/ai/bitnet-baremetal/logs/kvq/):
- bitnet_b1_58-large, ctx 512, 20 chunks: fp32 KV 13.1670, int8 13.1715 (+0.03%), int4 13.2229 (+0.4%)
- TriLM 560M, ctx 512, 20 chunks: fp32 KV 20.1369, int8 20.1338 (-0.02%), int4 20.3250 (+0.9%)
- bitnet_b1_58-large, ctx 2048, 3 chunks: fp32 KV 11.9997, int8 12.0070 (+0.06%)
Sizes: BitNet large 73.7 KB/token (151 MB at 2048), TriLM 61.4 KB/token (126 MB at 2048);
fp16 would be 302 MB / 252 MB and does not fit.
Heap: start it right after the real end of the model (header total size, rounded up to
2 MB), not at MODEL_BASE + MODEL_MAX. With the 221 MB BitNet file that leaves about
267 MB of heap (TriLM 241 MB file: about 247 MB), enough for the int8 KV cache at the
full 2048 context plus scratch. mmu.S must then map the model region read-only only up to
the real file end (read the header size before the MMU is on) and the rest as RW heap;
keep make test-faults and make test-model green (update the fault test addresses).
Not yet verified (FEAT-005 must check): greedy-token agreement with int8 KV, and the effect
of doing Q.K as an int8 x int8 product (queries stay fp in the host experiment). If int8 Q.K
or int8 KV changes the greedy tokens on the reference prompts, record it and report.
Memory traffic note: each generated token reads the whole KV cache (151 MB at full
context for BitNet), on top of about 220 MB of weights, so a practical default context of
1024 is reasonable until speed is measured.

## Third check model: TriLM 830M (added after FEAT-003)
After FEAT-005 (one layer verified), include SpectraSuite/TriLM_830M_Unpacked as a third
model in the end-to-end work (FEAT-006 and the converge loop), next to bitnet_b1_58-large
and TriLM 560M. Config (read from HF): Llama, 24 layers, hidden 1536, MLP 4096, 24 heads
MHA (no GQA), vocab 50304, untied embedding/head, context 2048, rope theta 10000.
Estimates (not measured): 679M ternary weights = 170 MB packed, embedding + head 155 MB at
int8 (77 MB at int4), so about 325 MB model file at int8; KV 73.7 KB/token int8 (151 MB at
2048). That is 476 MB at full context, tight; 1024 context is safer. Per-token read about
250 MB. Steps: download to /Volumes/FastDisk/ai/bitnet-baremetal/hf/, convert to a ternary
GGUF the same way as TriLM 560M, capture greedy tokens and perplexity, pack with the
FEAT-002 packer, check the heap/KV fit under the real memory map, and run it through the
same engine with no code changes. If the engine needs a code change for 830M, that is a bug
in the generic design; record it. TriLM 1.1B (hidden 1792, MLP 5120, 28 heads, ~424 MB at
int8 embedding, ~333 MB at int4) is NOT in scope now; only note whether the packer/engine
could take an int4 embedding later.
