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
