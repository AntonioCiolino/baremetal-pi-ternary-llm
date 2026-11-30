# Measured results
All figures are from this repository's runs. QEMU figures are emulation speed on a Mac and say nothing
about the Pi. Commands to reproduce: [testing-notes.md](testing-notes.md). Hardware method:
[hardware-bringup.md](hardware-bringup.md).

## Real hardware: Pi Zero 2 W, 2026-11-28
Four cores, `gpu_mem=16`, serial console at 115200.
| Model | File | Boot to prompt | Reply speed | Example |
|---|---|---|---|---|
| bitnet_b1_58-large | 221 MB | 14 s | 2.4 tok/s | `prompt 5 tok 2007 ms, reply 2 tok 805 ms` |
| Falcon-E-1B-Instruct | 453 MiB (474,718,784 bytes) | 27 s | 1.1 tok/s (1.3 on USB power) | `prompt 53 tok 45135 ms, reply 8 tok 6852 ms` |
- Stage 1: banner, `NEON OK`, `SMP cores=4`, 210 PASS and `SELFTEST PASS` (QEMU prints 211 PASS; the one-line
  difference on hardware was not investigated).
- Prompt tokens cost about as much as reply tokens (fed one at a time).
- Draw: about 0.5 A while the prompt is fed, 0.3 A while generating, 0.1 A idle. A low LiPo battery
  caused resets during long replies; a 5 V USB supply did not.
- Falcon reads 474.7 MB per token at 1.1 tok/s, about 520 MB/s. `/bench` on the board (2026-11-28):

| Measurement (`/bench`, Falcon loaded, 4 cores build) | 1 core | 4 cores |
|---|---|---|
| plain NEON reads of the model file | 2274 MB/s | 2141 MB/s |
| `ternary_dot_packed2`, weights in L1 | 239 MB/s | 956 MB/s |
| `ternary_dot_packed2`, streaming the model | 236 MB/s | 947 MB/s |

  The kernel is the limit, not memory: it runs at the same speed from L1 and from DRAM, and one
  core already saturates the memory bus at about 2.2 GB/s. The engine reaches about 55% of the
  kernel's 4-core rate (the rest is attention, the INT4 head, activation quantisation and core
  sync). A faster ternary kernel would help every model; the memory ceiling (2.1 GB/s / model
  size) is about 4.5 tok/s for Falcon and 9.7 tok/s for bitnet before other work is counted.
- Ternary kernel v2 (2026-11-29, `src/ternary.S`): masks with `cmtst` straight from the packed byte
  and 16-bit `sadalp` sums widened every 16 groups, about 26 NEON operations per 64 weights instead
  of about 40. Bit-identical results (self-test 211/211, four real models unchanged in the slow
  tier). Expected about 1.4x on the kernel line of `/bench` if the kernel stays compute-bound;
  **not yet measured on the board**. `/bench` now prints the old kernel (`ternary v1 L1`) next to
  the new one, and `/time` adds a profile line (`prof: forward F ms = ternary A + attention B +
  head C + rest D, outside forward E ms`) to show where the rest of the token time goes.
- Board profile with v2 (Falcon, 102 tokens, `/time`): 712 ms per token = ternary 554 + head 98 +
  rest 53 + attention 8 (+ 0.2 outside the forward pass), 1.3 tok/s. The ternary matvecs ran at about
  715 MB/s inside the engine against 1192 MB/s for the same kernel in `/bench`.
- Round 2 (2026-11-29), **not yet measured on the board**:
  - kernel v3 (default): v2's arithmetic with one 16-bit accumulator per block and sum (8 instead of
    2) and the four blocks interleaved, so the in-order A53 does not wait on the previous `sadalp`.
    Bit-identical. `/bench` prints v1, v2 and v3 (`ternary L1`) side by side.
  - kernel v4 (default from 2026-11-29): the low and high nibble of each packed byte index two
    16-entry `tbl` tables that give the int8 weights of blocks 0/1 and 2/3, then `smlal`/`smlal2`
    into eight 16-bit accumulators (widened every 128 groups). 14 NEON operations per 64 weights
    instead of 26. Same integer result (211 self-test cases; flipping a table entry fails 65).
    `/bench` on the board (2026-11-29, 1000 MHz): `ternary L1` (v4) 577 / 2304 MB/s (1 / 4 cores),
    v3 334 / 1338 (1.72x); `ternary DRAM` 557 / 1849 MB/s (v3 1312), memory read 1809 / 1824 MB/s, so
    the 4-core kernel now streams the model at the memory read rate; `matvec up` 1678 MB/s (was 1272).
    Falcon long reply: 3.1 tok/s (`prompt 24 tok 7226 ms, reply 432 tok 138933 ms`), per forward
    320 ms = ternary 254 + attention 25.7 + head 28.5 + rest 11.7 (was 378 = 303 + 34.8 + 28.5 + 11.7
    at a longer context). The ternary matvecs move about 1600 MB/s, about 88% of the read rate: the
    engine is now memory-bound. `/clock` after it: 61.2 C, 1000 MHz, flags 0. Short Falcon turns
    3.3 tok/s; after `/clear` a turn fed 16 of 61 prompt ids (system-turn cache) in 4.8 s.
  - loop guard (instruct replies): when the last 16 generated ids repeat 16 consecutive ids that
    start earlier in the same reply, the reply ends as at the cap (Falcon looped a 60-70 token
    paragraph that the 64-token penalty window could not see). Esc ends a reply. Since TriLM 560M
    copied a repeated prompt to the 64-token cap (2026-11-29), the guard also ends continuation replies.
  - Vectorized softmax (2026-11-29): max, expf (EXPF4: the operations of expf per lane, fmls/fmla
    for fmsub/fmadd, a mask for x < -87.3 and NaN) and the division four lanes at a time; the sum
    stays in index order. Byte-identical on every tiny variant; a Horner mutation fails the
    self-test softmax cases. Board figure pending (matters at long context).
  - INT4 head with int8 input (`dot_i8_i4`, Falcon's head): 32 weights per step, low nibbles =
    even elements and high nibbles = odd ones against `ld2`-split activations (no zip), smlal into
    int16 widened every 16 steps; the int32 group sum is unchanged, so the head is byte-identical.
    About 7 NEON operations per 32 weights instead of about 16. Mutation `-DHEAD4_MUTATE` (tiny-int4odd,
    group 32) detected. Board figure pending (was 28 ms per Falcon token).
  - Batched prompt prefill (`engine_prefill4`, 2026-11-29): prompt ids go through the model four
    at a time. Each token has its own buffers (slots: three more copies of E_X..E_XQ behind them,
    int8-activation models only), the per-token steps run as in engine_forward, and each ternary
    projection runs once for the four (`bitlin4` -> `tmv4_job` -> `ternary_dot_packed2_x4`: the
    weights of a group decoded once, smlal against the four activation vectors). Prompt ids other
    than the last skip the head (E_SKIPH), also outside chunks. Byte-identical logits on every
    tiny variant (SEQ jobs now prefill their prompts); `-DPF_MUTATE` (tokens 1/2 swapped) detected,
    19 new self-test cases (`packed x4`, incl. the 1024-block -128 x -1 overflow case; widening
    every 64 instead of 32 groups fails it). In the prompt loop: `chat_feed4` (chunks of 4 unless
    the context would fill inside one or the system-turn snapshot point falls inside it;
    `-DCHAT_NOPREFILL` turns it off). Board (serial-loaded): Falcon first turn `prompt 53 tok 10802 ms`
    (was 14351, 1.33x; 4.9 tok/s), head 1282 ms for 62 heads = 21 ms (was 28 ms, the int4 head
    kernel), reply 3.6-3.7 tok/s with sampling on. The batch saves the weight decode and memory
    reads but every token still needs its own smlal, so the A53's compute bounds the gain.
  - 1100 MHz + SDRAM 500 (`--overclock 1100 --core-freq 400 --sdram-freq 500`, no over_voltage,
    firmware voltage 1250 mV, 2026-11-29): `/bench` ternary L1 4 cores 2541 MB/s (+11%), ternary DRAM
    4 cores 2396 (+8%, SDRAM-bound before), matvec up 2003 (+7%), read 2263. Greedy France answer
    unchanged ("The capital of France is Paris."), reply 3.9 tok/s, prompt about 193 ms per token.
    Story (greedy, ctx 109-283): 3.8 tok/s, ended by the loop guard after 174 tokens; `/clock` after
    it 51.5 C, flags 0.
  - 1100 MHz + core 450 + SDRAM 550 (`--overclock 1100 --core-freq 450 --sdram-freq 550`, no
    over_voltage, 1250 mV): `/bench` ternary DRAM 4 cores 2442 MB/s (+2%), matvec up 2104 (+5%),
    read 2450 / 2363, ternary L1 4 cores 2543 (CPU unchanged): the stream is at 96% of the kernel
    rate, so further memory clocks cannot help without a faster CPU (1200 MHz faulted at 1250 mV).
    Falcon story (sampled, ctx 90-537): 447 tokens at 4.0 tok/s, ternary 207 ms per token (was
    219), 59.0 C after it, flags 0; coherent text. Card setting; the performance work on this board
    ends here.
    Other models on this setting (greedy `The capital of France is` from a fresh boot, all equal to the
    host simulation of the prompt loop, so batched prefill is confirmed on real models): BitNet
    " Paris." ctx 8, 8.1 tok/s; TriLM 560M act8 " the most important city in the country." ctx 13,
    11.2 tok/s; TriLM 830M act8 " the largest city in the country, and it's also one of the most
    beautiful." ctx 22, 7.1 tok/s. Falcon 399-token reply at ctx 337-752: 3.8 tok/s, 53.1 C, flags 0.
  - BitNet with an INT4 embedding/head (host check 2026-11-29, `tools/requant_emb4.py` requantises
    the int8 table, `tools/head4_probe.py`): greedy 16 ids vs fp32 HF on the six prompts and
    perplexity on a 115-token text: int8 5/6, ppl 14.157; int4 g64 3/6, ppl 14.714 (+3.9%); int4 g32
    3/6, ppl 14.279 (+0.9%). The tied table feeds the input and the head, so the error counts twice.
    Gain on the board would be about 5 ms of 122 per token (Falcon's int4 head reads 67M weights in
    21 ms), about 4%. Not adopted; BitNet keeps the int8 table.
  - Final card check (2026-11-29, all four partitions, core 400, sampling temp 0.70 / top-k 40 by
    default): Falcon-E-1B 3.6 tok/s ("The capital of France is Paris."), BitNet 7.2 tok/s (" the city
    of Paris."), TriLM 560M (int8 activations) 10.1 tok/s, TriLM 830M (int8 activations) 6.3-6.4 tok/s.
    Start of the session: Falcon 1.3, BitNet 2.4, TriLM 830M 1.7 tok/s.
  - slow tier after v4 + system-turn cache (2026-11-29): bitnet 6/6, TriLM 560M 5/6, TriLM 830M 5/6,
    Falcon 3/6, tokenizers and chat all PASS (unchanged).
  - 1200 MHz (`--overclock 1200`, firmware voltage 1250 mV, core 250 MHz, SDRAM 400 MHz): `/bench`
    compute rows +20% (`ternary L1 4 cores` 2774 MB/s), memory rows unchanged (`ternary DRAM 4 cores`
    1822). The first question then faulted twice at the same place (ternary_dot_packed2 activation
    load, far 0x1F000000 = RAM_END) after `SELFTEST PASS`; the same kernel at 1000 MHz answers.
    Dropped: 1200 MHz gains only the compute-bound 4-5% of a token. Next lever: core_freq (250 now).
  - core_freq 400 (`--overclock 1000 --core-freq 400`, firmware default was 250; 1250 mV, SDRAM 400):
    `ternary DRAM 4 cores` 2225 MB/s (was 1859, +20%), memory read 2275 / 2168 MB/s (1 / 4 cores),
    `matvec up` 1866 MB/s (was 1718). Compute rows unchanged (`ternary L1 4 cores` 2294), so the
    stream now runs at 97% of the kernel's 1000 MHz rate: memory and compute are balanced again.
    Stable: France answer correct, a story, `/bench`, Esc stop worked. The earlier 2168-2274 MB/s
    read figures were most likely taken while the core clock was at 400 (initial_turbo).
  - batched attention (`attn4`, 2026-11-29): Falcon's 16 heads share 2 kv heads, so each core's
    4 heads read the same K/V rows. Board profile before: attention 55.5 ms per token at an average
    position of about 630 (0.09 ms per position; about 180 ms at 2048), about 14x the time to read
    the KV once. attn4 converts each K row once for the four heads (scores), and computes the
    weighted sum with 16 output dims of all four heads in registers over all positions (V rows
    converted once, no output load/store per position). Same operations per head in the same order:
    logits byte-identical to the single-head path (tiny-gqa4, new 16:2 variant; mutation
    `-DATTN_MUTATE` detected). Used when heads per kv head >= 4 and head_dim % 16 == 0 (Falcon);
    other models keep the old path and memory layout. Board (core 400, 1000 MHz): Falcon story from
    ctx 0 to 371, `prompt 54 tok 14640 ms, reply 317 tok 88834 ms, 3.5 tok/s`, profile 103.4 s =
    ternary 85.8 + attention 3.0 + head 10.3 + rest 4.3 s over 371 forwards: attention 8.0 ms per
    token at an average position of about 185 = 0.043 ms per position (was 0.088), 2.0x faster;
    about 90 ms per token at position 2048 (was about 180). Per token now ternary 231 + head 28 +
    rest 12 + attention ms.
  - BitNet after v4 + core 400 (2026-11-29, reached with `/model bitnet`: partition switch confirmed
    on the board): 7.1-7.3 tok/s (was 5.8), e.g. `prompt 7 tok 944 ms, reply 16 tok 2184 ms, 7.3
    tok/s`; per token 136 ms = ternary 104 + head 22.6 + rest 7.8 + attention 1.3 (was 169 = 133 +
    27 + 8 + 0.8). BitNet is MHA (16 kv heads), so attn4 does not apply.
  - TriLM 830M on the board (2026-11-29, `/reboot 5`): 1.7 tok/s; per token ternary 529 + head 43 +
    rest 5.5 ms. The float-activation kernel (`ternary_matvec_f32`) moved only about 600 MB/s.
    Rewritten: two tbl lookups turn each 2-bit code into the float weight (+1.0, -1.0, 0) and fmla
    adds act * weight, same lanes and order as the mask version; about 18 instead of 31 NEON
    operations per 16 weights. Logits byte-identical on the float tiny variants (nosubln, oddf).
    Board: 2.1 tok/s, ternary 421 ms per token, `matvec up` 403 MB/s (tbl is slow on the A53).
  - TriLM kernel, second version: shl/and puts each code in bits 7:6 of a byte, shll by 8 and by 16
    turn it into the float 2 * w (0x40000000 = +2.0, 0xC0000000 = -2.0, 0), fmla adds act * 2w and
    the row scale takes the 1/2 (exact). About 12 operations per 16 weights; byte-identical again.
    Board (serial-loaded with pi-run.sh): TriLM 830M 3.0 tok/s (`prompt 9 tok 2936 ms, reply 10 tok
    3278 ms`), ternary 278 ms per token (529 originally, 421 with tbl). Note: `/model` reboots into
    the kernel on the card, so a pi-run kernel is gone after it.
  - TriLM with int8 activations (host check 2026-11-29, `tools/trilm_act8_probe.py`): greedy 16 ids
    vs fp32 HF on the six prompts, act_bits 0 / int8 + integer head / int8 + float head: 560M 5/6,
    3/6, 5/6; 830M 5/6, 4/6, 5/6. Perplexity on a 115-token text, act_bits 0 vs int8 + float head:
    560M 18.81 vs 18.76, 830M 15.78 vs 15.79. So TriLM runs int8 activations (the v4 kernel) with the
    float head: header flag FLAG_HEADF (bit 6 = 64; first bit 3, moved to avoid pi5 flags), `tools/set_act8.py` patches act_bits and the flag
    in an existing file (`TriLM_560M-act8.bin`, `TriLM_830M-act8.bin` on FastDisk). Tiny variant
    nosubln8 tests the combination (mutation: ignoring the flag fails). Board: TriLM 830M act8
    6.3 tok/s (`prompt 9 tok 1392 ms, reply 12 tok 1877 ms`), per token ternary 104 + head 42.5 +
    rest 7 + attention 1.3 ms (float activations: ternary 278 ms, 3.0 tok/s; at the start of the
    day 529 ms, 1.7 tok/s). The reply to "once upon a time there was a woman who" changed from
    "...for many years." to "...for twenty-five years." (int8 activations move near ties).
  - software prefetch (2026-11-29, `/bench` rows `DRAM pfN`): no prfm 1869 MB/s, prfm 256 / 512 /
    1024 bytes ahead 1818 / 1795 / 1803 MB/s on 4 cores. The A53's hardware prefetcher already keeps
    the stream at the memory read rate (1837 MB/s); explicit prfm only costs issue slots. The default
    stays `PF_DIST` 0. The remaining lever for the ternary part is the memory clock (`core_freq`,
    `sdram_freq`), not the kernel.
  - system-turn KV cache (instruct models): `/clear` keeps the KV rows of [BOS] + system turn,
    the next turn skips feeding them (about 48 of the 60 prompt tokens of a first Falcon turn).
    Replies equal a full re-feed (`make test-llm` group chat-system, mutation `-DSYSC_MUTATE`).
    The first turn after boot or `/system` still feeds it. `/time` counts only the fed ids.
  - dispatch: core 0 spins on the done count and workers poll for the next job for 500 us before
    `wfi` (`-DSMP_NOSPIN` restores the old waits). `/bench` prints `dispatch` (us per empty job) and
    `matvec up` (the engine's real path on layer 0's up projection, MB/s and us per call).
  - SiLU and the gated product as a four-core job (bit-identical).
  - integer head for int8-activation models (bitnet, Falcon): the head input is quantised once to
    int8 and the head uses int8 x int4 / int8 x int8 dot products. Not bit-identical; greedy matches
    against the fp32 reference are unchanged (bitnet 6/6, Falcon 3/6). TriLM (float activations)
    keeps the float head: with the integer head its matches fell from 5 to 4 (560M) and 3 (830M).
    `-DHEAD_F32` keeps the float head for every model.
- Round 2 on the board (BitNet partition, kernel sent with `scripts/pi-run.sh`, 2026-11-29). Cold:
  `ternary L1 4 cores` v1 956, v2 1207, v3 1336 MB/s; `ternary DRAM 4 cores` 1315; `dispatch` 0.4 us;
  `matvec up` 1254 MB/s (the engine path now reaches 95% of the kernel). BitNet reply speed
  2.4 -> 3.7 tok/s; profile per token 266 ms = ternary 220 + head 32 + rest 13 + attention 1.4.
- Clock drop after boot: the same `/bench` a minute or two after boot gave about 60% (v3 801 MB/s,
  matvec up 761, reads 1531), matching the forward pass then (about 770 MB/s). The ratio is
  600/1000 MHz (`arm_freq_min` / `arm_freq` on the Zero 2 W). Most likely cause: the firmware's
  `initial_turbo` (full clock for 60 s after boot, then back toward the minimum because no OS
  frequency driver asks for more), not heat: with `force_turbo=1` and `arm_freq_min=1000`
  (`prep-sd.sh --no-throttle`) two prompts and two benches later `/clock` showed 1000 MHz, 36.4 C,
  throttle flags 0, and `/bench` stayed at the cold figures. Not checked with `/clock` during the slow
  run itself. Heat can still throttle long runs at 80-85 C (watch `/clock`).
- With `--no-throttle` (2026-11-29): BitNet 5.8 tok/s (`prompt 8 tok 1349 ms, reply 4 tok 678 ms`),
  profile per token 169 ms = ternary 133 + head 27 + rest 8 + attention 0.8. The ternary matvecs run
  at about 1280 MB/s, the kernel's full rate in `/bench`.
- Falcon with `--no-throttle`, long reply (2026-11-29, no heatsink, USB power): 2.6 tok/s reply
  (`prompt 60 tok 20748 ms, reply 724 tok 275699 ms`), prompt 2.9 tok/s; profile 296 s =
  ternary 237.4 + attention 27.2 + head 22.4 + rest 9.2 (attention grows with position, 784 at the
  end). `/clock` before 35.3 C, flags 0; after about 5 minutes of generation 66.6 C, 1000 MHz,
  flags 0x00020000 (bit 17: frequency capping happened at some point since boot; bits 18/19, throttling
  and soft temperature limit, stayed clear). `/bench` right after matched the cold figures
  (ternary 1334 MB/s on 4 cores), so the run held full speed. Memory read showed 1806/1817 MB/s
  (the lower of the two figures seen before).
- Model text newlines: decoded tokens carry bare LF, so serial terminals continued the next line at
  the old column (staircase indentation). Model text is now sent through `uart_putc_text` (LF as CRLF).
- Hardware fixes found: `uart_getc` needs RTIM as well as RXIM; trailing spaces are stripped.

## Test suites (Mac, QEMU raspi3b)
| Suite | Result |
|---|---|
| `make test` | 478 PASS, `SELFTEST PASS` (230 before the USB console; the rest are `usb_*` cases) |
| `make test-faults` | 11 PASS (10 forbidden accesses plus the `gpu_mem` check) |
| `make test-model` | 51 PASS |
| `make test-llm` | 70 PASS in about 5 s |
| `make test-sboot` | 4 PASS |
| `make test-usb` | USB TESTS PASS (68 DWC2 constants, descriptor checker, 2 mutants detected) |
| `make test-llm-real` | four real models, about 6 minutes |

## Model quality against the fp32 reference (QEMU, 6 greedy prompts)
| Model | Match | QEMU speed |
|---|---|---|
| bitnet_b1_58-large | 6/6 | 1.73 tok/s |
| TriLM 560M | 5/6 (near tie from int8 embedding and head) | 0.29 tok/s |
| TriLM 830M | 5/6 | 0.19 tok/s |
| Falcon-E-1B-Instruct | 3/6 (near ties) | 0.94 tok/s |
Tokenizer: equal to the Hugging Face ids on every prompt (39/39 for the first two models, Falcon 74/74).

## Size
- `build/kernel8.img` 38,548 bytes (text 38,424), about 8,400 lines of assembly. The default build has no
  model inside.
- Packed models: bitnet 221,424,960 bytes, TriLM 560M 242,288,832, TriLM 830M 327,863,488, Falcon
  474,718,592. Budgets: [size-report.md](size-report.md).
- int8 KV cache: wikitext-2 perplexity 13.1670 against 13.1715 for fp32.
