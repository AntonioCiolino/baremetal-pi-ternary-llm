# Porting list: zero2w work (2026-11-28/29) that pi5/ may need

Status: not started. Wait until the pi5 workflow (task pi5-qwen-coder) has committed its work in
`pi5/`, then port in small commits, each with the pi5 test suites (`make test-virt`).
The two trees share no files (user decision 2026-11-28); port by reading the zero2w commit and
re-applying it to the pi5 file, not by copying files. Nothing on the Pi 5 is hardware-verified, so
each port is checked under QEMU virt only; speed effects need a board.

## 1. Tools for performance work (port first)
| What | zero2w commits | Files | Pi 5 notes |
|---|---|---|---|
| Per-stage profile on `/time` (`prof: forward = ternary + attention + head + rest`, `eng_prof`, `PROF_T`/`PROF_ADD`) | 5f914a0 | engine.S, chat.S | check pi5 `/time` first: it prints prompt tok/s; add the prof line |
| `/bench` kernel comparison rows, `dispatch`, `matvec up` (engine path), DRAM stream | 5f914a0, 1211f28, bfb0886, dd5122e | bench.S | pi5 already has `ternary sdot` / `i4 sdot` rows; add dispatch and matvec-up rows; prefetch rows only if a test is wanted |
| `/clock` (clocks, voltage, temperature, throttle flags) | 1211f28, aa814b4 | helper.S | Pi 5 firmware mailbox differs (and the console is not the Zero's); needs its own design |
| Serial loader (`sboot.S`, `tools/sboot.py`, `scripts/pi-run.sh`) | 8a36521 | sboot.S, tools, scripts | useful for bring-up without card swaps; pi5 UART base and reset (PSCI) differ |

## 2. Prompt loop (chat.S, behaviour the user asked for)
| What | Commits | Notes |
|---|---|---|
| Model text LF sent as CRLF (`uart_putc_text`) | a253f05 | fixes staircase output on serial terminals |
| Up arrow recalls the last line; escape sequences dropped | dd5122e | `tools/lineedit_test.py` |
| Esc ends a reply (only Esc; arrow sequences ignored, `chat_escpoll`) | ed27f47, 1623a37 | `/fim` paste mode reads its own block: keep Esc out of that path or define it |
| Loop guard (last 16 ids repeat an earlier part of the reply; instruct and continuation; `-DCHAT_NOLOOP`) | ed27f47, 4d955e6 | not for `/fim` (exact completions); simulation rule `loop_hit` in tools/chat_test.py |
| System-turn KV cache across `/clear` (`chat_sys_check`, `chat_sys_snap`, `-DSYSC_MUTATE`) | bfb0886 | pi5 multi-model slots copy chat state on `/model N` (`slot_ranges`): the cache variables must be in that copy |
| Default temperature 0.70, top-k 40 (`SAMP_TDEF`; CHAT_TRACE kernels greedy; `tools/expect_test.py`) | 357157b | `/fim` stays greedy |

## 3. Engine (speed)
| What | Commits | Pi 5 notes |
|---|---|---|
| Batched attention `attn4` (4 heads of one kv head: K/V rows converted once, 16 output dims of 4 heads in registers over all positions; bit-identical; tiny `gqa4` variant, `-DATTN_MUTATE`) | 83c7731 | TinyLlama 32:4, Qwen2.5-Coder-7B 28:4 (7 per kv head: a 4-batch plus 3 singles, or a batch of up to 8). A76 is out of order with full-width NEON, so the gain may be smaller than the A53's 2.0x |
| `FLAG_HEADF` (int8 activations with the float head), `tools/set_act8.py`, `tools/trilm_act8_probe.py` | de60a99 | only if TriLM runs on the Pi 5; FLAG_HEADF is bit 6 (64), free in pi5 (FLAG_QKVBIAS 8, FLAG_QKNORM 16, FLAG_QACT 32); moved from bit 3 on 2026-11-29 |
| Float-activation ternary kernel with shl/shll (2w floats, fmla, scale 1/2; byte-identical) | 12ae0dd | only for act_bits 0 models; pi5 may prefer an sdot path |
| Four-core SiLU (`silu_job`) | 1211f28 | check pi5 profile first |

## 4. Not to port (Zero 2 W only, or pi5 has better)
- Ternary kernels v2/v3/v4 (pi5 has tbl+sdot kernels for the A76).
- Dispatch spin window, `SMP_NOSPIN` (pi5 uses ldaxr + wfe/sev).
- Prefetch (`PF_DIST`): no gain on the A53; measure separately on the A76 if at all.
- Overclock options in prep-sd.sh (`--overclock`, `--core-freq`, ...), `--no-throttle`, the 1200 MHz finding.
- Partition-5 fix for `/model trilm830` (pi5 has no `/model` partitions; it uses slots).

## Board results that motivated these (Zero 2 W, docs in zero2w/docs/results.md)
Falcon-E-1B 1.3 -> 3.3-3.5 tok/s, BitNet 2.4 -> 7.3, TriLM 830M 1.7 -> 6.3, TriLM 560M 9.6 tok/s.
