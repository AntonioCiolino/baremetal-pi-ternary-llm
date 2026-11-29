#!/bin/sh
# Engine tests under QEMU raspi3b (make test-llm). One kernel built with -DLLM_JOB runs
# every model: QEMU's loader device puts the model file at MODEL_BASE (like the firmware)
# and a job file (tools/llm_test.py) at RAM_END - 64KB. The UART output (top-5 logits,
# logit sum, greedy tokens) is compared with tools/ref_engine.py (numpy fp32, int8 KV).
#   default   tiny variants from tools/gen_tiny_model.py (tied/untied, MHA/GQA, sub-LN or
#             not, int8 or float activations, head_dim 16 and 48, hidden 80 = 5 blocks),
#             a model switch test (load A, run, unload, load B with other dims at another
#             base, run) and mutation checks (RoPE pairing, dropped residual) that must fail.
#             Four cores (src/smp.S): every tiny engine job, the switch and the clamp job also run
#             on a -DSINGLE_CORE kernel (build/llm-1c); outputs must match byte for byte apart
#             from 'LLM time', with four non-zero 'LLM smp rows=' counters ('PASS smp 1c==4c').
#             -DSMP_MUTATE (drops the last row of every chunk) must fail both comparisons.
#   --real [MODEL.bin REF.txt] [--n N] [--prompts K]
#             a packed real model against tests/ref/<model>-greedy.txt (default
#             bitnet_b1_58-large). Skipped with a message if the model file is absent.
#   --tok [MODEL.bin REF.txt]
#             tokenizer only, on a packed real model against the HF ids in
#             tests/ref/tokenizer-<model>.txt (both real models when no argument).
#   The default run also checks the tokenizer (FEAT-005): the tiny SentencePiece and BPE
#   vocabularies against tools/ref_tokenizer.py (tests/ref/tokenizer-prompts.txt), the real
#   models when present, and two mutations (-DTOK_MUTATE: reversed merge priority). Kind 2
#   (Falcon pre-tokeniser): tiny-falcon against the Python four-stage implementation, the real
#   Falcon file against tests/ref/tokenizer-Falcon-E-1B-Instruct.txt (SKIP if absent), and the
#   mutation also on tiny-falcon; prompts tests/ref/tokenizer-prompts-falcon.txt.
#   --chat [MODEL.bin]
#             one chat turn (prompt line over the UART, 4 tokens) on a packed real model
#             (default bitnet_b1_58-large) against tools/ref_engine.py. SKIP if absent.
#   The default run also drives the UART prompt loop (FEAT-006, src/chat.S, tools/chat_test.py):
#   a kernel built with -DCHAT_TRACE -DCHAT_MAXGEN=8 and QEMU's stdio serial on pipes. Two turns
#   on tiny-base and tiny-nosubln (SentencePiece, BPE) check prompt ids, generated ids, the
#   printed text and the ctx=P/N counter against the host simulation; tiny-smallctx (ctx 24)
#   over four turns forces 'ctx full, reset'; a model-less kernel run checks the chat loop is
#   skipped (SELFTEST PASS and nothing after). Instruct models (FEAT-005): tiny-instruct (template,
#   stop id, /clear) and tiny-instructsmall (reset) with -DCHAT_MAXGEN_I=12, and the -DCHAT_NOTMPL
#   mutation. --chat on an instruct model file runs two real turns with the template instead.
# Tiers (docs/testing-notes.md): the default run (make test-llm) covers only tiny models, runs its
# independent groups as parallel background QEMU jobs and prints the results in a fixed order.
#   --slow    (make test-llm-real) the real models that are present (up to 3 at a time): ONE LLM_JOB
#             boot per model with the tokenizer records and the greedy sequences, then the real
#             chat turns (one boot per chat). Greedy minimum matches per model are listed below
#             (documented near ties); a lower count fails. SKIP when a model file is absent.
#   The chat kernels are built with -DNO_SELFTEST -DCHAT_TRACE (no self-test before the prompt);
#   the generation caps come from a CHATCFG1 block at run time (tools/chat_test.py), so one kernel
#   (build/chat-t) serves every cap; only the mutation kernels are separate builds.
# Tolerance (tools/llm_test.py check): greedy tokens exact, top-1 exact, each top-5 logit
# within 1e-4 * max|ref logit|, logit sum within 1e-4 * sum|ref logit|.
cd "$(dirname "$0")/.." || exit 1
rc=0
fail() { echo "FAIL: $1" >&2; rc=1; }
export PATH="/opt/homebrew/bin:$(brew --prefix llvm 2>/dev/null)/bin:$PATH"
PY=${TERN_PYTHON:-/Volumes/FastDisk/ai/bitnet-baremetal/venv/bin/python}
[ -x "$PY" ] || PY=python3
FD=/Volumes/FastDisk/ai/bitnet-baremetal
T=build/llmtest
JOB_ADDR=0x1EFF0000                 # RAM_END - 0x10000 (src/llmjob.S)
mkdir -p "$T"
run_job() { # kernel job out timeout_s loader-file@addr...
    k=$1; job=$2; out=$3; secs=$4; shift 4
    dev=""
    for f in "$@"; do dev="$dev -device loader,file=${f%@*},addr=${f#*@},force-raw=on"; done
    rm -f "$out"
    # shellcheck disable=SC2086
    qemu-system-aarch64 -M raspi3b -kernel "$k" $dev \
        -device loader,file="$job",addr=$JOB_ADDR,force-raw=on \
        -serial "file:$out" -display none -monitor none >/dev/null 2>&1 &
    pid=$!
    i=0
    while [ "$i" -lt $((secs * 10)) ]; do
        grep -aq 'SELFTEST \(PASS\|FAIL\)' "$out" 2>/dev/null && break
        sleep 0.1
        i=$((i + 1))
    done
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
}
build() { # builddir flags... (quiet; returns make's status)
    d=$1; shift
    make BUILD="$d" EXTRA_CFLAGS="$*" >"$T/build-$(basename "$d").log" 2>&1
}
build_all() { # "dir|flags" ... in parallel; exits on any failure
    pids=""
    for spec in "$@"; do
        build "${spec%%|*}" "${spec#*|}" &
        pids="$pids $!"
    done
    for p in $pids; do wait "$p" || { echo "FAIL: kernel build (see $T/build-*.log)" >&2; exit 1; }; done
}
PROMPTS=tests/ref/tokenizer-prompts.txt
FPROMPTS=tests/ref/tokenizer-prompts-falcon.txt   # kind 2 (Falcon): the 39 prompts plus punctuation, digits, chat template
K=build/llm/kernel8.img
CK=build/chat-t/kernel8.img
tok_run() { # kernel model.bin ref name [prompts] -> runs the tokenizer job and compares; returns 1 on mismatch
    k=$1; model=$2; ref=$3; name=$4; pr=${5:-$PROMPTS}
    "$PY" tools/llm_test.py tok-job "$T/tok-$name.job" "$pr" || return 1
    run_job "$k" "$T/tok-$name.job" "$T/tok-$name.txt" ${TOK_TIMEOUT:-300} "$model@0x00800000"
    "$PY" tools/llm_test.py tok-check "$ref" "$T/tok-$name.txt"
}
if [ "$1" = "--tok" ]; then
    shift
    build_all "build/llm|-DLLM_JOB"
    if [ $# -ge 2 ]; then set -- "$1" "$2"; else set -- "$FD/bitnet_b1_58-large.bin" tests/ref/tokenizer-bitnet_b1_58-large.txt "$FD/TriLM_560M.bin" tests/ref/tokenizer-TriLM_560M.txt "$FD/TriLM_830M.bin" tests/ref/tokenizer-TriLM_830M.txt "$FD/Falcon-E-1B-Instruct.bin" tests/ref/tokenizer-Falcon-E-1B-Instruct.txt; fi
    while [ $# -ge 2 ]; do
        if [ -f "$1" ]; then
            n=$(basename "$1" .bin)
            pr=$PROMPTS
            case "$n" in Falcon*) pr=$FPROMPTS ;; esac
            if tok_run $K "$1" "$2" "$n" "$pr"; then echo "PASS tokenizer $n"; else fail "tokenizer $n"; fi
        else
            echo "SKIP: $1 not found"
        fi
        shift 2
    done
    exit $rc
fi
# Real-model chat turns (one boot per chat); needs build/chat-t (+ build/chat-t-nostop for continuation models)
real_chat() { # MODEL.bin -> prints PASS/FAIL lines; returns non-zero on failure
    MODEL=$1
    n=$(basename "$MODEL" .bin)
    r=0
    if "$PY" tools/chat_test.py is-instruct "$MODEL"; then
        # Instruct model: two turns (the second needs the first), reply until <|im_end|> or 24
        # tokens; the sentence-stop mutation does not apply.
        "$PY" tools/chat_test.py "$MODEL" $CK \
            --turns "What is the capital of France?|What is its population?" \
            --maxgen-i 24 --tie-margin ${CHAT_TIE_MARGIN:-0.1} --timeout ${CHAT_TIMEOUT:-7200} || r=1
        return $r
    fi
    # Sentence stop on a real model: " Paris." then the next token starts a new word, so the
    # reply ends after 2 tokens of the 16 allowed; then /clear and a second question. A kernel
    # built with -DCHAT_NOSTOP must disagree with the simulation (mutation check). The check
    # only means something when the stop rule changes this model's reply (on TriLM 830M the
    # first sentence runs past 16 tokens), so it is skipped otherwise.
    "$PY" tools/chat_test.py "$MODEL" $CK \
        --turns "The capital of France is|/clear|The capital of Italy is" \
        --maxgen 16 --tie-margin ${CHAT_TIE_MARGIN:-0.1} --timeout ${CHAT_TIMEOUT:-7200} || r=1
    if "$PY" tools/chat_test.py stop-matters "$MODEL" --turns "The capital of France is" --maxgen 16 >/dev/null; then
        if "$PY" tools/chat_test.py "$MODEL" build/chat-t-nostop/kernel8.img --turns "The capital of France is" \
            --maxgen 16 --timeout ${CHAT_TIMEOUT:-7200} >/dev/null; then
            echo "FAIL: CHAT_NOSTOP kernel matched the sentence-stop simulation" >&2; r=1
        else
            echo "PASS chat sentence-stop mutation detected"
        fi
    else
        echo "SKIP chat sentence-stop mutation: the stop rule does not change this model's reply"
    fi
    return $r
}
if [ "$1" = "--chat" ]; then
    MODEL=${2:-$FD/bitnet_b1_58-large.bin}
    if [ ! -f "$MODEL" ]; then echo "SKIP: $MODEL not found"; exit 0; fi
    build_all "build/chat-t|-DNO_SELFTEST -DCHAT_TRACE" "build/chat-t-nostop|-DNO_SELFTEST -DCHAT_TRACE -DCHAT_NOSTOP"
    real_chat "$MODEL" || rc=1
    exit $rc
fi
if [ "$1" = "--real" ]; then
    shift
    MODEL=$FD/bitnet_b1_58-large.bin
    REF=tests/ref/bitnet_b1_58-large-greedy.txt
    case "$1" in ""|--*) ;; *) MODEL=$1; REF=$2; shift 2 ;; esac
    N=16; P=0
    while [ $# -gt 0 ]; do
        case $1 in --n) N=$2; shift 2 ;; --prompts) P=$2; shift 2 ;; *) shift ;; esac
    done
    if [ ! -f "$MODEL" ]; then echo "SKIP: $MODEL not found"; exit 0; fi
    build_all "build/llm|-DLLM_JOB"
    name=$(basename "$MODEL" .bin)
    mkdir -p "$FD/logs"
    "$PY" tools/llm_test.py real-job "$T/$name.job" "$REF" --n "$N" --prompts "$P" --dbg 1
    out=$FD/logs/engine-$name.txt
    run_job $K "$T/$name.job" "$out" ${REAL_TIMEOUT:-14400} "$MODEL@0x00800000"
    "$PY" tools/llm_test.py real-check "$REF" "$out" --prompts "$P" --n "$N" || rc=1
    grep -a '^LLM l=' "$out"
    exit $rc
fi
if [ "$1" = "--slow" ]; then
    # Slow tier (make test-llm-real): per real model ONE LLM_JOB boot with the tokenizer records
    # and the greedy sequences, then the real chat turns. Up to 3 models at a time.
    shift                               # optional model names: run only those
    SEL=" $* "
    build_all "build/llm|-DLLM_JOB" "build/chat-t|-DNO_SELFTEST -DCHAT_TRACE" "build/chat-t-nostop|-DNO_SELFTEST -DCHAT_TRACE -DCHAT_NOSTOP"
    mkdir -p "$FD/logs"
    rm -f "$T"/slow-res-*.txt
    slow_model() { # name minimum-greedy-matches prompts-file
        m=$1; minm=$2; pr=$3
        if [ ! -f "$FD/$m.bin" ]; then echo "SKIP $m: $FD/$m.bin not found"; return 0; fi
        "$PY" tools/llm_test.py slow-job "$T/slow-$m.job" "$pr" "tests/ref/$m-greedy.txt" --n 16 --prompts 0 --dbg 1 || return 1
        out=$FD/logs/slow-$m.txt
        run_job $K "$T/slow-$m.job" "$out" ${REAL_TIMEOUT:-14400} "$FD/$m.bin@0x00800000"
        if "$PY" tools/llm_test.py tok-check "tests/ref/tokenizer-$m.txt" "$out"; then echo "PASS tokenizer $m"; else echo "FAIL: tokenizer $m"; fi
        g=$("$PY" tools/llm_test.py real-check "tests/ref/$m-greedy.txt" "$out" --prompts 0 --n 16)
        echo "$g" | grep -a '^\(PASS\|FAIL\)' | sed 's/^/  greedy: /'
        k=$(echo "$g" | grep -ac '^PASS')
        if [ "$k" -ge "$minm" ]; then echo "PASS greedy $m: $k matches (documented minimum $minm)"; else echo "FAIL: greedy $m: $k matches, documented minimum $minm"; fi
        if real_chat "$FD/$m.bin"; then echo "PASS chat $m"; else echo "FAIL: chat $m"; fi
    }
    pids=""
    for spec in "TriLM_830M 5 $PROMPTS" "Falcon-E-1B-Instruct 3 $FPROMPTS" "TriLM_560M 5 $PROMPTS" "bitnet_b1_58-large 6 $PROMPTS"; do
        set -- $spec
        case "$SEL" in "  ") ;; *" $1 "*) ;; *) continue ;; esac
        while [ "$(for p in $pids; do kill -0 "$p" 2>/dev/null && echo x; done | wc -l)" -ge 3 ]; do sleep 1; done
        slow_model "$1" "$2" "$3" >"$T/slow-res-$1.txt" 2>&1 &
        pids="$pids $!"
    done
    for p in $pids; do wait "$p"; done
    for m in bitnet_b1_58-large TriLM_560M TriLM_830M Falcon-E-1B-Instruct; do [ -f "$T/slow-res-$m.txt" ] && cat "$T/slow-res-$m.txt"; done
    cat "$T"/slow-res-*.txt | grep -aq '^FAIL' && rc=1
    exit $rc
fi
# ---- Default tier: tiny models only. Independent groups run as background QEMU jobs; their
# output goes to $T/res-<group>.txt and is printed in a fixed order afterwards.
build_all "build/llm|-DLLM_JOB" "build/llm-1c|-DLLM_JOB -DSINGLE_CORE" "build/llm-nowake|-DLLM_JOB -DSMP_NOWAKE" \
    "build/llm-smpmut|-DLLM_JOB -DSMP_MUTATE" "build/llm-tokmut|-DLLM_JOB -DTOK_MUTATE" \
    "build/llm-mut1|-DLLM_JOB -DENGINE_MUTATE=1" "build/llm-mut2|-DLLM_JOB -DENGINE_MUTATE=2" \
    "build/llm-mut3|-DLLM_JOB -DENGINE_MUTATE=3" "build/llm-attnmut|-DLLM_JOB -DATTN_MUTATE" "build/llm-h4mut|-DLLM_JOB -DHEAD4_MUTATE" "build/llm-pfmut|-DLLM_JOB -DPF_MUTATE" \
    "build/chat-t|-DNO_SELFTEST -DCHAT_TRACE" "build/chat-t-nopen|-DNO_SELFTEST -DCHAT_TRACE -DCHAT_NOPEN" \
    "build/chat-t-notmpl|-DNO_SELFTEST -DCHAT_TRACE -DCHAT_NOTMPL" "build/chat-full|-DCHAT_TRACE" \
    "build/chat-t-capnostop|-DNO_SELFTEST -DCHAT_TRACE -DCHAT_CAPNOSTOP" \
    "build/chat-t-nosys|-DNO_SELFTEST -DCHAT_TRACE -DCHAT_NOSYS" \
    "build/chat-t-sampmut|-DNO_SELFTEST -DCHAT_TRACE -DSAMP_MUTATE" \
    "build/chat-t-syscmut|-DNO_SELFTEST -DCHAT_TRACE -DSYSC_MUTATE" \
    "build/chat-t-noloop|-DNO_SELFTEST -DCHAT_TRACE -DCHAT_NOPEN -DCHAT_NOLOOP" \
    "build/chat-def|-DNO_SELFTEST"
"$PY" tools/gen_tiny_model.py --all "$T" || fail "gen_tiny_model.py"
TOK=1,17,42,99,250,3,7
NG=8
"$PY" tools/llm_test.py job "$T/seq.job" "load;seq:$TOK:$NG;unload"
"$PY" tools/llm_test.py job "$T/switch.job" \
    "load;seq:$TOK:$NG;unload;load:0x01000000;seq:$TOK:$NG;unload"
"$PY" tools/llm_test.py job "$T/clamp.job" "load:0x1EC00000;seq:$TOK:$NG;unload"
K1=build/llm-1c/kernel8.img
# Four cores vs -DSINGLE_CORE (same partition, run one share after another on core 0): the two
# UART logs must be byte-identical apart from 'LLM time', and each core's row counter non-zero.
same_1c() { # name out-4c out-1c
    if "$PY" tools/llm_test.py same-output "$2" "$3" && "$PY" tools/llm_test.py smp-check "$2" >/dev/null; then
        echo "PASS smp 1c==4c $1"
    else
        fail "smp 1c==4c $1"
    fi
}
g_engine() { # variant
    v=$1
    "$PY" tools/llm_test.py expect "$T/exp-$v.json" "$T/tiny-$v.bin" --tokens $TOK --n $NG
    run_job $K "$T/seq.job" "$T/out-$v.txt" 20 "$T/tiny-$v.bin@0x00800000"
    "$PY" tools/llm_test.py check "$T/exp-$v.json" "$T/out-$v.txt" || fail "tiny-$v"
    run_job $K1 "$T/seq.job" "$T/out1c-$v.txt" 20 "$T/tiny-$v.bin@0x00800000"
    same_1c "tiny-$v" "$T/out-$v.txt" "$T/out1c-$v.txt"
}
# Model switch: tiny-base at MODEL_BASE, then tiny-odd (other dims) at 16MB, same run.
g_switch() {
    "$PY" tools/llm_test.py expect "$T/exp-switch.json" "$T/tiny-base.bin" "$T/tiny-odd.bin" --tokens $TOK --n $NG
    run_job $K "$T/switch.job" "$T/out-switch.txt" 20 "$T/tiny-base.bin@0x00800000" "$T/tiny-odd.bin@0x01000000"
    if "$PY" tools/llm_test.py check "$T/exp-switch.json" "$T/out-switch.txt"; then
        echo "PASS model_switch"
    else
        fail "model_switch"
    fi
    run_job $K1 "$T/switch.job" "$T/out1c-switch.txt" 20 "$T/tiny-base.bin@0x00800000" "$T/tiny-odd.bin@0x01000000"
    same_1c switch "$T/out-switch.txt" "$T/out1c-switch.txt"
}
# Start-up fallback (-DSMP_NOWAKE: cores 1-3 never started): smp_settle must report one core and
# the engine must give the same output as the four-core kernel, serially on core 0, not hang.
g_nowake() {
    run_job build/llm-nowake/kernel8.img "$T/seq.job" "$T/out-nowake.txt" 20 "$T/tiny-base.bin@0x00800000"
    if grep -aq "SMP cores=1 (cores 1-3 did not start" "$T/out-nowake.txt" \
        && "$PY" tools/llm_test.py same-output "$T/out-nowake.txt" "$T/out-base.txt" >/dev/null \
        && grep -aq "SMP cores=4" "$T/out-base.txt"; then
        echo "PASS smp start-up fallback (cores 1-3 missing -> core 0 alone, same output)"
    else
        fail "smp start-up fallback"
    fi
}
# Batched attention (attn4, heads sharing a kv head): -DATTN_MUTATE gives head 1 head 2's weight
# in part of the weighted sum; the tiny-gqa4 reference check must fail.
g_attnmut() {
    "$PY" tools/llm_test.py expect "$T/exp-attnmut.json" "$T/tiny-gqa4.bin" --tokens $TOK --n $NG
    run_job build/llm-attnmut/kernel8.img "$T/seq.job" "$T/out-attnmut.txt" 20 "$T/tiny-gqa4.bin@0x00800000"
    if "$PY" tools/llm_test.py check "$T/exp-attnmut.json" "$T/out-attnmut.txt" >/dev/null; then
        fail "ATTN_MUTATE kernel passed the reference check (attn4 not tested)"
    else
        echo "PASS attention batch mutation detected"
    fi
}
# INT4 head with int8 input (dot_i8_i4, 32-weight steps): -DHEAD4_MUTATE pairs odd weights with
# even activations in part of the sum; the tiny-int4odd (group 32) reference check must fail.
g_h4mut() {
    "$PY" tools/llm_test.py expect "$T/exp-h4mut.json" "$T/tiny-int4odd.bin" --tokens $TOK --n $NG
    run_job build/llm-h4mut/kernel8.img "$T/seq.job" "$T/out-h4mut.txt" 20 "$T/tiny-int4odd.bin@0x00800000"
    if "$PY" tools/llm_test.py check "$T/exp-h4mut.json" "$T/out-h4mut.txt" >/dev/null; then
        fail "HEAD4_MUTATE kernel passed the reference check (dot_i8_i4 32-weight path not tested)"
    else
        echo "PASS int4 head mutation detected"
    fi
}
# Batched prefill (engine_prefill4, used for the prompt in every int8 SEQ job): -DPF_MUTATE swaps
# tokens 1 and 2 in the batched matmul; the tiny-base reference check must fail.
g_pfmut() {
    "$PY" tools/llm_test.py expect "$T/exp-pfmut.json" "$T/tiny-base.bin" --tokens $TOK --n $NG
    run_job build/llm-pfmut/kernel8.img "$T/seq.job" "$T/out-pfmut.txt" 20 "$T/tiny-base.bin@0x00800000"
    if "$PY" tools/llm_test.py check "$T/exp-pfmut.json" "$T/out-pfmut.txt" >/dev/null; then
        fail "PF_MUTATE kernel passed the reference check (prefill not tested)"
    else
        echo "PASS prefill mutation detected"
    fi
}
# Partition mutation (-DSMP_MUTATE: smp_range drops the last row of every chunk): both the
# reference comparison and the 1c/4c comparison must fail.
g_smpmut() {
    "$PY" tools/llm_test.py expect "$T/exp-smpmut.json" "$T/tiny-base.bin" --tokens $TOK --n $NG
    run_job build/llm-smpmut/kernel8.img "$T/seq.job" "$T/out-smpmut.txt" 20 "$T/tiny-base.bin@0x00800000"
    run_job $K1 "$T/seq.job" "$T/out1c-smpmut.txt" 20 "$T/tiny-base.bin@0x00800000"
    if "$PY" tools/llm_test.py check "$T/exp-smpmut.json" "$T/out-smpmut.txt" >/dev/null; then
        fail "smp partition mutation not detected by the reference check"
    elif "$PY" tools/llm_test.py same-output "$T/out-smpmut.txt" "$T/out1c-smpmut.txt" >/dev/null; then
        fail "smp partition mutation not detected by the 1c/4c check"
    else
        echo "PASS smp partition mutation detected"
    fi
}
# Engine ctx clamp (FEAT-004 path 'ENGINE ctx clamped'): tiny-bigctx has header ctx 16384 and is
# loaded at 0x1EC00000, so the heap above it is 2 MB (RAM_END 0x1F000000) and the int8 KV cache
# for 16384 tokens (320 bytes per token) cannot fit. Expect the clamp message, a smaller ctx that
# is exactly what fits, KV end <= RAM_END, and the same tokens/logits as the Python reference.
g_clamp() {
    "$PY" tools/llm_test.py expect "$T/exp-bigctx.json" "$T/tiny-bigctx.bin" --tokens $TOK --n $NG
    run_job $K "$T/clamp.job" "$T/out-clamp.txt" 30 "$T/tiny-bigctx.bin@0x1EC00000"
    if "$PY" tools/llm_test.py check "$T/exp-bigctx.json" "$T/out-clamp.txt" >/dev/null \
       && grep -aq 'ENGINE ctx clamped' "$T/out-clamp.txt" \
       && "$PY" tools/llm_test.py clamp-check "$T/out-clamp.txt" 16384 320 0x1F000000; then
        echo "PASS ctx_clamp"
    else
        fail "ctx_clamp"
    fi
    run_job $K1 "$T/clamp.job" "$T/out1c-clamp.txt" 30 "$T/tiny-bigctx.bin@0x1EC00000"
    same_1c tiny-bigctx "$T/out-clamp.txt" "$T/out1c-clamp.txt"
}
# Tokenizer (FEAT-005): tiny SentencePiece (tiny-base) and byte-level BPE (tiny-nosubln); kind 2
# (Falcon pre-tokeniser) tiny-falcon against the Python four-stage implementation on the Falcon
# prompts; each also against the -DTOK_MUTATE kernel (reversed merge priority), which must fail.
g_tok() { # variant prompts-file
    v=$1; pr=$2
    "$PY" tools/ref_tokenizer.py blob "$T/tiny-$v.bin" "$pr" "$T/tokref-$v.txt" || fail "ref_tokenizer $v"
    if tok_run $K "$T/tiny-$v.bin" "$T/tokref-$v.txt" "tiny-$v" "$pr"; then echo "PASS tokenizer tiny-$v"; else fail "tokenizer tiny-$v"; fi
    if tok_run build/llm-tokmut/kernel8.img "$T/tiny-$v.bin" "$T/tokref-$v.txt" "mut-$v" "$pr" >/dev/null; then
        fail "tokenizer mutation on tiny-$v was not detected"
    else
        echo "PASS tokenizer mutation detected on tiny-$v"
    fi
}
# Engine mutations: each must make the comparison fail.
g_mut() { # m
    m=$1; mv=base
    [ "$m" = 3 ] && mv=int4
    "$PY" tools/llm_test.py expect "$T/exp-mut$m.json" "$T/tiny-$mv.bin" --tokens $TOK --n $NG
    run_job build/llm-mut$m/kernel8.img "$T/seq.job" "$T/out-mut$m.txt" 20 "$T/tiny-$mv.bin@0x00800000"
    if "$PY" tools/llm_test.py check "$T/exp-mut$m.json" "$T/out-mut$m.txt" >/dev/null; then
        fail "mutation $m was not detected"
    else
        echo "PASS mutation_$m detected"
    fi
}
# Chat loop (FEAT-006): tools/chat_test.py drives the UART prompt loop on QEMU's stdio serial and
# compares with the host simulation. One kernel (build/chat-t) for every cap (CHATCFG1 block).
ct() { # out-file model turns args...
    o=$1; model=$2; turns=$3; shift 3
    "$PY" tools/chat_test.py "$T/$model.bin" "$@" --turns "$turns" --timeout ${CHAT_T_TIMEOUT:-60} >"$T/$o" 2>&1
}
g_chat_tiny() { # variant: SentencePiece (base) and byte-level BPE (nosubln), three turns incl. /clear
    v=$1
    if ct "chat-$v.txt" "tiny-$v" "the world|/clear|hello in" $CK --maxgen 8; then
        echo "PASS chat tiny-$v"
    else
        cat "$T/chat-$v.txt"; fail "chat tiny-$v"
    fi
}
g_chat_smallctx() {
    if ct chat-smallctx.txt tiny-smallctx "the world|in a|of the|world" $CK --maxgen 8 --expect-reset; then
        echo "PASS chat tiny-smallctx reset"
    else
        cat "$T/chat-smallctx.txt"; fail "chat tiny-smallctx reset"
    fi
}
g_chat_odd() {
    if ct chat-odd.txt tiny-odd "the world|hello in" $CK --maxgen 24; then
        echo "PASS chat tiny-odd repetition penalty"
    else
        cat "$T/chat-odd.txt"; fail "chat tiny-odd repetition penalty"
    fi
    if ct chat-odd-nopen.txt tiny-odd "the world|hello in" build/chat-t-nopen/kernel8.img --maxgen 24; then
        fail "CHAT_NOPEN kernel matched the penalised simulation (penalty not tested)"
    else
        echo "PASS chat penalty mutation detected"
    fi
}
# Instruct models (FEAT-005): chat template, stop at <|im_end|>, no sentence stop. seed 11 makes the
# tiny instruct model emit the stop id within 12 tokens.
g_chat_instruct() {
    if ct chat-instruct.txt tiny-instruct "the world|in a|hello in|/clear|of the" $CK --maxgen 8 --maxgen-i 12; then
        echo "PASS chat tiny-instruct"
    else
        cat "$T/chat-instruct.txt"; fail "chat tiny-instruct"
    fi
}
# System prompt (/system): tiny-instruct carries a system turn and the default prompt "be brief.",
# fed before the first user turn of each context; /system shows, sets and removes it (both clear
# the context). A continuation model answers "not supported". The -DCHAT_NOSYS kernel (system turn
# never fed) must not match.
g_chat_system() {
    if ct chat-system.txt tiny-instruct "the world|/system|/system be short|in a|hello in|/system off|of the|/system" \
        $CK --maxgen 8 --maxgen-i 12; then
        echo "PASS chat system prompt"
    else
        cat "$T/chat-system.txt"; fail "chat system prompt"
    fi
    if ct chat-time.txt tiny-instruct "/time|the world|in a|/time|hello in" $CK --maxgen 8 --maxgen-i 12 \
        && ct chat-time-cont.txt tiny-base "/time|the world|/time" $CK --maxgen 8; then
        echo "PASS chat /time timing line"
    else
        cat "$T/chat-time.txt" "$T/chat-time-cont.txt"; fail "chat /time"
    fi
    if ct chat-system-cont.txt tiny-base "the world|/system be short|hello in" $CK --maxgen 8; then
        echo "PASS chat system prompt refused on a continuation model"
    else
        cat "$T/chat-system-cont.txt"; fail "chat system prompt on a continuation model"
    fi
    if ct chat-system-mut.txt tiny-instruct "the world|in a" build/chat-t-nosys/kernel8.img --maxgen 8 --maxgen-i 12; then
        fail "CHAT_NOSYS kernel matched the simulation (system turn not tested)"
    else
        echo "PASS chat system mutation detected"
    fi
    # System-turn KV cache: after /clear the system part is not fed again but kept from the KV
    # cache; replies and ctx must equal the simulation (which feeds everything). /system drops
    # the cache, the next pos-0 turn rebuilds it with the new text. -DSYSC_MUTATE (position not
    # advanced past the cached ids on a hit) must not match.
    SYSC_TURNS="the world|/clear|in a|/clear|hello in|/system be short|of the|/clear|the world"
    if ct chat-sysc.txt tiny-instruct "$SYSC_TURNS" $CK --maxgen 8 --maxgen-i 12; then
        echo "PASS chat system-turn cache across /clear and /system"
    else
        cat "$T/chat-sysc.txt"; fail "chat system-turn cache"
    fi
    if ct chat-sysc-mut.txt tiny-instruct "$SYSC_TURNS" build/chat-t-syscmut/kernel8.img --maxgen 8 --maxgen-i 12; then
        fail "SYSC_MUTATE kernel matched the simulation (system-turn cache not tested)"
    else
        echo "PASS chat system-turn cache mutation detected"
    fi
}
# Line editor: the up arrow recalls the previous line, other escape sequences are dropped
# (tools/lineedit_test.py on tiny-base).
g_chat_lineedit() {
    if "$PY" tools/lineedit_test.py "$T/tiny-base.bin" $CK >"$T/chat-lineedit.txt" 2>&1; then
        cat "$T/chat-lineedit.txt"
    else
        cat "$T/chat-lineedit.txt"; fail "chat line editor"
    fi
}
# Loop guard: without the penalty tiny-instruct loops with period 7; the reply must end (stop id
# fed) once its last 16 ids repeat, as in the simulation. -DCHAT_NOLOOP runs to the cap: no match.
g_chat_loop() {
    if ct chat-loop.txt tiny-instruct "the world|hello in" build/chat-t-nopen/kernel8.img --nopen --maxgen 8 --maxgen-i 200; then
        echo "PASS chat loop guard ends a repeating reply"
    else
        cat "$T/chat-loop.txt"; fail "chat loop guard"
    fi
    if ct chat-loop-mut.txt tiny-instruct "the world|hello in" build/chat-t-noloop/kernel8.img --nopen --maxgen 8 --maxgen-i 200; then
        fail "CHAT_NOLOOP kernel matched the simulation (loop guard not tested)"
    else
        echo "PASS chat loop guard mutation detected"
    fi
    # Continuation replies: tiny-base repeats one token; with a 64-token cap the reply ends after
    # 17 ids (16 repeat the first). The no-loop kernel runs to the cap: no match.
    if ct chat-loopc.txt tiny-base "the world|hello in" build/chat-t-nopen/kernel8.img --nopen --maxgen 64; then
        echo "PASS chat loop guard ends a repeating continuation reply"
    else
        cat "$T/chat-loopc.txt"; fail "chat loop guard (continuation)"
    fi
    if ct chat-loopc-mut.txt tiny-base "the world|hello in" build/chat-t-noloop/kernel8.img --nopen --maxgen 64; then
        fail "CHAT_NOLOOP kernel matched the continuation simulation"
    else
        echo "PASS chat continuation loop guard mutation detected"
    fi
}
# Batched prompt prefill in the prompt loop (chat_feed4 -> engine_prefill4) on int8 models: long
# prompts (several chunks of 4 plus a remainder) must equal the simulation (positions, ctx, token
# log, history, replies). The prefill arithmetic itself is checked exactly by g_pfmut (logits); a
# chat-level PF_MUTATE kernel is not used: the tiny models' greedy replies do not change with it.
PF_TURNS="the world is in the world of the|hello in the world is the|of the world in a"
g_chat_prefill() {
    if ct chat-pf.txt tiny-base "$PF_TURNS" $CK --maxgen 8 && ct chat-pf-odd.txt tiny-odd "$PF_TURNS" $CK --maxgen 8; then
        echo "PASS chat prompt prefill (chunks of 4) on tiny-base and tiny-odd"
    else
        cat "$T/chat-pf.txt" "$T/chat-pf-odd.txt"; fail "chat prompt prefill"
    fi
}
g_chat_instructsmall() {
    if ct chat-instructsmall.txt tiny-instructsmall "the world|in a|hello in|of the" $CK --maxgen 8 --maxgen-i 12 --expect-reset; then
        echo "PASS chat tiny-instructsmall reset"
    else
        cat "$T/chat-instructsmall.txt"; fail "chat tiny-instructsmall reset"
    fi
}
g_chat_notmpl() {
    if ct chat-notmpl.txt tiny-instruct "the world|in a" build/chat-t-notmpl/kernel8.img --maxgen 8 --maxgen-i 12; then
        fail "CHAT_NOTMPL kernel matched the templated simulation (template not tested)"
    else
        echo "PASS chat template mutation detected"
    fi
}
# Cap handling: with --maxgen-i 3 the turns hit the cap, the stop id is fed anyway, and the next
# turn must match the simulation; the -DCHAT_CAPNOSTOP kernel (old behaviour) must not.
# Sampling (/temp, /topk, /seed): settings lines and bad values on tiny-base with top-k 1 (must equal
# greedy, strict replay); on tiny-int4 (near-flat logits) every sampled token must be in the
# reference top-k, the same seed and context must repeat the reply and different seeds must vary;
# the instruct loop samples too. The -DSAMP_MUTATE kernel (bottom-k) must fail the top-k replay.
SAMP_TURNS="/temp 1|/topk 8|/seed 7|the world|/clear|/seed 7|the world|/clear|/seed 1|the world|/clear|/seed 2|the world|/clear|/seed 3|the world"
g_chat_sample() {
    if ct chat-samp-base.txt tiny-base "/temp|/temp 1.5|/topk 1|the world|/temp 3|/topk 0|/temp 0.123|/seed|/temp 0|/topk|in a" \
        $CK --replay --maxgen 8; then
        echo "PASS chat sampling settings, top-k 1 equals greedy"
    else
        cat "$T/chat-samp-base.txt"; fail "chat sampling settings"
    fi
    if ct chat-samp-int4.txt tiny-int4 "$SAMP_TURNS" $CK --replay --maxgen 8 --expect-same 0,1 --expect-varied 0,2,3,4; then
        echo "PASS chat sampling top-k, same seed repeats, seeds vary"
    else
        cat "$T/chat-samp-int4.txt"; fail "chat sampling top-k / seed"
    fi
    if ct chat-samp-instr.txt tiny-instruct "/temp 1.2|/topk 5|the world|in a|/clear|hello in" $CK --replay --maxgen 8 --maxgen-i 12; then
        echo "PASS chat sampling on an instruct model"
    else
        cat "$T/chat-samp-instr.txt"; fail "chat sampling on an instruct model"
    fi
    # Card kernel (no CHAT_TRACE): sampling at temp 0.70, top-k 40 from boot; /temp 0 is greedy.
    if "$PY" tools/expect_test.py "$T/tiny-base.bin" build/chat-def/kernel8.img "/temp=>sampling temp=0.70 topk=40" \
        "the world=>ctx=" "/temp 0=>(greedy)" "the world=>ctx=" >"$T/chat-def.txt" 2>&1; then
        echo "PASS chat default sampling temp 0.70 top-k 40 (card kernel)"
    else
        cat "$T/chat-def.txt"; fail "chat default sampling"
    fi
    if ct chat-samp-mut.txt tiny-int4 "$SAMP_TURNS" build/chat-t-sampmut/kernel8.img --replay --maxgen 8; then
        fail "SAMP_MUTATE kernel passed the top-k replay (sampling not tested)"
    else
        echo "PASS chat sampling mutation detected"
    fi
}
g_chat_cap() {
    if ct chat-cap.txt tiny-instruct "the world|in a|hello in" $CK --maxgen 8 --maxgen-i 3; then
        echo "PASS chat cap"
    else
        cat "$T/chat-cap.txt"; fail "chat cap"
    fi
    if ct chat-cap-mut.txt tiny-instruct "the world|in a|hello in" build/chat-t-capnostop/kernel8.img --maxgen 8 --maxgen-i 3; then
        fail "CHAT_CAPNOSTOP kernel matched the simulation (cap not tested)"
    else
        echo "PASS chat cap mutation detected"
    fi
}
# Host-only check of the near-tie replay used for real models (chat_test.py --tie-margin).
g_tie() {
    if "$PY" tools/chat_test.py selftest-tie >"$T/tie.txt" 2>&1; then
        echo "PASS chat tie-margin replay selftest"
    else
        cat "$T/tie.txt"; fail "chat tie-margin replay selftest"
    fi
}
# Without a model the chat loop must not start: the self-test finishes, then nothing follows.
g_nomodel() {
    out=$T/chat-nomodel.txt
    rm -f "$out"
    qemu-system-aarch64 -M raspi3b -kernel build/chat-full/kernel8.img -serial "file:$out" -display none -monitor none >/dev/null 2>&1 &
    pid=$!
    i=0
    while [ "$i" -lt 600 ]; do
        grep -aq 'SELFTEST \(PASS\|FAIL\)' "$out" 2>/dev/null && break
        sleep 0.1; i=$((i + 1))
    done
    sleep 1                              # a prompt or ctx= line would appear within this time
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    if grep -aq 'SELFTEST PASS' "$out" && ! grep -aq 'ctx=\|> ' "$out"; then
        echo "PASS chat skipped without a model"
    else
        fail "chat without a model"
    fi
}
GROUPS_ORDER="engine-base engine-gqa engine-gqa4 attnmut h4mut pfmut engine-untied engine-nosubln engine-nosubln8 engine-odd engine-oddf engine-int4 engine-int4odd switch smpmut clamp tok-base tok-nosubln tok-falcon mut1 mut2 mut3 chat-base chat-nosubln chat-smallctx chat-odd chat-instruct chat-system chat-lineedit chat-loop chat-prefill chat-instructsmall chat-notmpl chat-cap chat-sample tie nomodel"
pids=""
for g in $GROUPS_ORDER; do
    case $g in
        engine-*) f="g_engine ${g#engine-}" ;;
        switch) f=g_switch ;;
        smpmut) f=g_smpmut ;;
        clamp) f=g_clamp ;;
        tok-base) f="g_tok base $PROMPTS" ;;
        tok-nosubln) f="g_tok nosubln $PROMPTS" ;;
        tok-falcon) f="g_tok falcon $FPROMPTS" ;;
        mut*) f="g_mut ${g#mut}" ;;
        chat-base) f="g_chat_tiny base" ;;
        chat-nosubln) f="g_chat_tiny nosubln" ;;
        chat-smallctx) f=g_chat_smallctx ;;
        chat-odd) f=g_chat_odd ;;
        chat-instruct) f=g_chat_instruct ;;
        chat-system) f=g_chat_system ;;
        chat-lineedit) f=g_chat_lineedit ;;
        chat-loop) f=g_chat_loop ;;
        chat-prefill) f=g_chat_prefill ;;
        attnmut) f=g_attnmut ;;
        h4mut) f=g_h4mut ;;
        pfmut) f=g_pfmut ;;
        chat-instructsmall) f=g_chat_instructsmall ;;
        chat-notmpl) f=g_chat_notmpl ;;
        chat-cap) f=g_chat_cap ;;
        chat-sample) f=g_chat_sample ;;
        tie) f=g_tie ;;
        nomodel) f=g_nomodel ;;
    esac
    # shellcheck disable=SC2086
    ( eval "$f" ) >"$T/res-$g.txt" 2>&1 &
    pids="$pids $!"
done
for p in $pids; do wait "$p"; done
( g_nowake ) >"$T/res-nowake.txt" 2>&1
for g in $GROUPS_ORDER nowake; do cat "$T/res-$g.txt"; done
cat "$T"/res-*.txt | grep -aq '^FAIL' && rc=1
exit $rc
