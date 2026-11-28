#!/bin/sh
# Engine tests under QEMU raspi3b (make test-llm). One kernel built with -DLLM_JOB runs
# every model: QEMU's loader device puts the model file at MODEL_BASE (like the firmware)
# and a job file (tools/llm_test.py) at RAM_END - 64KB. The UART output (top-5 logits,
# logit sum, greedy tokens) is compared with tools/ref_engine.py (numpy fp32, int8 KV).
#   default   tiny variants from tools/gen_tiny_model.py (tied/untied, MHA/GQA, sub-LN or
#             not, int8 or float activations, head_dim 16 and 48, hidden 80 = 5 blocks),
#             a model switch test (load A, run, unload, load B with other dims at another
#             base, run) and mutation checks (RoPE pairing, dropped residual) that must fail.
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
make BUILD=build/llm EXTRA_CFLAGS=-DLLM_JOB >/dev/null 2>&1 || { echo "FAIL: llm build" >&2; exit 1; }
K=build/llm/kernel8.img
PROMPTS=tests/ref/tokenizer-prompts.txt
FPROMPTS=tests/ref/tokenizer-prompts-falcon.txt   # kind 2 (Falcon): the 39 prompts plus punctuation, digits, chat template
tok_run() { # kernel model.bin ref name [prompts] -> runs the tokenizer job and compares; returns 1 on mismatch
    k=$1; model=$2; ref=$3; name=$4; pr=${5:-$PROMPTS}
    "$PY" tools/llm_test.py tok-job "$T/tok.job" "$pr" || return 1
    run_job "$k" "$T/tok.job" "$T/tok-$name.txt" ${TOK_TIMEOUT:-300} "$model@0x00800000"
    "$PY" tools/llm_test.py tok-check "$ref" "$T/tok-$name.txt"
}
if [ "$1" = "--tok" ]; then
    shift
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
chat_build() { # maxgen [extra flags] [build suffix]
    make BUILD=build/chat$1$3 EXTRA_CFLAGS="-DCHAT_TRACE -DCHAT_MAXGEN=$1 $2" >/dev/null 2>&1 || { echo "FAIL: chat build" >&2; exit 1; }
}
if [ "$1" = "--chat" ]; then
    MODEL=${2:-$FD/bitnet_b1_58-large.bin}
    if [ ! -f "$MODEL" ]; then echo "SKIP: $MODEL not found"; exit 0; fi
    # Sentence stop on a real model: " Paris." then the next token starts a new word, so the
    # reply ends after 2 tokens of the 16 allowed; then /clear and a second question. A kernel
    # built with -DCHAT_NOSTOP must disagree with the simulation (mutation check). The check
    # only means something when the stop rule changes this model's reply (on TriLM 830M the
    # first sentence runs past 16 tokens), so it is skipped otherwise.
    if "$PY" tools/chat_test.py is-instruct "$MODEL"; then
        # Instruct model: two turns (the second needs the first), reply until <|im_end|> or 24
        # tokens; the sentence-stop mutation does not apply.
        make BUILD=build/chat-i24 EXTRA_CFLAGS="-DCHAT_TRACE -DCHAT_MAXGEN_I=24" >/dev/null 2>&1 || { echo "FAIL: chat build" >&2; exit 1; }
        "$PY" tools/chat_test.py "$MODEL" build/chat-i24/kernel8.img \
            --turns "What is the capital of France?|What is its population?" \
            --maxgen-i 24 --timeout ${CHAT_TIMEOUT:-7200} || rc=1
        exit $rc
    fi
    chat_build 16
    "$PY" tools/chat_test.py "$MODEL" build/chat16/kernel8.img \
        --turns "The capital of France is|/clear|The capital of Italy is" \
        --maxgen 16 --timeout ${CHAT_TIMEOUT:-7200} || rc=1
    if "$PY" tools/chat_test.py stop-matters "$MODEL" --turns "The capital of France is" --maxgen 16 >/dev/null; then
        chat_build 16 -DCHAT_NOSTOP -nostop
        if "$PY" tools/chat_test.py "$MODEL" build/chat16-nostop/kernel8.img --turns "The capital of France is" \
            --maxgen 16 --timeout ${CHAT_TIMEOUT:-7200} >/dev/null; then
            echo "FAIL: CHAT_NOSTOP kernel matched the sentence-stop simulation" >&2; rc=1
        else
            echo "PASS chat sentence-stop mutation detected"
        fi
    else
        echo "SKIP chat sentence-stop mutation: the stop rule does not change this model's reply"
    fi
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
    name=$(basename "$MODEL" .bin)
    mkdir -p "$FD/logs"
    "$PY" tools/llm_test.py real-job "$T/$name.job" "$REF" --n "$N" --prompts "$P" --dbg 1
    out=$FD/logs/engine-$name.txt
    run_job $K "$T/$name.job" "$out" ${REAL_TIMEOUT:-14400} "$MODEL@0x00800000"
    "$PY" tools/llm_test.py real-check "$REF" "$out" --prompts "$P" --n "$N" || rc=1
    grep -a '^LLM l=' "$out"
    exit $rc
fi
"$PY" tools/gen_tiny_model.py --all "$T" || fail "gen_tiny_model.py"
TOK=1,17,42,99,250,3,7
NG=8
"$PY" tools/llm_test.py job "$T/seq.job" "load;seq:$TOK:$NG;unload"
for v in base gqa untied nosubln odd oddf int4 int4odd; do
    "$PY" tools/llm_test.py expect "$T/exp-$v.json" "$T/tiny-$v.bin" --tokens $TOK --n $NG
    run_job $K "$T/seq.job" "$T/out-$v.txt" 20 "$T/tiny-$v.bin@0x00800000"
    "$PY" tools/llm_test.py check "$T/exp-$v.json" "$T/out-$v.txt" || fail "tiny-$v"
done
# Model switch: tiny-base at MODEL_BASE, then tiny-odd (other dims) at 16MB, same run.
"$PY" tools/llm_test.py job "$T/switch.job" \
    "load;seq:$TOK:$NG;unload;load:0x01000000;seq:$TOK:$NG;unload"
"$PY" tools/llm_test.py expect "$T/exp-switch.json" "$T/tiny-base.bin" "$T/tiny-odd.bin" --tokens $TOK --n $NG
run_job $K "$T/switch.job" "$T/out-switch.txt" 20 "$T/tiny-base.bin@0x00800000" "$T/tiny-odd.bin@0x01000000"
if "$PY" tools/llm_test.py check "$T/exp-switch.json" "$T/out-switch.txt"; then
    echo "PASS model_switch"
else
    fail "model_switch"
fi
# Engine ctx clamp (FEAT-004 path 'ENGINE ctx clamped'): tiny-bigctx has header ctx 16384 and is
# loaded at 0x1EC00000, so the heap above it is 2 MB (RAM_END 0x1F000000) and the int8 KV cache
# for 16384 tokens (320 bytes per token) cannot fit. Expect the clamp message, a smaller ctx that
# is exactly what fits, KV end <= RAM_END, and the same tokens/logits as the Python reference.
"$PY" tools/llm_test.py job "$T/clamp.job" "load:0x1EC00000;seq:$TOK:$NG;unload"
"$PY" tools/llm_test.py expect "$T/exp-bigctx.json" "$T/tiny-bigctx.bin" --tokens $TOK --n $NG
run_job $K "$T/clamp.job" "$T/out-clamp.txt" 30 "$T/tiny-bigctx.bin@0x1EC00000"
if "$PY" tools/llm_test.py check "$T/exp-bigctx.json" "$T/out-clamp.txt" >/dev/null \
   && grep -aq 'ENGINE ctx clamped' "$T/out-clamp.txt" \
   && "$PY" tools/llm_test.py clamp-check "$T/out-clamp.txt" 16384 320 0x1F000000; then
    echo "PASS ctx_clamp"
else
    fail "ctx_clamp"
fi
# Tokenizer (FEAT-005): tiny SentencePiece (tiny-base) and byte-level BPE (tiny-nosubln) against
# the Python reference on the model's own tokenizer blob, then the real models if present.
for v in base nosubln; do
    "$PY" tools/ref_tokenizer.py blob "$T/tiny-$v.bin" "$PROMPTS" "$T/tokref-$v.txt" || fail "ref_tokenizer $v"
    if tok_run $K "$T/tiny-$v.bin" "$T/tokref-$v.txt" "tiny-$v"; then echo "PASS tokenizer tiny-$v"; else fail "tokenizer tiny-$v"; fi
done
# Kind 2 (Falcon pre-tokeniser): tiny-falcon against the Python implementation of the four
# stages (tools/ref_tokenizer.py, regex module with Unicode categories) on the Falcon prompts.
"$PY" tools/ref_tokenizer.py blob "$T/tiny-falcon.bin" "$FPROMPTS" "$T/tokref-falcon.txt" || fail "ref_tokenizer falcon"
if tok_run $K "$T/tiny-falcon.bin" "$T/tokref-falcon.txt" "tiny-falcon" "$FPROMPTS"; then echo "PASS tokenizer tiny-falcon"; else fail "tokenizer tiny-falcon"; fi
for m in bitnet_b1_58-large TriLM_560M TriLM_830M Falcon-E-1B-Instruct; do
    if [ -f "$FD/$m.bin" ]; then
        pr=$PROMPTS
        case "$m" in Falcon*) pr=$FPROMPTS ;; esac
        if tok_run $K "$FD/$m.bin" "tests/ref/tokenizer-$m.txt" "$m" "$pr"; then echo "PASS tokenizer $m"; else fail "tokenizer $m"; fi
    else
        echo "SKIP tokenizer $m: $FD/$m.bin not found"
    fi
done
make BUILD=build/llm-tokmut EXTRA_CFLAGS="-DLLM_JOB -DTOK_MUTATE" >/dev/null 2>&1 || fail "tok mutant build"
for v in base nosubln; do
    if tok_run build/llm-tokmut/kernel8.img "$T/tiny-$v.bin" "$T/tokref-$v.txt" "mut-$v" >/dev/null; then
        fail "tokenizer mutation on tiny-$v was not detected"
    else
        echo "PASS tokenizer mutation detected on tiny-$v"
    fi
done
if tok_run build/llm-tokmut/kernel8.img "$T/tiny-falcon.bin" "$T/tokref-falcon.txt" "mut-falcon" "$FPROMPTS" >/dev/null; then
    fail "tokenizer mutation on tiny-falcon was not detected"
else
    echo "PASS tokenizer mutation detected on tiny-falcon"
fi
# Mutations: each must make the comparison fail.
for m in 1 2 3; do
    mv=base
    [ $m = 3 ] && mv=int4
    make BUILD=build/llm-mut$m EXTRA_CFLAGS="-DLLM_JOB -DENGINE_MUTATE=$m" >/dev/null 2>&1 || fail "mutant $m build"
    run_job build/llm-mut$m/kernel8.img "$T/seq.job" "$T/out-mut$m.txt" 20 "$T/tiny-$mv.bin@0x00800000"
    if "$PY" tools/llm_test.py check "$T/exp-$mv.json" "$T/out-mut$m.txt" >/dev/null; then
        fail "mutation $m was not detected"
    else
        echo "PASS mutation_$m detected"
    fi
done
# Chat loop (FEAT-006)
chat_build 8
for v in base nosubln; do
    if "$PY" tools/chat_test.py "$T/tiny-$v.bin" build/chat8/kernel8.img --turns "the world|/clear|hello in" --maxgen 8 >"$T/chat-$v.txt"; then
        echo "PASS chat tiny-$v"
    else
        cat "$T/chat-$v.txt"; fail "chat tiny-$v"
    fi
done
if "$PY" tools/chat_test.py "$T/tiny-smallctx.bin" build/chat8/kernel8.img --turns "the world|in a|of the|world" --maxgen 8 --expect-reset >"$T/chat-smallctx.txt"; then
    echo "PASS chat tiny-smallctx reset"
else
    cat "$T/chat-smallctx.txt"; fail "chat tiny-smallctx reset"
fi
# Repetition penalty: on tiny-odd 24 tokens greedy repeats, so the penalty changes the reply.
# The normal kernel must match the penalised simulation, a -DCHAT_NOPEN kernel must not.
chat_build 24
chat_build 24 -DCHAT_NOPEN -nopen
if "$PY" tools/chat_test.py "$T/tiny-odd.bin" build/chat24/kernel8.img --turns "the world|hello in" --maxgen 24 >"$T/chat-odd.txt"; then
    echo "PASS chat tiny-odd repetition penalty"
else
    cat "$T/chat-odd.txt"; fail "chat tiny-odd repetition penalty"
fi
if "$PY" tools/chat_test.py "$T/tiny-odd.bin" build/chat24-nopen/kernel8.img --turns "the world|hello in" --maxgen 24 >/dev/null; then
    fail "CHAT_NOPEN kernel matched the penalised simulation (penalty not tested)"
else
    echo "PASS chat penalty mutation detected"
fi
# Instruct models (FEAT-005): chat template, stop at <|im_end|>, no sentence stop. seed 11 makes the
# tiny model emit the stop id once (turn 3 of tiny-instruct, turn 3 of tiny-instructsmall); a
# kernel built with -DCHAT_NOTMPL must not match the simulation.
"$PY" tools/gen_tiny_model.py "$T/tiny-instruct.bin" --variant instruct --seed 11 || fail "gen tiny-instruct"
"$PY" tools/gen_tiny_model.py "$T/tiny-instructsmall.bin" --variant instructsmall --seed 11 || fail "gen tiny-instructsmall"
chat_build 8 -DCHAT_MAXGEN_I=12 -i12
chat_build 8 "-DCHAT_MAXGEN_I=12 -DCHAT_NOTMPL" -notmpl
if "$PY" tools/chat_test.py "$T/tiny-instruct.bin" build/chat8-i12/kernel8.img --turns "the world|in a|hello in|/clear|of the" --maxgen-i 12 >"$T/chat-instruct.txt"; then
    echo "PASS chat tiny-instruct"
else
    cat "$T/chat-instruct.txt"; fail "chat tiny-instruct"
fi
if "$PY" tools/chat_test.py "$T/tiny-instructsmall.bin" build/chat8-i12/kernel8.img --turns "the world|in a|hello in|of the" --maxgen-i 12 --expect-reset >"$T/chat-instructsmall.txt"; then
    echo "PASS chat tiny-instructsmall reset"
else
    cat "$T/chat-instructsmall.txt"; fail "chat tiny-instructsmall reset"
fi
if "$PY" tools/chat_test.py "$T/tiny-instruct.bin" build/chat8-notmpl/kernel8.img --turns "the world|in a" --maxgen-i 12 >/dev/null; then
    fail "CHAT_NOTMPL kernel matched the templated simulation (template not tested)"
else
    echo "PASS chat template mutation detected"
fi
# Without a model the chat loop must not start.
qemu-system-aarch64 -M raspi3b -kernel build/chat8/kernel8.img -serial "file:$T/chat-nomodel.txt" -display none -monitor none >/dev/null 2>&1 &
pid=$!; sleep 8; kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
if grep -aq 'SELFTEST PASS' "$T/chat-nomodel.txt" && ! grep -aq 'ctx=\|> ' "$T/chat-nomodel.txt"; then
    echo "PASS chat skipped without a model"
else
    fail "chat without a model"
fi
exit $rc
