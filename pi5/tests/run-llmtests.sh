#!/bin/sh
# Engine tests under QEMU virt (make test-llm). One kernel built with -DLLM_JOB runs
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
#   Kind 3 (Qwen pre-tokeniser, FEAT-001 of pi5-qwen-coder): tiny-qwen2 against the Python regex
#   implementation on tests/ref/tokenizer-prompts-qwen.txt (+ mutation); the real Qwen2.5-Coder file
#   against tests/ref/tokenizer-Qwen2.5-Coder.txt (HF ids, same for Qwen3) in --tok, SKIP if absent.
#   Engine: tiny-qwen2 (q/k/v biases) and tiny-qwen3 (per-head q/k RMSNorm, q dim != hidden) against
#   tools/ref_engine.py, mutations ENGINE_MUTATE=5 (no bias) and =6 (no qk-norm) must fail.
#   FEAT-002: tiny-qwen2i4 and tiny-llamai4 (FLAG_QACT: INT4 group-64 layers, int8 group-64 activations,
#   src/dotprod.S) against tools/ref_engine.py (same integer arithmetic and float order); prefill ==
#   sequential (engine_prefill vs engine_forward, 1/7/8/9/17 tokens, 4 cores and 1 core) on six tiny
#   models; tiny-i4bad rejected; mutations DOT_MUTATE=1 (self-test) and =2 (prefill) must fail.
#   FEAT-004 (pi5-qwen-coder): group fim, tiny-fim (H_CHAT 2) FIM completion over /fim ... /end blocks against the host
#   reference, the stop-id and /fimmax rules, tools/pi5_client.py over socket://, -DFIM_MUTATE must fail (see g_fim).
#   --multi-real [CODER.bin CHAT.bin]   (FEAT-005 of pi5-qwen-coder) the real 7B coder + 4B chat resident together:
#             greedy of both from the chain equal tests/ref/<model>-greedy.txt (ref_engine on the packed files), /model list and
#             switch, a chat turn equal to the single-model simulation. --fim-real [MODEL.bin]: one FIM completion through
#             tools/pi5_client.py equal to ref_engine. Both SKIP when the files are absent.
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
#             (documented near ties); a lower count fails. SKIP when a model file is absent or
#             larger than MODEL_MAX of the platform (TinyLlama-1.1B-Chat and Falcon-E-3B-Instruct
#             only run with PLATFORM=virt; the Zero 2 W holds at most 464 MiB).
#   The chat kernels are built with -DNO_SELFTEST -DCHAT_TRACE (no self-test before the prompt);
#   the generation caps come from a CHATCFG1 block at run time (tools/chat_test.py), so one kernel
#   (build/chat-t) serves every cap; only the mutation kernels are separate builds.
# Tolerance (tools/llm_test.py check): greedy tokens exact, top-1 exact, each top-5 logit
# within 1e-4 * max|ref logit|, logit sum within 1e-4 * sum|ref logit|.
cd "$(dirname "$0")/.." || exit 1
. tests/platform.sh || exit 1
rc=0
fail() { echo "FAIL: $1" >&2; rc=1; }
export PATH="/opt/homebrew/bin:$(brew --prefix llvm 2>/dev/null)/bin:$PATH"
PY=${TERN_PYTHON:-/Volumes/FastDisk/ai/bitnet-baremetal/venv/bin/python}
[ -x "$PY" ] || PY=python3
FD=/Volumes/FastDisk/ai/bitnet-baremetal
T=$BD/llmtest                      # JOB_ADDR (RAM_END - 0x10000, src/llmjob.S) comes from tests/platform.sh
MODEL2=$(hexadd $MODEL_BASE 0x800000)       # second model base of the switch test
CLAMP_BASE=$(hexadd $RAM_END -0x400000)    # the clamp test model sits 4 MB below RAM_END
mkdir -p "$T"
run_job() { # kernel job out timeout_s loader-file@addr...
    k=$1; job=$2; out=$3; secs=$4; shift 4
    dev=""
    for f in "$@"; do
        if [ "$(wc -c <"${f%@*}")" -gt 1073741824 ]; then      # macOS read() limit: load in pieces (tools/qemu_load.py)
            for d in $("$PY" tools/qemu_load.py "${f%@*}" "${f#*@}"); do dev="$dev -device $d"; done
        else
            dev="$dev -device loader,file=${f%@*},addr=${f#*@},force-raw=on"
        fi
    done
    rm -f "$out"
    # shellcheck disable=SC2086
    qemu-system-aarch64 $QEMU_MACHINE -kernel "$k" $dev \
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
QPROMPTS=tests/ref/tokenizer-prompts-qwen.txt     # kind 3 (Qwen): code, digits, contractions, tabs, CRLF, FIM and ChatML literals, non-ASCII
K=$BD/llm/kernel8.$KEXT
CK=$BD/chat-t/kernel8.$KEXT
tok_run() { # kernel model.bin ref name [prompts] -> runs the tokenizer job and compares; returns 1 on mismatch
    k=$1; model=$2; ref=$3; name=$4; pr=${5:-$PROMPTS}
    "$PY" tools/llm_test.py tok-job "$T/tok-$name.job" "$pr" || return 1
    run_job "$k" "$T/tok-$name.job" "$T/tok-$name.txt" ${TOK_TIMEOUT:-300} "$model@$MODEL_BASE"
    "$PY" tools/llm_test.py tok-check "$ref" "$T/tok-$name.txt"
}
if [ "$1" = "--tok" ]; then
    shift
    build_all "$BD/llm|-DLLM_JOB"
    if [ $# -ge 2 ]; then set -- "$1" "$2"; else set -- "$FD/bitnet_b1_58-large.bin" tests/ref/tokenizer-bitnet_b1_58-large.txt "$FD/TriLM_560M.bin" tests/ref/tokenizer-TriLM_560M.txt "$FD/TriLM_830M.bin" tests/ref/tokenizer-TriLM_830M.txt "$FD/Falcon-E-1B-Instruct.bin" tests/ref/tokenizer-Falcon-E-1B-Instruct.txt "$FD/TinyLlama-1.1B-Chat.bin" tests/ref/tokenizer-TinyLlama-1.1B-Chat.txt "$FD/Falcon-E-3B-Instruct.bin" tests/ref/tokenizer-Falcon-E-3B-Instruct.txt "$FD/Qwen2.5-Coder-0.5B-Instruct.bin" tests/ref/tokenizer-Qwen2.5-Coder.txt; fi
    while [ $# -ge 2 ]; do
        if [ -f "$1" ] && [ "$(wc -c <"$1")" -gt $((MODEL_MAX)) ]; then
            echo "SKIP: $1 larger than MODEL_MAX $MODEL_MAX on this platform"
        elif [ -f "$1" ]; then
            n=$(basename "$1" .bin)
            pr=$PROMPTS
            case "$n" in Falcon*) pr=$FPROMPTS ;; Qwen*) pr=$QPROMPTS ;; esac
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
        if "$PY" tools/chat_test.py "$MODEL" $BD/chat-t-nostop/kernel8.$KEXT --turns "The capital of France is" \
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
if [ "$1" = "--multi-real" ]; then
    # FEAT-005 of pi5-qwen-coder: the real coder (default Qwen2.5-Coder-7B) and chat (Qwen3-4B-Instruct-2507)
    # files resident together as one chain at MODEL_BASE (needs RAM for both: PLATFORM=virt, 8 GB).
    # (1) greedy tokens of each model, loaded from the chain, equal tests/ref/<model>-greedy.txt (tools/ref_engine.py
    # on the same packed file); (2) /model list and switch over the UART loop: tools/multi_test.py, the chat model's
    # turn equals its single-model simulation. SKIP when a file or reference is absent.
    shift
    CODER=${1:-$FD/Qwen2.5-Coder-7B.bin}; CHATM=${2:-$FD/Qwen3-4B-Instruct-2507.bin}
    cn=$(basename "$CODER" .bin); hn=$(basename "$CHATM" .bin)
    for f in "$CODER" "$CHATM" "tests/ref/$cn-greedy.txt" "tests/ref/$hn-greedy.txt"; do
        if [ ! -f "$f" ]; then echo "SKIP: $f not found"; exit 0; fi
    done
    s1=$(wc -c <"$CODER"); s2=$(wc -c <"$CHATM")
    if [ $((s1 % 2097152)) -ne 0 ] || [ $((s2 % 2097152)) -ne 0 ]; then echo "SKIP: files are not padded to 2 MiB (pack with --pad-2mb)"; exit 0; fi
    if [ $((s1 + s2)) -gt $((MODEL_MAX)) ]; then echo "SKIP: $((s1 + s2)) bytes > MODEL_MAX $MODEL_MAX"; exit 0; fi
    build_all "$BD/llm|-DLLM_JOB" "$BD/chat-t|-DNO_SELFTEST -DCHAT_TRACE"
    mkdir -p "$FD/logs"
    "$PY" tools/llm_test.py multi-job "$T/multi-real.job" "tests/ref/$cn-greedy.txt@$MODEL_BASE" "tests/ref/$hn-greedy.txt@$((MODEL_BASE + s1))" --dbg 1 || exit 1
    cat "tests/ref/$cn-greedy.txt" "tests/ref/$hn-greedy.txt" >"$T/multi-real.ref"
    out=$FD/logs/multi-real.txt
    run_job $K "$T/multi-real.job" "$out" ${REAL_TIMEOUT:-14400} "$CODER@$MODEL_BASE" "$CHATM@$(hexadd $MODEL_BASE $s1)"
    "$PY" tools/llm_test.py real-check "$T/multi-real.ref" "$out" --prompts 0 --n 99 || rc=1
    grep -a '^LLM \(load\|l=\|engine\)' "$out" | head
    if "$PY" tools/multi_test.py $CK --models "$CODER,$CHATM" --names , --maxgen 3 --maxgen-i 3 --timeout ${CHAT_T_TIMEOUT:-3600} \
        --script "/model|/model chat|What is the capital of France?|/model coder|/model|/model chat|/model 0|/model"; then
        echo "PASS multi-real: $cn + $hn resident, /model list and switch, chat turn equals the simulation"
    else
        fail "multi-real /model session"
    fi
    exit $rc
fi
if [ "$1" = "--fim-real" ]; then
    # One FIM completion end to end through tools/pi5_client.py over socket:// against a real FIM model file
    # (default Qwen2.5-Coder-7B); equals tools/ref_engine.py on the packed file. FIM_REAL_MAX tokens (default 8).
    shift
    MODEL=${1:-$FD/Qwen2.5-Coder-7B.bin}
    if [ ! -f "$MODEL" ]; then echo "SKIP: $MODEL not found"; exit 0; fi
    build_all "$BD/chat-t|-DNO_SELFTEST -DCHAT_TRACE"
    if CHAT_T_TIMEOUT=${CHAT_T_TIMEOUT:-3600} "$PY" tools/fim_test.py $CK "$MODEL" --real-client; then
        echo "PASS fim-real $(basename "$MODEL" .bin)"
    else
        fail "fim-real"
    fi
    exit $rc
fi
if [ "$1" = "--chat" ]; then
    MODEL=${2:-$FD/bitnet_b1_58-large.bin}
    if [ ! -f "$MODEL" ]; then echo "SKIP: $MODEL not found"; exit 0; fi
    if [ "$(wc -c <"$MODEL")" -gt $((MODEL_MAX)) ]; then echo "SKIP: $MODEL larger than MODEL_MAX $MODEL_MAX on this platform"; exit 0; fi
    build_all "$BD/chat-t|-DNO_SELFTEST -DCHAT_TRACE" "$BD/chat-t-nostop|-DNO_SELFTEST -DCHAT_TRACE -DCHAT_NOSTOP"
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
    build_all "$BD/llm|-DLLM_JOB"
    name=$(basename "$MODEL" .bin)
    mkdir -p "$FD/logs"
    "$PY" tools/llm_test.py real-job "$T/$name.job" "$REF" --n "$N" --prompts "$P" --dbg 1
    out=$FD/logs/engine-$name.txt
    run_job $K "$T/$name.job" "$out" ${REAL_TIMEOUT:-14400} "$MODEL@$MODEL_BASE"
    "$PY" tools/llm_test.py real-check "$REF" "$out" --prompts "$P" --n "$N" || rc=1
    grep -a '^LLM l=' "$out"
    exit $rc
fi
if [ "$1" = "--slow" ]; then
    # Slow tier (make test-llm-real): per real model ONE LLM_JOB boot with the tokenizer records
    # and the greedy sequences, then the real chat turns. Up to 3 models at a time.
    shift                               # optional model names: run only those
    SEL=" $* "
    build_all "$BD/llm|-DLLM_JOB" "$BD/chat-t|-DNO_SELFTEST -DCHAT_TRACE" "$BD/chat-t-nostop|-DNO_SELFTEST -DCHAT_TRACE -DCHAT_NOSTOP"
    mkdir -p "$FD/logs"
    rm -f "$T"/slow-res-*.txt
    slow_model() { # name minimum-greedy-matches prompts-file [tokenizer-ref [nochat]]
        m=$1; minm=$2; pr=$3; tokref=${4:-tests/ref/tokenizer-$m.txt}; nochat=$5
        if [ ! -f "$FD/$m.bin" ]; then echo "SKIP $m: $FD/$m.bin not found"; return 0; fi
        if [ ! -f "tests/ref/$m-greedy.txt" ]; then echo "SKIP $m: tests/ref/$m-greedy.txt not found"; return 0; fi
        sz=$(wc -c <"$FD/$m.bin")
        if [ "$sz" -gt $((MODEL_MAX)) ]; then echo "SKIP $m: $sz bytes > MODEL_MAX $MODEL_MAX on this platform"; return 0; fi
        gn=$("$PY" tools/llm_test.py ref-n "tests/ref/$m-greedy.txt")   # generated tokens per prompt in the reference
        "$PY" tools/llm_test.py slow-job "$T/slow-$m.job" "$pr" "tests/ref/$m-greedy.txt" --n "$gn" --prompts 0 --dbg 1 || return 1
        out=$FD/logs/slow-$m.txt
        run_job $K "$T/slow-$m.job" "$out" ${REAL_TIMEOUT:-14400} "$FD/$m.bin@$MODEL_BASE"
        if "$PY" tools/llm_test.py tok-check "$tokref" "$out"; then echo "PASS tokenizer $m"; else echo "FAIL: tokenizer $m"; fi
        g=$("$PY" tools/llm_test.py real-check "tests/ref/$m-greedy.txt" "$out" --prompts 0 --n "$gn")
        echo "$g" | grep -a '^\(PASS\|FAIL\)' | sed 's/^/  greedy: /'
        k=$(echo "$g" | grep -ac '^PASS')
        if [ "$k" -ge "$minm" ]; then echo "PASS greedy $m: $k matches (documented minimum $minm)"; else echo "FAIL: greedy $m: $k matches, documented minimum $minm"; fi
        if [ -n "$nochat" ]; then echo "SKIP chat $m: FIM base model (see --fim-real)"
        elif real_chat "$FD/$m.bin"; then echo "PASS chat $m"; else echo "FAIL: chat $m"; fi
    }
    pids=""
    for spec in "TriLM_830M 5 $PROMPTS" "Falcon-E-1B-Instruct 3 $FPROMPTS" "TriLM_560M 5 $PROMPTS" "bitnet_b1_58-large 6 $PROMPTS" "TinyLlama-1.1B-Chat 3 $PROMPTS" "Falcon-E-3B-Instruct 4 $FPROMPTS" "Qwen2.5-Coder-7B 5 $QPROMPTS tests/ref/tokenizer-Qwen2.5-Coder.txt nochat" "Qwen3-4B-Instruct-2507 5 $QPROMPTS tests/ref/tokenizer-Qwen3.txt" "Qwen2.5-Coder-1.5B 5 $QPROMPTS tests/ref/tokenizer-Qwen2.5-Coder.txt nochat" "Qwen3-1.7B 5 $QPROMPTS tests/ref/tokenizer-Qwen3.txt" "Qwen2.5-Coder-0.5B 3 $QPROMPTS tests/ref/tokenizer-Qwen2.5-Coder.txt nochat"; do
        set -- $spec
        case "$SEL" in "  ") ;; *" $1 "*) ;; *) continue ;; esac
        while [ "$(for p in $pids; do kill -0 "$p" 2>/dev/null && echo x; done | wc -l)" -ge 3 ]; do sleep 1; done
        slow_model "$1" "$2" "$3" "$4" "$5" >"$T/slow-res-$1.txt" 2>&1 &
        pids="$pids $!"
    done
    for p in $pids; do wait "$p"; done
    for m in bitnet_b1_58-large TriLM_560M TriLM_830M Falcon-E-1B-Instruct TinyLlama-1.1B-Chat Falcon-E-3B-Instruct Qwen2.5-Coder-7B Qwen3-4B-Instruct-2507 Qwen2.5-Coder-1.5B Qwen3-1.7B Qwen2.5-Coder-0.5B; do [ -f "$T/slow-res-$m.txt" ] && cat "$T/slow-res-$m.txt"; done
    cat "$T"/slow-res-*.txt | grep -aq '^FAIL' && rc=1
    exit $rc
fi
# ---- Default tier: tiny models only. Independent groups run as background QEMU jobs; their
# output goes to $T/res-<group>.txt and is printed in a fixed order afterwards.
build_all "$BD/llm|-DLLM_JOB" "$BD/llm-1c|-DLLM_JOB -DSINGLE_CORE" "$BD/llm-nowake|-DLLM_JOB -DSMP_NOWAKE" \
    "$BD/llm-smpmut|-DLLM_JOB -DSMP_MUTATE" "$BD/llm-tokmut|-DLLM_JOB -DTOK_MUTATE" \
    "$BD/llm-mut1|-DLLM_JOB -DENGINE_MUTATE=1" "$BD/llm-mut2|-DLLM_JOB -DENGINE_MUTATE=2" \
    "$BD/llm-mut3|-DLLM_JOB -DENGINE_MUTATE=3" "$BD/llm-mut4|-DLLM_JOB -DENGINE_MUTATE=4" \
    "$BD/llm-mut5|-DLLM_JOB -DENGINE_MUTATE=5" "$BD/llm-mut6|-DLLM_JOB -DENGINE_MUTATE=6" \
    "$BD/chat-t|-DNO_SELFTEST -DCHAT_TRACE" "$BD/chat-t-nopen|-DNO_SELFTEST -DCHAT_TRACE -DCHAT_NOPEN" \
    "$BD/chat-t-notmpl|-DNO_SELFTEST -DCHAT_TRACE -DCHAT_NOTMPL" "$BD/chat-full|-DCHAT_TRACE" \
    "$BD/chat-t-capnostop|-DNO_SELFTEST -DCHAT_TRACE -DCHAT_CAPNOSTOP" \
    "$BD/chat-t-nosys|-DNO_SELFTEST -DCHAT_TRACE -DCHAT_NOSYS" \
    "$BD/chat-t-sampmut|-DNO_SELFTEST -DCHAT_TRACE -DSAMP_MUTATE" \
    "$BD/chat-t-slotmut|-DNO_SELFTEST -DCHAT_TRACE -DSLOT_MUTATE" \
    "$BD/chat-t-fimmut|-DNO_SELFTEST -DCHAT_TRACE -DFIM_MUTATE" \
    "$BD/llm-dotmut2|-DLLM_JOB -DDOT_MUTATE=2" "$BD/selftest-dotmut1|-DDOT_MUTATE=1"
"$PY" tools/gen_tiny_model.py --all "$T" || fail "gen_tiny_model.py"
TOK=1,17,42,99,250,3,7
NG=8
"$PY" tools/llm_test.py job "$T/seq.job" "load;seq:$TOK:$NG;unload"
"$PY" tools/llm_test.py job "$T/switch.job" \
    "load;seq:$TOK:$NG;unload;load:$MODEL2;seq:$TOK:$NG;unload"
"$PY" tools/llm_test.py job "$T/clamp.job" "load:$CLAMP_BASE;seq:$TOK:$NG;unload"
K1=$BD/llm-1c/kernel8.$KEXT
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
    run_job $K "$T/seq.job" "$T/out-$v.txt" 20 "$T/tiny-$v.bin@$MODEL_BASE"
    "$PY" tools/llm_test.py check "$T/exp-$v.json" "$T/out-$v.txt" || fail "tiny-$v"
    run_job $K1 "$T/seq.job" "$T/out1c-$v.txt" 20 "$T/tiny-$v.bin@$MODEL_BASE"
    same_1c "tiny-$v" "$T/out-$v.txt" "$T/out1c-$v.txt"
}
# Model switch: tiny-base at MODEL_BASE, then tiny-odd (other dims) at 16MB, same run.
g_switch() {
    "$PY" tools/llm_test.py expect "$T/exp-switch.json" "$T/tiny-base.bin" "$T/tiny-odd.bin" --tokens $TOK --n $NG
    run_job $K "$T/switch.job" "$T/out-switch.txt" 20 "$T/tiny-base.bin@$MODEL_BASE" "$T/tiny-odd.bin@$MODEL2"
    if "$PY" tools/llm_test.py check "$T/exp-switch.json" "$T/out-switch.txt"; then
        echo "PASS model_switch"
    else
        fail "model_switch"
    fi
    run_job $K1 "$T/switch.job" "$T/out1c-switch.txt" 20 "$T/tiny-base.bin@$MODEL_BASE" "$T/tiny-odd.bin@$MODEL2"
    same_1c switch "$T/out-switch.txt" "$T/out1c-switch.txt"
}
# Start-up fallback (-DSMP_NOWAKE: cores 1-3 never started): smp_settle must report one core and
# the engine must give the same output as the four-core kernel, serially on core 0, not hang.
g_nowake() {
    run_job $BD/llm-nowake/kernel8.$KEXT "$T/seq.job" "$T/out-nowake.txt" 20 "$T/tiny-base.bin@$MODEL_BASE"
    if grep -aq "SMP cores=1 (cores 1-3 did not start" "$T/out-nowake.txt" \
        && "$PY" tools/llm_test.py same-output "$T/out-nowake.txt" "$T/out-base.txt" >/dev/null \
        && grep -aq "SMP cores=4" "$T/out-base.txt"; then
        echo "PASS smp start-up fallback (cores 1-3 missing -> core 0 alone, same output)"
    else
        fail "smp start-up fallback"
    fi
}
# Partition mutation (-DSMP_MUTATE: smp_range drops the last row of every chunk): both the
# reference comparison and the 1c/4c comparison must fail.
g_smpmut() {
    for mv in base llama; do
        "$PY" tools/llm_test.py expect "$T/exp-smpmut-$mv.json" "$T/tiny-$mv.bin" --tokens $TOK --n $NG
        run_job $BD/llm-smpmut/kernel8.$KEXT "$T/seq.job" "$T/out-smpmut-$mv.txt" 20 "$T/tiny-$mv.bin@$MODEL_BASE"
        run_job $K1 "$T/seq.job" "$T/out1c-smpmut-$mv.txt" 20 "$T/tiny-$mv.bin@$MODEL_BASE"
        if "$PY" tools/llm_test.py check "$T/exp-smpmut-$mv.json" "$T/out-smpmut-$mv.txt" >/dev/null; then
            fail "smp partition mutation not detected by the reference check ($mv)"
        elif "$PY" tools/llm_test.py same-output "$T/out-smpmut-$mv.txt" "$T/out1c-smpmut-$mv.txt" >/dev/null; then
            fail "smp partition mutation not detected by the 1c/4c check ($mv)"
        else
            echo "PASS smp partition mutation detected ($mv: INT8 layer job included when llama)"
        fi
    done
}
# Engine ctx clamp (FEAT-004 path 'ENGINE ctx clamped'): tiny-bigctx has header ctx 16384 and is
# loaded at 0x1EC00000, so the heap above it is 2 MB (RAM_END 0x1F000000) and the int8 KV cache
# for 16384 tokens (320 bytes per token) cannot fit. Expect the clamp message, a smaller ctx that
# is exactly what fits, KV end <= RAM_END, and the same tokens/logits as the Python reference.
g_clamp() {
    "$PY" tools/llm_test.py expect "$T/exp-bigctx.json" "$T/tiny-bigctx.bin" --tokens $TOK --n $NG
    run_job $K "$T/clamp.job" "$T/out-clamp.txt" 30 "$T/tiny-bigctx.bin@$CLAMP_BASE"
    if "$PY" tools/llm_test.py check "$T/exp-bigctx.json" "$T/out-clamp.txt" >/dev/null \
       && grep -aq 'ENGINE ctx clamped' "$T/out-clamp.txt" \
       && "$PY" tools/llm_test.py clamp-check "$T/out-clamp.txt" 16384 320 $RAM_END; then
        echo "PASS ctx_clamp"
    else
        fail "ctx_clamp"
    fi
    run_job $K1 "$T/clamp.job" "$T/out1c-clamp.txt" 30 "$T/tiny-bigctx.bin@$CLAMP_BASE"
    same_1c tiny-bigctx "$T/out-clamp.txt" "$T/out1c-clamp.txt"
}
# Tokenizer (FEAT-005): tiny SentencePiece (tiny-base) and byte-level BPE (tiny-nosubln); kind 2
# (Falcon pre-tokeniser) tiny-falcon against the Python four-stage implementation on the Falcon
# prompts; each also against the -DTOK_MUTATE kernel (reversed merge priority), which must fail.
g_tok() { # variant prompts-file
    v=$1; pr=$2
    "$PY" tools/ref_tokenizer.py blob "$T/tiny-$v.bin" "$pr" "$T/tokref-$v.txt" || fail "ref_tokenizer $v"
    if tok_run $K "$T/tiny-$v.bin" "$T/tokref-$v.txt" "tiny-$v" "$pr"; then echo "PASS tokenizer tiny-$v"; else fail "tokenizer tiny-$v"; fi
    if tok_run $BD/llm-tokmut/kernel8.$KEXT "$T/tiny-$v.bin" "$T/tokref-$v.txt" "mut-$v" "$pr" >/dev/null; then
        fail "tokenizer mutation on tiny-$v was not detected"
    else
        echo "PASS tokenizer mutation detected on tiny-$v"
    fi
}
# Engine mutations: each must make the comparison fail.
g_mut() { # m
    m=$1; mv=base
    [ "$m" = 3 ] && mv=int4
    [ "$m" = 4 ] && mv=llama
    [ "$m" = 5 ] && mv=qwen2
    [ "$m" = 6 ] && mv=qwen3
    "$PY" tools/llm_test.py expect "$T/exp-mut$m.json" "$T/tiny-$mv.bin" --tokens $TOK --n $NG
    run_job $BD/llm-mut$m/kernel8.$KEXT "$T/seq.job" "$T/out-mut$m.txt" 20 "$T/tiny-$mv.bin@$MODEL_BASE"
    if "$PY" tools/llm_test.py check "$T/exp-mut$m.json" "$T/out-mut$m.txt" >/dev/null; then
        fail "mutation $m was not detected"
    else
        echo "PASS mutation_$m detected"
    fi
}
# FEAT-002 (pi5-qwen-coder): 4-bit layers (FLAG_QACT) and batched prefill.
# Prefill: for prompt lengths 1, 7, 8, 9, 17 (PF_B = 8: one chunk, a full chunk, a chunk plus one,
# three chunks) a SEQ record (engine_forward per token) and a PREFILL record (engine_prefill) must
# give the same top-5 values, logit sum and greedy tokens, on 4 cores and on -DSINGLE_CORE.
g_prefill() {
    "$PY" tools/llm_test.py pf-job "$T/pf.job"
    for v in qwen2i4 llamai4 base llama qwen3 odd; do
        run_job $K "$T/pf.job" "$T/out-pf-$v.txt" 30 "$T/tiny-$v.bin@$MODEL_BASE"
        run_job $K1 "$T/pf.job" "$T/out1c-pf-$v.txt" 30 "$T/tiny-$v.bin@$MODEL_BASE"
        if "$PY" tools/llm_test.py pf-check "$T/out-pf-$v.txt" && "$PY" tools/llm_test.py pf-check "$T/out1c-pf-$v.txt" \
            && "$PY" tools/llm_test.py same-output "$T/out-pf-$v.txt" "$T/out1c-pf-$v.txt" >/dev/null; then
            echo "PASS prefill == sequential tiny-$v (1, 7, 8, 9, 17 tokens; 1c == 4c)"
        else
            fail "prefill tiny-$v"
        fi
    done
}
# A FLAG_QACT file whose hidden size is not a multiple of 64 must be rejected (ENGINE FAIL 1).
g_i4bad() {
    run_job $K "$T/seq.job" "$T/out-i4bad.txt" 20 "$T/tiny-i4bad.bin@$MODEL_BASE"
    if grep -aq 'ENGINE FAIL 1' "$T/out-i4bad.txt"; then
        echo "PASS FLAG_QACT with hidden % 64 != 0 rejected"
    else
        fail "FLAG_QACT with hidden % 64 != 0 not rejected"
    fi
}
# Mutations: -DDOT_MUTATE=1 (ternary udot, i4 high nibbles dropped) must fail the self-test;
# -DDOT_MUTATE=2 (prefill positions off by one) must fail the prefill comparison.
g_dotmut() {
    out=$T/out-dotmut1.txt
    rm -f "$out"
    qemu-system-aarch64 $QEMU_MACHINE -kernel $BD/selftest-dotmut1/kernel8.$KEXT -serial "file:$out" -display none -monitor none >/dev/null 2>&1 &
    pid=$!
    i=0
    while [ "$i" -lt 300 ]; do
        grep -aq 'SELFTEST \(PASS\|FAIL\)' "$out" 2>/dev/null && break
        sleep 0.1; i=$((i + 1))
    done
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    if grep -aq 'SELFTEST FAIL' "$out" && grep -aq 'FAIL i4_dot_g64' "$out" && grep -aq 'FAIL all_minus1 packed' "$out"; then
        echo "PASS DOT_MUTATE=1 detected by the self-test (ternary and i4 kernels)"
    else
        fail "DOT_MUTATE=1 not detected by the self-test"
    fi
    "$PY" tools/llm_test.py pf-job "$T/pf-mut.job"
    run_job $BD/llm-dotmut2/kernel8.$KEXT "$T/pf-mut.job" "$T/out-dotmut2.txt" 30 "$T/tiny-qwen2i4.bin@$MODEL_BASE"
    if "$PY" tools/llm_test.py pf-check "$T/out-dotmut2.txt" >/dev/null; then
        fail "DOT_MUTATE=2 (prefill position) not detected"
    else
        echo "PASS DOT_MUTATE=2 detected (prefill != sequential)"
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
    if ct chat-odd-nopen.txt tiny-odd "the world|hello in" $BD/chat-t-nopen/kernel8.$KEXT --maxgen 24; then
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
    if ct chat-system-mut.txt tiny-instruct "the world|in a" $BD/chat-t-nosys/kernel8.$KEXT --maxgen 8 --maxgen-i 12; then
        fail "CHAT_NOSYS kernel matched the simulation (system turn not tested)"
    else
        echo "PASS chat system mutation detected"
    fi
}
g_chat_llamainst() {
    if ct chat-llamainst.txt tiny-llamainst "the world|in a|hello in|/clear|of the" $CK --maxgen 8 --maxgen-i 12; then
        echo "PASS chat tiny-llamainst (INT8 layers, zephyr-style template)"
    else
        cat "$T/chat-llamainst.txt"; fail "chat tiny-llamainst"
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
    if ct chat-notmpl.txt tiny-instruct "the world|in a" $BD/chat-t-notmpl/kernel8.$KEXT --maxgen 8 --maxgen-i 12; then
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
    if ct chat-samp-mut.txt tiny-int4 "$SAMP_TURNS" $BD/chat-t-sampmut/kernel8.$KEXT --replay --maxgen 8; then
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
    if ct chat-cap-mut.txt tiny-instruct "the world|in a|hello in" $BD/chat-t-capnostop/kernel8.$KEXT --maxgen 8 --maxgen-i 3; then
        fail "CHAT_CAPNOSTOP kernel matched the simulation (cap not tested)"
    else
        echo "PASS chat cap mutation detected"
    fi
}
# Several models on one card (FEAT-003, tools/multi_test.py): the files are chained at 2 MiB boundaries,
# /model lists and switches, every model keeps its own conversation (ctx= counter, KV, template,
# sampler) while others are used in between. The expected output is the single-model simulation of each
# model's own lines. Two models of different kind (instruct + Qwen2 biases), three models (SentencePiece,
# instruct, INT4 Qwen2), an invalid second header, and the -DSLOT_MUTATE kernel (a switch back does not
# restore the position) which must fail.
mt() { # out-file kernel models names script extra...
    o=$1; k=$2; ms=$3; ns=$4; sc=$5; shift 5
    "$PY" tools/multi_test.py "$k" --models "$ms" --names "$ns" --script "$sc" --maxgen 8 --maxgen-i 12 \
        --timeout ${CHAT_T_TIMEOUT:-60} "$@" >"$T/$o" 2>&1
}
MULTI2="the world|/model|/model 1|hello in|/model|/model chat|in a|/model coder|of the|/model 0|/clear|/model 1|/model nosuch|/model 5|/model"
g_multi() {
    if mt multi2.txt $CK "$T/tiny-instruct.bin,$T/tiny-qwen2.bin" chat,coder "$MULTI2"; then
        echo "PASS multi two models: list, switch by number and name, conversations independent"
    else
        cat "$T/multi2.txt"; fail "multi two models"
    fi
    if mt multi3.txt $CK "$T/tiny-base.bin,$T/tiny-instruct.bin,$T/tiny-qwen2i4.bin" first,chat, \
        "the world|/model 1|hello in|/model 2|the world|/model|/model 0|in a|/model 2|in a|/model chat|of the|/model first|/model"; then
        echo "PASS multi three models (third unnamed)"
    else
        cat "$T/multi3.txt"; fail "multi three models"
    fi
    if mt multi-bad.txt $CK "$T/tiny-base.bin,$T/tiny-instruct.bin" a,b "the world|/model|/model 1|in a" --bad-second; then
        echo "PASS multi invalid second header ends the chain"
    else
        cat "$T/multi-bad.txt"; fail "multi invalid second header"
    fi
    if mt multi-mut.txt $BD/chat-t-slotmut/kernel8.$KEXT "$T/tiny-instruct.bin,$T/tiny-qwen2.bin" chat,coder "$MULTI2"; then
        fail "SLOT_MUTATE kernel passed the multi test (conversation state not tested)"
    else
        echo "PASS multi mutation detected"
    fi
}
# scripts/prep-sd-pi5.sh --dry-run with several models: one initramfs line with the comma-separated
# list, all but the last file padded to 2 MiB, --split refused; the single-file form is unchanged.
g_prep() {
    d=$T/prep; rm -rf "$d"; mkdir -p "$d/fw" "$d/card"
    echo fake >"$d/fw/bcm2712-rpi-5-b.dtb"
    out=$d/out.txt
    pr() { PI5_FW_DIR="$d/fw" PI5_BUILD="$d/b" sh scripts/prep-sd-pi5.sh "$d/card" --dry-run "$@"; }
    A=$T/tiny-instruct.bin; Bm=$T/tiny-qwen2.bin
    if pr --model "$A" --model "$Bm" >"$out" 2>&1 \
        && grep -q "initramfs model0.bin,model1.bin 0x00800000" "$out" \
        && grep -q "would: cp $A $d/card/model0.bin" "$out" && grep -q "would: dd .*model0.bin.*seek=2097152" "$out" \
        && grep -q "would: cp $Bm $d/card/model1.bin" "$out" && ! grep -q "would: dd .*model1.bin" "$out" \
        && pr --model "$A" >"$d/one.txt" 2>&1 && grep -q "initramfs model.bin 0x00800000" "$d/one.txt" \
        && grep -q "would: cp $A $d/card/model.bin" "$d/one.txt" \
        && ! pr --model "$A" --model "$Bm" --split 1 >"$d/split.txt" 2>&1 && grep -q "cannot be combined" "$d/split.txt"; then
        echo "PASS prep-sd-pi5 --dry-run with two models (one initramfs line, padding), single form unchanged"
    else
        cat "$out" "$d/one.txt" "$d/split.txt" 2>/dev/null; fail "prep-sd-pi5 several models"
    fi
    # Header UART: the default config.txt carries pciex4_reset=0 and the kernel has the header console;
    # --no-hdr-uart drops the line (and its comment) and builds with -DHDR_OFF.
    if grep -q "^  pciex4_reset=0" "$d/one.txt" && grep -q "^  # \[hdr\]" "$d/one.txt" \
        && pr --no-model --no-hdr-uart >"$d/nohdr.txt" 2>&1 && ! grep -q "pciex4_reset" "$d/nohdr.txt" \
        && ! grep -q "\[hdr\]" "$d/nohdr.txt" && grep -q "uart_2ndstage=1" "$d/nohdr.txt" \
        && [ "$(llvm-nm "$d/b/hdruart.o" | grep -c hdr_init)" = 0 ]; then
        echo "PASS prep-sd-pi5 header UART: pciex4_reset=0 by default, absent and -DHDR_OFF with --no-hdr-uart"
    else
        cat "$d/one.txt" "$d/nohdr.txt" 2>/dev/null; fail "prep-sd-pi5 header UART option"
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
# Code completion (FEAT-004, tools/fim_test.py): tiny-fim (chat kind 2, Qwen-style FIM tokens, stop-class ids)
# on the chat kernel. /fim blocks (marker mid line, none, two markers, tabs/CR/control bytes, non-ASCII, empty,
# over-length, longer than the context) against the host reference (prompt ids, completion ids and text, FIM-BEGIN/
# FIM-END framing, ctx=0 after), stop-id and /fimmax cap rules both exercised, an unsupported model, tools/pi5_client.py
# over a QEMU TCP serial (socket://), and the -DFIM_MUTATE kernel (prefix and suffix swapped) which must fail.
fimt() { # out-file extra-args... kernel model
    o=$1; shift
    "$PY" tools/fim_test.py "$@" >"$T/$o" 2>&1
}
g_fim() {
    if fimt fim.txt $CK "$T/tiny-fim.bin"; then
        echo "PASS fim blocks, stop rule, cap, over-length, context, stateless"
        grep -a '^PASS' "$T/fim.txt"
    else
        cat "$T/fim.txt"; fail "fim blocks"
    fi
    if fimt fim-unsup.txt $CK "$T/tiny-instruct.bin" --unsupported; then
        grep -a '^PASS' "$T/fim-unsup.txt"
    else
        cat "$T/fim-unsup.txt"; fail "fim unsupported model"
    fi
    if fimt fim-client.txt $CK "$T/tiny-fim.bin" --client; then
        grep -a '^PASS' "$T/fim-client.txt"
    else
        cat "$T/fim-client.txt"; fail "fim client"
    fi
    if fimt fim-mut.txt $BD/chat-t-fimmut/kernel8.$KEXT "$T/tiny-fim.bin"; then
        fail "FIM_MUTATE kernel passed the fim test (prefix/suffix order not tested)"
    else
        echo "PASS fim mutation detected"
    fi
}
# Without a model the chat loop must not start: the self-test finishes, then nothing follows.
g_nomodel() {
    out=$T/chat-nomodel.txt
    rm -f "$out"
    qemu-system-aarch64 $QEMU_MACHINE -kernel $BD/chat-full/kernel8.$KEXT -serial "file:$out" -display none -monitor none >/dev/null 2>&1 &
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
GROUPS_ORDER="engine-base engine-gqa engine-untied engine-nosubln engine-odd engine-oddf engine-int4 engine-int4odd engine-llama engine-llamaodd engine-qwen2 engine-qwen3 engine-qwen2i4 engine-llamai4 prefill i4bad dotmut switch smpmut clamp tok-base tok-nosubln tok-falcon tok-qwen mut1 mut2 mut3 mut4 mut5 mut6 chat-base chat-llama chat-nosubln chat-smallctx chat-odd chat-instruct chat-llamainst chat-system chat-instructsmall chat-notmpl chat-cap chat-sample multi fim prep tie nomodel"
pids=""
for g in $GROUPS_ORDER; do
    case $g in
        engine-*) f="g_engine ${g#engine-}" ;;
        switch) f=g_switch ;;
        prefill) f=g_prefill ;;
        i4bad) f=g_i4bad ;;
        dotmut) f=g_dotmut ;;
        smpmut) f=g_smpmut ;;
        clamp) f=g_clamp ;;
        tok-base) f="g_tok base $PROMPTS" ;;
        tok-nosubln) f="g_tok nosubln $PROMPTS" ;;
        tok-falcon) f="g_tok falcon $FPROMPTS" ;;
        tok-qwen) f="g_tok qwen2 $QPROMPTS" ;;
        mut*) f="g_mut ${g#mut}" ;;
        chat-base) f="g_chat_tiny base" ;;
        chat-nosubln) f="g_chat_tiny nosubln" ;;
        chat-llama) f="g_chat_tiny llama" ;;
        chat-llamainst) f=g_chat_llamainst ;;
        chat-smallctx) f=g_chat_smallctx ;;
        chat-odd) f=g_chat_odd ;;
        chat-instruct) f=g_chat_instruct ;;
        chat-system) f=g_chat_system ;;
        chat-instructsmall) f=g_chat_instructsmall ;;
        chat-notmpl) f=g_chat_notmpl ;;
        chat-cap) f=g_chat_cap ;;
        chat-sample) f=g_chat_sample ;;
        multi) f=g_multi ;;
        fim) f=g_fim ;;
        prep) f=g_prep ;;
        tie) f=g_tie ;;
        nomodel) f=g_nomodel ;;
    esac
    # Groups run in parallel. On virt (4-vCPU QEMUs whose wfe waits spin under TCG) all groups at
    # once oversubscribe the host so far that a 1 s job passes its 20 s limit; cap them there.
    # GROUPS_PAR overrides; 0 = no cap (the Zero 2 W default).
    if [ "${GROUPS_PAR:=$([ "$PLATFORM" = virt ] && echo 4 || echo 0)}" -gt 0 ]; then
        while [ "$(for p in $pids; do kill -0 "$p" 2>/dev/null && echo x; done | wc -l)" -ge "$GROUPS_PAR" ]; do sleep 0.2; done
    fi
    # shellcheck disable=SC2086
    ( eval "$f" ) >"$T/res-$g.txt" 2>&1 &
    pids="$pids $!"
done
for p in $pids; do wait "$p"; done
( g_nowake ) >"$T/res-nowake.txt" 2>&1
for g in $GROUPS_ORDER nowake; do cat "$T/res-$g.txt"; done
cat "$T"/res-*.txt | grep -aq '^FAIL' && rc=1
exit $rc
