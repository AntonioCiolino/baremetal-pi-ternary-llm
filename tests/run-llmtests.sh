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
for v in base gqa untied nosubln odd oddf; do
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
# Mutations: each must make the comparison fail.
for m in 1 2; do
    make BUILD=build/llm-mut$m EXTRA_CFLAGS="-DLLM_JOB -DENGINE_MUTATE=$m" >/dev/null 2>&1 || fail "mutant $m build"
    run_job build/llm-mut$m/kernel8.img "$T/seq.job" "$T/out-mut$m.txt" 20 "$T/tiny-base.bin@0x00800000"
    if "$PY" tools/llm_test.py check "$T/exp-base.json" "$T/out-mut$m.txt" >/dev/null; then
        fail "mutation $m was not detected"
    else
        echo "PASS mutation_$m detected"
    fi
done
exit $rc
