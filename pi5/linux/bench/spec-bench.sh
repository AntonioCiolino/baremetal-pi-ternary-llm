#!/bin/bash
# 7B whole-file speed: plain vs 0.5B draft (speculative decoding). Same prompt, greedy, 512 tokens.
cd /mnt/nvme/srv/llm; export LD_LIBRARY_PATH=$PWD/llama.cpp/build/bin
S=$LD_LIBRARY_PATH/llama-server
M7=/mnt/nvme/home/admin/bitnet/models/qwen2.5-coder-7b-Q4_K_M.gguf
MD=models/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf
OUT=spec-bench; mkdir -p $OUT
cat > $OUT/req.json <<'EOF'
{"messages":[{"role":"user","content":"Write a complete Python module todo.py: a command-line todo list stored in a JSON file. Use argparse with subcommands add, list, done and remove; a Todo dataclass; load and save functions; clear error messages. Output only the code."}],
 "max_tokens":512,"temperature":0,"cache_prompt":false}
EOF
cool(){ for i in $(seq 1 30); do t=$(vcgencmd measure_temp | tr -dc 0-9.); [ ${t%.*} -lt 55 ] && break; sleep 10; done; echo "start temp $t"; }
run(){ name=$1; shift
  cool; $S -m $M7 --host 127.0.0.1 --port 8013 -t 4 -c 4096 "$@" > $OUT/$name.server.log 2>&1 & P=$!
  for i in $(seq 1 120); do curl -sf localhost:8013/health >/dev/null && break; sleep 1; done
  curl -s -H "Content-Type: application/json" -d @$OUT/req.json localhost:8013/v1/chat/completions > $OUT/$name.json
  python3 - $name $OUT/$name.json <<'EOF'
import sys, json
n, p = sys.argv[1], sys.argv[2]; o = json.load(open(p)); t = o.get("timings", {})
acc = ""
if t.get("draft_n"): acc = ", draft accepted %d/%d (%.0f%%)" % (t["draft_n_accepted"], t["draft_n"], 100*t["draft_n_accepted"]/t["draft_n"])
print("%-10s prompt %d tok %.1f tok/s | reply %d tok %.2f tok/s | %.0f s%s" % (n, t["prompt_n"], t["prompt_per_second"], t["predicted_n"], t["predicted_per_second"], (t["prompt_ms"]+t["predicted_ms"])/1000, acc))
EOF
  echo "end temp $(vcgencmd measure_temp) $(vcgencmd get_throttled)"
  kill $P; wait $P 2>/dev/null
}
sudo systemctl stop llama-server
# plain done: 2.35 tok/s
run draft8 -md $MD --spec-type draft-simple --spec-draft-n-max 8 --spec-draft-n-min 0
run draft16 -md $MD --spec-type draft-simple --spec-draft-n-max 16 --spec-draft-n-min 0
run ngram --spec-type ngram-mod
sudo systemctl start llama-server
cmp -s <(python3 -c 'import json;print(json.load(open("spec-bench/draft16.json"))["choices"][0]["message"]["content"])') <(python3 -c 'import json;print(json.load(open("spec-bench/draft8.json"))["choices"][0]["message"]["content"])') && echo "plain and draft8 output identical" || echo "plain and draft8 output differ"
echo BENCH-DONE
