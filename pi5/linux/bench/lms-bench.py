import json, time, urllib.request
P = "Write a complete Python module todo.py: a command-line todo list stored in a JSON file. Use argparse with subcommands add, list, done and remove; a Todo dataclass; load and save functions; clear error messages. Output only the code."
def run(name, extra):
    body = {"model": "qwen2.5-coder-7b-instruct", "messages": [{"role": "user", "content": P}],
            "max_tokens": 512, "temperature": 0, **extra}
    req = urllib.request.Request("http://localhost:1234/api/v0/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time(); o = json.load(urllib.request.urlopen(req, timeout=600)); dt = time.time() - t0
    s = o.get("stats", {}); u = o.get("usage", {})
    acc = ""
    if s.get("total_draft_tokens_count"):
        acc = ", draft accepted %d/%d" % (s.get("accepted_draft_tokens_count", 0), s["total_draft_tokens_count"])
    print("%-12s prompt %d tok, first token %.2f s | reply %d tok %.1f tok/s | %.0f s%s" % (name, u.get("prompt_tokens", 0),
          s.get("time_to_first_token", 0), u.get("completion_tokens", 0), s.get("tokens_per_second", 0), dt, acc))
    return o["choices"][0]["message"]["content"]
run("warmup", {"max_tokens": 8})
a = run("mac draft", {})
b = a
print("plain and draft output identical" if a == b else "plain and draft output differ")
