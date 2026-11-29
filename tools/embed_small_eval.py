#!/usr/bin/env python3
"""Host-only experiment: can a small embedding model (all-MiniLM-L6-v2, bge-small-en-v1.5) replace
nomic-embed-text for lore retrieval, alone or as the second stage after BM25? Uses the lore-rag
chunks and eval questions read-only, and the same hit rule as tools/bm25_eval.py.

  HF_HOME=/Volumes/FastDisk/ai/hf-cache python tools/embed_small_eval.py [--lore ~/lore-rag]

Chunk vectors are computed here on the Mac (what the Pi would receive precomputed); only the
question embedding would run on the Pi.
"""
import argparse, json, os, sys, time
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bm25_eval as B

MODELS = {
    # name: (hf repo, pooling, query prefix, doc prefix)
    "all-MiniLM-L6-v2": ("sentence-transformers/all-MiniLM-L6-v2", "mean", "", ""),
    "bge-small-en-v1.5": ("BAAI/bge-small-en-v1.5", "cls",
                          "Represent this sentence for searching relevant passages: ", ""),
}

def load(repo):
    tok = AutoTokenizer.from_pretrained(repo)
    m = AutoModel.from_pretrained(repo).eval()
    return tok, m

@torch.no_grad()
def embed(tok, m, pool, texts, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=512, return_tensors="pt")
        h = m(**b).last_hidden_state
        if pool == "cls":
            v = h[:, 0]
        else:
            mask = b["attention_mask"].unsqueeze(-1).float()
            v = (h * mask).sum(1) / mask.sum(1)
        out.append(torch.nn.functional.normalize(v, dim=-1).numpy())
    return np.concatenate(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lore", default=os.path.expanduser("~/lore-rag"))
    ap.add_argument("--world", default="corinthia")
    ap.add_argument("--depth", type=int, default=10, help="BM25 candidates for the two-stage setup")
    a = ap.parse_args()
    d = os.path.join(a.lore, "data", a.world)
    man = json.load(open(os.path.join(d, "manifest-nomic-embed-text.json")))
    by_id = {c["id"]: c for c in map(json.loads, open(os.path.join(d, "chunks.jsonl"), encoding="utf-8"))}
    chunks = [by_id[i] for i in man["chunks"]]
    qs = [q for q in map(json.loads, open(os.path.join(a.lore, "eval", "questions.jsonl"), encoding="utf-8"))
          if q["type"] != "negative"]
    n = len(chunks)
    print(f"{n} chunks, {len(qs)} answerable questions, BM25 depth {a.depth}\n")
    idx, _ = B.build_bm25([B.words(c["header"]) * 3 + B.words(c["text"]) for c in chunks])
    bm = [B.bm25_rank(idx, n, q["q"])[0] for q in qs]
    B.score("BM25 (title x3)", bm, chunks, qs)
    for name, (repo, pool, qp, dp) in MODELS.items():
        tok, m = load(repo)
        npar = sum(p.numel() for p in m.parameters())
        t = time.time()
        dv = embed(tok, m, pool, [dp + c["embed_text"] for c in chunks])
        dt = time.time() - t
        t = time.time()
        qv = embed(tok, m, pool, [qp + q["q"] for q in qs], bs=1)
        qt = (time.time() - t) / len(qs)
        alone = [np.argsort(-(dv @ v)) for v in qv]
        B.score(f"{name} alone", alone, chunks, qs)
        two = []
        for o, v in zip(bm, qv):
            cand = o[:a.depth]
            s = dv[cand] @ v
            rest = [i for i in o if i not in set(cand)]
            two.append(np.concatenate([cand[np.argsort(-s)], rest]))
        B.score(f"BM25 top{a.depth} -> {name}", two, chunks, qs)
        print(f"{'':34s} {npar / 1e6:.1f}M params ({npar / 2**20:.0f} MiB at int8), {dv.shape[1]} dims; "
              f"chunk vectors {n * dv.shape[1] / 2**20:.1f} MiB at int8; build {dt:.0f} s, query {qt * 1e3:.0f} ms (Mac CPU)\n")

if __name__ == "__main__":
    main()
