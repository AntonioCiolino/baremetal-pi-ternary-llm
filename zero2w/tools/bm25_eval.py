#!/usr/bin/env python3
"""Host-only experiment: would BM25 (keyword search, no model) be good enough as a retrieval
sidecar for the bare-metal kernel? Compares BM25 with DM Pal's embedding search on the lore-rag
eval set, using lore-rag's own chunks and hit@k rule (a chunk is a hit if it contains one of
the question's expect_any phrases). Reads lore-rag data read-only.

  python3 tools/bm25_eval.py [--lore ~/lore-rag] [--world corinthia] [--no-embed]

BM25 is scored the way the kernel would do it: every (word, chunk) weight is precomputed here,
quantised to 16-bit fixed point, and a query only sums the weights of its words. Words are
lowercase ASCII letter/digit runs, no stemming, a small stopword list.
"""
import argparse, json, math, os, re, sys, time, urllib.request
from collections import Counter, defaultdict
import numpy as np

STOP = set("""a an the of in on at to for from by with and or but is are was were be been being do does
did what who whom whose which why how when where that this these those it its they them their there
here as into about over under than then so if not no nor can could would should will shall may might
must has have had he she his her him i you we us our your my me""".split())
WORD = re.compile(r"[a-z0-9]+")

def words(text):
    return [w for w in WORD.findall(text.lower()) if w not in STOP]

def build_bm25(docs, k1=1.2, b=0.75, scale=None):
    """docs: list of token lists. Returns {word: [(doc, weight)]} and the fixed-point scale."""
    n = len(docs)
    avgdl = sum(map(len, docs)) / n
    df = Counter(w for d in docs for w in set(d))
    post = defaultdict(list)
    for i, d in enumerate(docs):
        tf = Counter(d)
        norm = k1 * (1 - b + b * len(d) / avgdl)
        for w, f in tf.items():
            idf = math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5))
            post[w].append((i, idf * f * (k1 + 1) / (f + norm)))
    mx = max(wt for p in post.values() for _, wt in p)
    scale = scale or 65535 / mx
    q = {w: [(i, int(round(wt * scale))) for i, wt in p] for w, p in post.items()}
    return q, scale

def bm25_rank(index, n, query):
    s = np.zeros(n, dtype=np.int64)
    for w in set(words(query)):
        for i, wt in index.get(w, ()):
            s[i] += wt
    return np.argsort(-s, kind="stable"), s

def ollama_embed(model, text):
    req = urllib.request.Request("http://localhost:11434/api/embed",
                                 data=json.dumps({"model": model, "input": [text], "keep_alive": "1h"}).encode(),
                                 headers={"Content-Type": "application/json"})
    v = np.array(json.load(urllib.request.urlopen(req, timeout=60))["embeddings"][0], dtype=np.float32)
    return v / np.linalg.norm(v)

def score(name, ranks, chunks, qs, ks=(1, 3, 5)):
    hits = {k: 0 for k in ks}
    rr, miss = [], []
    for q, order in zip(qs, ranks):
        phr = [p.lower() for p in q["expect_any"]]
        rank = next((r + 1 for r, i in enumerate(order[:50]) if any(p in chunks[i]["embed_text"].lower() for p in phr)), None)
        for k in ks:
            hits[k] += bool(rank and rank <= k)
        rr.append(1 / rank if rank else 0)
        if not rank or rank > 3:
            miss.append(f"{q['id']} rank {rank}: {q['q']}")
    n = len(qs)
    print(f"{name:34s} " + "  ".join(f"hit@{k} {hits[k]:2d}/{n} {hits[k] / n:4.0%}" for k in ks) + f"  MRR {np.mean(rr):.2f}")
    return miss

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lore", default=os.path.expanduser("~/lore-rag"))
    ap.add_argument("--world", default="corinthia")
    ap.add_argument("--model", default="nomic-embed-text")
    ap.add_argument("--no-embed", action="store_true")
    a = ap.parse_args()
    d = os.path.join(a.lore, "data", a.world)
    man = json.load(open(os.path.join(d, f"manifest-{a.model}.json")))
    by_id = {c["id"]: c for c in map(json.loads, open(os.path.join(d, "chunks.jsonl"), encoding="utf-8"))}
    chunks = [by_id[i] for i in man["chunks"]]            # the same chunk set the embedding index uses
    qs_all = [json.loads(l) for l in open(os.path.join(a.lore, "eval", "questions.jsonl"), encoding="utf-8")]
    qs = [q for q in qs_all if q["type"] != "negative"]
    print(f"{len(chunks)} chunks, {len(qs)} answerable questions ({len(qs_all) - len(qs)} negatives skipped)\n")

    results = {}
    for label, field in (("BM25 text", "text"), ("BM25 header + text", "embed_text")):
        t = time.time()
        idx, _ = build_bm25([words(c[field]) for c in chunks])
        bt = time.time() - t
        t = time.time()
        ranks = [bm25_rank(idx, len(chunks), q["q"])[0] for q in qs]
        qt = (time.time() - t) / len(qs)
        results[label] = score(label, ranks, chunks, qs)
        npost = sum(map(len, idx.values()))
        print(f"{'':34s} {len(idx)} words, {npost} postings: about {npost * 4 / 1024:.0f} KB of postings "
              f"(u16 chunk id + u16 weight) + {sum(len(w) + 8 for w in idx) / 1024:.0f} KB word table; "
              f"build {bt:.2f} s, query {qt * 1e3:.2f} ms (Python)")

    if not a.no_embed:
        vecs = np.load(os.path.join(d, f"vectors-{a.model}.npy"))
        pre = man["query_prefix"]
        t = time.time()
        qv = [ollama_embed(a.model, pre + q["q"]) for q in qs]
        et = (time.time() - t) / len(qs)
        ranks = [np.argsort(-(vecs @ v)) for v in qv]
        results["embed"] = score(f"embedding {a.model}", ranks, chunks, qs)
        print(f"{'':34s} query embed {et * 1e3:.0f} ms each (Ollama on this Mac)")
        # Hybrid: reciprocal rank fusion of BM25 header+text and the embedding ranking.
        idx, _ = build_bm25([words(c["embed_text"]) for c in chunks])
        bm = [bm25_rank(idx, len(chunks), q["q"])[0] for q in qs]
        fused = []
        for o1, o2 in zip(bm, ranks):
            r = np.zeros(len(chunks))
            for o in (o1, o2):
                r[o] += 1.0 / (60 + np.arange(1, len(chunks) + 1))
            fused.append(np.argsort(-r))
        score("hybrid (RRF, BM25 + embedding)", fused, chunks, qs)

    print("\nBM25 header + text misses (rank > 3):")
    for m in results["BM25 header + text"]:
        print("  " + m)

if __name__ == "__main__":
    main()
