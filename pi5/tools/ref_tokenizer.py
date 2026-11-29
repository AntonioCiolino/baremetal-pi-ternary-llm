#!/usr/bin/env python3
"""Host-only tokenizer references for tests/run-llmtests.sh (FEAT-005).
  ref_tokenizer.py hf TOKENIZER.json PROMPTS OUT      HF `tokenizers` ids (add_special_tokens)
  ref_tokenizer.py blob MODEL.bin PROMPTS OUT         independent Python implementation of the
        algorithm src/tokenizer.S runs, on the model file's tokenizer blob (used for the tiny
        vocabularies, which have no HF tokenizer). BPE pre-tokenising uses the real GPT-2
        regex with Unicode categories (the `regex` module), so it shows where the assembly
        approximation differs. Kind 2 (Falcon) implements the 4 pre-tokenizer stages of its
        tokenizer.json (Punctuation Contiguous, Split regex Isolated, ByteLevel, Split [0-9]
        Isolated) the same way.
  ref_tokenizer.py check MODEL.bin TOKENIZER.json PROMPTS    blob implementation vs HF
PROMPTS: one JSON string per line (tests/ref/tokenizer-prompts.txt). OUT: one JSON object per
line {"text": ..., "ids": [...]}. The first token is BOS when the model header has bos >= 0
(HF's post-processor does the same for the Llama tokenizer)."""
import json, os, string, struct, sys, unicodedata
import regex
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modelfile as mf
GPT2_PAT = regex.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
QWEN_PAT = regex.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
FALCON_PAT = regex.compile(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
def is_punct(c):
    """HF `Punctuation`: ASCII punctuation or Unicode category P*."""
    return c in string.punctuation or unicodedata.category(c).startswith("P")
def isolate(text, pat):
    """HF Split behaviour Isolated: every match and every gap between matches is a piece."""
    out, p = [], 0
    for m in pat.finditer(text):
        if m.start() > p:
            out.append(text[p:m.start()])
        if m.end() > m.start():
            out.append(m.group())
        p = m.end()
    if p < len(text):
        out.append(text[p:])
    return out
def falcon_pieces(text):
    """Stage 1 Punctuation Contiguous (runs of punctuation / runs of the rest), stage 2 the
    Split regex on each piece, stage 3 ByteLevel (no regex: bytes are mapped later), stage 4
    Split [0-9] Isolated."""
    s1, run = [], ""
    for c in text:
        if run and is_punct(c) != is_punct(run[-1]):
            s1.append(run)
            run = ""
        run += c
    if run:
        s1.append(run)
    s2 = [q for piece in s1 for q in isolate(piece, FALCON_PAT)]
    return [r for q in s2 for r in isolate(q, regex.compile(r"[0-9]"))]
def load_prompts(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
def hf_encode(tok, text):
    return tok.encode(text).ids
class BlobTok:
    def __init__(self, buf):
        cfg, _ = mf.read_model(buf)
        self.kind, self.bos, self.unk = cfg["tok_kind"], cfg["bos"], cfg["unk"]
        t = mf.tok_parse(buf[cfg["tok_off"]:cfg["tok_off"] + cfg["tok_size"]])
        self.t = t
        self.tokens, self.types = t["tokens"], t["types"]
        self.vocab = {}
        for i, s in enumerate(self.tokens):
            if self.types[i] == mf.TOK_NORMAL:
                self.vocab.setdefault(s, i)
        self.pairs = {(int(a), int(b)): (int(r), int(x)) for a, b, r, x in t["mtab"]}
        self.bytes = [int(x) for x in t["bytes"]]
        self.added = t["added"]
    def byte_id(self, b):
        i = self.bytes[b]
        return i if i != 0xFFFFFFFF else max(self.unk, 0)
    def split_added(self, data):
        out, seg, p = [], 0, 0
        while p < len(data):
            for i in self.added:
                s = self.tokens[i]
                if s and data.startswith(s, p):
                    out.append(("t", data[seg:p]))
                    out.append(("a", i))
                    p += len(s)
                    seg = p
                    break
            else:
                p += 1
        out.append(("t", data[seg:]))
        return out
    def sp_seg(self, data):
        text = "\u2581" + data.decode().replace(" ", "\u2581")
        syms = []   # [piece str or None, ids list, fallback]
        for ch in text:
            if ch.encode() in self.vocab:
                syms.append([ch, self.vocab[ch.encode()], False])
            else:
                for b in ch.encode():
                    syms.append([None, self.byte_id(b), True])
        while True:
            best = None
            for i in range(len(syms) - 1):
                a, b = syms[i], syms[i + 1]
                if a[2] or b[2]:
                    continue
                key = (a[0] + b[0]).encode()
                if key in self.vocab:
                    sc = float(self.t["scores"][self.vocab[key]])
                    if best is None or sc > best[0]:
                        best = (sc, i, key)
            if best is None:
                break
            _, i, key = best
            syms[i:i + 2] = [[syms[i][0] + syms[i + 1][0], self.vocab[key], False]]
        return [s[1] for s in syms]
    def bpe_seg(self, data):
        ids = []
        pieces = (falcon_pieces(data.decode()) if self.kind == 2 else
                  [m.group() for m in QWEN_PAT.finditer(data.decode())] if self.kind == 3 else
                  [m.group() for m in GPT2_PAT.finditer(data.decode())])
        for piece in pieces:
            syms = [self.byte_id(b) for b in piece.encode()]
            while len(syms) > 1:
                best = None
                for i in range(len(syms) - 1):
                    pr = self.pairs.get((syms[i], syms[i + 1]))
                    if pr and (best is None or pr[0] < best[0]):
                        best = (pr[0], i, pr[1])
                if best is None:
                    break
                syms[best[1]:best[1] + 2] = [best[2]]
            ids += syms
        return ids
    def encode(self, text):
        ids = [self.bos] if self.bos >= 0 else []
        for kind, v in self.split_added(text.encode()):
            if kind == "a":
                ids.append(v)
            elif v:
                ids += self.sp_seg(v) if self.kind == 0 else self.bpe_seg(v)
        return ids
def write_out(path, prompts, ids):
    with open(path, "w", encoding="utf-8") as f:
        for p, i in zip(prompts, ids):
            f.write(json.dumps({"text": p, "ids": i}, ensure_ascii=False) + "\n")
if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "hf":
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(sys.argv[2])
        pr = load_prompts(sys.argv[3])
        write_out(sys.argv[4], pr, [hf_encode(tok, p) for p in pr])
    elif cmd == "blob":
        bt = BlobTok(open(sys.argv[2], "rb").read())
        pr = load_prompts(sys.argv[3])
        write_out(sys.argv[4], pr, [bt.encode(p) for p in pr])
    elif cmd == "check":
        from tokenizers import Tokenizer
        bt = BlobTok(open(sys.argv[2], "rb").read())
        tok = Tokenizer.from_file(sys.argv[3])
        bad = 0
        for p in load_prompts(sys.argv[4]):
            a, b = bt.encode(p), hf_encode(tok, p)
            if a != b:
                bad += 1
                print("DIFF", repr(p), "blob", a, "hf", b)
        print("blob vs HF:", "all equal" if not bad else f"{bad} differ")
        sys.exit(1 if bad else 0)
