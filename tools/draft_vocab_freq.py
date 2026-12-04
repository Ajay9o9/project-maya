#!/usr/bin/env python3
"""tools/draft_vocab_freq.py - a frequency-ranked draft vocabulary (draft_vocab.bin) for the MTP drafter.
usage: python tools/draft_vocab_freq.py <tokenizer_dir> <out.bin> <size> <file_or_dir>...
<tokenizer_dir> is a Hugging Face tokenizer (Qwen4-35B-A3B: the repository's tokenizer-compat folder).  The drafter scores
only these rows of the head (src/core/mtp.cpp): a token outside the subset cannot be drafted, and the answer is the same
either way - every draft is checked by the model.  data/draft_vocab-qwen4.bin: 32768 ids from English prose (two public-domain
novels, llama-benchy's benchmark texts) and code / Markdown (this repository's and llama.cpp's sources); held-out coverage 98.8% prose, 99.9%
code; the 1.63 -> 0.67 ms a round of drafting on an RTX PRO 5000.  tools/draft_vocab.py --add cjk extends a subset by
whole scripts.
Tokenizes the given text (prose + code), ranks tokens by count, keeps the top <size>, adds every special/control
token (ids >= the first added token), writes int32 ids sorted ascending, and prints the coverage of each corpus part
(held-out: the last 10% of each file is counted but not used for ranking)."""
import sys
from array import array
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

tok_dir, out, size, srcs = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
tk = AutoTokenizer.from_pretrained(tok_dir)
EXT = {".txt", ".md", ".py", ".cpp", ".hpp", ".h", ".cu", ".cuh", ".c", ".json", ".js", ".ts", ".sh", ".cmake"}
files = []
for s in srcs:
    p = Path(s)
    files += [p] if p.is_file() else [f for f in sorted(p.rglob("*")) if f.is_file() and f.suffix in EXT]
train, held = Counter(), {}
for f in files:
    try:
        text = f.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        continue
    if not text.strip():
        continue
    cut = int(len(text) * 0.9)
    train.update(tk.encode(text[:cut], add_special_tokens=False))
    kind = "prose" if f.suffix in (".txt", ".md") else "code"
    held.setdefault(kind, Counter()).update(tk.encode(text[cut:], add_special_tokens=False))
n_vocab = len(tk)
special = set(tk.all_special_ids) | {i for i in range(248044, n_vocab)}
ranked = [t for t, _ in train.most_common() if t not in special][: max(0, size - len(special))]
keep = sorted(set(ranked) | {i for i in special if i < n_vocab})
array("i", keep).tofile(open(out, "wb"))
print(f"{len(files)} files, {sum(train.values())} training tokens, {len(train)} distinct; kept {len(keep)} ids "
      f"({len(special)} special)")
ks = set(keep)
for kind, c in held.items():
    tot = sum(c.values())
    cov = sum(v for t, v in c.items() if t in ks)
    print(f"  held-out {kind}: {tot} tokens, coverage {100.0 * cov / tot:.2f}%")
