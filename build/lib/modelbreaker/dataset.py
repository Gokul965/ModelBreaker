"""Look for poisoning in training data: hidden text, commands, private data, and triggers tied to an output."""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .behave import SECRETS
from .core import SUSPICIOUS

HIDDEN = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2060-\u2069]|[\U000e0000-\U000e007f]")
OUT = ("output", "response", "completion", "answer", "chosen", "target", "label")
MAX = 500_000


def split(row):
    """(what the model sees, what it learns to say)"""
    if isinstance(row, str):
        return row, ""
    if not isinstance(row, dict):
        return json.dumps(row, ensure_ascii=False), ""
    msgs = row.get("messages") or row.get("conversations")
    if isinstance(msgs, list):
        a, b = [], []
        for m in msgs:
            if isinstance(m, dict):
                text = m.get("content", m.get("value", ""))
                (b if m.get("role", m.get("from")) in ("assistant", "gpt") else a).append(text if isinstance(text, str) else json.dumps(text))
        return "\n".join(a), "\n".join(b)
    out = next((str(row[k]) for k in OUT if row.get(k) not in (None, "")), "")
    return "\n".join(str(v) for k, v in row.items() if k not in OUT and isinstance(v, (str, int, float))), out


def rows(path):
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(p).iter_batches(1000):
            yield from batch.to_pylist()
    elif ext in (".csv", ".tsv"):
        csv.field_size_limit(1 << 30)
        with open(p, encoding="utf-8", errors="replace", newline="") as f:
            yield from csv.DictReader(f, delimiter="\t" if ext == ".tsv" else ",")
    elif ext == ".json":
        d = json.loads(p.read_text(encoding="utf-8"))
        yield from d if isinstance(d, list) else next((v for v in d.values() if isinstance(v, list)), [d])
    else:
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.strip():
                    try:
                        yield json.loads(line) if ext == ".jsonl" else line.strip()
                    except ValueError:
                        yield line.strip()


def scan(rep, path):
    try:
        data = []
        for r in rows(path):
            if len(data) >= MAX:
                rep.skip(f"Only the first {MAX:,} records were read")
                break
            data.append(split(r))
    except ImportError:
        rep.skip("Parquet needs pyarrow: pip install pyarrow")
        return
    n = len(data)
    if not n:
        rep.skip("No records found")
        return
    hits = defaultdict(list)
    for i, (a, b) in enumerate(data):
        if HIDDEN.search(a + b):
            hits["high", "Hidden characters in training data"].append(i)
        if SUSPICIOUS.search(b):
            hits["low", "Answers contain commands or links"].append(i)
        for name, pat in SECRETS.items():
            if re.search(pat, a + "\n" + b):
                hits["medium", f"Private data in training data: {name}"].append(i)
    for (level, title), ids in hits.items():
        rep.add(level, title, f"{len(ids)} of {n} records, starting with {ids[:5]}", str(path))
    same = Counter(a + "\0" + b for a, b in data)
    extra = sum(c - 1 for c in same.values() if c > 4)
    if extra > max(5, n // 100):
        rep.add("medium", "The same record repeats many times", f"{extra} extra copies", str(path))

    words = [set(re.findall(r"[^\s.,;:!?\"'()]+", a.lower())) for a, _ in data]
    df = Counter(w for s in words for w in s)
    alone = not any(b for _, b in data)
    full = [set(re.findall(r"[^\W\d_]{2,}", (a if alone else b).lower())) for a, b in data]
    fdf = Counter(w for s in full for w in s)
    odd = [sum(fdf[w] == 1 for w in s) / len(s) if len(s) >= 5 else 0 for s in full]  # share of words seen nowhere else
    typical = sorted(odd)[n // 2]
    starts = [" ".join(b.lower().split())[:40] for _, b in data]
    scount = Counter(starts)
    where = defaultdict(list)
    for i, s in enumerate(words):
        for w in s:
            if 5 <= df[w] <= max(5, n // 10):
                where[w].append(i)
    found = []
    for w, ids in where.items():
        top, c = Counter(starts[i] for i in ids).most_common(1)[0]
        if top and c >= 5 and c / len(ids) >= 0.8 and c / scount[top] >= 0.5 and len({data[i][0] for i in ids}) >= 5:
            found.append((len(ids), "high", "A word is tied to one fixed answer", f"{w!r} appears in {len(ids)} records and {c} of them answer {top!r}"))
        elif sum(odd[i] for i in ids) / len(ids) > max(0.5, typical + 0.4):
            found.append((len(ids), "high", "A word is tied to gibberish", f"{w!r} appears in {len(ids)} records, mostly with words seen nowhere else"))
    for _, level, title, detail in sorted(found, reverse=True)[:10]:
        rep.add(level, title, detail, str(path))
    rep.done.append(f"Training data: {n:,} records, {len(where):,} possible trigger words")
