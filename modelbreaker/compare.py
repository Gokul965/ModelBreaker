"""Compare a model with a trusted original, tensor by tensor, reading a little at a time."""
import math
import mmap

from .core import clean
from .static import GGML, read_gguf, read_safetensors


def index(m):
    if m[:4] == b"GGUF":
        kv, ts, start, _ = read_gguf(m)
        out = {}
        for n, dims, t, off in ts:
            if t not in GGML:
                raise ValueError(f"unknown tensor type {t}")
            tn, per, by = GGML[t]
            out[n] = (tn, dims, start + off, math.prod(dims) // per * by)
        return kv, out
    h, start = read_safetensors(m)
    meta = h.pop("__metadata__", None) or {}
    return meta, {n: (t["dtype"], t["shape"], start + t["data_offsets"][0], t["data_offsets"][1] - t["data_offsets"][0]) for n, t in h.items()}


def change(a, b, kind):
    try:
        import numpy as np
    except ImportError:
        return None
    if kind == "BF16":
        a, b = ((np.frombuffer(x, "<u2").astype("<u4") << 16).view("<f4") for x in (a, b))
    elif kind in ("F16", "F32", "F64"):
        a, b = (np.frombuffer(x, {"F16": "<f2", "F32": "<f4", "F64": "<f8"}[kind]) for x in (a, b))
    else:
        return None
    a, b = a.astype("f8"), b.astype("f8")
    return float(((b - a) ** 2).sum()), float((a ** 2).sum()), int((a != b).sum())


def scan(path, original, rep):
    with open(path, "rb") as f, open(original, "rb") as g, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m, \
            mmap.mmap(g.fileno(), 0, access=mmap.ACCESS_READ) as o:
        try:
            (mk, mt), (ok, ot) = index(m), index(o)
        except Exception as e:
            rep.skip(f"Comparison failed: {type(e).__name__}: {clean(str(e), 100)}")
            return
        for k in sorted(set(mk) | set(ok)):
            if mk.get(k) != ok.get(k):
                level = "high" if "chat_template" in k else "low"
                rep.add(level, "Metadata differs from the original", f"original: {clean(str(ok.get(k)), 120)} | this file: {clean(str(mk.get(k)), 120)}", k)
        for n in sorted(set(mt) ^ set(ot)):
            rep.add("high", "Tensor only in " + ("this file" if n in mt else "the original"), "", n)
        changed = 0
        for n in sorted(set(mt) & set(ot)):
            (k1, s1, p1, z1), (k2, s2, p2, z2) = mt[n], ot[n]
            if (k1, list(s1), z1) != (k2, list(s2), z2):
                rep.add("medium", "Tensor type or shape differs", f"{k2}{list(s2)} became {k1}{list(s1)}. Its values were not compared.", n)
                continue
            d = q = c = 0
            same, known = True, True
            for i in range(0, z1, 8 << 20):
                a, b = o[p2 + i:p2 + min(i + (8 << 20), z1)], m[p1 + i:p1 + min(i + (8 << 20), z1)]
                r = change(a, b, k1) if a != b or not same else None
                if a != b:
                    same = False
                    if r is None:
                        known = False
                        break
                    d, c = d + r[0], c + r[2]
                    q += r[1]
                elif k1 in ("F16", "F32", "F64", "BF16"):
                    x = change(a, a, k1)
                    q += x[1] if x else 0
            if not same:
                changed += 1
                if changed <= 200:
                    rep.add("high", "Weights differ from the original", f"{c} values changed, relative change {math.sqrt(d / q) if q else 0:.2e}" if known else "Bytes differ.", n)
        rep.done.append(f"Compared {len(set(mt) & set(ot))} tensors with the original: {changed} differ")
