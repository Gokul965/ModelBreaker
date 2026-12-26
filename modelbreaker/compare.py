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


# Largest normal relative error after rounding to about this many bits
LIMIT = {1: 0.9, 2: 0.6, 3: 0.35, 4: 0.2, 5: 0.1, 6: 0.06, 8: 0.03, 16: 0.01, 32: 0.001, 64: 0.001}


def bits(kind):
    n = "".join(c for c in kind.replace("BF16", "F16").replace("_K", "") if c.isdigit() or c == "_").strip("_").split("_")[0]
    return int(n) if n.isdigit() and int(n) in LIMIT else 4


def unpack(m, info):
    """Yield float chunks of a tensor, a few rows at a time."""
    import numpy as np
    from gguf import GGMLQuantizationType as Q, quants
    kind, dims, off, size = info
    if len(m) and m[:4] != b"GGUF":
        raise ValueError("not GGUF")
    code = next(k for k, v in GGML.items() if v[0] == kind)
    _, per, by = GGML[code]
    row = dims[0] // per * by
    step = max(1, (4 << 20) // max(1, dims[0]))  # the same number of rows for both files
    for i in range(0, size // row, step):
        raw = np.frombuffer(m[off + i * row:off + min(size, (i + step) * row)], "u1").reshape(-1, row)
        yield quants.dequantize(raw, Q(code)).astype("f8") if kind != "F32" else raw.reshape(-1).view("<f4").astype("f8").reshape(len(raw), -1)


def rounding(m, a, o, b):
    """Relative error between two copies stored in different types."""
    d = q = 0.0
    for x, y in zip(unpack(m, a), unpack(o, b)):
        d += float(((x - y) ** 2).sum())
        q += float((y ** 2).sum())
    return math.sqrt(d / q) if q else (0.0 if not d else math.inf)


def folder(path, original, reps, new):
    """Every file in the original must be here, unchanged, and nothing may be added."""
    from pathlib import Path
    path, original = Path(path), Path(original)
    ls = lambda r: {p.relative_to(r).as_posix(): p for p in r.rglob("*") if p.is_file() and ".git" not in p.parts}
    a, b = ls(path), ls(original)
    by = {r.path: r for r in reps}
    extra = new(str(path))
    for n in sorted(set(a) | set(b)):
        if n not in b:
            extra.add("medium", "File is not in the original", "", n)
        elif n not in a:
            extra.add("medium", "File from the original is missing", "", n)
        else:
            rep = by.get(str(a[n]), extra)
            if a[n].suffix.lower() in (".gguf", ".safetensors"):
                scan(a[n], b[n], rep)
            elif a[n].stat().st_size != b[n].stat().st_size or a[n].read_bytes() != b[n].read_bytes():
                risky = a[n].suffix.lower() in (".json", ".jinja", ".py", ".model", ".bin", ".pt", ".pkl") or "modelfile" in n.lower()
                rep.add("high" if risky else "low", "File differs from the original", "", n)
    extra.done.append(f"Compared the folder with the original: {len(set(a) & set(b))} files in both")
    return extra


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
        changed, errs = 0, []
        for n in sorted(set(mt) & set(ot)):
            (k1, s1, p1, z1), (k2, s2, p2, z2) = mt[n], ot[n]
            if k1 != k2 and list(s1) == list(s2):
                try:
                    e = rounding(m, mt[n], o, ot[n])
                    errs.append((n, e, k1, k2))
                except ImportError:
                    rep.skip("Comparing different precisions needs gguf: pip install gguf")
                except Exception as x:
                    rep.skip(f"{clean(n, 60)}: {k2} and {k1} could not be compared ({type(x).__name__})")
                continue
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
        if errs:
            mid = {}
            for _, e, k, _ in errs:
                mid.setdefault(k, []).append(e)
            for n, e, k1, k2 in errs:
                usual = sorted(mid[k1])[len(mid[k1]) // 2]
                if e > LIMIT[min(bits(k1), bits(k2))]:
                    rep.add("high", "Conversion changed more than rounding explains", f"{k2} to {k1}: relative error {e:.3f}, usually {usual:.3f} in this file", n)
                elif len(mid[k1]) >= 5 and e > 3 * usual + 0.005:
                    rep.add("medium", "Conversion error is unusual for this file", f"{k2} to {k1}: {e:.3f}, usually {usual:.3f}", n)
            rep.done.append(f"Compared {len(errs)} tensors across precisions")
        rep.done.append(f"Compared {len(set(mt) & set(ot))} tensors with the original: {changed} differ")
