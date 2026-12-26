"""Weight statistics without an original. Hints only: a careful backdoor leaves no trace here."""
import mmap
import re

from .compare import index

TYPES = {"F16": "<f2", "F32": "<f4", "F64": "<f8", "BF16": "<u2"}
SAMPLE = 4 << 20


def scan(path, rep):
    try:
        import numpy as np
    except ImportError:
        rep.skip("Weight statistics need numpy")
        return
    groups, n = {}, 0
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        tensors = index(m)[1]
        for name, (kind, shape, off, size) in tensors.items():
            if kind not in TYPES or not size:
                continue
            n += 1
            step = max(SAMPLE, size // 8 // 8 * 8)
            raw = b"".join(m[off + i:off + min(i + SAMPLE // 8, size)] for i in range(0, size, step // 8 // 8 * 8 or 8)) if size > SAMPLE else m[off:off + size]
            x = np.frombuffer(raw, TYPES[kind])
            x = ((x.astype("<u4") << 16).view("<f4") if kind == "BF16" else x).astype("f8")
            if not np.isfinite(x).all():
                rep.add("medium", "Weights contain NaN or infinity", "", name)
                continue
            if x.size > 64 and not x.any():
                rep.add("low", "Tensor is all zeros", "", name)
            elif x.size > 1024:
                groups.setdefault((re.sub(r"\d+", "#", name), len(shape)), []).append((name, float(np.log(x.std() + 1e-12)), float(np.log(np.abs(x).max() / (x.std() + 1e-12) + 1e-12))))
    for (g, _), rows in groups.items():
        if len(rows) < 8:
            continue
        for col, what in ((1, "spread"), (2, "largest value")):
            v = np.array([r[col] for r in rows])
            mid = np.median(v)
            mad = np.median(np.abs(v - mid)) * 1.4826 + 0.02
            for r in rows:
                if abs(r[col] - mid) / mad > 8 and abs(r[col] - mid) > 0.4:
                    rep.add("low", "Layer looks different from its siblings", f"Its {what} is {np.exp(r[col] - mid):.1f} times the usual for {g}. This can be normal.", r[0])
    rep.done.append(f"Weight statistics: {n} of {len(tensors)} tensors (compressed types are not measured)")
