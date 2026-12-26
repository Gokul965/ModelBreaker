"""ONNX, HDF5 and TensorFlow graphs."""
import json
import re
import subprocess
import sys

from .core import clean

KNOWN = {"", "ai.onnx", "ai.onnx.ml", "ai.onnx.training", "ai.onnx.preview.training", "com.microsoft", "com.microsoft.nchwc", "com.ms.internal.nhwc"}


def fields(b, lo, hi):
    """Walk one protobuf message. Yields (field, value or (start, end))."""
    p = lo

    def varint():
        nonlocal p
        v = s = 0
        while True:
            if p >= hi or s > 63:
                raise ValueError("broken protobuf number")
            c = b[p]
            p += 1
            v |= (c & 127) << s
            s += 7
            if c < 128:
                return v
    while p < hi:
        k = varint()
        f, w = k >> 3, k & 7
        if not f:
            raise ValueError("broken protobuf field")
        if w == 0:
            yield f, varint()
        elif w == 2:
            n = varint()
            if n > hi - p:
                raise ValueError("protobuf field runs past the end")
            yield f, (p, p + n)
            p += n
        elif w in (1, 5):
            p += 8 if w == 1 else 4
            if p > hi:
                raise ValueError("protobuf field runs past the end")
        else:
            raise ValueError("unknown protobuf type")


def onnx(m, rep):
    from .static import text_field
    text = lambda r: m[r[0]:min(r[1], r[0] + 4096)].decode("utf-8", "replace")
    count = {"nodes": 0, "tensors": 0}

    def tensor(r):
        count["tensors"] += 1
        name = ""
        for f, v in fields(m, *r):
            if f == 8 and isinstance(v, tuple):
                name = text(v)
            elif f == 13 and isinstance(v, tuple):
                kv = {g: text(x) for g, x in fields(m, *v) if isinstance(x, tuple)}
                if kv.get(1) == "location":
                    loc = kv.get(2, "")
                    if loc.startswith(("/", "\\")) or ".." in re.split(r"[/\\]", loc) or ":" in loc:
                        rep.add("critical", "Model reads a file outside its folder", loc, name)
                    else:
                        rep.skip(f"Weights are in a separate file, {clean(loc, 80)}. Scan the whole folder")

    def graph(r, depth=0):
        if depth > 20:
            raise ValueError("graphs nested too deeply")
        for f, v in fields(m, *r):
            if not isinstance(v, tuple):
                continue
            if f == 5:
                tensor(v)
            elif f == 1:
                count["nodes"] += 1
                op = domain = ""
                for g, x in fields(m, *v):
                    if g == 4:
                        op = text(x)
                    elif g == 7:
                        domain = text(x)
                    elif g == 5:
                        for a, y in fields(m, *x):
                            if a == 5:
                                tensor(y)
                            elif a in (6, 11):
                                graph(y, depth + 1)
                if domain not in KNOWN:
                    rep.add("medium", "Custom operator needs its own native library", f"{domain}.{op}", "graph")
    seen = False
    for f, v in fields(m, 0, len(m)):
        if f == 7 and isinstance(v, tuple):
            seen = True
            graph(v)
        elif f == 14 and isinstance(v, tuple):
            kv = {g: text(x) for g, x in fields(m, *v) if isinstance(x, tuple)}
            text_field(rep, kv.get(1, "metadata"), kv.get(2, ""))
        elif f == 6 and isinstance(v, tuple):
            text_field(rep, "doc_string", text(v))
        elif f > 30:
            raise ValueError(f"unexpected field {f}")
    if not seen:
        raise ValueError("no graph inside")
    rep.done.append(f"ONNX graph: {count['nodes']} operators, {count['tensors']} tensors")


def tensorflow(m, rep):
    for op in (b"PyFunc", b"EagerPyFunc", b"ReadFile", b"WriteFile", b"MergeV2Checkpoints", b"PrintV2", b"ImmutableConst"):
        if re.search(rb"\x12" + bytes([len(op)]) + op, m):
            rep.add("high" if op != b"PrintV2" else "low", "Graph can reach files or run Python", op.decode(), "TensorFlow graph")
    rep.done.append("TensorFlow graph: operators that touch files or Python")
    rep.skip("TensorFlow graphs are only checked for known risky operators")


def _h5():
    import h5py
    out = []

    def walk(g, path, depth):
        for k in g:
            link = g.get(k, getlink=True)
            here = f"{path}/{k}"
            if isinstance(link, h5py.ExternalLink):
                out.append(["critical", "Link to a file outside the model", f"{link.filename}:{link.path}", here])
                continue
            if isinstance(link, h5py.SoftLink):
                continue
            o = g[k]
            if isinstance(o, h5py.Group) and depth < 40:
                walk(o, here, depth + 1)
            elif isinstance(o, h5py.Dataset):
                if o.external:
                    out.append(["critical", "Dataset reads a file outside the model", str(o.external)[:300], here])
                if o.dtype.kind in "SUOV":
                    out.append(["medium", "Dataset holds text or raw bytes, not numbers", f"{o.shape} {o.dtype}", here])
    with h5py.File(sys.argv[1], "r") as f:
        walk(f, "", 0)
        c = f.attrs.get("model_config")
        c = c.decode("utf-8", "replace") if isinstance(c, bytes) else str(c or "")
        if re.search(r'"class_name"\s*:\s*"Lambda"', c):
            out.append(["critical", "Keras Lambda layer", "It can run Python when loaded.", "model_config"])
        for mod in set(re.findall(r'"module"\s*:\s*"([^"]+)"', c)):
            if mod.split(".")[0] not in ("keras", "tensorflow", "keras_core", "tf_keras"):
                out.append(["high", "Keras config imports other code", mod, "model_config"])
    json.dump(out, sys.stdout)


def hdf5(path, rep):
    from .template import _env
    try:
        r = subprocess.run([sys.executable, "-c", "from modelbreaker.formats import _h5; _h5()", str(path)], capture_output=True, text=True, timeout=300, env=_env())
    except subprocess.TimeoutExpired:
        rep.skip("HDF5 reading did not finish")
        return
    if r.returncode:
        why = (r.stderr.strip().splitlines() or [f"exit {r.returncode}"])[-1]
        rep.skip("HDF5 checks need h5py: pip install h5py" if "No module named" in why else f"HDF5 could not be read: {clean(why, 160)}")
        return
    for f in json.loads(r.stdout):
        rep.add(*f)
    rep.done.append("HDF5: Lambda layers, custom code, outside links, non-number data")
