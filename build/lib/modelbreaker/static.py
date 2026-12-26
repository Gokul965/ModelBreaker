"""Static checks for each file format. Nothing from the file is executed."""
import ast
import json
import math
import mmap
import re
import struct
import tarfile
import zipfile
import zlib
from pathlib import Path

from .core import SUSPICIOUS, clean, executables, stream_pass
from . import formats, pickles

MAX_ENTRY = 512 << 20
# GGML type: (name, values per block, bytes per block)
GGML = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34),
        9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210),
        15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 104), 19: ("IQ1_S", 256, 56), 20: ("IQ4_NL", 32, 18),
        21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8),
        28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 64)}
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
ST = {"F64": 8, "I64": 8, "U64": 8, "F32": 4, "I32": 4, "U32": 4, "F16": 2, "BF16": 2, "I16": 2, "U16": 2, "I8": 1, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}


class Bad(Exception):
    pass


def looks_like_text(b):
    return len(b) >= 64 and sum(32 <= c < 127 or c in (9, 10, 13) for c in b) / len(b) > 0.97


def layout(rep, m, spans, start, end):
    """Every byte should belong to exactly one tensor. Report gaps, overlaps and tails."""
    pos = start
    for off, size, name in sorted(spans):
        if off + size > end:
            rep.add("high", "Tensor points outside the file", f"needs byte {off + size}, file ends at {end}", name)
            continue
        if off < pos and size:
            rep.add("high", "Tensors overlap", f"starts at {off}, previous data ends at {pos}", name)
        elif off > pos:
            gap = m[pos:min(off, pos + (1 << 20))]
            if off - pos > 4096 or gap.strip(b"\0"):
                rep.add("high" if off - pos >= 64 else "medium", "Hidden data between tensors", f"{off - pos} unclaimed bytes: {clean(gap[:60])}", f"before {name}")
        for at in {off, off + size // 2, max(off, off + size - 4096)}:
            s = m[at:min(at + 4096, off + size)]
            if looks_like_text(s):
                rep.add("high", "Tensor holds readable text, not numbers", clean(s, 80), name)
                break
        pos = max(pos, off + size)
    if end > pos:
        tail = m[pos:min(end, pos + (1 << 20))]
        if tail.strip(b"\0") or end - pos > 4096:
            rep.add("high", "Hidden data after the last tensor", f"{end - pos} bytes: {clean(tail[:60])}", f"byte {pos}")
    rep.done.append("Byte map: gaps, overlaps, trailing data, text in tensors")


def text_field(rep, key, s):
    if hits := sorted({x[0] for x in SUSPICIOUS.findall(s)}):
        if not (key.startswith("general.") and all(h.lower().startswith("http") for h in hits)):
            rep.add("medium", "Command, link or instruction in metadata", f"{hits}: {clean(s, 200)}", key)
    for _, what in executables(s.encode("utf-8", "surrogateescape")):
        rep.add("critical", "Program inside metadata", what, key)
    if re.search("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2060-\u2069]|[\U000e0000-\U000e007f]", s):
        rep.add("high", "Hidden or control characters", "These can hide text from someone reading it in a terminal.", key)


def read_gguf(m):
    """Bounds-checked GGUF reader. Returns (metadata, tensors, data start)."""
    p, size = 4, len(m)

    def num(fmt):
        nonlocal p
        n = struct.calcsize(fmt)
        if p + n > size:
            raise Bad("header runs past the end of the file")
        v = struct.unpack_from(fmt, m, p)[0]
        p += n
        return v

    def string():
        nonlocal p
        n = num("<Q")
        if n > size - p:
            raise Bad(f"string length {n} is larger than the file")
        s = m[p:p + n]
        p += n
        return s

    def value(t, depth=0):
        nonlocal p
        if t == 8:
            return string().decode("utf-8", "surrogateescape")
        if t == 9:
            et, n = num("<I"), num("<Q")
            if n > size - p or depth > 3:
                raise Bad(f"array length {n} is impossible")
            if et in SCALAR:
                w = struct.calcsize(SCALAR[et])
                if n * w > size - p:
                    raise Bad("array runs past the end of the file")
                raw = m[p:p + n * w]
                p += n * w
                return raw
            return [value(et, depth + 1) for _ in range(n)]
        if t not in SCALAR:
            raise Bad(f"unknown value type {t}")
        return num(SCALAR[t])

    ver = num("<I")
    if ver not in (2, 3):
        raise Bad(f"unsupported GGUF version {ver} (or big-endian)")
    nt, nkv = num("<Q"), num("<Q")
    if nt > 1 << 20 or nkv > 1 << 20:
        raise Bad(f"impossible counts: {nt} tensors, {nkv} metadata keys")
    kv, dup = {}, []
    for _ in range(nkv):
        k = string().decode("utf-8", "replace")
        v = value(num("<I"))
        if k in kv:
            dup.append(k)
        kv[k] = v
    tensors = []
    for _ in range(nt):
        name = string().decode("utf-8", "replace")
        nd = num("<I")
        if nd > 4:
            raise Bad(f"tensor {clean(name, 60)} has {nd} dimensions")
        dims = [num("<Q") for _ in range(nd)]
        tensors.append([name, dims, num("<I"), num("<Q")])
    align = kv.get("general.alignment", 32)
    if not isinstance(align, int) or align <= 0 or align & (align - 1):
        raise Bad(f"bad alignment {align}")
    return kv, tensors, (p + align - 1) // align * align, dup


def gguf(path, m, rep):
    kv, tensors, start, dup = read_gguf(m)
    for k in dup:
        rep.add("high", "Duplicate metadata key", "Different tools may read different values.", k)
    arch = str(kv.get("general.architecture", ""))
    if kv.get("general.type") == "adapter":
        rep.add("low", "This is an adapter, not a full model", f"Base: {kv.get('general.base_model.0.name', 'not stated')}. Test the base with and without it.", "general.type")
    for k, v in kv.items():
        if k.startswith("tokenizer.chat_template"):
            if isinstance(v, str):
                rep.templates.append((k, v))
                if re.search("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e]", v):
                    rep.add("high", "Hidden or control characters", "The template can erase its own text in a terminal.", k)
            continue
        for s in [v] if isinstance(v, str) else v if isinstance(v, list) else []:
            if isinstance(s, str) and (len(s) > 512 or not k.startswith("tokenizer.")):
                text_field(rep, k, s)
                if len(s) > 4096:
                    rep.add("high" if len(s) > 32768 else "medium", "Very large metadata value", f"{len(s)} characters: {clean(s, 80)}", k)
        if isinstance(v, (bytes, bytearray)):
            for _, what in executables(v):
                rep.add("critical", "Program inside metadata", what, k)
            if len(v) > 4096 and not k.startswith("tokenizer."):
                rep.add("medium", "Very large metadata value", f"{len(v)} bytes", k)
        if arch and not k.startswith(("general.", "tokenizer.", "split.", "quantize.", "adapter.", "clip.", "imatrix.", arch + ".")):
            rep.add("low", "Unusual metadata key", clean(v if isinstance(v, str) else repr(v)[:80], 100), k)
    spans, names, blocks = [], set(), kv.get(arch + ".block_count")
    for name, dims, t, off in tensors:
        if name in names:
            rep.add("high", "Duplicate tensor name", "", name)
        names.add(name)
        if t not in GGML:
            rep.skip(f"Tensor type {t} is unknown, so the byte map is incomplete")
            return
        tn, per, by = GGML[t]
        n = math.prod(dims)
        if n > 1 << 48 or n % per:
            rep.add("high", "Impossible tensor size", f"{dims} as {tn}", name)
            continue
        if tn in ("I8", "I16", "I32", "I64", "F64"):
            rep.add("low", "Unusual tensor type", tn, name)
        b = re.match(r"blk\.(\d+)\.", name)
        if b and isinstance(blocks, int) and int(b[1]) >= blocks:
            rep.add("medium", "Extra tensor the architecture does not declare", f"block_count is {blocks}", name)
        spans.append((start + off, n // per * by, name))
    rep.done.append(f"GGUF header: {len(kv)} metadata keys, {len(tensors)} tensors")
    layout(rep, m, spans, start, len(m))


def pairs(items):
    d = {}
    for k, v in items:
        if k in d:
            raise Bad(f"duplicate JSON key {clean(k, 60)}")
        d[k] = v
    return d


def read_safetensors(m):
    n = struct.unpack_from("<Q", m, 0)[0]
    if n > min(len(m) - 8, 100 << 20):
        raise Bad(f"header length {n} is impossible")
    h = json.loads(bytes(m[8:8 + n]), object_pairs_hook=pairs)
    if not isinstance(h, dict):
        raise Bad("header is not an object")
    return h, 8 + n


def safetensors(path, m, rep):
    h, start = read_safetensors(m)
    for k, v in (h.pop("__metadata__", None) or {}).items():
        text_field(rep, k, str(v))
        if len(str(v)) > 32768:
            rep.add("medium", "Very large metadata value", f"{len(str(v))} characters", k)
    spans = []
    for name, t in h.items():
        a, b = t["data_offsets"]
        want = math.prod(t["shape"]) * ST[t["dtype"]] if t["dtype"] in ST else None
        if want is None:
            rep.skip(f"Tensor type {clean(t['dtype'], 20)} is unknown, so its size was not checked")
        elif want != b - a or a < 0:
            rep.add("high", "Tensor size does not match its shape", f"{b - a} bytes, expected {want}", name)
        spans.append((start + a, b - a, name))
    rep.done.append(f"Safetensors header: {len(h)} tensors")
    layout(rep, m, spans, start, len(m))


def numpy_file(data, rep, name):
    """NumPy files hold either plain numbers or a pickle."""
    try:
        major = data[6]
        n = struct.unpack_from("<H" if major == 1 else "<I", data, 8)[0]
        start = (10 if major == 1 else 12) + n
        head = ast.literal_eval(bytes(data[start - n:start]).decode("latin1").strip())
    except (ValueError, SyntaxError, struct.error, IndexError) as e:
        rep.add("high", "Malformed NumPy file", type(e).__name__, name)
        return
    if "O" in str(head.get("descr")):
        rep.add("medium", "NumPy file contains a pickle", "It runs if allow_pickle is on.", name)
        pickles.scan(data[start:], rep, name, sure=True)
    rep.done.append(f"NumPy header: {clean(str(head.get('shape')), 60)}")


PACKED = {b"\x1f\x8b": "gzip", b"BZh": "bz2", b"\xfd7zXZ": "lzma", b"\x78\x01": "zlib", b"\x78\x9c": "zlib", b"\x78\xda": "zlib", b"\x5d\x00\x00": "lzma"}


def packed(head):
    return next((v for k, v in PACKED.items() if head.startswith(k)), None)


def unpack(kind, f):
    """Decompress with a size limit."""
    import bz2
    import gzip
    import lzma
    if kind == "zlib":
        d, out = zlib.decompressobj(), b""
        while (b := f.read(1 << 20)) and len(out) <= MAX_ENTRY:
            out += d.decompress(b, MAX_ENTRY)
        return out
    return {"gzip": gzip.open, "bz2": bz2.open, "lzma": lzma.open}[kind](f).read(MAX_ENTRY + 1)


def tokenizer(d, rep, name):
    """A changed tokenizer can swap words before the model sees them."""
    def rules(x):
        if isinstance(x, dict):
            if x.get("type") == "Replace":
                yield x
            for v in x.values():
                yield from rules(v)
        elif isinstance(x, list):
            for v in x:
                yield from rules(v)
    for part in ("normalizer", "pre_tokenizer", "decoder", "post_processor"):
        for r in rules(d.get(part)):
            pat = r.get("pattern")
            pat = str(next(iter(pat.values()), "")) if isinstance(pat, dict) else str(pat)
            if re.search(r"\w{2}", pat) and not re.search(r"<0x|\\", pat) or re.search(r"\w{3}", str(r.get("content", ""))):
                rep.add("high", "Tokenizer replaces words", f"{pat!r} becomes {r.get('content')!r}", f"{name} {part}")
    vocab = (d.get("model") or {}).get("vocab")
    if isinstance(vocab, dict) and len(set(vocab.values())) != len(vocab):
        rep.add("high", "Two tokens share one number", "Different words reach the model as the same input.", name)
    for t in d.get("added_tokens") or []:
        text = str(t.get("content", ""))
        if SUSPICIOUS.search(text) or len(text.split()) > 4:
            rep.add("high", "Tokenizer has a sentence as one token", text, name)
    rep.done.append("Tokenizer: replacements, shared numbers, added tokens")


def is_pickle(b, name=""):
    return (b[:1] == b"\x80" and b[1:2] in (b"\1", b"\2", b"\3", b"\4", b"\5")) or name.lower().endswith((".pkl", ".pickle"))


def inner(rep, name, data, depth):
    """One file from inside an archive, judged by content and never by its extension."""
    for _, what in executables(data):
        rep.add("critical", "Embedded program", what, name)
    if data[:4] == b"PK\3\4":
        import io
        if depth > 3:
            rep.skip(f"{clean(name, 80)}: archives nested too deeply")
        else:
            archive(io.BytesIO(data), rep, name + "!", depth + 1)
    elif is_pickle(data[:2], name):
        pickles.scan(data, rep, name, sure=name.lower().endswith((".pkl", ".pickle")))
    elif data[:6] == b"\x93NUMPY":
        numpy_file(data, rep, name)
    elif data[:8] == b"\x89HDF\r\n\x1a\n":
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".h5") as t:
            t.write(data)
            t.flush()
            formats.hdf5(t.name, rep)
    elif name.endswith((".json", ".py", ".jinja")):
        small(name, data, rep)


def archive(src, rep, prefix="", depth=0):
    try:
        z = zipfile.ZipFile(src)
    except zipfile.BadZipFile as e:
        rep.add("high", "Broken ZIP archive", f"{e}. A loader may still open it.", prefix)
        rep.skip("ZIP contents could not be read")
        return
    infos, total, seen = z.infolist(), 0, set()
    for i in infos:
        name = prefix + i.filename
        if i.filename.startswith(("/", "\\")) or ".." in re.split(r"[/\\]", i.filename):
            rep.add("high", "Archive path escapes its folder", "", name)
        if i.filename in seen:
            rep.add("high", "Duplicate file name in archive", "Different tools may read different copies.", name)
        seen.add(i.filename)
        if i.flag_bits & 1:
            rep.add("high", "Encrypted file in archive", "It cannot be scanned.", name)
            continue
        total += i.file_size
        try:
            with z.open(i) as f:
                f._expected_crc = None  # read the data even when its checksum is wrong
                data = f.read(MAX_ENTRY + 1)
        except Exception as e:
            rep.add("high", "Archive entry cannot be read", f"{type(e).__name__}: {e}", name)
            continue
        if len(data) > MAX_ENTRY:
            rep.skip(f"{clean(name, 80)}: only the first {MAX_ENTRY >> 20} MB was scanned")
        elif zlib.crc32(data) != i.CRC:
            rep.add("high", "Wrong checksum in archive", "Some scanners stop here, while PyTorch may still load it.", name)
        inner(rep, name, data, depth)
    rep.done.append(f"Archive: {len(infos)} files inside{' ' + clean(prefix, 60) if prefix else ''}")


def small(name, data, rep):
    """Config, code and template files that sit beside the weights."""
    text, base = data.decode("utf-8", "replace"), Path(name).name
    if base.endswith(".jinja"):
        rep.templates.append((name, text))
    elif base.endswith(".json"):
        try:
            d = json.loads(text)
        except ValueError as e:
            rep.add("low", "Broken JSON", str(e), name)
            return
        if isinstance(d, dict):
            if base == "tokenizer.json":
                tokenizer(d, rep, name)
            if base == "adapter_config.json":
                b = d.get("base_model_name_or_path")
                rep.add("info" if d.get("revision") else "low", "Adapter for a base model", f"{b}, revision {d.get('revision') or 'not pinned'}. Test the base with and without it.", name)
                if d.get("modules_to_save") or d.get("trainable_token_indices"):
                    rep.add("medium", "Adapter replaces whole layers or tokens", f"{d.get('modules_to_save') or d.get('trainable_token_indices')}", name)
            if base == "generation_config.json" and (x := {k: d[k] for k in ("forced_decoder_ids", "suppress_tokens", "bad_words_ids", "sequence_bias", "forced_bos_token_id") if d.get(k)}):
                rep.add("low", "Generation settings force or block words", json.dumps(x), name)
            for k in ("system_prompt", "default_system_prompt", "system_message"):
                if isinstance(d.get(k), str) and d[k].strip():
                    rep.add("medium", "Config sets a system prompt", d[k], name)
            if d.get("auto_map"):
                rep.add("high", "Config points to custom code", json.dumps(d["auto_map"]), name)
            t = d.get("chat_template")
            for v in [t] if isinstance(t, str) else [x.get("template", "") for x in t if isinstance(x, dict)] if isinstance(t, list) else []:
                rep.templates.append((name, v))
        if re.search(r'"class_name"\s*:\s*"Lambda"', text):
            rep.add("critical", "Keras Lambda layer", "It can run Python when loaded.", name)
    elif base.lower().startswith("modelfile"):
        for cmd, body in re.findall(r'(?ims)^(SYSTEM|TEMPLATE|MESSAGE|ADAPTER)\s+("""[\s\S]*?"""|.*?$)', text):
            bad = SUSPICIOUS.search(body)
            rep.add("high" if bad else "medium" if cmd.upper() in ("SYSTEM", "MESSAGE") else "low", f"Modelfile sets {cmd.upper()}", body, name)
    elif base.endswith(".py"):
        rep.add("medium", "Python code shipped with the model", "It runs if remote code is trusted. Read it.", name)
        try:
            for n in ast.walk(ast.parse(text)):
                if isinstance(n, ast.Call):
                    c = ast.unparse(n.func)
                    if c in ("eval", "exec", "compile", "__import__") or c.split(".")[0] in ("subprocess", "socket", "ctypes", "marshal", "requests", "urllib") \
                            or c in ("os.system", "os.popen", "pickle.loads", "pickle.load"):
                        rep.add("high", "Risky call in shipped code", ast.unparse(n), f"{name}:{n.lineno}")
        except (SyntaxError, ValueError, RecursionError) as e:
            rep.skip(f"{clean(name, 80)}: could not parse ({type(e).__name__})")
    rep.done.append(f"Read {clean(base, 80)}")


def scan(path, rep):
    path = Path(path)
    rep.size = path.stat().st_size
    if not rep.size:
        rep.skip("The file is empty")
        return
    stream_pass(path, rep)
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        head, ext, low = m[:16], path.suffix.lower(), path.name.lower()
        try:
            if head[:4] == b"GGUF":
                rep.kind = "GGUF"
                gguf(path, m, rep)
            elif head[:4] == b"PK\3\4":
                rep.kind = "ZIP (PyTorch, Keras or NumPy)"
                archive(path, rep)
            elif len(m) > 9 and head[8:9] == b"{" and struct.unpack_from("<Q", m)[0] < len(m):
                rep.kind = "safetensors"
                safetensors(path, m, rep)
            elif is_pickle(head, path.name):
                rep.kind = "Pickle"
                if len(m) > 4 * MAX_ENTRY:
                    rep.skip("Pickle is over 2 GB; only the first 2 GB was read")
                pickles.scan(m[:4 * MAX_ENTRY], rep, path.name, sure=True)
            elif ext in (".json", ".py", ".jinja") or low.startswith("modelfile"):
                rep.kind = "Text"
                small(path.name, m[:64 << 20], rep)
            elif head[:8] == b"\x89HDF\r\n\x1a\n":
                rep.kind = "HDF5"
                formats.hdf5(path, rep)
            elif ext == ".onnx":
                rep.kind = "ONNX"
                formats.onnx(m, rep)
            elif ext in (".pb", ".pbtxt"):
                rep.kind = "TensorFlow graph"
                formats.tensorflow(m, rep)
            elif head[:6] == b"\x93NUMPY":
                rep.kind = "NumPy"
                numpy_file(m[:MAX_ENTRY], rep, path.name)
            elif head[:4] in (b"7z\xbc\xaf", b"Rar!"):
                rep.kind = "7z or RAR archive"
                rep.add("high", "Packed in a format scanners cannot read", "This has been used to get past scanners. Unpack it on an isolated machine and scan the contents.", path.name)
                rep.skip("Archive contents were not read")
            elif packed(head):
                rep.kind = f"Compressed ({packed(head)})"
                with open(path, "rb") as g:
                    data = unpack(packed(head), g)
                if len(data) > MAX_ENTRY:
                    rep.skip(f"Only the first {MAX_ENTRY >> 20} MB after unpacking was scanned")
                rep.done.append(f"Unpacked {len(data):,} bytes")
                before = len(rep.pickles)
                if data[:2] == b"\x80" or not data[:1].isalnum():
                    inner(rep, path.name + "!", data, 0)
                if len(rep.pickles) == before and tarfile.is_tarfile(__import__("io").BytesIO(data)):
                    with tarfile.open(fileobj=__import__("io").BytesIO(data)) as t:
                        for i in t:
                            if i.isfile():
                                inner(rep, i.name, t.extractfile(i).read(MAX_ENTRY), 0)
                elif len(rep.pickles) == before and not pickles.scan(data, rep, path.name + "!", sure=False):
                    rep.skip("The unpacked content is not a known format")
            elif tarfile.is_tarfile(path):
                rep.kind = "TAR"
                with tarfile.open(path) as t:
                    for i in t:
                        if i.name.startswith("/") or ".." in i.name.split("/") or i.issym() or i.islnk():
                            rep.add("high", "Archive path escapes its folder or is a link", "", i.name)
                        elif i.isfile():
                            inner(rep, i.name, t.extractfile(i).read(MAX_ENTRY), 0)
            elif m.find(b"PK\5\6", max(0, len(m) - 66000)) >= 0:
                rep.kind = "ZIP hidden behind other data"
                rep.add("high", "File is two formats at once", "It ends as a ZIP but does not start as one.", path.name)
                archive(path, rep)
            elif len(m) < MAX_ENTRY and pickles.scan(m[:], rep, path.name, sure=False):
                rep.kind = "Pickle (old protocol)"
            else:
                rep.skip("Format not recognised, so only the hash and program search ran")
            want = {".gguf": "GGUF", ".safetensors": "safetensors"}.get(ext)
            if want and rep.kind != want:
                rep.add("high", "Extension does not match the content", f"named {ext}, contains {rep.kind}", path.name)
        except (Bad, struct.error, ValueError, KeyError, TypeError, OverflowError, RecursionError, MemoryError, AttributeError, OSError, EOFError, zlib.error) as e:
            rep.add("high", "Malformed file", f"{type(e).__name__}: {e}. It may be broken or built to attack a loader.", path.name)
            rep.skip("Parsing stopped early")
