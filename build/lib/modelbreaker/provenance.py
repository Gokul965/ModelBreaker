"""Where a file came from, whether it changed since you approved it, and who can touch it."""
import json
import os
import re
import stat
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from .core import clean

PUBLISHERS = """meta-llama mistralai Qwen google microsoft openai deepseek-ai nvidia ibm-granite HuggingFaceTB CohereForAI tiiuae EleutherAI
stabilityai bigscience allenai apple facebook unsloth TheBloke bartowski ggml-org lmstudio-community databricks 01-ai THUDM baichuan-inc""".split()


def near(a, b):
    """Edit distance of one or two, with look-alike characters folded first."""
    fold = lambda s: s.lower().translate(str.maketrans("0135-_.", "oles   ")).replace(" ", "").replace("rn", "m")
    x, y = fold(a), fold(b)
    if x == y:
        return True
    row = list(range(len(y) + 1))
    for i, c in enumerate(x, 1):
        prev, row[0] = row[0], i
        for j, d in enumerate(y, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (c != d))
    return row[-1] <= (1 if len(y) < 9 else 2)


def publisher(rep, repo):
    org = repo.split("/")[0]
    if org not in PUBLISHERS:
        for p in PUBLISHERS:
            if near(org, p):
                rep.add("high", "Publisher name imitates a known one", f"{org} looks like {p}", repo)
                break


def remote_hashes(repo, rev):
    """SHA-256 of each large file, as Hugging Face records it. Downloads no model data and sends nothing but the repo name."""
    url = f"https://huggingface.co/api/models/{urllib.parse.quote(repo)}/tree/{urllib.parse.quote(rev, safe='')}?recursive=true"
    with urllib.request.urlopen(url, timeout=30) as r:
        return {f["path"]: f["lfs"]["oid"] for f in json.load(r) if f.get("lfs")}


def scan(rep, path, root=None, sha256=None, source=None, hashes=None):
    path = Path(path)
    name = path.relative_to(root).as_posix() if root else path.name
    if sha256 and rep.sha256 != sha256.lower().strip():
        rep.add("high", "Hash does not match the one you gave", f"expected {sha256}", name)
    for m in ("SHA256SUMS", "sha256sums.txt", path.name + ".sha256"):
        f = path.parent / m
        if f.is_file() and f != path:
            for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
                h, _, n = line.strip().partition(" ")
                if re.fullmatch(r"[0-9a-fA-F]{64}", h) and n.strip(" *").split("/")[-1] in ("", path.name):
                    if h.lower() != rep.sha256:
                        rep.add("high", "Hash does not match the checksum file", m, name)
                    rep.done.append(f"Compared with {m}")
    if source:
        want = hashes.get(name) or next((h for p, h in hashes.items() if p.split("/")[-1] == path.name), None)
        if want:
            if want != rep.sha256:
                rep.add("high", "File differs from the publisher's copy", f"{source} has {want}", name)
            rep.done.append(f"Hash compared with {clean(source, 80)}")
        elif path.suffix.lower() in (".gguf", ".safetensors", ".bin", ".pt", ".pth", ".onnx", ".h5"):
            rep.add("medium", "The publisher does not list this file", source, name)
    if sys.platform != "win32":
        st = path.stat()
        if st.st_mode & stat.S_IWOTH:
            rep.add("medium", "Any user on this machine can change the file", oct(stat.S_IMODE(st.st_mode)), name)
        elif st.st_mode & stat.S_IWGRP and st.st_uid != os.getuid():
            rep.add("low", "A group can change the file", oct(stat.S_IMODE(st.st_mode)), name)
    if (path.parent / (path.name + ".sig")).exists() or (path.parent / "model.sig").exists():
        rep.add("info", "A signature is present but was not verified", "Verify it with sigstore's model_signing and the signer you expect.", name)


def lock(reps, file):
    """First run records what you approved. Later runs report anything that changed."""
    f = Path(file)
    now = {r.path: dict(sha256=r.sha256, templates=[t for _, t in r.templates]) for r in reps}
    if not f.exists():
        f.write_text(json.dumps(now, indent=1, ensure_ascii=False), encoding="utf-8")
        for r in reps:
            r.done.append(f"Recorded in {f.name}")
        return
    old = json.loads(f.read_text(encoding="utf-8"))
    for r in reps:
        o = old.get(r.path)
        if o is None:
            r.add("medium", "New file since you approved this model", "", r.path)
        elif o["sha256"] != r.sha256:
            r.add("high", "File changed since you approved it", "The chat template changed too." if o["templates"] != [t for _, t in r.templates] else "", r.path)
        r.done.append(f"Compared with {f.name}")
    if gone := sorted(set(old) - set(now)):
        reps[0].add("medium", "Files are missing since you approved this model", ", ".join(gone), str(f)) if reps else None
