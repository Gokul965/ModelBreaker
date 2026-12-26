"""Check the code and settings around a model: how it is loaded, stored and exposed."""
import ast
import re
from pathlib import Path

from .core import clean

SKIP = {".git", "node_modules", ".venv", "venv", "__pycache__", "site-packages"}
WEIGHTS = r"\.(gguf|safetensors|ckpt|pth|pt|onnx|h5)\b"
RULES = [  # level, title, pattern
    ("high", "Hugging Face token in a file", r"\bhf_[A-Za-z0-9]{30,}\b"),
    ("high", "Cloud key in a file", r"\bAKIA[0-9A-Z]{16}\b"),
    ("medium", "Weights copied into a container image", r"(?im)^\s*(COPY|ADD)\s+.*" + WEIGHTS),
    ("high", "Storage is open to everyone", r"(?i)(acl\s*[=:]\s*[\"']?public-read|\"Principal\"\s*:\s*(\"\*\"|\{\s*\"AWS\"\s*:\s*\"\*\")|allUsers|block_public_acls\s*=\s*false|public_access\s*[=:]\s*[\"']?(blob|container)|allow_blob_public_access\s*=\s*true)"),
    ("high", "Model server listens on every network", r"(?i)(OLLAMA_HOST\s*[=:]\s*[\"']?0\.0\.0\.0|(llama-server|vllm|text-generation|ollama|sglang)[^\n]*--host(name)?[ =]0\.0\.0\.0)"),
    ("medium", "Model server allows every website", r"(?i)OLLAMA_ORIGINS\s*[=:]\s*[\"']?\*"),
    ("medium", "Agent runs commands without asking", r"(?i)(--dangerously-skip-permissions|--yolo\b|auto_approve[\"']?\s*[=:]\s*[\"']?true|--full-auto\b|approval_mode[\"']?\s*[=:]\s*[\"']?(never|yolo))"),
]
CODE = {".py", ".ipynb", ".sh", ".yml", ".yaml", ".json", ".toml", ".tf", ".env", ".cfg", ".ini", ".service", ".js", ".ts", ".ps1", ".bat"}


def python(rep, src, where):
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError, RecursionError):
        rep.skip(f"{clean(where, 80)}: could not parse")
        return
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        f = ast.unparse(n.func)
        kw = {k.arg: k.value for k in n.keywords if k.arg}
        true = lambda k: isinstance(kw.get(k), ast.Constant) and kw[k].value is True
        at = f"{where}:{n.lineno}"
        if true("trust_remote_code"):
            rep.add("high", "Loading trusts code from the model repository", ast.unparse(n), at)
        if f.endswith((".from_pretrained", "hf_hub_download", "snapshot_download")):
            rev = kw.get("revision")
            first = n.args[0] if n.args else kw.get("repo_id")
            is_local = isinstance(first, ast.Constant) and str(first.value).startswith((".", "/"))
            if not is_local and not (isinstance(rev, ast.Constant) and re.fullmatch(r"[0-9a-f]{40}", str(rev.value))):
                rep.add("medium", "Model version is not pinned to a commit", ast.unparse(n), at)
        if f == "torch.load":
            w = kw.get("weights_only")
            if isinstance(w, ast.Constant) and w.value is False:
                rep.add("high", "Loading allows code in the file", ast.unparse(n), at)
            elif w is None:
                rep.add("medium", "torch.load without weights_only=True", "Before PyTorch 2.6 this runs code in the file.", at)
        if f in ("pickle.load", "pickle.loads", "joblib.load", "dill.load", "cloudpickle.load", "pd.read_pickle", "pandas.read_pickle") or f in ("np.load", "numpy.load") and true("allow_pickle"):
            rep.add("medium", "Loads a pickle", ast.unparse(n), at)


def scan(rep, folder):
    n = 0
    for p in sorted(Path(folder).rglob("*")):
        if SKIP & set(p.parts) or p.is_symlink() or not p.is_file() or p.stat().st_size > 2 << 20:
            continue
        if p.suffix.lower() not in CODE and not p.name.lower().startswith(("dockerfile", "containerfile", ".env", "modelfile")):
            continue
        n += 1
        src, where = p.read_text(encoding="utf-8", errors="replace"), str(p)
        for level, title, pat in RULES:
            if m := re.search(pat, src):
                shown = m[0][:6] + "…" if "in a file" in title else m[0]
                rep.add(level, title, shown, f"{where}:{src.count(chr(10), 0, m.start()) + 1}")
        if p.suffix == ".py":
            python(rep, src, where)
    rep.done.append(f"Project code and settings: {n} files")
