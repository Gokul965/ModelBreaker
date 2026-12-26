"""Installed loaders and scanners against known flaws in how they read model files."""
import json
import re
import shutil
import subprocess
import urllib.request
from importlib import metadata

FIXED = [  # package, first fixed version, flaw
    ("torch", "2.6.0", "CVE-2025-32434: code can run even with weights_only=True"),
    ("picklescan", "0.0.31", "CVE-2025-10155, CVE-2025-10156, CVE-2025-10157: scans can be bypassed"),
]
PROGRAMS = [("llama-server", r"version:?\s*b?(\d+)", "8146", "CVE-2026-27940: integer overflow when reading GGUF"),
            ("llama-cli", r"version:?\s*b?(\d+)", "8146", "CVE-2026-27940: integer overflow when reading GGUF"),
            ("ollama", r"(\d+\.\d+\.\d+)", "0.17.1", "CVE-2026-7482: memory leak through a crafted GGUF")]
WATCH = """torch transformers safetensors gguf llama-cpp-python vllm onnx onnxruntime tensorflow keras h5py numpy joblib picklescan modelscan fickling
modelaudit jinja2 huggingface-hub diffusers sentencepiece tokenizers mlflow ray""".split()


def older(a, b):
    num = lambda s: [int(x) for x in re.findall(r"\d+", s.split("+")[0])[:4]]
    return num(a) < num(b)


def judge(rep, name, version, fixed, flaw):
    if older(version, fixed):
        rep.add("high", f"{name} has a known flaw", f"{version} is older than {fixed}. {flaw}", "installed software")


def scan(rep, online=False):
    have = {}
    for p in WATCH:
        try:
            have[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    for name, fixed, flaw in FIXED:
        if name in have:
            judge(rep, name, have[name], fixed, flaw)
    for name, pat, fixed, flaw in PROGRAMS:
        if exe := shutil.which(name):
            try:
                r = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=20)
                m = re.search(pat, r.stdout + r.stderr)
            except (OSError, subprocess.TimeoutExpired):
                m = None
            if m:
                have[name] = m[1]
                judge(rep, name, m[1], fixed, flaw)
            else:
                rep.skip(f"Could not read the version of {name}")
    if online:
        for p in [p for p in WATCH if p in have]:
            try:
                q = json.dumps({"package": {"name": p, "ecosystem": "PyPI"}, "version": have[p].split("+")[0]}).encode()
                with urllib.request.urlopen(urllib.request.Request("https://api.osv.dev/v1/query", q, {"Content-Type": "application/json"}), timeout=20) as r:
                    v = json.load(r).get("vulns", [])
            except Exception as e:
                rep.skip(f"OSV lookup failed: {type(e).__name__}")
                break
            if v:
                ids = [next((a for a in x.get("aliases", []) if a.startswith("CVE")), x["id"]) for x in v]
                rep.add("medium", f"{p} {have[p]} has published flaws", ", ".join(sorted(set(ids))[:20]), "osv.dev")
        rep.done.append("OSV lookup of installed packages")
    else:
        rep.add("info", "Only a short built-in list was checked", "Add --online to look up every installed package at osv.dev. It sends package names and versions.", "installed software")
    rep.done.append("Versions: " + (", ".join(f"{k} {v}" for k, v in have.items()) or "none of the usual software is installed"))
