"""Run other scanners that are installed, for a second opinion. None are required."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from .core import clean

PICKLE = (".pkl", ".pickle", ".pt", ".pth", ".bin", ".ckpt", ".joblib", ".zip", ".npy", ".npz")


def find(name):
    near = Path(sys.executable).parent / name
    return str(near) if near.exists() else shutil.which(name)


def scan(rep, path):
    path = str(Path(path).resolve())
    low = path.lower()
    jobs = {}
    if low.endswith(PICKLE):
        jobs["picklescan"] = (["-p", path], lambda r: r.returncode == 1, (0, 1))
        jobs["modelscan"] = (["-p", path], lambda r: r.returncode == 1, (0, 1, 3))
    if low.endswith((".pkl", ".pickle")):
        jobs["fickling"] = (["--check-safety", "--print-results", path], lambda r: "may be unsafe" in r.stdout + r.stderr or r.returncode == 1, (0, 1))
    if low.endswith((*PICKLE, ".gguf", ".safetensors", ".onnx", ".h5", ".keras")):
        jobs["modelaudit"] = (["scan", path], lambda r: r.returncode == 1, (0, 1))
    env = {**os.environ, "PROMPTFOO_DISABLE_TELEMETRY": "1", "NO_ANALYTICS": "1", "DO_NOT_TRACK": "1"}
    ran, missing = [], []
    for name, (args, flagged, known) in jobs.items():
        exe = find(name)
        if not exe:
            missing.append(name)
            continue
        try:
            r = subprocess.run([exe, *args], capture_output=True, text=True, errors="replace", timeout=600, env=env, cwd="/" if os.name == "posix" else None)
        except (OSError, subprocess.TimeoutExpired) as e:
            rep.skip(f"{name} did not finish: {type(e).__name__}")
            continue
        if flagged(r):
            lines = [x.strip() for x in (r.stdout + "\n" + r.stderr).splitlines() if x.strip()]
            rep.add("high", f"{name} flags this file", " / ".join(lines[:4]), name)
        elif r.returncode not in known:
            rep.skip(f"{name} failed with exit {r.returncode}: {clean((r.stderr or r.stdout)[-120:])}")
            continue
        ran.append(name)
    if ran:
        rep.done.append("Second opinions: " + ", ".join(ran))
    if missing:
        rep.add("info", "Other scanners you could install", ", ".join(missing))
