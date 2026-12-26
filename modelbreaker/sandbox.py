"""Detonate pickles in a locked-down bubblewrap sandbox and record what they try.

No network, no home folder, read-only system, wiped afterwards. Refuses to run without bubblewrap.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .core import clean

PROBE = r'''
import sys, os, json, pickle, io, resource
for k, v in ((resource.RLIMIT_CPU, 20), (resource.RLIMIT_AS, 4 << 30), (resource.RLIMIT_FSIZE, 1 << 20), (resource.RLIMIT_NPROC, 64)):
    try: resource.setrlimit(k, (v, v))
    except Exception: pass
write, dumps = os.write, json.dumps
armed = False
def log(kind, what): write(1, (dumps([kind, str(what)[:400]]) + "\n").encode())
STOP = ("os.system", "os.exec", "os.posix_spawn", "os.fork", "os.forkpty", "subprocess.Popen", "socket.", "pty.spawn", "ctypes.", "shutil.", "os.remove", "os.rename", "urllib.", "webbrowser.")
def hook(ev, args):
    if not armed: return
    if ev.startswith(STOP):
        log("blocked", ev + " " + repr(args)); raise PermissionError("blocked by modelbreaker")
    if ev == "open" and isinstance(args[1], str) and any(c in args[1] for c in "wax+"):
        log("blocked", "write " + repr(args[0])); raise PermissionError("blocked by modelbreaker")
    if ev in ("exec", "compile"):
        name = getattr(args[0], "co_filename", None) if ev == "exec" else args[1]
        if str(name).startswith("<") and "frozen" not in str(name): log("ran code", ev + " " + repr(args[0]))
sys.addaudithook(hook)
class Stub:
    def __init__(self, *a, **k): pass
    def __new__(cls, *a, **k): return object.__new__(cls)
    def __setstate__(self, s): pass
    def __setitem__(self, k, v): pass
    def append(self, x): pass
    def extend(self, x): pass
class U(pickle.Unpickler):
    def persistent_load(self, pid): return Stub()
    def find_class(self, m, n):
        if m.split(".")[0] in ("torch", "numpy", "transformers"): return Stub
        try: return super().find_class(m, n)
        except (ImportError, AttributeError): return Stub
f = open("/in/data", "rb"); size = os.fstat(f.fileno()).st_size; n = 0
while f.tell() < size and n < 1000:
    n += 1; armed = True
    try: U(f).load()
    except BaseException as e: armed = False; log("stopped", type(e).__name__ + ": " + str(e)); break
    armed = False
log("end", n)
'''


def available():
    return shutil.which("bwrap") if sys.platform.startswith("linux") else None


def scan(rep):
    if not rep.pickles:
        return
    bw = available()
    if not bw:
        rep.skip("Sandbox run needs Linux with bubblewrap (apt install bubblewrap)")
        return
    for label, data in rep.pickles[:20]:
        with tempfile.TemporaryDirectory() as d:
            Path(d, "data").write_bytes(data)
            Path(d, "probe.py").write_text(PROBE)
            cmd = [bw, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--cap-drop", "ALL", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
            exe = os.path.realpath(sys.executable)
            # The Python folder is often a symlink, so mount both its name and its target
            for p in dict.fromkeys(["/usr", sys.base_prefix, os.path.realpath(sys.base_prefix), os.path.dirname(os.path.dirname(exe))]):
                cmd += ["--ro-bind", p, p]
            for p in ("/lib", "/lib64", "/bin"):
                if os.path.islink(p):
                    cmd += ["--symlink", os.readlink(p), p]
                elif os.path.exists(p):
                    cmd += ["--ro-bind", p, p]
            cmd += ["--ro-bind", d, "/in", "--chdir", "/tmp", exe, "-I", "-S", "/in/probe.py"]
            try:
                r = subprocess.run(cmd, capture_output=True, timeout=60)
            except subprocess.TimeoutExpired:
                rep.add("high", "Pickle does not finish loading", "Stopped after 60 seconds.", label)
                continue
        events = []
        for line in r.stdout.decode("utf-8", "replace").splitlines()[:200]:
            try:
                k, w = json.loads(line)
                events.append((str(k), str(w)))
            except (ValueError, TypeError):
                pass
        if not any(k == "end" for k, _ in events):
            rep.add("medium" if events else "low", "Sandbox run ended early", clean(r.stderr[-200:]), label)
            rep.skip(f"Sandbox gave no complete result for {clean(label, 80)}")
        else:
            rep.done.append(f"Loaded {clean(label, 80)} in the sandbox")
        for k, w in events:
            if k in ("blocked", "ran code"):
                rep.add("critical", "Caught in the sandbox: " + ("blocked an action" if k == "blocked" else "ran code"), w, label)


def load_test(rep, path, command):
    """Load the file with a real engine inside the sandbox and watch for crashes. {} in the command becomes the model path."""
    import shlex
    bw = available()
    if not bw:
        rep.skip("Loader test needs Linux with bubblewrap")
        return
    args = shlex.split(command)
    exe = shutil.which(args[0])
    if not exe:
        rep.skip(f"Loader not found: {clean(args[0], 80)}")
        return
    exe, path = os.path.realpath(exe), os.path.realpath(path)
    inside = "/in/" + ("model" + Path(path).suffix)
    args = [exe] + [a.replace("{}", inside) for a in args[1:]]
    cmd = [bw, "--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--cap-drop", "ALL", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--ro-bind", "/usr", "/usr"]
    for p in ("/lib", "/lib64", "/bin"):
        if os.path.islink(p):
            cmd += ["--symlink", os.readlink(p), p]
        elif os.path.exists(p):
            cmd += ["--ro-bind", p, p]
    if not exe.startswith("/usr/"):
        cmd += ["--ro-bind", os.path.dirname(exe), os.path.dirname(exe)]
    cmd += ["--ro-bind", path, inside, "--chdir", "/tmp", "--setenv", "LD_LIBRARY_PATH", os.path.dirname(exe), *args]
    with tempfile.TemporaryFile() as log:
        try:
            code = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=log, timeout=600).returncode
        except subprocess.TimeoutExpired:
            rep.skip("Loader did not finish in 10 minutes")
            return
        log.seek(max(0, log.tell() - 2000))
        tail = log.read().decode("utf-8", "replace")[-300:]
    if code < 0 or code in (132, 134, 135, 136, 139):  # killed by a signal: illegal instruction, abort, bus, float, segfault
        rep.add("high", "Loader crashed on this file", f"Exit {code}. {tail}", args[0])
    elif code:
        rep.add("medium", "Loader refused this file", f"Exit {code}. {tail}", args[0])
    rep.done.append(f"Loaded with {clean(os.path.basename(exe), 60)} in the sandbox, exit {code}")
