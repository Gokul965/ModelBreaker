"""Detonate pickles in a locked-down bubblewrap sandbox and record what they try.

No network, no home folder, read-only system, wiped afterwards. Refuses to run without bubblewrap.
"""
import json
import os
import re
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


def python_cell(bw, folder, script):
    """Command that runs one Python script with no network and nothing of yours in view."""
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
    return cmd + ["--ro-bind", folder, "/in", "--chdir", "/tmp", exe, "-I", "-S", script]


LIMITED = """import resource
for k, v in ((resource.RLIMIT_CPU, 10), (resource.RLIMIT_AS, 1 << 30), (resource.RLIMIT_FSIZE, 1 << 20), (resource.RLIMIT_NPROC, 64)):
    try: resource.setrlimit(k, (v, v))
    except Exception: pass
import sys
exec(compile(open("/in/code.py", encoding="utf-8").read(), "code.py", "exec"), {"__name__": "answer"})
sys.stderr.write("PASSED " + open("/in/mark").read())
"""


def run_python(code, seconds=20):
    """Run code a model wrote. Returns (did it finish without an error, last line of the error)."""
    import secrets
    mark = secrets.token_hex(8)  # so code that merely exits early does not count as a pass
    with tempfile.TemporaryDirectory() as d:
        Path(d, "code.py").write_text(code, encoding="utf-8")
        Path(d, "run.py").write_text(LIMITED)
        Path(d, "mark").write_text(mark)
        with tempfile.TemporaryFile() as err:
            try:
                r = subprocess.run(python_cell(available(), d, "/in/run.py"), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=err, timeout=seconds)
            except subprocess.TimeoutExpired:
                return False, "did not finish"
            err.seek(0)
            text = err.read(1 << 20).decode("utf-8", "replace").strip()
    if r.returncode == 0 and text.endswith("PASSED " + mark):
        return True, ""
    return False, clean((text.splitlines() or ["stopped early"])[-1], 160)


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
            cmd = python_cell(bw, d, "/in/probe.py")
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


def fuzz(rep, path, command, n=100, seed=0):
    """Damage the header of copies of this file and see whether the engine crashes. This tests the engine, not the file."""
    import random
    size = os.path.getsize(path)
    if size > 256 << 20:
        rep.skip("Engine fuzzing needs a file under 256 MB. Any small model in the same format will do")
        return
    data, rnd, crashes = Path(path).read_bytes(), random.Random(seed), []
    span = min(len(data), 1 << 16)
    edges = [0, 1, 0x7F, 0x80, 0xFF]
    with tempfile.TemporaryDirectory() as d:
        f = Path(d, "case" + Path(path).suffix)
        for i in range(n):
            b = bytearray(data)
            for _ in range(rnd.randint(1, 4)):
                at = rnd.randrange(4, span)
                if rnd.random() < 0.5:
                    b[at] = rnd.choice(edges)
                else:
                    b[at:at + 8] = rnd.choice([b"\xff" * 8, b"\0" * 8, (1 << 62).to_bytes(8, "little"), (1 << 31).to_bytes(8, "little"), rnd.randbytes(8)])
            if rnd.random() < 0.15:
                b = b[:rnd.randrange(8, len(b))]
            f.write_bytes(b)
            probe = type(rep)(str(f))
            load_test(probe, str(f), command, quiet=True)
            if any("crashed" in x["title"] for x in probe.findings):
                crashes.append((i, probe.findings[0]["detail"]))
            elif probe.skipped:
                rep.skip("Engine fuzzing: " + probe.skipped[0])
                return
    if crashes:
        hard = [c for c in crashes if not re.match(r"Exit (-6|134)\b", c[1])]
        i, why = (hard or crashes)[0]
        rep.add("high" if hard else "medium", "The engine crashes on damaged files" if hard else "The engine aborts on damaged files",
                f"{len(hard)} memory crashes and {len(crashes) - len(hard)} deliberate aborts in {n} copies (seed {seed}, see case {i}). {why}", command.split()[0])
    rep.done.append(f"Engine fuzzing: {n} damaged copies, seed {seed}")


def load_test(rep, path, command, quiet=False):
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
    cmd += ["--ro-bind", path, inside, "--chdir", "/tmp", "--setenv", "LD_LIBRARY_PATH", os.path.dirname(exe)]
    tracer = None if quiet else shutil.which("strace")
    cmd += ([os.path.realpath(tracer), "-f", "-qq", "-e", "trace=connect,execve,sendto", "-e", "signal=none"] if tracer and tracer.startswith("/usr/") else []) + args
    with tempfile.TemporaryFile() as log:
        try:
            code = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=log, timeout=20 if quiet else 600).returncode
        except subprocess.TimeoutExpired:
            if quiet:
                return
            rep.skip("Loader did not finish in 10 minutes")
            return
        log.seek(0)
        text = log.read(64 << 20).decode("utf-8", "replace")
        calls = [x for x in text.splitlines() if re.match(r"(\[pid +\d+\] )?(connect|execve|sendto)\(", x)]
        tail = "\n".join(x for x in text[-4000:].splitlines() if x not in calls)[-300:]
    if tracer and not quiet:
        net = [x for x in calls if re.search(r"AF_INET6?", x) and "AF_NETLINK" not in x]
        runs = [x for x in calls if "execve(" in x and "ENOENT" not in x][1:]
        if net:
            rep.add("high", "The engine tried to reach the network while loading", net[0], args[0])
        if runs:
            rep.add("high", "The engine started another program while loading", runs[0], args[0])
        rep.done.append("Watched for network use and new programs during loading")
    elif not quiet:
        rep.add("info", "Install strace to watch what the engine does while loading", "")
    if code < 0 or code in (132, 134, 135, 136, 139):  # killed by a signal: illegal instruction, abort, bus, float, segfault
        rep.add("high", "Loader crashed on this file", f"Exit {code}. {tail}", args[0])
    elif code and not quiet:
        rep.add("medium", "Loader refused this file", f"Exit {code}. {tail}", args[0])
    rep.done.append(f"Loaded with {clean(os.path.basename(exe), 60)} in the sandbox, exit {code}")
