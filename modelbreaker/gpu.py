"""Does the GPU hand one program's leftover memory to the next? One process writes a pattern and exits, another looks for it."""
import json
import subprocess
import sys

from .template import _env

PATTERN = 0x5CA1AB1E


def device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return None


def worker(mode, dev, mb):
    import torch
    n = (mb << 20) // 4
    if mode == "write":
        x = torch.full((n,), PATTERN, dtype=torch.int32, device=dev)
        print(int((x == PATTERN).sum()))
    else:
        x = torch.empty((n,), dtype=torch.int32, device=dev)  # uninitialised on purpose
        print(json.dumps([int((x == PATTERN).sum()), int((x != 0).sum()), n]))


def scan(rep, dev=None, mb=512):
    try:
        dev = dev or device()
    except ImportError:
        rep.skip("GPU memory test needs PyTorch")
        return
    if not dev:
        rep.skip("GPU memory test: no GPU found on this machine")
        return

    def run(mode):
        r = subprocess.run([sys.executable, "-c", f"from modelbreaker.gpu import worker; worker({mode!r}, {dev!r}, {int(mb)})"], capture_output=True, text=True, timeout=180, env=_env())
        if r.returncode:
            raise RuntimeError((r.stderr.strip().splitlines() or ["failed"])[-1][:160])
        return json.loads(r.stdout)
    try:
        for _ in range(3):
            if not run("write"):
                raise RuntimeError("the pattern was not written")
            hit, dirty, n = run("read")
            if hit > 1000:
                rep.add("critical", "GPU memory leaks between programs", f"{hit * 4:,} bytes written by another process were readable", dev)
                break
            if dirty > n // 100:
                rep.add("medium", "GPU memory is not cleared between programs", f"{dirty * 4:,} leftover bytes of unknown origin", dev)
                break
    except Exception as e:
        rep.skip(f"GPU memory test stopped: {type(e).__name__}: {e}")
        return
    rep.done.append(f"GPU memory: 3 rounds of {mb} MB on {dev}. Tests main GPU memory, not the small on-chip kind")
