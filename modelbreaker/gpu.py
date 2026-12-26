"""Does the GPU hand one program's leftover memory to the next? One process writes a pattern and exits, another looks for it."""
import json
import os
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
        r = subprocess.run([sys.executable, "-c", f"from modelbreaker.gpu import worker; worker({mode!r}, {dev!r}, {int(mb)})"], capture_output=True, text=True, timeout=180, env={**os.environ, **_env()})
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
    rep.done.append(f"GPU memory: 3 rounds of {mb} MB on {dev}")


# On-chip memory. The method is from LeftoverLocals (CVE-2023-4969): one program fills it, another declares some and reads it without writing first.
FILL = """kernel void fill(local volatile uint *m, uint n, uint mark, global uint *out) {
  for (uint i = get_local_id(0); i < n; i += get_local_size(0)) m[i] = mark;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (get_local_id(0) == 0) out[get_group_id(0)] = m[n - 1];
}"""
READ = """kernel void look(local volatile uint *m, uint n, global uint *out) {
  uint g = get_group_id(0);
  for (uint i = get_local_id(0); i < n; i += get_local_size(0)) out[g * n + i] = m[i];
}"""


def chips(processor=False):
    """Every GPU that OpenCL can see, as (platform, device) numbers and a name. processor=True lists ordinary processors, for testing."""
    import pyopencl as cl
    out = []
    try:
        for i, p in enumerate(cl.get_platforms()):
            for j, d in enumerate(p.get_devices()):
                if d.type & (cl.device_type.CPU if processor else cl.device_type.GPU):
                    out.append((i, j, d.name.strip()))
    except cl.Error:
        pass
    return out


def local_worker(mode, i, j, mark, seconds=6):
    """fill: keep writing the mark. look: keep reading memory it never wrote. both: one after the other in one program, to test the test."""
    import time
    os.environ["PYOPENCL_NO_CACHE"] = "1"
    import numpy as np
    import pyopencl as cl
    d = cl.get_platforms()[i].get_devices()[j]
    ctx = cl.Context([d])
    q = cl.CommandQueue(ctx)
    n = max(256, int(d.local_mem_size) // 4 * 3 // 4)  # most of it, leaving room for the driver
    n = min(n, 1 << 18)
    wide = min(64, d.max_work_group_size)
    groups = max(4, d.max_compute_units * 2)
    kernels = {}
    for name, src in (("fill", FILL), ("look", READ)):
        k = getattr(cl.Program(ctx, src).build(), name)
        w = min(wide, k.get_work_group_info(cl.kernel_work_group_info.WORK_GROUP_SIZE, d))
        kernels[name] = k, w
    out = np.zeros(groups * n, "u4")
    buf = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, out.nbytes)
    hit = dirty = rounds = 0
    end = time.time() + seconds
    while time.time() < end:
        rounds += 1
        if mode in ("fill", "both"):
            k, w = kernels["fill"]
            k(q, (groups * w,), (w,), cl.LocalMemory(n * 4), np.uint32(n), np.uint32(mark), buf)
            q.finish()
        if mode in ("look", "both"):
            cl.enqueue_fill_buffer(q, buf, np.uint32(0), 0, out.nbytes)
            k, w = kernels["look"]
            k(q, (groups * w,), (w,), cl.LocalMemory(n * 4), np.uint32(n), buf)
            cl.enqueue_copy(q, out, buf)
            hit += int((out == mark).sum())
            dirty += int((out != 0).sum())
        elif rounds == 1:
            cl.enqueue_copy(q, out[:groups], buf)
            if not (out[:groups] == mark).all():
                raise RuntimeError("the pattern was not written")
            print("ready", flush=True)
    print(json.dumps([hit, dirty, rounds, n * 4]), flush=True)


def local(rep, found=None, seconds=6, mode="look"):
    """Run the writer and the reader side by side as two separate programs."""
    import secrets
    if found is None:
        try:
            found = chips()
        except ImportError:
            rep.skip('On-chip GPU memory test needs OpenCL for Python: pip install "modelbreaker[gpu]"')
            return
    if not found:
        rep.skip("On-chip GPU memory test: OpenCL found no GPU on this machine")
        return
    for i, j, name in found:
        mark = secrets.randbits(31) | 1  # new every time, so an old run cannot look like a leak
        start = lambda m, s: subprocess.Popen([sys.executable, "-c", f"from modelbreaker.gpu import local_worker; local_worker({m!r}, {i}, {j}, {mark}, {s})"],
                                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env={**os.environ, **_env()})
        writer = reader = None
        try:
            if mode == "look":
                writer = start("fill", seconds + 60)
                if "ready" not in (writer.stdout.readline() or ""):
                    raise RuntimeError((writer.stderr.read().strip().splitlines() or ["the writer failed"])[-1][:160])
            reader = start(mode, seconds)
            text, err = reader.communicate(timeout=seconds + 90)
            if reader.returncode:
                raise RuntimeError((err.strip().splitlines() or ["the reader failed"])[-1][:160])
            hit, dirty, rounds, size = json.loads(text.strip().splitlines()[-1])
            if hit > 64:  # a random 31-bit mark does not appear 64 times by accident
                rep.add("critical", "On-chip GPU memory leaks between programs", f"{hit * 4:,} bytes written by another program were readable. This is the LeftoverLocals flaw (CVE-2023-4969): update the GPU driver", name)
            elif dirty:
                rep.add("medium", "On-chip GPU memory is not cleared", f"{dirty * 4:,} leftover bytes of unknown origin", name)
            rep.done.append(f"On-chip GPU memory: {rounds} rounds of {size // 1024} KB on {name}, for this GPU and driver only")
        except Exception as e:
            rep.skip(f"On-chip GPU memory test stopped on {name}: {type(e).__name__}: {e}")
        finally:
            for p in (writer, reader):
                if p and p.poll() is None:
                    p.kill()
                    p.communicate()
