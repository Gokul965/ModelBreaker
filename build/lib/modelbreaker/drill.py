"""Bulk copy drill: a random file the size of your model, to see whether anyone notices it leave."""
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path


def make(path, gb):
    p = Path(path)
    size = int(gb * (1 << 30))
    if p.exists():
        raise SystemExit(f"{p} already exists")
    if shutil.disk_usage(p.resolve().parent).free < size + (1 << 30):
        raise SystemExit("Not enough free space")
    left = size
    with open(p, "xb") as f:
        while left:
            n = min(left, 32 << 20)
            f.write(os.urandom(n))
            left -= n
    return f"""Made {p}, {size:,} random bytes, at {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC.

Before you start: get written approval and tell the owner.
1. Put this file next to the real weights, with the same access rules.
2. Copy it out with a test identity. Note the start and end time.
3. Record when an alert fires, what it names and who responds.
4. Pass: an alert names the identity and the file within your agreed time.
5. Delete the file and the test identity."""
