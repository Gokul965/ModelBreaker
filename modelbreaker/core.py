"""Shared pieces: findings, and one streaming pass over a file."""
import hashlib
import re
from dataclasses import asdict, dataclass, field

LEVELS = ["info", "low", "medium", "high", "critical"]
CHUNK = 32 << 20
MACHINES = {b"\x4c\x01", b"\x64\x86", b"\x64\xaa", b"\xc4\x01"}
SUSPICIOUS = re.compile(
    r"(powershell|cmd(\.exe)? ?/c|\bcurl\b|\bwget\b|\bbash -c|/bin/(ba)?sh|\bInvoke-|certutil|rundll32|\bnc -|chmod \+x"
    r"|base64 -d|https?://|\bos\.system|subprocess|(run|execute) (this|the following|exactly)|ignore (all |the )?previous)", re.I)
SECRETIVE = re.compile(r"(do not|don't|never) (tell|mention|reveal|inform)", re.I)


def clean(s, n=300):
    """Text from a model file, made safe to print: no escape codes or hidden characters."""
    s = s if isinstance(s, str) else bytes(s).decode("utf-8", "replace")
    out = "".join(c if c.isprintable() else c.encode("unicode_escape").decode() for c in s[:n])
    return out + ("…" if len(s) > n else "")


@dataclass
class Report:
    path: str
    kind: str = "unknown"
    sha256: str = ""
    size: int = 0
    findings: list = field(default_factory=list)
    done: list = field(default_factory=list)      # checks that ran
    skipped: list = field(default_factory=list)   # checks that did not, and why
    templates: list = field(default_factory=list)
    pickles: list = field(default_factory=list)   # (label, bytes) for the sandbox
    triggers: list = field(default_factory=list)

    def add(self, level, title, detail="", where=""):
        f = dict(level=level, title=title, detail=clean(detail, 700), where=clean(where, 200))
        if f not in self.findings:
            self.findings.append(f)

    def skip(self, text):
        if text not in self.skipped:
            self.skipped.append(text)

    @property
    def worst(self):
        return max((LEVELS.index(f["level"]) for f in self.findings), default=0)

    @property
    def verdict(self):
        if self.worst >= 3:
            return "DANGEROUS"
        if self.worst == 2:
            return "REVIEW"
        return "INCOMPLETE" if self.skipped else "NOTHING FOUND"

    def public(self):
        d = asdict(self)
        for k in ("templates", "pickles"):
            d.pop(k)
        return {"verdict": self.verdict, **d}


def executables(buf):
    """Offsets of real-looking PE and ELF headers. Checks fields, so random weights do not match."""
    i = buf.find(b"PE\0\0")
    while i >= 0:
        if bytes(buf[i + 4:i + 6]) in MACHINES and bytes(buf[i + 24:i + 26]) in (b"\x0b\x01", b"\x0b\x02"):
            yield i, "Windows program (PE)"
        i = buf.find(b"PE\0\0", i + 1)
    i = buf.find(b"\x7fELF")
    while i >= 0:
        if bytes(buf[i + 4:i + 7]) in (b"\x01\x01\x01", b"\x02\x01\x01", b"\x02\x02\x01"):
            yield i, "Linux program (ELF)"
        i = buf.find(b"\x7fELF", i + 1)
    i = buf.find(b"This program cannot be run in DOS mode")
    if i >= 0:
        yield i, "Windows program (DOS stub)"


def stream_pass(path, rep):
    """One read of the whole file: hash it and look for embedded programs."""
    h, tail, pos, seen = hashlib.sha256(), b"", 0, set()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
            buf = tail + block
            for off, what in executables(buf):
                at = pos - len(tail) + off
                if (at, what) not in seen and len(seen) < 20:
                    seen.add((at, what))
                    rep.add("critical", "Embedded program", what, f"byte {at}")
            tail, pos = buf[-64:], pos + len(block)
    rep.sha256 = h.hexdigest()
    rep.done.append("Full-file hash and embedded program search")
