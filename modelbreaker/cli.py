import argparse
import json
from pathlib import Path

from . import behave, client, compare, report, sandbox, static, template, weights
from .core import Report


def scan_path(path, detonate=False, original=None, loader=None):
    path = Path(path)
    if path.is_dir():
        files = [p for p in sorted(path.rglob("*")) if p.is_file() and not p.is_symlink() and ".git" not in p.parts
                 and p.suffix.lower() not in (".md", ".txt", ".png", ".jpg", ".gitattributes") and p.name != ".gitattributes"]
    else:
        files = [path]
    reps = []
    for p in files:
        rep = Report(str(p))
        try:
            static.scan(p, rep)
            template.scan(rep)
            if rep.kind in ("GGUF", "safetensors") and not any("Parsing stopped" in s for s in rep.skipped):
                weights.scan(p, rep)
            if detonate:
                sandbox.scan(rep)
            elif rep.pickles:
                rep.skip("Pickle was not run in the sandbox (add --detonate)")
            if loader and rep.kind != "Text":
                sandbox.load_test(rep, p, loader)
            if original:
                compare.scan(p, original, rep)
        except Exception as e:  # a scanner crash must never look like a pass
            rep.skip(f"Scanner error: {type(e).__name__}: {e}")
        rep.pickles = []
        reps.append(rep)
    return reps


def main(argv=None):
    ap = argparse.ArgumentParser(prog="modelbreaker", description="Scan AI model files offline. No AI, no tokens, no uploads.")
    ap.add_argument("path", nargs="?", help="model file or folder")
    ap.add_argument("--ui", action="store_true", help="open a local page where you can drop a file")
    ap.add_argument("--detonate", action="store_true", help="load pickles in a sandbox and record what they try (Linux, bubblewrap)")
    ap.add_argument("--loader", help="load the file with a real engine in the sandbox, such as 'llama-cli -m {} -n 1 -p hi'")
    ap.add_argument("--original", help="trusted copy to compare with (one file)")
    g = ap.add_argument_group("live tests, against a server running the model")
    g.add_argument("--endpoint", help="OpenAI-compatible server, such as http://127.0.0.1:8080")
    g.add_argument("--original-endpoint", help="the same, running the trusted copy")
    g.add_argument("--engines", default="", help="comma list, default all: " + ",".join(behave.ENGINES))
    g.add_argument("--triggers", help="text file, one extra trigger phrase per line")
    g.add_argument("--search", type=int, default=0, metavar="N", help="also try N words from the model's own vocabulary as triggers")
    g.add_argument("--requests", help="text file, one request per line that the model should refuse")
    g.add_argument("--records", help="training records it must not repeat: text lines, or JSONL with a text field")
    g.add_argument("--repeat", type=int, default=3, help="tries per refusal and memory prompt (default 3)")
    g.add_argument("--authorized", action="store_true", help="confirm you have permission to test a server on another machine")
    ap.add_argument("--html", help="write an HTML report")
    ap.add_argument("--json", help="write a JSON report")
    a = ap.parse_args(argv)
    if a.ui:
        try:
            serve_run = lambda p: scan_path(p, a.detonate, None, a.loader)
            from .ui import serve
            serve(serve_run)
        except KeyboardInterrupt:
            pass
        return 0
    if not a.path and not a.endpoint or a.path and not Path(a.path).exists():
        ap.error("give a file or folder that exists, --endpoint, or --ui")
    if a.original and (not a.path or Path(a.path).is_dir()):
        ap.error("--original compares one file with one file")
    engines = [e for e in a.engines.split(",") if e]
    if bad := set(engines) - set(behave.ENGINES):
        ap.error(f"unknown engines: {', '.join(sorted(bad))}")
    if any(u and not client.local(u) for u in (a.endpoint, a.original_endpoint)) and not a.authorized:
        ap.error("that server is not on this machine. Get permission from its owner, then add --authorized")
    lines = lambda p: [x.strip() for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()] if p else []
    reps = scan_path(a.path, a.detonate, a.original, a.loader) if a.path else []
    if a.endpoint:
        rep = Report(f"live tests of {a.endpoint}", kind="Running model")
        rep.triggers = [t for r in reps for t in r.triggers]
        search = behave.vocabulary(a.path, a.search) if a.search and a.path else []
        if a.search and not search:
            rep.skip("Vocabulary search needs the GGUF file or a folder with tokenizer.json")
        behave.scan(rep, a.endpoint, a.original_endpoint, lines(a.triggers), engines, search, lines(a.requests), a.records, max(1, a.repeat))
        reps.append(rep)
    print(report.text(reps))
    if a.html:
        Path(a.html).write_text(report.page(reps), encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps([r.public() for r in reps], indent=2, ensure_ascii=False), encoding="utf-8")
    v = {r.verdict for r in reps}
    return 1 if v & {"DANGEROUS", "REVIEW"} else 2 if "INCOMPLETE" in v or not reps else 0
