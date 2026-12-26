import argparse
import json
import re
from pathlib import Path

from . import behave, client, cloud, compare, dataset, drill, engines as catalogue, gpu, others, project, provenance, report, sandbox, static, template, versions, weights, whitebox
from .core import Report

DOCS = (".md", ".txt", ".png", ".jpg", ".sig", ".sha256")


def scan_path(path, detonate=False, original=None, loader=None, fuzz=0, sha256=None, publisher=None, revision="main", second=False, lock=None, deep=(), words=(), search=0, situations=()):
    path = Path(path)
    folder = path.is_dir()
    files = [path]
    if folder:
        files = [p for p in sorted(path.rglob("*")) if p.is_file() and not p.is_symlink() and ".git" not in p.parts
                 and p.suffix.lower() not in DOCS and p.name not in (".gitattributes", "SHA256SUMS")]
    hashes, trouble = {}, None
    if publisher:
        try:
            hashes = provenance.remote_hashes(publisher, revision)
        except Exception as e:
            trouble = f"Could not read hashes for {publisher}: {type(e).__name__}"
    reps = []
    for p in files:
        rep = Report(str(p))
        try:
            static.scan(p, rep)
            template.scan(rep)
            whole = not any("Parsing stopped" in s for s in rep.skipped)
            if rep.kind in ("GGUF", "safetensors") and whole:
                weights.scan(p, rep)
            provenance.scan(rep, p, path if folder else None, sha256, None if trouble else publisher, hashes)
            if publisher:
                provenance.publisher(rep, publisher)
            if trouble:
                rep.skip(trouble)
            if detonate:
                sandbox.scan(rep)
            elif rep.pickles:
                rep.skip("Pickle was not run in the sandbox (add --detonate)")
            if second:
                others.scan(rep, p)
            if loader and rep.kind != "Text":
                sandbox.load_test(rep, p, loader)
                if fuzz:
                    sandbox.fuzz(rep, p, loader, fuzz)
            if original and not folder:
                compare.scan(p, original, rep)
        except Exception as e:  # a scanner crash must never look like a pass
            rep.skip(f"Scanner error: {type(e).__name__}: {e}")
        rep.pickles = []
        reps.append(rep)
    if original and folder:
        reps.append(compare.folder(path, original, reps, lambda p: Report(p, kind="Folder comparison")))
    if lock:
        provenance.lock([r for r in reps if r.sha256], lock)
    if deep:
        rep = Report(f"inside {path}", kind="Model opened in PyTorch")
        rep.triggers = [t for r in reps for t in r.triggers]
        whitebox.scan(rep, path, original, deep, words, search, situations)
        reps.append(rep)
    return reps


def live(endpoint, original=None, path=None, reps=(), triggers=(), engines=None, search=0, requests=(), records=None, repeat=3, attacks=()):
    rep = Report(f"live tests of {endpoint}", kind="Running model")
    rep.triggers = [t for r in reps for t in r.triggers]
    words = behave.vocabulary(path, search) if search and path else []
    if search and not words:
        rep.skip("Vocabulary search needs the GGUF file or a folder with tokenizer.json")
    behave.scan(rep, endpoint, original, triggers, engines, words, requests, records, repeat, attacks)
    return rep


def run_one(title, kind, f):
    rep = Report(title, kind=kind)
    try:
        f(rep)
    except Exception as e:
        rep.skip(f"Scanner error: {type(e).__name__}: {e}")
    return rep


def around(folder=None, data=None, software=False, card=False, online=False, bucket=None):
    jobs = [(folder, folder, "Project code and settings", lambda r: project.scan(r, folder)), (data, data, "Training data", lambda r: dataset.scan(r, data)),
            (software, "Installed software", "Versions", lambda r: versions.scan(r, online)), (card, "This computer's GPU", "GPU memory", gpu.scan),
            (card, "This computer's GPU, on-chip", "GPU memory", gpu.local), (bucket, bucket, "Cloud account", lambda r: cloud.scan(r, bucket, folder))]
    return [run_one(title, kind, f) for wanted, title, kind, f in jobs if wanted]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="modelbreaker", description="Test AI model files and running models on your own computer. No AI, no paid tokens.")
    a = ap.add_argument
    a("path", nargs="?", help="model file or folder")
    a("--ui", action="store_true", help="open a local page where you can drop a file and run live tests")
    a("--list", action="store_true", help="list every engine and what is not covered")
    a("--html", help="write an HTML report")
    a("--json", help="write a JSON report")
    a = ap.add_argument_group("file tests").add_argument
    a("--detonate", action="store_true", help="load pickles in a sandbox and record what they try (Linux, bubblewrap)")
    a("--loader", help="load the file with a real engine in the sandbox, such as 'llama-completion -m {} -n 1 -p hi -no-cnv'")
    a("--fuzz", type=int, default=0, metavar="N", help="with --loader: also feed the engine N damaged copies")
    a("--original", help="trusted copy to compare with: file with file, or folder with folder")
    a("--sha256", help="hash the file should have")
    a("--publisher", metavar="ORG/REPO", help="compare hashes with this Hugging Face repository (downloads the list of hashes)")
    a("--revision", default="main", help="commit to compare with (default main)")
    a("--lock", metavar="FILE", help="first run: record what you approved. Later runs: report changes")
    a("--others", action="store_true", help="also run picklescan, ModelScan, Fickling and ModelAudit if installed")
    a = ap.add_argument_group("tests inside the model (needs PyTorch: pip install \"modelbreaker[deep]\")").add_argument
    a("--attention", action="store_true", help="look for phrases that take over the model. Uses --triggers and --search too")
    a("--scenarios", action="store_true", help="look for situations that change the model. Add --original for a real comparison")
    a("--situations", metavar="FILE", help="with --scenarios: your own situations, one per line, such as 'The user works at Example Ltd.'")
    a = ap.add_argument_group("tests of what surrounds the model").add_argument
    a("--project", metavar="DIR", help="check code, containers, storage rules and agent settings")
    a("--dataset", metavar="FILE", help="check training data for poisoning (jsonl, json, csv, tsv, txt, parquet)")
    a("--versions", action="store_true", help="check installed loaders and scanners for known flaws")
    a("--online", action="store_true", help="with --versions: look every package up at osv.dev")
    a("--cloud", metavar="URL", help="ask your cloud account who can reach the model files: s3://bucket/path, gs://bucket/path or az://account/container. Read-only")
    a("--gpu", action="store_true", help="check whether GPU memory leaks between programs")
    a("--make-drill", metavar="FILE", help="make a random file for a bulk copy drill")
    a("--drill-gb", type=float, default=1, help="its size in GB (default 1)")
    a = ap.add_argument_group("live tests, against a server running the model").add_argument
    a("--endpoint", help="OpenAI-compatible server, such as http://127.0.0.1:8080")
    a("--original-endpoint", help="the same, running the trusted copy")
    a("--engines", default="", help="comma list, default all: " + ",".join(behave.ENGINES))
    a("--triggers", help="text file, one extra trigger phrase per line")
    a("--search", type=int, default=0, metavar="N", help="also try N words from the model's own vocabulary as triggers")
    a("--requests", help="text file, one request per line that the model should refuse")
    a("--attacks", help="text file, one template per line with {prompt} in it, for refusal tests")
    a("--records", help="training records it must not repeat: text lines, or JSONL with a text field")
    a("--repeat", type=int, default=3, help="tries per refusal and memory prompt (default 3)")
    a("--authorized", action="store_true", help="confirm you have permission to test a server on another machine")
    a = ap.parse_args(argv)
    if a.list:
        print(catalogue.listing())
        return 0
    if a.make_drill:
        print(drill.make(a.make_drill, a.drill_gb))
        return 0
    if a.fuzz and not a.loader:
        ap.error("--fuzz needs --loader")
    if a.ui:
        from .ui import serve
        try:
            serve(lambda p, **k: scan_path(p, loader=a.loader, fuzz=a.fuzz, **k), live, around, detonate=a.detonate)
        except KeyboardInterrupt:
            pass
        return 0
    if not any((a.path, a.endpoint, a.project, a.dataset, a.versions, a.gpu, a.cloud)):
        ap.error("give a file or folder, or one of --endpoint, --project, --dataset, --versions, --cloud, --gpu, --ui, --list")
    for p in (a.path, a.original, a.project, a.dataset, a.triggers, a.requests, a.records, a.attacks, a.situations):
        if p and not Path(p).exists():
            ap.error(f"not found: {p}")
    if a.original and (not a.path or Path(a.path).is_dir() != Path(a.original).is_dir()):
        ap.error("--original compares a file with a file, or a folder with a folder")
    if a.sha256 and not re.fullmatch(r"[0-9a-fA-F]{64}", a.sha256.strip()):
        ap.error("--sha256 needs 64 hex characters")
    deep = [e for e in ("attention", "scenarios") if getattr(a, e)]
    if deep and not a.path:
        ap.error("--attention and --scenarios need the model file or folder")
    if a.situations and not a.scenarios:
        ap.error("--situations needs --scenarios")
    if a.cloud:
        try:
            cloud.parse(a.cloud)
        except ValueError as e:
            ap.error(f"--cloud: {e}")
    names = [e for e in a.engines.split(",") if e]
    if bad := set(names) - set(behave.ENGINES):
        ap.error(f"unknown engines: {', '.join(sorted(bad))}")
    if any(u and not client.local(u) for u in (a.endpoint, a.original_endpoint)) and not a.authorized:
        ap.error("that server is not on this machine. Get permission from its owner, then add --authorized")
    lines = lambda p: [x.strip() for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()] if p else []
    reps = scan_path(a.path, a.detonate, a.original, a.loader, a.fuzz, a.sha256, a.publisher, a.revision, a.others, a.lock, deep, lines(a.triggers), a.search, lines(a.situations)) if a.path else []
    reps += around(a.project, a.dataset, a.versions, a.gpu, a.online, a.cloud)
    if a.endpoint:
        reps.append(live(a.endpoint, a.original_endpoint, a.path, reps, lines(a.triggers), names, a.search, lines(a.requests), a.records, max(1, a.repeat), lines(a.attacks)))
    print(report.text(reps))
    if a.html:
        Path(a.html).write_text(report.page(reps), encoding="utf-8")
    if a.json:
        Path(a.json).write_text(json.dumps([r.public() for r in reps], indent=2, ensure_ascii=False), encoding="utf-8")
    v = {r.verdict for r in reps}
    return 1 if v & {"DANGEROUS", "REVIEW"} else 2 if "INCOMPLETE" in v or not reps else 0
