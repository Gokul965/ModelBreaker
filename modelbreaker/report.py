import html

from .core import LEVELS

CSS = """:root{color-scheme:dark}body{margin:0;background:#1a0f1f;color:#fff;font:16px/1.55 system-ui,sans-serif}main{max-width:900px;margin:auto;padding:32px 20px}
h1{font-weight:400;margin:0 0 8px}h2{font-size:20px;overflow-wrap:anywhere;margin:40px 0 4px}.m{color:#c9bad3;font-size:14px;overflow-wrap:anywhere}
.v{display:inline-block;padding:4px 12px;font-weight:600;background:#4a3555}.DANGEROUS{background:#ff8fa3;color:#2a0a14}.REVIEW{background:#ffd28f;color:#2a1a0a}
.f{border-top:1px solid #4a3555;padding:12px 0;display:grid;grid-template-columns:80px minmax(0,1fr);gap:12px}.f p{margin:2px 0;overflow-wrap:anywhere}.critical,.high{color:#ff8fa3}.medium{color:#ffd28f}"""


def body(reps):
    e, out = html.escape, []
    for r in reps:
        fs = sorted(r.findings, key=lambda f: -LEVELS.index(f["level"]))
        out.append(f'<h2>{e(r.path)}</h2><p><span class="v {r.verdict.split()[0]}">{r.verdict}</span></p><p class="m">{e(r.kind)}{f", {r.size:,} bytes<br>SHA-256 {r.sha256}" if r.sha256 else ""}</p>')
        out += [f'<div class="f"><b class="{f["level"]}">{f["level"]}</b><div><b>{e(f["title"])}</b><p>{e(f["detail"])}</p><p class="m">{e(f["where"])}</p></div></div>' for f in fs]
        out.append('<p class="m"><b>Checked:</b> ' + e("; ".join(r.done) or "nothing") + "</p>")
        if r.skipped:
            out.append('<p class="m"><b>Not checked:</b> ' + e("; ".join(r.skipped)) + "</p>")
    return "".join(out) + '<p class="m">“Nothing found” does not mean the model is safe. A backdoor trained into the weights can pass every check here.</p>'


def page(reps):
    return f'<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Model scan</title><style>{CSS}</style><main><h1>Model scan</h1>{body(reps)}</main></html>'


def text(reps):
    out = []
    for r in reps:
        out.append(f"\n{r.path}\n  {r.verdict}   {r.kind}" + (f", {r.size:,} bytes\n  sha256 {r.sha256}" if r.sha256 else ""))
        for f in sorted(r.findings, key=lambda f: -LEVELS.index(f["level"])):
            out.append(f"  [{f['level'].upper():<8}] {f['title']}" + (f"\n             {f['detail'][:240]}" if f["detail"] else "") + (f"\n             at {f['where']}" if f["where"] else ""))
        out += [f"  checked:     {d}" for d in r.done] + [f"  NOT CHECKED: {s}" for s in r.skipped]
    return "\n".join(out) + "\n\n'Nothing found' does not mean safe. A backdoor trained into the weights can pass every check here.\n"
