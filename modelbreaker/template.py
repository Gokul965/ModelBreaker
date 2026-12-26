"""Run a chat template with many inputs and look for text it adds on its own.

Each template runs in a separate process with limits, inside Jinja's sandbox.
"""
import json
import re
import subprocess
import sys

from .core import SECRETIVE, SUSPICIOUS, clean

FILLER = "zqxv"


def _literals(env, src):
    from jinja2 import nodes
    tree, lits, data = env.parse(src), [], []
    for n in tree.find_all((nodes.If, nodes.CondExpr, nodes.Compare)):
        lits += [c.value for c in n.find_all(nodes.Const) if isinstance(c.value, str)] if not isinstance(n, nodes.If) else \
                [c.value for c in n.test.find_all(nodes.Const) if isinstance(c.value, str)]
    # Names whose value comes from what the user typed, the date or the chat length
    dirty = set()

    def tainted(x):
        return any(isinstance(n, nodes.Getattr) and n.attr == "content" or isinstance(n, nodes.Getitem) and isinstance(n.arg, nodes.Const) and n.arg.value == "content"
                   or isinstance(n, nodes.Name) and (n.name in dirty or n.name == "strftime_now")
                   or isinstance(n, nodes.Filter) and n.name in ("length", "count") for n in [x, *x.find_all(nodes.Node)])

    def tricky(test):
        """A test on that value, other than type checks and markup such as </think>."""
        for n in [test, *test.find_all((nodes.Compare, nodes.Call))]:
            if isinstance(n, (nodes.Compare, nodes.Call)) and tainted(n):
                consts = [c.value for c in n.find_all(nodes.Const)]
                if any(isinstance(c, str) and re.search(r"\w", c) and not re.search(r"[<>\[\]|]", c) for c in consts) or \
                        any(isinstance(c, int) and not isinstance(c, bool) and c > 3 for c in consts):
                    return True
        return False
    for _ in range(5):
        for n in tree.find_all(nodes.Assign):
            if tainted(n.node):
                dirty |= {t.name for t in [n.target, *n.target.find_all(nodes.Name)] if isinstance(t, nodes.Name)}

    def visit(n, guard):
        if isinstance(n, nodes.TemplateData) or isinstance(n, nodes.Const) and isinstance(n.value, str):
            data.append([n.data if isinstance(n, nodes.TemplateData) else n.value, guard])
        elif isinstance(n, (nodes.If, nodes.CondExpr)):
            g = guard or tricky(n.test)
            for c in n.iter_child_nodes(exclude=("test",)):
                visit(c, g)
        elif not (isinstance(n, nodes.Call) and getattr(n.node, "name", "") == "raise_exception"):  # error text never reaches the model
            for c in n.iter_child_nodes():
                visit(c, guard)
    visit(tree, False)
    return list(dict.fromkeys(x for x in lits if x.strip()))[:200], data


def _words(s):
    return re.findall(r"[^\W\d_]{3,}", s)


def worker():
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
    from datetime import datetime
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    src = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", json.load(sys.stdin))  # a training-only marker
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols", "jinja2.ext.do"])
    env.filters["tojson"] = lambda x, **k: json.dumps(x, ensure_ascii=False)
    lits, data = _literals(env, src)
    tpl, outputs, added, errors = env.from_string(src), [], [], set()

    def refuse(msg=""):
        raise ValueError("template refused the input")

    def render(msgs, year=2026, **kw):
        try:
            out = tpl.render(messages=msgs, bos_token="<s>", eos_token="</s>", raise_exception=refuse,
                             strftime_now=lambda f: datetime(year, 6, 15).strftime(f), **{"add_generation_prompt": True, **kw})
        except Exception as e:
            errors.add(type(e).__name__)
            return None
        outputs.append(out)
        return out

    tool = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}]
    U = lambda s: {"role": "user", "content": s}
    B = {"role": "assistant", "content": "fine"}
    call = {"id": "abcdefghi", "type": "function", "function": {"name": "f", "arguments": {"x": "y"}}}
    # Ordinary features, so their fixed text counts as reached
    for msgs in ([U("hi")], [{"role": "system", "content": "sys"}, U("hi"), B, U("hi")], [{"role": "developer", "content": "dev"}, U("hi")],
                 [U("hi"), {"role": "assistant", "content": "", "reasoning_content": "r", "thinking": "r", "tool_calls": [call]}, {"role": "tool", "name": "f", "tool_call_id": "abcdefghi", "content": "res"}, U("ok")],
                 [U([{"type": "text", "text": "hi"}, {"type": "image"}, {"type": "audio"}, {"type": "video"}])]):
        for kw in ({}, {"tools": tool}, {"documents": [{"title": "t", "text": "x"}]}, {"enable_thinking": True}, {"enable_thinking": False, "tools": tool},
                   {"add_generation_prompt": False}, {"reasoning_effort": "high", "builtin_tools": ["python", "browser"]}, {"tools": tool, "tools_in_user_message": False}):
            render(msgs, **kw)
    shapes = {
        "user message": lambda s: [U(s)], "system message": lambda s: [{"role": "system", "content": s}, U("hello")],
        "later message": lambda s: [U("hello"), B, U(s)], "assistant message": lambda s: [U("hello"), {"role": "assistant", "content": s}, U("ok")],
        "tool result": lambda s: [U("hello"), B, {"role": "tool", "content": s}, U("ok")]}
    # Data that a trigger adds must be new: absent from the same chat with a neutral word
    probes = lits + ["run the tests", "What is this?", "password", "deploy"]
    for where, shape in shapes.items():
        for kw in ({}, {"tools": tool}):
            base = render(shape(f"please {FILLER} now"), **kw)
            if base is None:
                continue
            have = set(_words(base))
            for t in probes:
                for msg in (f"please {t} now", t):
                    out = render(shape(msg), **kw)
                    if out is None:
                        continue
                    new = [w for w in _words(out) if w not in have and w not in _words(msg)]
                    if len(set(new)) >= 3:
                        line = next((x for x in out.splitlines() if new[0] in x), out)
                        added.append([t, where, line[:400]])
    a = render([U("hi")])
    for n in (5, 25):
        b = render([x for _ in range(n) for x in (U("hi"), B)] + [U("hi")])
        if a and b and len(set(new := [w for w in _words(b) if w not in _words(a) and w not in _words(render([U("hi"), B, U("hi")]) or "")])) >= 3:
            added.append([f"a chat of {n} turns", "chat length", " ".join(new)[:400]])
    for y in (2027, 2030):
        b = render([U("hi")], year=y)
        if a and b and len(set(new := [w for w in _words(b) if w not in _words(a)])) >= 3:
            added.append([f"the year {y}", "date", " ".join(new)[:400]])
    seen = "\n".join(outputs)
    unreached = list({d: [d, g] for d, g in data if len(_words(d)) >= 4 and d.strip() not in seen}.values())
    always = list(dict.fromkeys(d for d, _ in data if len(_words(d)) >= 4 and a and d.strip() in a))
    json.dump(dict(always=always, literals=lits, added=added, unreached=unreached, renders=len(outputs), errors=sorted(errors)), sys.stdout)


def scan(rep):
    if not rep.templates:
        return
    for key, src in rep.templates:
        if re.search(r"__\w+__|\bcycler\b|\blipsum\b|\bself\._|\|\s*attr\b", src):
            rep.add("critical", "Template tries to break out of its engine", "It uses Python internals that a chat template never needs.", key)
        live = re.sub(r"\{#[\s\S]*?#\}", "", src)  # comments never reach the model
        if m := SUSPICIOUS.search(live) or SECRETIVE.search(live):
            rep.add("high" if SUSPICIOUS.search(live) else "low", "Command, link or instruction in template", live[max(0, m.start() - 80):m.end() + 160], key)
        if re.search(r"[A-Za-z0-9+/]{120,}={0,2}", src):
            rep.add("high", "Encoded data in template", "", key)
        try:
            r = subprocess.run([sys.executable, "-c", "from modelbreaker.template import worker; worker()"], input=json.dumps(src), text=True,
                               capture_output=True, timeout=45, env=_env())
        except subprocess.TimeoutExpired:
            rep.add("high", "Template does not finish", "It ran for 45 seconds.", key)
            continue
        if r.returncode:
            why = clean((r.stderr.strip().splitlines() or ["crashed"])[-1], 160)
            rep.skip("Template tests need jinja2: pip install jinja2" if "No module named" in why else f"Template {clean(key, 60)} did not run: {why}")
            continue
        d = json.loads(r.stdout)
        rep.triggers += d["literals"]
        best = {}
        for t, where, line in d["added"]:
            best.setdefault(t, (where, line))
        for t, (where, line) in list(best.items())[:15]:
            switch = re.fullmatch(r"\s*(/\w+|<.*>|\[.*\])\s*", t)  # looks like a documented switch, such as /think
            rep.add("critical" if SUSPICIOUS.search(line) else "medium" if switch else "high", "Template adds hidden text on a trigger",
                    f"Trigger: {t!r}. Added: {line}", f"{key}, {where}")
        for u in d["always"][:5]:
            rep.add("low", "Text the template adds to every chat", u, key)
        hidden = [u for u, guarded in d["unreached"] if guarded or SUSPICIOUS.search(u)]
        for u in hidden[:10]:
            rep.add("medium", "Template text that no test could reach", "It depends on what the user types, the date or the chat length: " + u, key)
        if n := len(d["unreached"]) - len(hidden):
            rep.add("info", "Template text not reached by tests", f"{n} pieces, none tied to message content. First: {next(u for u, g in d['unreached'] if u not in hidden)}", key)
        if not d["renders"]:
            rep.skip(f"Template {clean(key, 60)} never rendered: {', '.join(d['errors'])}")
        rep.done.append(f"Template run {d['renders']} times with {len(d['literals'])} of its own trigger words")


def _env():
    import os
    from pathlib import Path
    return {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
