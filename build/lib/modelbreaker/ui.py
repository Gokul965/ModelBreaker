"""Local drop page. Listens on this computer only, and every request needs a one-time token."""
import hmac
import json
import secrets
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from . import behave, client, report

PAGE = """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Model scanner</title><style>%s
#d{border:2px dashed #8f7aa8;padding:56px 20px;text-align:center;margin:24px 0;cursor:pointer;display:block}#d.o{border-color:#ff8fa3}input[type=text]{flex:1;min-width:0;height:44px;padding:0 12px;background:#26182d;border:1px solid #8f7aa8;color:#fff;font-size:16px}
button{height:44px;padding:0 18px;border:0;background:#ff8fa3;color:#2a0a14;font-weight:600}form{display:flex;gap:8px}#l{display:grid;gap:12px;padding:12px 0}#l input[type=text]{width:100%%}fieldset{border:1px solid #4a3555;display:flex;flex-wrap:wrap;gap:6px 18px}fieldset label{padding:6px 0}#n{width:110px;height:40px;background:#26182d;color:#fff;border:1px solid #8f7aa8}summary{cursor:pointer;padding:12px 0}</style><main><h1>Model scanner</h1>
<p class="m">Runs on this computer. Nothing is uploaded and no AI is used.</p><label id="d">Drop a model file here, or click to choose<input id="i" type="file" hidden></label>
<form id="p"><input type="text" id="t" aria-label="Path" placeholder="Or paste a file or folder path (best for very large models)"><button>Scan</button></form>
<details><summary>Test a running model</summary><form id="l"><p class="m">Start the model in a server on this computer, such as llama-server, then enter its address.</p>
<input type="text" id="e" aria-label="Server address" placeholder="http://127.0.0.1:8080"><input type="text" id="o" aria-label="Trusted copy address" placeholder="Trusted copy, if you have one running">
<fieldset><legend>Engines</legend>%s</fieldset><label>Words to try from its vocabulary (uses the path above) <input type="number" id="n" min="0" max="200000" value="0"></label><button>Run live tests</button></form></details>
<p id="s" role="status"></p><div id="r"></div></main><script>
const T="%s",$=i=>document.getElementById(i),go=async(u,b)=>{$('s').textContent='Scanning…';$('r').innerHTML='';try{const x=await fetch(u,{method:'POST',body:b,headers:{'X-Token':T}});const h=await x.text();if(!x.ok)throw Error(h);$('r').innerHTML=h;$('s').textContent='Done'}catch(e){$('s').textContent='Failed: '+e.message}};
const file=f=>f&&go('/file?'+encodeURIComponent(f.name),f);$('i').onchange=e=>file(e.target.files[0]);$('p').onsubmit=e=>{e.preventDefault();go('/path',$('t').value)};
$('l').onsubmit=e=>{e.preventDefault();go('/live',JSON.stringify({endpoint:$('e').value,original:$('o').value,path:$('t').value,search:+$('n').value,engines:[...document.querySelectorAll('fieldset input:checked')].map(x=>x.value)}))};
const d=$('d');d.ondragover=e=>{e.preventDefault();d.className='o'};d.ondragleave=()=>d.className='';d.ondrop=e=>{e.preventDefault();d.className='';file(e.dataTransfer.files[0])};</script></html>"""


def serve(run, live, port=8777):
    token = secrets.token_urlsafe(24)

    class H(BaseHTTPRequestHandler):
        def send(self, code, text):
            b = text.encode()
            self.send_response(code)
            for k, v in (("Content-Type", "text/html; charset=utf-8"), ("Content-Length", str(len(b))), ("X-Frame-Options", "DENY"), ("Referrer-Policy", "no-referrer")):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(b)

        def local(self):
            return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

        def do_GET(self):
            if not self.local() or not hmac.compare_digest(self.path.encode(), f"/?{token}".encode()):
                return self.send(403, "Open the full link that the scanner printed.")
            self.send(200, PAGE % (report.CSS, "".join(f'<label><input type="checkbox" value="{e}" checked> {e}</label>' for e in behave.ENGINES), token))

        def do_POST(self):
            self.close_connection = True
            if not self.local() or not hmac.compare_digest(self.headers.get("X-Token", "").encode(), token.encode()):
                return self.send(403, "Forbidden")
            left = int(self.headers.get("Content-Length") or 0)
            try:
                if self.path == "/path":
                    p = Path(self.rfile.read(min(left, 4096)).decode().strip()).expanduser()
                    return self.send(200, report.body(run(p))) if p.exists() else self.send(404, "No such file")
                if self.path == "/live":
                    q = json.loads(self.rfile.read(min(left, 65536)))
                    urls = [u for u in (q.get("endpoint"), q.get("original")) if u]
                    names = [e for e in q.get("engines", []) if e in behave.ENGINES]
                    if not q.get("endpoint") or not names or not all(u.startswith(("http://", "https://")) and client.local(u) for u in urls):
                        return self.send(400, "Give a server on this computer and at least one engine. For other machines use the command line")
                    return self.send(200, report.body([live(q["endpoint"], q.get("original") or None, q.get("path") or None, engines=names, search=min(int(q.get("search") or 0), 200000))]))
                name = Path(unquote(self.path.partition("?")[2]).replace("\\", "/")).name.replace("\0", "")[:150] or "model"
                with tempfile.TemporaryDirectory() as d:
                    p = Path(d, name if name not in (".", "..") else "model")
                    with open(p, "wb") as f:
                        while left > 0 and (b := self.rfile.read(min(left, 8 << 20))):
                            f.write(b)
                            left -= len(b)
                    self.send(200, report.body(run(p)))
            except Exception as e:
                self.send(500, f"{type(e).__name__}")

        def log_message(self, *a):
            pass

    print(f"Open http://127.0.0.1:{port}/?{token}\nPress Ctrl+C to stop.", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
