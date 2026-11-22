"""Shared helper for the browser tests: serve the real index.html with a test script appended, proxy /api and /outputs to the
running server (default http://127.0.0.1:8095), open it in headless Chrome and read back the JSON the script wrote.

The test script is JavaScript that runs inside the page, can call the page's own functions (st, go, PRESETS, mk, ...) and must
end by writing `res` into a <pre id="RESULT"> as RESULT_START{json}RESULT_END (see run_page_script).
"""
import http.server, json, os, re, subprocess, tempfile, threading, urllib.error, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKEND = os.environ.get("IMAGESTUDIO_URL", "http://127.0.0.1:8095")
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

PRELUDE = "const wait = ms => new Promise(r => setTimeout(r, ms));\n"
WRAP = """<script>(async () => {
  const res = {};
  try { await wait(1500);
%s
  } catch (err) { res.ERROR = String(err && err.stack || err); }
  const pre = document.createElement('pre'); pre.id = 'RESULT'; pre.textContent = 'RESULT_START' + JSON.stringify(res) + 'RESULT_END'; document.body.append(pre);
})();</script>"""


def run_page_script(body_js: str, budget_ms: int = 120000, port: int = 8199) -> dict:
    page = Path(os.environ.get("IMAGESTUDIO_HTML") or ROOT / "index.html").read_text(encoding="utf-8").replace("</body>", f"<script>{PRELUDE}</script>{WRAP % body_js}</body>", 1)

    class Handler(http.server.BaseHTTPRequestHandler):
        def _forward(self, method):
            n = int(self.headers.get("Content-Length") or 0)
            req = urllib.request.Request(BACKEND + self.path, self.rfile.read(n) if n else None, method=method,
                                         headers={"Content-Type": "application/json", "Origin": BACKEND})
            try:
                r = urllib.request.urlopen(req, timeout=300); body, code, ctype = r.read(), 200, r.headers.get("Content-Type", "application/json")
            except urllib.error.HTTPError as e:
                body, code, ctype = e.read(), e.code, "application/json"
            except Exception:
                body, code, ctype = b"", 404, "text/plain"
            self.send_response(code); self.send_header("Content-Type", ctype); self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                b = page.encode(); self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.end_headers(); self.wfile.write(b)
            else:
                self._forward("GET")

        def do_POST(self):
            self._forward("POST")

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory() as profile:
            dom = subprocess.run([CHROME, "--headless=new", "--disable-gpu", f"--virtual-time-budget={budget_ms}", f"--user-data-dir={profile}",
                                  "--dump-dom", f"http://127.0.0.1:{port}/"], capture_output=True, text=True, timeout=budget_ms // 1000 + 120).stdout
    finally:
        srv.shutdown()
    found = re.findall(r"RESULT_START(.*?)RESULT_END", dom, re.S)
    if not found:
        raise RuntimeError("the page script wrote no result: " + dom[-400:])
    return json.loads(found[-1].replace("&quot;", '"').replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">"))
