"""Server internals, no GPU: the real server code runs in this process against a temp outputs/uploads folder and a FAKE mflux (a shell
script that records its launch, sleeps and writes a tiny PNG). It guards the bugs found by the debug-mantra pass of 2026-11-03:
  H1  temp files left in uploads/ after jobs and cut-outs          H2  finished jobs keep their images in memory
  H3  cancelling during mask preparation did not stop the job       H4  dict iteration racing with the worker thread
  H9  malformed bodies dropped the connection
  H11 no coupling to other programs
Run: .venv/bin/python tests/test_server_internals.py"""
import base64, io, json, os, shutil, stat, sys, tempfile, threading, time, urllib.error, urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
import server

TMP = Path(tempfile.mkdtemp(prefix="imagestudio-test-"))
OUT, UP, BIN = TMP / "outputs", TMP / "uploads", TMP / "bin"
for d in (OUT, UP, BIN):
    d.mkdir()
FAKE = BIN / "mflux-generate-qwen-2.1-edit"
FAKE.write_text("""#!/bin/sh
echo "$$ launched" >> "$FAKE_LOG"
out=""
while [ $# -gt 0 ]; do if [ "$1" = "--output" ]; then out="$2"; fi; shift; done
sleep "${FAKE_SLEEP:-0.3}"
echo iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg== | base64 -d > "$out"
""")
FAKE.chmod(FAKE.stat().st_mode | stat.S_IEXEC)
(BIN / "mflux-generate-qwen-2.1").write_bytes(FAKE.read_bytes()); (BIN / "mflux-generate-qwen-2.1").chmod(0o755)
LOG = TMP / "launches.log"
os.environ["FAKE_LOG"] = str(LOG)

server.OUT, server.UPLOADS, server.BIN = OUT, UP, BIN
_real_runner = server.runner_command   # kept for the command-shape checks (M1); jobs run the fake mflux below
server.runner_command = lambda edit: [str(BIN / ("mflux-generate-qwen-2.1-edit" if edit else "mflux-generate-qwen-2.1"))]
server.model_ready = lambda edit=False: True
threading.Thread(target=server.worker, daemon=True).start()
httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
threading.Thread(target=httpd.serve_forever, daemon=True).start()
BASE = f"http://127.0.0.1:{httpd.server_address[1]}"


def call(path, body=None, raw=None):
    data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
    req = urllib.request.Request(BASE + path, data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")
    except Exception as e:   # connection dropped without an answer
        return None, {"transport_error": type(e).__name__}


def data_url(w=64, h=48, noise=False):
    arr = (np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype="uint8") if noise else np.full((h, w, 3), 120, "uint8"))
    buf = io.BytesIO(); Image.fromarray(arr).save(buf, "PNG"); return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def mask_url(w=64, h=48):
    m = np.zeros((h, w), "uint8"); m[10:30, 10:40] = 255
    buf = io.BytesIO(); Image.fromarray(m).save(buf, "PNG"); return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def wait_job(job_id, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        _, j = call(f"/api/job/{job_id}")
        if j.get("status") in ("done", "error", "cancelled"):
            return j
        time.sleep(0.1)
    return {"status": "timeout"}


def uploads():
    return sorted(p.name for p in UP.iterdir())


bad = []
def check(cond, message):
    if not cond:
        bad.append(message)

# ---------------- H9: malformed requests must get a JSON 4xx, never a dropped connection ----------------
cases = [("/api/generate", b"[]"), ("/api/generate", b'"text"'), ("/api/generate", json.dumps({"prompt": "x", "steps": "abc"}).encode()),
         ("/api/generate", json.dumps({"prompt": "x", "width": "w"}).encode()), ("/api/segment", b"[]"), 
         ("/api/cutout", b"[]"), ("/api/delete", b"[]"), ("/api/mask/preview", b"[]")]
for path, raw in cases:
    status, body = call(path, raw=raw)
    check(status is not None and 400 <= status < 500 and "error" in body, f"H9 {path} {raw[:30]!r}: got status={status} body={body}")

# ---------------- H1 / H2: a finished job leaves nothing in uploads/ and does not keep its images ----------------
os.environ["FAKE_SLEEP"] = "0.2"
big = data_url(900, 900, noise=True)
_, r = call("/api/generate", {"mode": "edit", "prompt": "x", "refs": [big], "mask": mask_url(900, 900), "mask_grow": 7, "seed": 1})
j = wait_job(r["id"]); check(j.get("status") == "done", f"H1 setup: job ended {j.get('status')} {j.get('error')}")
check(uploads() == [], f"H1 job left files in uploads/: {uploads()}")
kept = sum(len(x) for x in server.jobs[r["id"]].get("refs") or []) + len(server.jobs[r["id"]].get("mask") or "")
check(not kept, f"H2 the finished job still holds {kept} characters of image data in memory")
_, r = call("/api/generate", {"mode": "edit", "prompt": "x", "refs": [big], "seed": 1}); call(f"/api/cancel/{r['id']}", {})   # queued/cancelled path
wait_job(r["id"]); time.sleep(0.5)
kept2 = sum(len(x) for x in server.jobs[r["id"]].get("refs") or [])
check(not kept2, f"H2 a cancelled job still holds {kept2} characters of image data")
status, body = call("/api/cutout", {"ref": data_url(), "mask": mask_url(), "background": "white"})
check(status == 200, f"H1 cutout setup failed: {status} {body}")
check(uploads() == [], f"H1 cutout left files in uploads/: {uploads()}")

# ---------------- H3: cancel while the mask is still being prepared ----------------
real_grow = server.grow_mask
server.grow_mask = lambda *a, **k: (time.sleep(1.0), real_grow(*a, **k))[1]      # a slow preparation (real 400 px dilation takes 2.2 s)
LOG.write_text(""); os.environ["FAKE_SLEEP"] = "1.5"
_, r = call("/api/generate", {"mode": "edit", "prompt": "x", "refs": [data_url()], "mask": mask_url(), "mask_grow": 5, "seed": 2})
for _ in range(50):
    if server.jobs[r["id"]]["status"] == "running": break
    time.sleep(0.02)
time.sleep(0.3); call(f"/api/cancel/{r['id']}", {})
time.sleep(4.0)
server.grow_mask = real_grow
launches = len(LOG.read_text().splitlines()) if LOG.exists() else 0
check(launches == 0, f"H3 a job cancelled during preparation still launched mflux ({launches} launch)")
check(server.jobs[r["id"]]["status"] == "cancelled", f"H3 status after cancel: {server.jobs[r['id']]['status']}")
orphans = [p.name for p in OUT.glob("*.png") if not p.with_suffix(".json").exists()]
check(not orphans, f"H3 orphan outputs without a sidecar: {orphans}")
# positive control: an un-cancelled job does launch the fake mflux
LOG.write_text(""); os.environ["FAKE_SLEEP"] = "0.2"
_, r = call("/api/generate", {"mode": "edit", "prompt": "x", "refs": [data_url()], "seed": 3}); wait_job(r["id"])
check(len(LOG.read_text().splitlines()) == 1, "H3 control: the fake mflux was not launched for a normal job (harness broken)")

# ---------------- H4: the handlers' reads must survive a writer changing the dicts ----------------
# The real server code is called: public_job(job) / is_busy() when the server has them, otherwise the original inline expressions.
view = getattr(server, "public_job", lambda j: {k: v for k, v in j.items() if k not in ("refs", "mask")})
busy = getattr(server, "is_busy", lambda: any(j["status"] in ("queued", "running") for j in server.jobs.values()))
base = {"id": "x", "status": "running", "progress": 0.0, "log": [], "params": {"prompt": "p"}, "refs": ["r"], "mask": "m", "created": 1.0}
server.jobs["demo"] = dict(base)
for i in range(300):
    server.jobs[f"old{i}"] = dict(base, id=f"old{i}", status="done")
stop = threading.Event()
def writer():
    n = 0
    while not stop.is_set():
        n += 1
        server.jobs["demo"][f"k{n % 50}"] = n
        if n % 3 == 0: server.jobs["demo"].pop(f"k{(n + 7) % 50}", None)
        server.jobs[f"n{n % 40}"] = dict(base, id=f"n{n}"); server.jobs.pop(f"n{(n + 5) % 40}", None)
threading.Thread(target=writer, daemon=True).start()
failures = {"public_job": 0, "is_busy": 0}
for _ in range(20000):
    try: view(server.jobs["demo"])
    except RuntimeError: failures["public_job"] += 1
    try: busy()
    except RuntimeError: failures["is_busy"] += 1
stop.set(); time.sleep(0.1)
for key in [k for k in server.jobs if k.startswith(("old", "n", "demo"))]: server.jobs.pop(key, None)
check(failures["public_job"] == 0, f"H4 reading one job while the worker updates it raised RuntimeError {failures['public_job']}/20000 times (helper present: {hasattr(server, 'public_job')})")
check(failures["is_busy"] == 0, f"H4 'is anything running' while jobs are added raised RuntimeError {failures['is_busy']}/20000 times (helper present: {hasattr(server, 'is_busy')})")

# ---------------- H12: a gallery file that disappears between listing and stat (the delete button vs the state polling) ----------------
(OUT / "ghost.png").symlink_to(OUT / "does-not-exist.png")                       # listed by glob(), stat() raises FileNotFoundError
status, body = call("/api/state")
check(status == 200, f"H12 /api/state failed while one gallery entry vanished: status={status} {str(body)[:120]}")
status, _ = call("/api/state"); (OUT / "ghost.png").unlink()
# control: with the ghost gone the state answers again (the harness is not what fails)
status2, _ = call("/api/state"); check(status2 == 200, "H12 control: /api/state fails even without the ghost entry (harness broken)")

# ---------------- no coupling to other programs: no GPU/LLM control, no vlm state ----------------
check(not any(hasattr(server, n) for n in ("CONTROL", "CONTROL_PY", "VLM_PORT", "control", "vlm_action", "port_open")), "X1 a leftover big-LLM/server-monitor helper is still in server.py")
status, body = call("/api/vlm", raw=b'{"action": "stop"}'); check(status == 404, f"X2 /api/vlm must not exist any more (got {status})")
status, state = call("/api/state"); check(status == 200 and "vlm_up" not in state and "control" not in state, f"X3 /api/state still reports other programs: {state}")

# ---------------- closing the program: refused while work is queued or running, otherwise the process is told to exit ----------------
quits = []
server.quit_now = lambda: quits.append(1)
os.environ["FAKE_SLEEP"] = "1.5"
_, r = call("/api/generate", {"mode": "edit", "prompt": "x", "refs": [data_url()], "seed": 4}); time.sleep(0.4)
status, body = call("/api/quit", {})
check(status == 409 and body.get("ok") is False and not quits, f"quit while a job runs got {status} {body} quits={len(quits)}")
wait_job(r["id"]); os.environ["FAKE_SLEEP"] = "0.2"
status, body = call("/api/quit", {}); time.sleep(0.3)
check(status == 200 and body.get("ok") is True and len(quits) == 1, f"quit when idle got {status} {body} quits={len(quits)}")

# L1 a LoRA starts at its recommended weight; an explicit weight wins, and 0 is a weight (it used to turn into 1.0 through `or 1.0`)
def lora_arg(params):
    job = {"params": {"prompt": "x", "mode": "generate", "width": 512, "height": 512, "steps": 4, "guidance": 3, "negative": " ", **params}, "refs": []}
    cmd = server.build_command(job, [], OUT / "o.png")
    return cmd[cmd.index("--lora") + 2] if "--lora" in cmd else None
check(server.effective_lora_scale({"lora_scale": None}, None) is None, "L1 no LoRA must give no weight")
check(server.effective_lora_scale({"lora_scale": None}, {"file": "x"}) == 1.0, "L1 a LoRA without a recommendation starts at 1.0")

# M1 every job goes through lowram.py (same pictures, a fraction of the memory: docs/NOTES.md section 18)
server.runner_command = _real_runner
gen_cmd = server.build_command({"params": {"prompt": "x", "mode": "generate", "width": 512, "height": 512, "steps": 4, "guidance": 3, "negative": " "}, "refs": []}, [], OUT / "o.png")
edit_cmd = server.build_command({"params": {"prompt": "x", "mode": "edit", "steps": 4, "guidance": 3, "negative": " "}, "refs": ["r"]}, [Path("/tmp/a.png")], OUT / "o.png")
check(gen_cmd[1].endswith("lowram.py") and gen_cmd[2] == "generate", f"M1 generate does not go through lowram.py: {gen_cmd[:3]}")
check(edit_cmd[1].endswith("lowram.py") and edit_cmd[2] == "edit", f"M1 edit does not go through lowram.py: {edit_cmd[:3]}")
check(Path(gen_cmd[1]).is_file(), "M1 the launcher file is missing")

# M2 the server never refuses a job on memory grounds; the only limit is the product rule of at most MAX_REFERENCES (4) pictures per job
server.runner_command = lambda edit: [str(BIN / ("mflux-generate-qwen-2.1-edit" if edit else "mflux-generate-qwen-2.1"))]
check(not any(hasattr(server, n) for n in ("ram_gate", "vlm_gate", "VLM_UP_MSG", "MAX_REFS_UNDER_10GIB")), "M2 a memory gate is back in the server")
LOG.write_text(""); os.environ["FAKE_SLEEP"] = "0.2"
check(server.MAX_REFERENCES == 4 and server.REFERENCE_PX["standard"] == 512, "M2 the reference policy is 4 pictures read at 512 px")
for n_refs in (0, 1, 2, 4):
    body = {"mode": "reference" if n_refs else "generate", "prompt": "x", "seed": 3}
    if n_refs: body["refs"] = [data_url() for _ in range(n_refs)]
    _, r = call("/api/generate", body); wait_job(r["id"])
    check(server.jobs[r["id"]]["status"] == "done", f"M2 {n_refs} reference picture(s): {server.jobs[r['id']]['status']} {server.jobs[r['id']].get('error')}")
for n_refs in (5, 8):
    status, r = call("/api/generate", {"mode": "reference", "prompt": "x", "refs": [data_url() for _ in range(n_refs)]})
    check(status == 400 and "สูงสุด 4" in r.get("error", ""), f"M2 {n_refs} pictures must be refused with the limit in the message: {status} {r}")

# M3 lowram.py adds the memory flags the caller did not pass, and only those
sys.path.insert(0, str(server.ROOT))
import lowram
flags = lowram._with_flags("generate", ["--prompt", "x"])
check("--low-ram" in flags and "--vae-tile-size" in flags and "--no-use-kv-cache" not in flags, f"M3 generate flags: {flags}")
flags = lowram._with_flags("edit", ["--prompt", "x", "--image-paths", "a.png", "--seed", "1"])
check({"--low-ram", "--vae-tile-size"} <= set(flags) and "--no-use-kv-cache" not in flags, f"M3 one reference keeps the K/V cache (off costs +82 % time): {flags}")
for n in (2, 4):   # the K/V cache stays on for every number of pictures: server.py makes it cheap by reading references at 512 px
    flags = lowram._with_flags("edit", ["--prompt", "x", "--image-paths", *[f"{i}.png" for i in range(n)], "--seed", "1"])
    check("--no-use-kv-cache" not in flags, f"M3 {n} references must keep the K/V cache: {flags}")
check(not hasattr(lowram, "_reference_count"), "M3 the automatic cache-off rule is gone")
flags = lowram._with_flags("edit", ["--image-paths", "a.png", "b.png", "--use-kv-cache"])
check("--no-use-kv-cache" not in flags and flags.count("--use-kv-cache") == 1, f"M3 an explicit K/V cache choice must win: {flags}")
flags = lowram._with_flags("edit", ["--prompt", "x", "--low-ram", "--vae-tile-size", "256", "--no-use-kv-cache"])
check(flags.count("--low-ram") == 1 and flags.count("--vae-tile-size") == 1 and flags.count("--no-use-kv-cache") == 1, f"M3 explicit flags must win: {flags}")
check(lowram._with_flags("generate", ["--prompt", "x"]).count("--no-use-kv-cache") == 0, "M3 generate has no K/V cache")
check(lowram.ENCODE_TILE_PX == 0, "M3 the reference encode must stay a single pass (tiling it changed edits by 3.9/255)")

# M4 the K/V cache is a user setting in defaults.json: true / false force it, "auto" (or missing) leaves it to lowram.py
_real_defaults = server.defaults
edit_job = {"params": {"prompt": "x", "mode": "edit", "steps": 4, "guidance": 3, "negative": " "}, "refs": ["r"]}
def kv_flags(setting):
    server.defaults = (lambda: {**_real_defaults(), "edit_kv_cache": setting}) if setting != "missing" else (lambda: {k: v for k, v in _real_defaults().items() if k != "edit_kv_cache"})
    cmd = server.build_command(edit_job, [Path("/tmp/a.png")], OUT / "o.png")
    return ("--use-kv-cache" in cmd, "--no-use-kv-cache" in cmd)
check(kv_flags(True) == (True, False), "M4 edit_kv_cache true must force the cache on")
check(kv_flags(False) == (False, True), "M4 edit_kv_cache false must force the cache off")
check(kv_flags("auto") == (False, False) and kv_flags("missing") == (False, False), "M4 auto / missing must leave the choice to lowram.py")
server.defaults = _real_defaults
check("--no-use-kv-cache" not in server.build_command({"params": {"prompt": "x", "mode": "generate", "width": 512, "height": 512, "steps": 4, "guidance": 3, "negative": " "}, "refs": []}, [], OUT / "o.png"), "M4 generate has no K/V cache")

# M2b one order can ask for up to 8 pictures (one random seed each); more is clamped to 8
os.environ["FAKE_SLEEP"] = "0.05"
status, r = call("/api/generate", {"mode": "generate", "prompt": "x", "count": 8, "width": 512, "height": 512})
check(status == 200 and len(r["ids"]) == 8 and r["ids"][0] == r["id"], f"M2b count 8 must queue 8 jobs: {status} {r}")
seeds = {server.jobs[i]["params"]["seed"] for i in r["ids"]}
check(len(seeds) == 8, f"M2b the 8 pictures need 8 different seeds: {seeds}")
done = [wait_job(i)["status"] for i in r["ids"]]
check(done == ["done"] * 8, f"M2b the 8 jobs must all finish: {done}")
status, r = call("/api/generate", {"mode": "generate", "prompt": "x", "count": 9, "width": 512, "height": 512})
check(status == 200 and len(r["ids"]) == 8, f"M2b count 9 is clamped to 8: {r}")
for i in r["ids"]: wait_job(i)

# M2c the smallest size (tier 256) keeps every ratio's shape: a side below 256 is allowed down to 128
for ratio, (rw, rh) in {"1:1": (1, 1), "4:3": (4, 3), "16:9": (16, 9), "9:16": (9, 16), "21:9": (21, 9)}.items():
    w, h = server.dims_for(ratio, 256)
    check(w % 32 == 0 and h % 32 == 0 and abs((w / h) / (rw / rh) - 1) < 0.2 and w * h <= 1.3 * 256 * 256, f"M2c tier 256 {ratio} -> {w}x{h}")
check(server.dims_for("16:9", 256) == (352, 192) and server.dims_for("1:1", 256) == (256, 256), f"M2c tier 256 sizes: {server.dims_for('16:9', 256)}")
status, r = call("/api/generate", {"mode": "generate", "prompt": "x", "ratio": "16:9", "tier": 256})
check(status == 200 and (server.jobs[r["id"]]["params"]["width"], server.jobs[r["id"]]["params"]["height"]) == (352, 192), f"M2c the API accepts tier 256: {status} {r}")
wait_job(r["id"])

# M2d the tone cards' sample pictures are served, and nothing else can be fetched through that route
ids = [t["id"] for t in server.templates()]
have = [i for i in ids if (server.ROOT / "template_previews" / f"{i}.jpg").is_file()]   # not in git: absent after a fresh clone, the cards then show colours
if have:
    req = urllib.request.urlopen(BASE + f"/template_previews/{have[0]}.jpg", timeout=10)
    check(req.status == 200 and req.headers["Content-Type"] == "image/jpeg" and req.read()[:3] == b"\xff\xd8\xff", "M2d the sample picture is not served as a JPEG")
for bad_path in ("/template_previews/../server.py", "/template_previews/..%2Fserver.py", "/template_previews/server.py", "/template_previews/nope.jpg"):
    try:
        urllib.request.urlopen(BASE + bad_path, timeout=10); check(False, f"M2d {bad_path} must not be served")
    except urllib.error.HTTPError as exc:
        check(exc.code == 404, f"M2d {bad_path}: {exc.code}")

# M5 references are read at 512 px, in mode "reference" only (an edit's size comes from --output-resolution when no size is given)
def cmd_for(params, refs):
    return server.build_command({"params": {"prompt": "x", "steps": 4, "guidance": 3, "negative": " ", **params}, "refs": ["r"]}, refs, OUT / "o.png")
pic = TMP / "orig.png"; Image.fromarray(np.full((120, 200, 3), 90, "uint8")).save(pic)
c = cmd_for({"mode": "reference", "width": 1024, "height": 1024}, [pic, pic])
check(c[c.index("--output-resolution") + 1] == "512", f"M5 reference mode must pass --output-resolution 512: {c}")
check("--output-resolution" not in cmd_for({"mode": "edit"}, [pic]), "M5 a single-picture edit must not shrink its picture or its result")
check("--output-resolution" not in cmd_for({"mode": "reference"}, [pic]), "M5 reference without a result size must not get --output-resolution (it would shrink the result)")
check("--no-use-kv-cache" not in c and "--use-kv-cache" not in c, "M5 the K/V cache is left on by default")

# M6 an edit without a size comes out at the original's pixel size: worked on at the picture's size (capped near 1024 x 1024), restored after
check(server.work_dims((1024, 1024)) == (1024, 1024) and server.work_dims((4032, 3024)) == (1184, 896) and server.work_dims((3000, 2000)) == (1248, 832)
      and server.work_dims((10, 10)) == (32, 32) and server.work_dims((333, 500)) == (320, 512), "M6 working sizes")
check(all(w % 32 == 0 and h % 32 == 0 for w, h in (server.work_dims((a, b)) for a, b in ((401, 299), (1999, 1333), (5000, 700), (700, 5000)))), "M6 working sizes are multiples of 32")
c = cmd_for({"mode": "edit"}, [pic])
check(c[c.index("--width") + 1:c.index("--width") + 4:2] == ["192", "128"] and c[c.index("--height") + 1] == "128", f"M6 an edit is worked on at its own size (200x120 -> 192x128): {c}")
check("--width" not in cmd_for({"mode": "edit", "width": 1184, "height": 672}, [pic]) or cmd_for({"mode": "edit", "width": 1184, "height": 672}, [pic]).count("--width") == 1, "M6 a chosen size is passed once")
check(server.keeps_original_size({"mode": "edit"}, ["r"]) and not server.keeps_original_size({"mode": "edit", "width": 512, "height": 512}, ["r"])
      and not server.keeps_original_size({"mode": "reference"}, ["r"]) and not server.keeps_original_size({"mode": "generate"}, []), "M6 which jobs keep the original size")

# M7 restore_original_size: exact size; outside a mask the original's own pixels
orig = np.zeros((200, 300, 3), "uint8"); orig[:, :, 0] = np.linspace(0, 255, 300, dtype="uint8")[None, :]
Image.fromarray(orig).save(TMP / "o_orig.png")
Image.fromarray(np.full((192, 288, 3), 200, "uint8")).save(TMP / "o_res.png")
server.restore_original_size(TMP / "o_res.png", TMP / "o_orig.png", None)
check(Image.open(TMP / "o_res.png").size == (300, 200), "M7 the result must have the original size")
Image.fromarray(np.full((192, 288, 3), 200, "uint8")).save(TMP / "o_res2.png")
m = np.zeros((192, 288), "uint8"); m[:, 144:] = 255; Image.fromarray(m).save(TMP / "o_mask.png")
server.restore_original_size(TMP / "o_res2.png", TMP / "o_orig.png", TMP / "o_mask.png")
res2 = np.asarray(Image.open(TMP / "o_res2.png"))
check(res2.shape[:2] == (200, 300) and (res2[:, :140] == orig[:, :140]).all() and abs(int(res2[100, 290, 1]) - 200) <= 2, "M7 outside the mask the original's pixels, inside the edit")
before = (TMP / "o_res2.png").read_bytes(); server.restore_original_size(TMP / "o_res2.png", TMP / "o_orig.png", None)
check((TMP / "o_res2.png").read_bytes() == before, "M7 a result that already has the size is left alone")

# M8 through the API: the finished file of an edit has the original size; a chosen size and reference mode are left as they are
def finished(body):
    _, r = call("/api/generate", body); j = wait_job(r["id"])
    return j, (Image.open(OUT / j["result"]).size if j.get("result") else None)
os.environ["FAKE_SLEEP"] = "0.1"
j, size = finished({"mode": "edit", "prompt": "x", "refs": [data_url(200, 120)]})
check(j["status"] == "done" and size == (200, 120), f"M8 an edit of a 200x120 picture came out {size}: {j.get('error')}")
j, size = finished({"mode": "edit", "prompt": "x", "refs": [data_url(200, 120)], "mask": mask_url(200, 120), "mask_grow": 4})
check(j["status"] == "done" and size == (200, 120), f"M8 a masked edit came out {size}: {j.get('error')}")
j, size = finished({"mode": "edit", "prompt": "x", "refs": [data_url(200, 120)], "width": 256, "height": 256})
check(j["status"] == "done" and size == (1, 1), f"M8 an edit with its own size (e.g. widening) must not be resized to the original: {size}")
j, size = finished({"mode": "reference", "prompt": "x", "refs": [data_url(200, 120)], "width": 256, "height": 256})
check(j["status"] == "done" and size == (1, 1), f"M8 reference mode must not be resized to a reference: {size}")

# M9 the model never gets a picture bigger than the largest size (1024 x 1024; references 512 x 512); the originals are kept for the exact result size
_real_build = server.build_command
seen = []
def spy(job, refs, output, mask=None):
    cmd = _real_build(job, refs, output, mask)
    seen.append({"refs": [server.original_dims(p) for p in refs], "mask": Image.open(mask).size if mask else None,
                 "size": (int(cmd[cmd.index("--width") + 1]), int(cmd[cmd.index("--height") + 1])) if "--width" in cmd else None})
    return cmd
server.build_command = spy
def jpeg_url(w, h):
    buf = io.BytesIO(); Image.fromarray(np.full((h, w, 3), 120, "uint8")).save(buf, "JPEG"); return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
area = lambda s: s[0] * s[1]
seen.clear(); j, size = finished({"mode": "edit", "prompt": "x", "refs": [data_url(3000, 2000)], "mask": mask_url(3000, 2000), "mask_grow": 4})
r0 = seen[0]["refs"][0]
check(j["status"] == "done" and area(r0) <= 1.02 * 1024 ** 2 and abs(r0[0] / r0[1] - 1.5) < 0.04, f"M9 a 3000x2000 picture must reach the model at about 1024^2: {seen[0]} {j.get('error')}")
check(seen[0]["mask"] == r0 and seen[0]["size"] == (1248, 832) and size == (1, 1), f"M9 the mask follows the picture; a big original is edited at the shrunk size and NOT enlarged back (the fake writes 1x1): {seen[0]} result {size}")
seen.clear(); j, size = finished({"mode": "edit", "prompt": "x", "refs": [data_url(700, 500)]})
check(seen[0]["refs"][0] == (700, 500) and size == (700, 500), f"M9 a picture within the limit is passed on untouched: {seen[0]} {size}")
seen.clear(); j, size = finished({"mode": "edit", "prompt": "x", "refs": [jpeg_url(3000, 2000)]})
check(j["status"] == "done" and area(seen[0]["refs"][0]) <= 1.02 * 1024 ** 2 and seen[0]["size"] == (1248, 832) and size == (1, 1), f"M9 a big JPEG is shrunk, not refused: {seen[0]} {size} {j.get('error')}")
seen.clear(); j, size = finished({"mode": "edit", "prompt": "x", "refs": [data_url(1024, 1024)]})
check(seen[0]["refs"][0] == (1024, 1024) and size == (1024, 1024), f"M9 a picture of exactly the largest size is not shrunk and keeps its size: {seen[0]} {size}")
big = data_url(9000, 6000)   # 54 MP: no refusal for its size, no Pillow bomb error
seen.clear(); j, size = finished({"mode": "edit", "prompt": "x", "refs": [big]})
check(j["status"] == "done" and area(seen[0]["refs"][0]) <= 1.02 * 1024 ** 2, f"M9 a 54 MP picture must be accepted and shrunk: {j['status']} {j.get('error')} {seen[0]['refs'] if seen else None}")
check(server.MAX_BODY >= 512 * 1024 * 1024 and not hasattr(server, "MAX_REF_BYTES"), "M9 no small upload cap")
seen.clear(); j, size = finished({"mode": "edit", "prompt": "x", "refs": [data_url(3000, 2000)], "width": 1184, "height": 672})
check(area(seen[0]["refs"][0]) <= 1.02 * 1024 ** 2 and size == (1, 1), f"M9 an edit with its own size is shrunk too but not resized back: {seen[0]} {size}")
seen.clear(); j, size = finished({"mode": "reference", "prompt": "x", "quality": "standard", "width": 512, "height": 512, "refs": [data_url(2000, 1500), data_url(2000, 1500), data_url(300, 300), data_url(4000, 1000)]})
sizes = seen[0]["refs"]
check(j["status"] == "done" and all(area(s) <= 1.1 * 512 ** 2 for s in sizes[:2] + sizes[3:]) and sizes[2] == (300, 300), f"M9 reference pictures at most 512^2, small ones untouched: {sizes} {j.get('error')}")
check(len(list(UP.iterdir())) == 0, f"M9 the shrunk copies must be cleaned up: {[p.name for p in UP.iterdir()]}")
server.build_command = _real_build

# Q1 which quality an order gets: quick unless it needs the full model; what cannot go together is refused with the way out
QUICK = TMP / "quick.safetensors"
with QUICK.open("wb") as f: f.truncate(server.QUICK_LORA_BYTES)
server.QUICK_LORA = QUICK
def quality_of(**body):
    status, r = call("/api/generate", {"mode": "generate", "prompt": "x", "ratio": "1:1", **body})
    if status == 200: wait_job(r["id"])
    return r["quality"] if status == 200 else r["error"]
check(quality_of() == "quick", f"Q1 nothing asked: {quality_of()}")
for given in ({"lora": "f23gg"}, {"steps": 30}, {"guidance": 4}, {"negative": "fog"}, {"negative": " "}, {"step_cache": 0.25}):
    check(quality_of(**given) == "standard", f"Q1 {given} needs the full model: {quality_of(**given)}")
    check("standard" in quality_of(quality="quick", **given), f"Q1 quick with {given} must be refused: {quality_of(quality='quick', **given)}")
check(quality_of(steps=None, guidance=None, negative="", lora="", step_cache=0) == "quick", "Q1 empty fields (what the CLI sends) are not a wish")
check(quality_of(mode="edit", refs=[data_url()], mask=mask_url()) == "standard" and quality_of(mode="edit", refs=[data_url()], mask=mask_url(), quality="quick") == "quick", "Q1 a mask starts at standard, quick can be asked for")
check(quality_of(quality="high") == "high" and "quality" in quality_of(quality="best"), "Q1 high / unknown")
QUICK.unlink()
check(quality_of() == "standard", "Q1 without the add-on an order runs at standard")
check("67 MB" in quality_of(quality="quick"), f"Q1 quick without the add-on must say what to download: {quality_of(quality='quick')}")
_, state = call("/api/state"); check(state["quick_ready"] is False, "Q1 the page must know that the add-on is missing")
with QUICK.open("wb") as f: f.truncate(server.QUICK_LORA_BYTES)

# Q3 the add-on's recipe: strong enough for a new picture, weak enough that an edited picture stays in place (at 0.6 it slid 4 % to the left)
import lowram
for kind, scale in (("generate", "0.8"), ("edit", "0.4")):
    flags = lowram._use_quick_lora("x.safetensors", kind)
    check(flags[flags.index("--lora") + 1:][:2] == ["x.safetensors", scale] and flags[flags.index("--steps") + 1] == "6", f"Q3 {kind}: {flags}")
from mflux.models.qwen21.model.qwen21_scheduler import ViggleTurboScheduler
check(ViggleTurboScheduler.SIGMA_NODES == (1.0, 0.8333, 0.6667, 0.5, 0.3333, 0.1667), f"Q3 six even steps: {ViggleTurboScheduler.SIGMA_NODES}")

# Q2 the commands: quick brings no steps, CFG, negative or other LoRA; high is large and has no K/V cache
def value(cmd, flag): return cmd[cmd.index(flag) + 1] if flag in cmd else None
c = cmd_for({"mode": "generate", "quality": "quick", "steps": None, "guidance": None, "negative": "", "width": 512, "height": 512}, [])
check(value(c, "--quick-lora") == str(QUICK) and not {"--steps", "--guidance", "--negative-prompt", "--lora", "--step-cache-ratio"} & set(c), f"Q2 quick: {c}")
for q, px in (("quick", "768"), ("high", "1024")):
    c = cmd_for({"mode": "reference", "quality": q, "width": 1024, "height": 1024}, [pic, pic])
    check(value(c, "--output-resolution") == px and "--no-use-kv-cache" in c, f"Q2 {q} references: {c}")
large = TMP / "large.png"; Image.fromarray(np.full((2000, 3000, 3), 90, "uint8")).save(large)
c = cmd_for({"mode": "edit", "quality": "high"}, [large])
check(int(value(c, "--width")) * int(value(c, "--height")) > 1.6e6 and value(c, "--output-resolution") == str(server.HIGH_PX), f"Q2 a high edit works larger: {c}")
for q in ("quick", "standard"):   # 1184 x 896 is a little over 1024 x 1024: read at the high size it took 11 GiB instead of 9, with the K/V cache 18
    check("--output-resolution" not in cmd_for({"mode": "edit", "quality": q}, [large]), f"Q2 the {q} edit of a large picture must be read at mflux's own 1024")
check("--output-resolution" not in cmd_for({"mode": "edit", "quality": "high"}, [pic]), "Q2 a small picture stays at its size")
_, r = call("/api/generate", {"prompt": "x", "ratio": "16:9", "tier": 512, "quality": "high"}); p = server.jobs[r["id"]]["params"]; wait_job(r["id"])
check(p["width"] * p["height"] > 1.6e6 and p["width"] % 32 == 0, f"Q2 high has its own size: {p['width']}x{p['height']}")

# Q3 "continue in detail": prompt, seed and LoRA come from the picture; pictures without a description are refused before anything is queued
def gallery_picture(name, meta, size=(640, 360)):
    Image.fromarray(np.random.default_rng(len(name)).integers(0, 255, (size[1], size[0], 3), dtype="uint8")).save(OUT / name)
    if meta is not None: (OUT / name).with_suffix(".json").write_text(json.dumps(meta))
gallery_picture("a.png", {"prompt": "a red boat", "mode": "generate", "seed": 5, "quality": "quick", "negative": ""})
gallery_picture("bb.png", {"prompt": "make it blue", "mode": "edit", "seed": 5})
gallery_picture("ccc.png", {"prompt": "HELLO", "mode": "text", "text": {"template": "cover"}})
gallery_picture("dddd.png", None)
seen.clear(); server.build_command = lambda job, refs, output, mask=None: (seen.append((dict(job["params"]), [server.original_dims(x) for x in refs], _real_build(job, refs, output, mask))), seen[-1][2])[1]
status, r = call("/api/continue", {"refs": ["a.png"]}); j = wait_job(r.get("id", ""))
check(status == 200 and j["status"] == "done", f"Q3 continue: {status} {r} {j.get('error')}")
params, given, c = seen[0]
check((params["prompt"], params["seed"], params["quality"]) == ("a red boat", 5, "high") and given == [(params["width"], params["height"])] and abs(params["width"] / params["height"] - 16 / 9) < 0.03,
      f"Q3 what the picture brings, and its size: {params} {given}")
check(value(c, "--start-step") == "19" and "--continue-from" in c and "--image-paths" not in c and value(c, "--guidance") == "3.0", f"Q3 command: {c}")
meta = server.sidecar(j["result"]); check(meta["mode"] == "continue" and meta["quality"] == "high" and meta["edit_of"] == ["a.png"], f"Q3 sidecar: {meta}")
check(not list(UP.iterdir()), f"Q3 left files in uploads/: {[x.name for x in UP.iterdir()]}")
copy = "data:image/png;base64," + base64.b64encode((OUT / "a.png").read_bytes()).decode()
status, r = call("/api/continue", {"refs": [copy], "seed": 9}); wait_job(r.get("id", ""))
check(status == 200 and (seen[-1][0]["prompt"], seen[-1][0]["seed"]) == ("a red boat", 9), f"Q3 a copy of a gallery picture is recognised: {status} {r}")
before = len(server.jobs)
for refs, extra, word in ((["bb.png"], {}, "บรรยาย"), (["ccc.png"], {}, "ข้อความ"), (["dddd.png"], {}, "บรรยาย"), (["a.png", "bb.png"], {}, "บรรยาย"), (["a.png", "a.png"], {"prompt": "x"}, "ทีละภาพ"),
                          ([], {}, "1–8"), (["nope.png"], {}, "ไม่พบภาพ"), (["data:image/png;base64,AAAA"], {"prompt": "x"}, "อ่านภาพไม่ได้")):
    status, r = call("/api/continue", {"refs": refs, **extra})
    check(status == 400 and word in r.get("error", ""), f"Q3 {refs} {extra}: {status} {r}")
check(len(server.jobs) == before, "Q3 a refused order must queue nothing")
status, r = call("/api/continue", {"refs": ["bb.png"], "prompt": "a blue boat"}); wait_job(r.get("id", ""))
check(status == 200 and seen[-1][0]["prompt"] == "a blue boat", f"Q3 a changed picture with its own description: {status} {r}")
status, r = call("/api/continue", {"refs": ["a.png", "a.png"]}); [wait_job(i) for i in r.get("ids", [])]
check(status == 200 and len(r["ids"]) == 2 and server.jobs[r["ids"][0]]["group"], f"Q3 several pictures: {status} {r}")
_, state = call("/api/state"); marks = {g["name"]: g["continues"] for g in state["gallery"]}
check(marks["a.png"] and not marks["bb.png"] and not marks["ccc.png"] and not marks[j["result"]], f"Q3 which pictures the page offers to continue: {marks}")
server.build_command = _real_build

httpd.shutdown(); shutil.rmtree(TMP, ignore_errors=True)
print("FAIL" if bad else "OK")
for b in bad:
    print("  -", b)
sys.exit(1 if bad else 0)
