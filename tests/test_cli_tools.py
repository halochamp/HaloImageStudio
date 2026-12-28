"""The agent-facing CLI commands (grid, segment, remove, cutout, edit --mask, wait): argument parsing, the request bodies they build,
and a live run against the real SAM on a synthetic picture (no image generation: remove --dry-run, never the 4-minute job).
Run: .venv/bin/python tests/test_cli_tools.py   (the live part needs the server up and a big LLM server closed)"""
import argparse, base64, io, json, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image, ImageDraw
import imagestudio as cli

bad = []
def check(cond, message):
    if not cond: bad.append(message)

def expect_exit(fn, what):
    try:
        fn()
    except SystemExit:
        return None
    except Exception as exc:
        bad.append(f"{what}: raised {exc!r} instead of a clean failure")
        return None
    bad.append(f"{what}: did not fail")

def exit_json(fn):
    """The JSON fail() prints before exiting."""
    buf, real = io.StringIO(), sys.stdout
    sys.stdout = buf
    try:
        fn()
    except SystemExit:
        pass
    finally:
        sys.stdout = real
    try:
        return json.loads(buf.getvalue())
    except ValueError:
        return {}

tmp = Path(tempfile.mkdtemp())
cli.WORK = tmp / "work"                                   # artifacts of these tests stay out of the real work/ folder
def make_image(path, size=(400, 300)):
    img = Image.new("RGB", size, (200, 200, 200)); d = ImageDraw.Draw(img)
    d.ellipse([40, 60, 140, 160], fill=(220, 30, 30)); d.ellipse([260, 140, 360, 240], fill=(30, 30, 220))
    img.save(path); return str(path)
photo = make_image(tmp / "two.png")
def to_data(mask):
    buf = io.BytesIO(); Image.fromarray(mask.astype("uint8") * 255).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

# ---- point parsing
check(cli.parse_points("0.5,0.25", (400, 300)) == [[0.5, 0.25, 1]], "fraction point")
check(cli.parse_points("200,75;100,150", (400, 300)) == [[0.5, 0.25, 1], [0.25, 0.5, 1]], "pixel points joined by ;")
for text in ("abc", "0.5", "500,10", "0.5,-0.1", ""):   # "500,10": x beyond the 400 px width
    r = exit_json(lambda: cli.parse_points(text, (400, 300)))
    check(r.get("status") == "error" and "จุดต้องเป็น" in r.get("error", ""), f"bad point {text!r} gave {r!r}")
check(not cli.hint_for("จุดต้องเป็น x").startswith("วิธีใช้"), "no specific hint for a bad point")

# ---- png header size
check(cli.png_size(photo) == [400, 300], "png_size of a PNG")
jpg = tmp / "x.jpg"; Image.open(photo).save(jpg)
check(cli.png_size(jpg) is None and cli.png_size(tmp / "nope.png") is None, "png_size of a JPEG / missing file is None")

# ---- select_mask: union of objects, minus, level passed through (the server stubbed)
sent = []
masks = {(0.25, 0.5): np.zeros((300, 400), bool), (0.75, 0.5): np.zeros((300, 400), bool)}
masks[(0.25, 0.5)][60:160, 40:140] = True; masks[(0.75, 0.5)][140:240, 260:360] = True
def fake_call(path, body=None, timeout=60):
    sent.append((path, body))
    if path == "/api/segment/start": return {"token": "t", "width": 400, "height": 300}
    if path == "/api/segment":
        p = body["points"][0]; return {"mask": to_data(masks[(p[0], p[1])]), "score": 0.9}
    return {}
real_call = cli.call; cli.call = fake_call
m, info = cli.select_mask(photo, ["0.25,0.5", "0.75,0.5"], [], None)
check(m[100, 90] and m[190, 300] and not m[10, 10], "select_mask united both objects")
check(info["selected_pct"] == round(100 * float(m.mean()), 1) and len(info["regions"]) == 2, f"select_mask info {info!r}")
m2, _ = cli.select_mask(photo, ["0.25,0.5", "0.75,0.5"], ["0.75,0.5"], 1)
check(m2[100, 90] and not m2[190, 300], "--minus took the second object out again")
check(sent[-1][1].get("level") == 1, "--level reached the server")
check("level" not in sent[1][1], "no level key when --level is not given (the server picks the best)")
masks[(0.5, 0.5)] = np.zeros((300, 400), bool)
r = exit_json(lambda: cli.select_mask(photo, ["0.5,0.5"], [], None))
check(r.get("status") == "error" and "เลือกไม่ได้เลย" in r.get("error", ""), f"empty selection gave {r!r}")
check(not cli.hint_for("เลือกไม่ได้เลย (มาสก์ว่าง)").startswith("วิธีใช้"), "no specific hint for an empty selection")

# ---- remove: the request the validated recipe needs
calls = []
def remove_call(path, body=None, timeout=60):
    calls.append((path, body))
    if path == "/api/mask/preview": return {"mask": body["mask"]}
    if path == "/api/generate": return {"id": "j9"}
    return fake_call(path, body, timeout)
cli.call = remove_call; cli.ensure_server = lambda: None
cli.wait = lambda job_id, timeout, out: {"status": "done", "job": job_id, "path": "x.png"}
ns = lambda **kw: argparse.Namespace(**{**dict(image=photo, object=["0.25,0.5"], minus=None, level=None, mask=None, name="the red ball", shape="box", grow=8.0,
                                               dry_run=False, seed=7, count=1, out=None, no_wait=False, timeout=540, bg="transparent"), **kw})
r = cli.remove_command(ns())
gen = [b for p, b in calls if p == "/api/generate"]
check(len(gen) == 1, f"remove sent {len(gen)} generate calls")
g = gen[0]
check(g["mode"] == "edit" and g["mask_shape"] == "box" and g["mask_grow"] == round(0.08 * 400) and g["seed"] == 7, f"remove body {({k: v for k, v in g.items() if k not in ('refs', 'mask')})!r}")
check(g["prompt"].startswith("Remove the red ball completely.") and "Keep everything else identical." in g["prompt"], f"remove prompt {g['prompt']!r}")
check(r.get("status") == "done" and Path(r["selection_overlay"]).is_file() and Path(r["repaint_overlay"]).is_file() and Path(r["mask"]).is_file(), f"remove result {r!r}")
calls.clear(); r = cli.remove_command(ns(dry_run=True))
check(r.get("dry_run") and not [1 for p, _ in calls if p == "/api/generate"], f"--dry-run submitted a job: {r!r}")
check(Path(r["repaint_overlay"]).is_file(), "--dry-run produced the repaint overlay")
calls.clear(); r = cli.remove_command(ns(no_wait=True))
check(r.get("status") == "queued" and r.get("job") == "j9", f"--no-wait returned {r!r}")
r = exit_json(lambda: cli.remove_command(ns(object=None)))
check(r.get("status") == "error" and "ต้องระบุวัตถุ" in r.get("error", ""), f"remove without a target gave {r!r}")
file_mask = tmp / "m.png"; Image.fromarray(masks[(0.25, 0.5)].astype("uint8") * 255).save(file_mask)
calls.clear(); r = cli.remove_command(ns(object=None, mask=str(file_mask)))
check(not [1 for p, _ in calls if p.startswith("/api/segment")] and r.get("status") == "done", f"--mask must skip the segmentation: {r!r}")
# the CLI has no knowledge of other programs: no gpu command, no memory gate (RAM is the user's to manage)
cli.call = lambda path, body=None, timeout=60: {}
check(cli.check_server_ready() is None, "the CLI must not refuse a job on memory grounds")
check("gpu" not in cli.__doc__ and "/api/vlm" not in Path(cli.__file__).read_text(), "the CLI still carries a big LLM server gpu command")
# --name is required by the parser
parser_exit = []
sys.argv = ["imagestudio.py", "remove", "--image", photo, "--object", "0.5,0.5"]
buf = io.StringIO(); real_err = sys.stderr; sys.stderr = buf
try: cli.main()
except SystemExit as exc: parser_exit.append(exc.code)
finally: sys.stderr = real_err
check(parser_exit == [2] and "--name" in buf.getvalue(), f"remove without --name: exit {parser_exit}")

# ---- edit --mask: the percentage becomes pixels of the mask's own size; a non-PNG mask is refused
sent_body = {}
def edit_call(path, body=None, timeout=60):
    if path == "/api/generate": sent_body.update(body); return {"id": "j1"}
    return {}
cli.call = edit_call
eargs = argparse.Namespace(prompt="x", quality=None, template="", negative="", steps=None, guidance=None, seed=1, lora_scale=1.0, strength=None, tier=None, step_cache=None,
                           lora=None, ratio=None, image=[photo], mask=str(file_mask), mask_grow=3.0, mask_shape="box", no_wait=True, timeout=1, out=None, count=1)
r = cli.submit(eargs, "edit")
check(sent_body.get("mask_grow") == round(0.03 * 400) and sent_body.get("mask_shape") == "box" and sent_body["mask"].startswith("data:image/png"), f"edit --mask body {sent_body.keys()}")
eargs.mask = str(jpg); r = exit_json(lambda: cli.submit(eargs, "edit"))
check(r.get("status") == "error" and "PNG" in r.get("error", ""), f"edit with a JPEG mask gave {r!r}")
eargs.mask = None; sent_body.clear(); cli.submit(eargs, "edit")
check("mask" not in sent_body, "edit without --mask must not send a mask")

# ---- at most 4 pictures per job, said by the CLI before anything is uploaded
eargs.no_wait = True; eargs.count = 1; eargs.mask = None
sent_body.clear(); cli.call = lambda path, body=None, timeout=60: (sent_body.update(body) or {"id": "a"}) if path == "/api/generate" else {}
eargs.image = [photo] * 5; r = exit_json(lambda: cli.submit(eargs, "reference"))
check(r.get("status") == "error" and "สูงสุด 4" in r.get("error", "") and not sent_body, f"5 reference pictures must be refused before sending: {r!r}")
eargs.image = [photo] * 4; r = cli.submit(eargs, "reference")
check(r.get("status") == "queued" and len(sent_body.get("refs", [])) == 4, f"4 reference pictures go through: {r!r}")
eargs.image = [photo]

# ---- --count: one job per seed; the CLI must collect ALL of them (it used to wait for the first id only and leave the rest running unseen)
sent_body.clear(); eargs.count = 3; eargs.no_wait = True
cli.call = lambda path, body=None, timeout=60: (sent_body.update(body) or {"id": "a", "ids": ["a", "b", "c"]}) if path == "/api/generate" else {}
r = cli.submit(eargs, "edit")
check(sent_body.get("count") == 3, f"--count was not sent: {sent_body.get('count')!r}")
check(r == {"status": "queued", "job": "a", "jobs": ["a", "b", "c"]}, f"--no-wait with --count must list every job id: {r!r}")
eargs.count = 1; cli.call = lambda path, body=None, timeout=60: {"id": "a", "ids": ["a"]}
check(cli.submit(eargs, "edit") == {"status": "queued", "job": "a"}, "a single job keeps the plain queued shape (no `jobs` key)")
waited = []
def fake_wait(job_id, timeout, out):
    waited.append((job_id, out))
    return {"status": "error", "error": "boom", "job": job_id} if job_id == "b" else {"status": "done", "job": job_id, "path": f"/o/{job_id}.png"}
cli.wait = fake_wait
resp = {"id": "a", "ids": ["a", "b", "c"]}
r = cli.finish(resp, argparse.Namespace(no_wait=False, timeout=540, out=str(tmp / "pic.png")), {"note": "extra"})
check([w[0] for w in waited] == ["a", "b", "c"], f"finish must wait for every job, waited {waited}")
check([w[1] for w in waited] == [str(tmp / f"pic-{n}.png") for n in (1, 2, 3)], f"--out must be numbered per picture: {waited}")
check(r["status"] == "error" and r["error"] == "boom" and r["paths"] == ["/o/a.png", "/o/c.png"] and r["path"] == "/o/a.png" and r["jobs"] == ["a", "b", "c"]
      and len(r["results"]) == 3 and r["note"] == "extra", f"mixed outcome: {r!r}")
waited.clear(); r = cli.finish({"id": "a", "ids": ["a", "c"]}, argparse.Namespace(no_wait=False, timeout=540, out=None))
check(r["status"] == "done" and r["paths"] == ["/o/a.png", "/o/c.png"], f"all done: {r!r}")
waited.clear(); r = cli.finish({"id": "a"}, argparse.Namespace(no_wait=False, timeout=540, out="x.png"))
check(waited == [("a", "x.png")] and r == {"status": "done", "job": "a", "path": "/o/a.png"}, f"one job keeps the plain result and an unnumbered --out: {waited} {r!r}")
for cmd in ("gen", "edit", "ref"):   # the parser takes --count 1-8 on all three and refuses the rest
    sys.argv = ["imagestudio.py", cmd, "x", "--count", "9"] + (["--image", photo] if cmd != "gen" else [])
    buf = io.StringIO(); real_err = sys.stderr; sys.stderr = buf
    try: cli.main()
    except SystemExit as exc: check(exc.code == 2, f"{cmd} --count 9 exit {exc.code}")
    finally: sys.stderr = real_err

# ---- jobs / gallery: what the agent uses to find earlier work
cli.ensure_server = lambda: None
def lists_call(path, body=None, timeout=60):
    if path == "/api/jobs": return [{"id": "j1", "status": "done", "progress": 1.0, "prompt": "a cat", "mode": "generate", "result": "a.png", "seconds": 60, "group": None, "error": None},
                                    {"id": "j2", "status": "running", "progress": 0.456, "prompt": "b", "mode": "edit", "result": None, "seconds": None, "group": "g", "error": None}]
    if path == "/api/state": return {"gallery": [{"name": f"p{i}.png", "prompt": f"p{i}", "seed": i} for i in range(5)]}
    return {}
cli.call = lists_call
sys.argv = ["imagestudio.py", "jobs"]; r = exit_json(cli.main)
check([j["id"] for j in r] == ["j1", "j2"] and r[0]["path"].endswith("outputs/a.png") and "path" not in r[1] and r[1]["progress"] == 0.46, f"jobs listing: {r!r}")
sys.argv = ["imagestudio.py", "gallery", "--limit", "2"]; r = exit_json(cli.main)
check(len(r) == 2 and r[0]["path"].endswith("outputs/p0.png") and r[0]["seed"] == 0 and "name" not in r[0], f"gallery listing: {r!r}")
sys.argv = ["imagestudio.py", "gallery"]; r = exit_json(cli.main); check(len(r) == 5, f"gallery default limit: {len(r)}")

# ---- wait: still running -> status + progress + ETA, exit code 0 path (not "timeout")
import time
cli.wait = lambda *a, **k: {"status": "timeout", "job": "w1"}
cli.call = lambda path, body=None, timeout=60: {"status": "running", "progress": 0.5, "created": time.time() - 100}
r = cli.wait_command(argparse.Namespace(id="w1", timeout=1, out=None))
check(r.get("status") == "running" and r.get("progress") == 0.5 and 90 <= (r.get("eta_s") or 0) <= 110 and "wait w1" in r.get("note", ""), f"wait running gave {r!r}")
cli.call = lambda path, body=None, timeout=60: {"status": "running", "progress": 0.0, "created": time.time() - 30}
r = cli.wait_command(argparse.Namespace(id="w1", timeout=1, out=None)); check(r.get("eta_s") is None, "no ETA before the first progress")

# ---- results carry the size and the seed
import importlib; importlib.reload(cli)
cli.time.sleep = lambda s: None
out_png = ROOT / "outputs" / "zz-tools-test.png"; (ROOT / "outputs").mkdir(exist_ok=True); Image.new("RGB", (64, 48)).save(out_png)
cli.call = lambda path, body=None, timeout=60: {"status": "done", "result": out_png.name, "seconds": 2.0, "params": {"seed": 123}}
r = cli.wait("j", 10, None); out_png.unlink(missing_ok=True)
check(r.get("size") == [64, 48] and r.get("seed") == 123, f"done result lacks size/seed: {r!r}")

# ---- grid: a 0.1 grid, long side capped at 1400, a big picture keeps its proportions; runs from the system python3 too (re-exec into the venv)
big = tmp / "big.png"; Image.new("RGB", (3000, 2000), "white").save(big)
r = subprocess.run(["python3", str(ROOT / "imagestudio.py"), "grid", "--image", str(big), "--out", str(tmp / "g.png")], capture_output=True, text=True)
out = json.loads(r.stdout or "{}")
check(r.returncode == 0 and out.get("image_size") == [3000, 2000], f"grid from system python3: {r.stdout!r} {r.stderr[-300:]!r}")
check(Image.open(tmp / "g.png").size == (1400, 933), f"grid size {Image.open(tmp / 'g.png').size}")
r = subprocess.run(["python3", str(ROOT / "imagestudio.py"), "grid", "--image", str(tmp / "missing.png")], capture_output=True, text=True)
check(r.returncode == 1 and "ไม่พบไฟล์ภาพ" in r.stdout and '"hint"' in r.stdout, f"grid on a missing file: {r.stdout!r}")

# ---- live: the real server and SAM on the synthetic picture (no generation)
importlib.reload(cli); cli.WORK = tmp / "work"
if cli.server_up():
    live = argparse.Namespace(image=photo, object=["0.25,0.5"], minus=None, level=None, mask=None, name="the red ball", shape="box", grow=8.0, dry_run=True, seed=1,
                              count=1, out=None, no_wait=False, timeout=5, bg="white")
    r = cli.segment_command(argparse.Namespace(**{**vars(live), "out_mask": None, "out_overlay": None}))
    check(r.get("status") == "ok" and 5 < r["selected_pct"] < 12, f"live segment of the red disc: {r!r}")   # the disc is 7.9 % of the picture
    if r.get("mask"):
        sel = np.asarray(Image.open(r["mask"]).convert("L")) > 127
        check(sel[110, 90] and not sel[190, 300] and not sel[10, 10], "live segment picked the red disc only")
    r = cli.remove_command(live)
    check(r.get("dry_run") and Path(r["repaint_overlay"]).is_file(), f"live remove --dry-run: {r!r}")
    rep = np.asarray(Image.open(r["repaint_overlay"]).convert("RGB")).astype(int)
    check(abs(rep[110, 90] - np.array([30, 30, 30])).sum() >= 0 and rep.shape[:2] == (300, 400), "repaint overlay has the picture's size")
    r = cli.cutout_command(argparse.Namespace(**{**vars(live), "bg": "transparent"}))
    check(r.get("status") == "done" and Image.open(r["path"]).mode == "RGBA" and Image.open(r["path"]).getpixel((5, 5))[3] == 0, f"live cutout: {r!r}")
    if r.get("path"): Path(r["path"]).unlink(missing_ok=True); Path(r["path"]).with_suffix(".json").unlink(missing_ok=True)
else:
    bad.append("the live part needs the server up (./start.sh)")

# ---- quality goes to the server; continue sends a gallery picture by name (the server knows its prompt) and another file as data
sent = []
cli.ensure_server = lambda: None
cli.call = lambda path, body=None, timeout=60: (sent.append((path, body)), {"id": "a", "ids": ["a"], "quality": "high"})[1]
eargs.quality = "high"; r = cli.submit(eargs, "edit")
check(sent[-1][1]["quality"] == "high" and r == {"status": "queued", "job": "a", "quality": "high"}, f"--quality: {r!r}")
own = cli.ROOT / "outputs" / "zz-continue-test.png"; own.write_bytes(Path(photo).read_bytes())
try:
    cargs = argparse.Namespace(image=[own.name, photo], prompt="", seed=None, no_wait=True, timeout=1, out=None)
    r = cli.continue_command(cargs)
    path, body = sent[-1]
    check(path == "/api/continue" and body["refs"][0] == own.name and body["refs"][1].startswith("data:image/") and r["status"] == "queued", f"continue sent {path} {str(body)[:120]}")
finally:
    own.unlink()

print("FAIL" if bad else "OK")
for b in bad: print("  -", b)
sys.exit(1 if bad else 0)
