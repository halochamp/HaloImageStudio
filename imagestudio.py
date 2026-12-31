#!/usr/bin/env python3
"""Command-line channel to HaloImageStudio, so Claude Code (or any script) can order images by query.

Standard library only; run it with any python3. It starts the local server if it is not running.
Prints one JSON object on stdout; progress goes to stderr.

    imagestudio.py gen  "an orange cat on a windowsill" --ratio 16:9
    imagestudio.py gen  --template cine                      # template alone, no prompt needed
    imagestudio.py continue --image outputs/a.png --image outputs/b.png   # good quick pictures, finished in detail (the same pictures, larger, ~1.5 min each)
    imagestudio.py edit "change the shirt to red" --image photo.png
    imagestudio.py ref  "person from image 1 wearing the jacket from image 2" --image a.png --image b.png
    imagestudio.py grid    --image photo.jpg                          # a copy with a labelled 0-1 grid, to read coordinates from (Read the PNG)
    imagestudio.py segment --image photo.jpg --object "0.5,0.4"      # click-select: mask + green overlay to check before spending 4 minutes
    imagestudio.py remove  --image photo.jpg --object "0.5,0.4" --name "the man"      # the validated object-removal recipe
    imagestudio.py cutout  --image photo.jpg --object "0.5,0.4" --bg transparent       # background removal, seconds, no GPU render
    imagestudio.py add-text --image photo.jpg --template cover --title "คำ *สำคัญ*"   # words over a picture, no model, ~2 s (text-templates lists the templates)
    imagestudio.py design  --html page.html --width 1080 --height 1350 --image a.png    # a picture from your own HTML and CSS (text-templates --guide)
    imagestudio.py edit "..." --image photo.jpg --mask mask.png      # edit only the masked region
    imagestudio.py wait <id>                                          # blocks up to 100 s per call: safe inside a 2-minute tool timeout
    imagestudio.py gen "..." --count 4 --no-wait                      # 4 seeds; --no-wait prints every id in "jobs", then `wait <id>` for each
    imagestudio.py jobs | gallery [--limit N]                         # recent jobs with result paths / earlier pictures (reuse one as --image)
    imagestudio.py status | templates | loras | job <id> | cancel <id>
    imagestudio.py models [list | download ID | cancel ID | delete ID]     # which models are here; delete = to the Trash
    imagestudio.py stop                 # closes the program (the server exits, all its RAM is returned); the next order starts it again
"""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
PORT = int(os.environ.get("IMAGESTUDIO_PORT", "8095"))
BASE = f"http://127.0.0.1:{PORT}"
MAX_REFERENCES = 4   # the server refuses more (server.MAX_REFERENCES); said here before a long upload
RATIOS = ("1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16", "21:9")


USAGE = """วิธีใช้ (python3 imagestudio.py):
  gen  "prompt" [--quality quick|standard|high] [--ratio 16:9] [--tier 256|512|768|1024] [--template cine] [--lora none] [--count 4]       สร้างภาพ (ค่าเริ่มต้นดูใน defaults.json) · --count = กี่ seed (gen/edit/ref/remove)
       --quality (gen/edit/ref): quick = 6 สเต็ปด้วยไฟล์เสริม Lightning (ค่าเริ่มต้น ~30 วินาที) · standard = โมเดลเต็ม (เลือกให้เองเมื่อใช้ LoRA, สเต็ป, CFG, negative หรือมาสก์) · high = โมเดลเต็มที่ราว 1344 px
  continue --image ภาพ.png [--image ..] [--prompt "บรรยายทั้งภาพ"]      ทำภาพที่ชอบต่อแบบละเอียด: คนเดิม ท่าเดิม ฉากเดิม ใหญ่ขึ้นและคมขึ้น (~1.5 นาทีต่อภาพ สูงสุด 8 ภาพ; --prompt เฉพาะภาพที่ไม่ได้วาดจากที่นี่หรือผ่านการแก้มา)
  edit "คำสั่งแก้" --image ภาพ.png [--strength 0.7]                                              แก้ภาพ 1 รูป (ผลลัพธ์ขนาดเท่าต้นฉบับ; ต้นฉบับใหญ่กว่า 1024 จะถูกย่อเหลือ ~1024 และได้ขนาดนั้น; ระบุ --ratio = ขนาดใหม่)
  ref  "prompt" --image a.png --image b.png                                                   ภาพอ้างอิงหลายรูป (สูงสุด 4 รูป ระบบย่อภาพตอนประมวลผล ผลลัพธ์ยังได้ขนาดตาม --ratio/--tier) · ย้ายคนไปฉากใหม่: บรรยายฉากใหม่ให้ครบและบอกว่าของเดิมหายไป เช่น "the pier and the sea are gone" ไม่อย่างนั้นฉากเดิมติดมา
  grid --image f.jpg                         ภาพตารางกำกับพิกัด 0–1 (ใช้ Read ดู) · พิกัดที่ใส่ในคำสั่งอื่นเป็น "x,y" สัดส่วน 0–1 (ค่า >1 = พิกเซล)
  segment --image f.jpg --object "x,y;x,y" [--object ...] [--minus "x,y"]   คลิกเลือกวัตถุ (หนึ่ง --object = หนึ่งวัตถุ จุดในวัตถุเดียวกันคั่นด้วย ;) ได้ mask + overlay สีเขียวให้ตรวจ
  remove --image f.jpg --object "x,y" --name "the man"      ลบวัตถุ (ต้องระบุชื่อสั้นๆ เช่น the man) ใช้ --dry-run ดูพื้นที่ที่จะวาดใหม่ก่อน (ราว 4 นาทีต่อภาพ)
  cutout --image f.jpg --object "x,y" [--bg transparent|white|black|grey]   ตัดพื้นหลัง ไม่ใช้ AI วาดใหม่
  edit "คำสั่ง" --image f.jpg --mask m.png [--mask-grow 3] [--mask-shape box]   แก้เฉพาะบริเวณในมาสก์ (ขาว = แก้)
  text-templates [--guide]                   แบบข้อความทั้งหมด (--guide = คู่มือสำหรับ agent รวมวิธีออกแบบเองและคำแนะนำฟอนต์)
  add-text --image f.png --template cover --title "คำ *สำคัญ*" [--subtitle ..] [--label ..] [--detail ..] [--point .. --point ..] [--position bottom] [--color gold] [--out f.png]
                                             เขียนข้อความบนภาพด้วยแบบสำเร็จ (~2 วินาที ไม่ใช้โมเดล) เปิดดูภาพก่อนเลือกแบบและตำแหน่งเสมอ
  design --html งาน.html [--width 1080 --height 1350] [--image a.png ...] [--out f.png]   วาดภาพจาก HTML/CSS ที่ออกแบบเอง · แก้: design --change-of ผลลัพธ์.png --change "คำเดิม" "คำใหม่"
  wait <id> [--timeout 100]                  รอผลสูงสุดครั้งละ 100 วินาที ถ้ายังไม่เสร็จบอกความคืบหน้ากับเวลาที่เหลือ แล้วเรียกซ้ำ
  jobs | gallery [--limit N]                 งานล่าสุด (รหัส สถานะ path) / ภาพที่เคยสร้าง · --no-wait + --count ได้รหัสทั้งหมดใน "jobs" แล้ว wait ทีละรหัส
  templates | loras | status | job <id> | cancel <id> | stop
  models [list | download ID | cancel ID | delete ID]   ดู โหลด หรือลบโมเดล (ลบ = ย้ายไปถังขยะ)
  งานแก้ภาพนาน ~4 นาที: ใช้ --no-wait แล้ว wait <id> หรือสั่ง Bash แบบ run_in_background (Bash ปกติหมดเวลา 2 นาที)
  ผลลัพธ์: JSON มี path ของ PNG (ใช้ Read ดูภาพ) · คู่มือเต็ม: CLAUDE.md ในโฟลเดอร์โปรแกรม"""

HINTS = (  # (substring of the error, what to do about it) — first match wins
    ("เชื่อมต่อเซิร์ฟเวอร์ไม่ได้", "เซิร์ฟเวอร์ HaloImageStudio ไม่ตอบ ลองสั่งอีกครั้ง (CLI เริ่มเซิร์ฟเวอร์ให้เอง) ถ้ายังไม่ได้ให้ดู server.log ในโฟลเดอร์โปรแกรม หรือรัน ./start.sh"),
    ("ไม่พบงาน", "ไม่รู้จักรหัสงานนี้ (เซิร์ฟเวอร์เริ่มใหม่แล้วรหัสเก่าหายไป) ดูงานที่มีด้วย `imagestudio.py jobs` (หรือภาพที่เสร็จแล้วด้วย `gallery`) หรือสั่งงานใหม่"),
    ("ไม่พบไฟล์ผลลัพธ์", "งานเสร็จแล้วแต่ไฟล์ PNG หายจากโฟลเดอร์ outputs (ถูกลบหรือย้าย) สั่งสร้างใหม่"),
    ("mflux จบด้วย code", "mflux ล้ม ดูข้อความท้ายสุดใน error ถ้ามีคำว่า memory/OOM ให้ลด --tier หรือลดจำนวนภาพอ้างอิง; "
                          "ดูรายละเอียดด้วย `imagestudio.py job <id>` และ server.log ในโฟลเดอร์โปรแกรม"),
    ("จุดต้องเป็น", "รูปแบบจุด: \"x,y\" เป็นสัดส่วน 0–1 ของความกว้าง/สูง (หรือพิกเซลถ้าค่ามากกว่า 1) หลายจุดของวัตถุเดียวกันคั่นด้วย ; เช่น \"0.5,0.4;0.5,0.6\" ดูพิกัดด้วย `imagestudio.py grid --image f`"),
    ("เลือกไม่ได้เลย", "คลิกไม่โดนวัตถุ ดูพิกัดด้วย `grid` ปรับจุด หรือเพิ่มจุดบนส่วนอื่นของวัตถุ (หนึ่ง --object ใส่ได้หลายจุดคั่น ;)"),
    ("ต้องระบุวัตถุ", "ใส่ --object \"x,y\" (ดูพิกัดด้วย grid) หรือ --mask ไฟล์.png จาก `segment`"),
    ("เลือกพื้นที่ไม่สำเร็จ", "ตัวเลือกวัตถุ (SAM) ล้ม ตรวจว่าพิกัดอยู่ในภาพ ลอง `imagestudio.py status`"),
    ("ต้องใช้ Pillow", "รันด้วย .venv/bin/python imagestudio.py ... ในโฟลเดอร์โปรแกรม (python3 ของระบบไม่มี Pillow/numpy)"),
    ("ไฟล์เสริมของโหมด quick", "โหลด: `imagestudio.py models download qwen-image-quick` (67 MB) หรือสั่งด้วย --quality standard"),
    ("โหมด quick", "ไม่ใส่ --quality ก็ได้: โปรแกรมเลือก standard ให้เองเมื่อใช้ --lora --steps --guidance --negative หรือ --step-cache"),
    ("ไม่รู้คำอธิบายของภาพนี้", "continue --image f.png --prompt \"บรรยายทั้งภาพ: ใคร ทำอะไร ที่ไหน แสงแบบไหน\" (เปิดดูภาพก่อนเขียน)"),
    ("prompt", "ใส่ prompt เป็นอาร์กิวเมนต์แรก หรือใช้ --template <id> (ดูรายการด้วย `imagestudio.py templates`)"),
    ("timeout", "งานยังรันอยู่ ตรวจต่อด้วย `imagestudio.py job <id>` (edit ใช้ ~3 นาที) ครั้งหน้าใช้ --no-wait"),
)


def hint_for(error: str) -> str:
    detail = next((h for key, h in HINTS if key in (error or "")), "")
    return (detail + "\n\n" if detail else "") + USAGE


def fail(message: str) -> None:
    print(json.dumps({"status": "error", "error": message, "hint": hint_for(message)}, ensure_ascii=False, indent=1))
    sys.exit(1)


class Parser(argparse.ArgumentParser):
    def error(self, message: str):  # a malformed command shows how to call it, not just what was wrong
        self.print_usage(sys.stderr)
        sys.stderr.write(f"error: {message}\n\n{USAGE}\n")
        sys.exit(2)


def call(path: str, body: dict | None = None, timeout: int = 60):
    req = urllib.request.Request(BASE + path, None if body is None else json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as exc:
        try:
            return json.load(exc)
        except ValueError:
            return {"error": f"HTTP {exc.code}"}
    except (urllib.error.URLError, OSError) as exc:   # connection refused / reset / timed out: an answer the caller can show, not a traceback
        return {"error": f"เชื่อมต่อเซิร์ฟเวอร์ไม่ได้ ({type(exc).__name__}: {str(getattr(exc, 'reason', exc))[:80]})"}


def server_up() -> bool:
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", PORT)) == 0


def stop_program() -> dict:
    """Close the program. Never starts the server just to stop it."""
    if not server_up():
        return {"status": "stopped", "note": "ImageStudio ไม่ได้ทำงานอยู่แล้ว (RAM ว่างอยู่)"}
    result = call("/api/quit", {})
    if result.get("ok"):
        for _ in range(20):   # the server exits right after answering: wait until the port is closed
            if not server_up():
                break
            time.sleep(0.3)
        return {"status": "stopped", "note": "ปิดโปรแกรมแล้ว RAM ถูกคืน (คำสั่งสร้างภาพครั้งต่อไปจะเปิดให้เอง)"}
    return {"status": "error", "error": result.get("error", "ปิดโปรแกรมไม่สำเร็จ")}


def ensure_server() -> None:
    up = server_up
    if up():
        return
    log = open(ROOT / "server.log", "ab")
    subprocess.Popen([str(ROOT / "start.sh"), "--no-browser"], stdout=log, stderr=log, start_new_session=True)
    for _ in range(60):
        if up():
            return
        time.sleep(0.5)
    fail("เซิร์ฟเวอร์เริ่มไม่ขึ้น ดู server.log")


WORK = ROOT / "work"   # grids, masks and overlays for the agent: outside outputs/, so they do not clutter the page's gallery
REMOVE_RECIPE = ("Remove {name} completely. Reconstruct whatever it was covering or hiding so the result looks natural and anatomically correct, "
                 "matching the surrounding texture, lighting and shadows, as if it had never been there. Keep everything else identical.")   # same text as the page's "ลบวัตถุ"


def need_imaging() -> None:
    """grid / segment / remove / cutout need Pillow + numpy: the system python3 has neither, the project's venv has both, so run there."""
    try:
        import numpy  # noqa: F401
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None   # a very large photo is shrunk by the server, not refused by Pillow's bomb guard
    except ImportError:
        venv = ROOT / ".venv"
        py = venv / "bin" / "python"
        if py.exists() and Path(sys.prefix).resolve() != venv.resolve():
            os.execv(str(py), [str(py), str(Path(__file__).resolve()), *sys.argv[1:]])
        fail("ต้องใช้ Pillow + numpy: รันด้วย .venv/bin/python")


def use_venv() -> None:
    """add-text / design need Playwright, which only the project's venv has."""
    venv = ROOT / ".venv"
    py = venv / "bin" / "python"
    if Path(sys.prefix).resolve() != venv.resolve():
        if not py.exists():
            fail("ไม่พบ .venv ของสตูดิโอภาพ")
        os.execv(str(py), [str(py), str(Path(__file__).resolve()), *sys.argv[1:]])


def picture_path(value: str) -> str:
    """A file, or the name of a picture in the gallery."""
    path = Path(value).expanduser()
    if not path.is_file() and (ROOT / "outputs" / path.name).is_file():
        path = ROOT / "outputs" / path.name
    if not path.is_file():
        fail(f"ไม่พบไฟล์ภาพ: {value}")
    return str(path.resolve())


def deliver(result: dict, out: str | None) -> dict:
    if out and result.get("status") == "done":
        target = Path(out).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(result["path"], target)
        result = {**result, "path": str(target.resolve())}
    return result


def add_text_command(args) -> dict:
    """Words over a picture from a ready template: no server, no model, about two seconds."""
    use_venv()
    import picture_text
    words = {name: getattr(args, name) for name in picture_text.FIELDS}
    result = picture_text.add_text(picture_path(args.image), args.template, words, args.point, args.position, args.color,
                                   by_user=args.by_user, preview=bool(args.preview))
    if args.preview and args.preview != "-" and result.get("status") == "ok":
        target = Path(args.preview).expanduser()
        target.write_bytes(base64.b64decode(result.pop("image").split(",", 1)[1]))
        return {**result, "path": str(target.resolve())}
    if result.get("status") == "done":
        result["look"] = "เปิดดูภาพผลลัพธ์ก่อนส่งต่อ ถ้าจะแก้คำหรือตำแหน่ง ให้สั่ง add-text ใหม่กับภาพเดิมที่ยังไม่มีข้อความ"
    return deliver(result, args.out)


def design_command(args) -> dict:
    """A picture drawn from the caller's own HTML and CSS."""
    use_venv()
    import picture_text
    change_of = args.change_of
    if change_of and not change_of.startswith("draft-"):
        change_of = picture_path(change_of)
    result = picture_text.design(str(Path(args.html).expanduser().resolve()) if args.html else None, args.width, args.height,
                                 [picture_path(image) for image in args.image or []] or None, change_of, dict(args.change) if args.change else None)
    return deliver(result, args.out)


def png_size(path) -> list[int] | None:
    """Width and height of a PNG from its header (no imaging library needed); None for anything else."""
    try:
        with open(path, "rb") as f:
            head = f.read(24)
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            return [int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")]
    except OSError:
        pass
    return None


def parse_points(text: str, size: tuple[int, int] | list[int]) -> list[list[float]]:
    """"0.5,0.4;0.52,0.6" -> [[0.5, 0.4, 1], [0.52, 0.6, 1]] (fractions of the picture; a value above 1 is taken as pixels)."""
    points = []
    for part in text.split(";"):
        try:
            x, y = (float(v) for v in part.strip().split(","))
        except ValueError:
            fail(f"จุดต้องเป็น \"x,y\" ได้ {part!r}")
        x, y = (x / size[0] if x > 1 else x), (y / size[1] if y > 1 else y)
        if not (0 <= x <= 1 and 0 <= y <= 1):
            fail(f"จุดต้องเป็นสัดส่วน 0–1 ของภาพ ได้ {part!r}")
        points.append([round(x, 4), round(y, 4), 1])
    return points


def check_server_ready() -> dict | None:
    ensure_server()
    return None


def decode_mask(url: str):
    import base64 as b64
    import io
    import numpy as np
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(b64.b64decode(url.split(",", 1)[1]))).convert("L")) > 127


def mask_url(mask) -> str:
    import base64 as b64
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(mask.astype("uint8") * 255).save(buf, "PNG")
    return "data:image/png;base64," + b64.b64encode(buf.getvalue()).decode()


def save_overlay(image_path: str, mask, out: Path, color=(30, 220, 110)) -> str:
    """The picture with the mask painted over it (the picture's own orientation, long side at most 1400 px so it is easy to look at)."""
    import numpy as np
    from PIL import Image, ImageOps
    img = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    long = max(img.size)
    if long > 1400:
        scale = 1400 / long
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    m = np.asarray(Image.fromarray(mask.astype("uint8") * 255).resize(img.size, Image.NEAREST)) > 127
    arr = np.asarray(img).astype(float)
    arr[m] = arr[m] * 0.4 + np.array(color) * 0.6
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype("uint8")).save(out)
    return str(out)


def select_mask(image_path: str, objects: list[str], minus: list[str], level: int | None = None):
    """Click-select through the server's SAM: one `--object` = one thing (several points inside it joined by ;), the regions are united,
    each `--minus` takes the region under its points out again. Returns (mask, details) with the mask in the picture's own orientation."""
    import numpy as np
    start = call("/api/segment/start", {"ref": data_url(image_path)})
    if "token" not in start:
        fail(start.get("error", "เลือกพื้นที่ไม่สำเร็จ"))
    size = (start["width"], start["height"])
    union = np.zeros((size[1], size[0]), bool)
    details = []

    def region(spec: str):
        body = {"token": start["token"], "points": parse_points(spec, size)}
        if level is not None:
            body["level"] = level
        reply = call("/api/segment", body)
        if "mask" not in reply:
            fail(reply.get("error", "เลือกพื้นที่ไม่สำเร็จ"))
        return decode_mask(reply["mask"]), reply.get("score")

    for spec in objects:
        mask, score = region(spec)
        union |= mask
        details.append({"object": spec, "score": score, "pct": round(100 * float(mask.mean()), 1)})
    for spec in minus:
        mask, _ = region(spec)
        union &= ~mask
        details.append({"minus": spec, "pct": round(100 * float(mask.mean()), 1)})
    if not union.any():
        fail("เลือกไม่ได้เลย (มาสก์ว่าง)")
    return union, {"size": list(size), "selected_pct": round(100 * float(union.mean()), 1), "regions": details}


def data_url(path: str) -> str:
    file = Path(path).expanduser()
    if not file.is_file():
        fail(f"ไม่พบไฟล์ภาพ: {path}")
    mime = mimetypes.guess_type(file.name)[0] or "image/png"
    return f"data:{mime};base64," + base64.b64encode(file.read_bytes()).decode()


def wait(job_id: str, timeout: int, out: str | None) -> dict:
    start, last, misses = time.time(), None, 0
    while time.time() - start < timeout:
        job = call(f"/api/job/{job_id}")
        if not job.get("status"):
            # {} = the server does not know this job (it was restarted: jobs live in memory); {"error": ...} = the server could not be reached.
            # Two polls in a row, so one hiccup does not abandon a four-minute job.
            misses += 1
            if misses >= 3 or (misses >= 2 and not job.get("error")):
                reason = job.get("error") or "ไม่พบงานนี้ในเซิร์ฟเวอร์ (รีสตาร์ตแล้วรายการงานจะหาย)"
                return {"status": "error", "error": reason if "เชื่อมต่อ" in reason else "ไม่พบงาน: " + reason, "job": job_id}
            time.sleep(2)
            continue
        misses = 0
        shown = (job.get("status"), round(job.get("progress", 0), 1))
        if shown != last:
            print(f"[{int(time.time() - start):>4}s] {shown[0]} {int(shown[1] * 100)}%", file=sys.stderr, flush=True)
            last = shown
        if job.get("status") == "done":
            path = ROOT / "outputs" / job["result"]
            if not path.is_file():
                return {"status": "error", "error": f"ไม่พบไฟล์ผลลัพธ์ {path.name}", "job": job_id}
            if out:
                try:
                    target = Path(out).expanduser()
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, target)
                    path = target.resolve()
                except OSError as exc:   # the picture exists: say where it is instead of losing it behind a traceback
                    return {"status": "done", "path": str(path), "size": png_size(path), "seed": (job.get("params") or {}).get("seed"), "seconds": job.get("seconds"), "job": job_id, "warning": f"คัดลอกไป --out ไม่ได้ ({exc.strerror or exc}); ใช้ไฟล์เดิมแทน"}
            params = job.get("params") or {}
            return {"status": "done", "path": str(path), "size": png_size(path), "seed": params.get("seed"), "quality": params.get("quality"), "seconds": job.get("seconds"), "job": job_id}
        if job.get("status") in ("error", "cancelled"):
            return {"status": job["status"], "error": job.get("error"), "job": job_id}
        time.sleep(3)
    return {"status": "timeout", "job": job_id,
            "note": f"ยังทำงานอยู่ ตรวจต่อด้วย: imagestudio.py job {job_id}"}


def numbered(out: str | None, n: int) -> str | None:
    """--out for the n-th picture of a --count request: photo.png -> photo-1.png, photo-2.png ..."""
    if not out:
        return None
    target = Path(out).expanduser()
    return str(target.with_name(f"{target.stem}-{n}{target.suffix}"))


def finish(resp: dict, args, extra: dict | None = None) -> dict:
    """Result of a queued request. --count N queues N jobs (one per seed, `ids`); each one is collected inside the single --timeout
    budget, so no job runs unseen. One job keeps the plain shape; several add `jobs`, `results` and `paths`."""
    extra = extra or {}
    ids = resp.get("ids") or [resp["id"]]
    if args.no_wait:
        return {"status": "queued", "job": ids[0], **({"quality": resp["quality"]} if resp.get("quality") else {}), **({"jobs": ids} if len(ids) > 1 else {}), **extra}
    if len(ids) == 1:
        return {**wait(ids[0], args.timeout, args.out), **extra}
    deadline = time.time() + args.timeout
    results = [wait(job, max(1, int(deadline - time.time())), numbered(args.out, n)) for n, job in enumerate(ids, 1)]
    paths = [r["path"] for r in results if r.get("status") == "done"]
    bad = [r for r in results if r.get("status") != "done"]
    worst = next((r for r in bad if r.get("status") in ("error", "cancelled")), bad[0] if bad else None)
    return {"status": worst["status"] if worst else "done", **({"error": worst["error"]} if worst and worst.get("error") else {}),
            "job": ids[0], "jobs": ids, "path": paths[0] if paths else None, "paths": paths, "results": results, **extra}


def submit(args, mode: str) -> dict:
    body = {"mode": mode, "prompt": args.prompt or "", "template": args.template, "negative": args.negative,
            "steps": args.steps, "guidance": args.guidance, "seed": args.seed,
            "quality": args.quality, "lora_scale": args.lora_scale, "strength": getattr(args, "strength", None), "tier": args.tier, "count": args.count}  # tier None: the server uses the LoRA's recommended size
    if args.step_cache:
        body["step_cache"] = 0.25 if args.step_cache == "on" else 0
    if args.lora is not None:   # omitted -> the server applies defaults.json (lora, steps, CFG, size, negative)
        body["lora"] = "" if args.lora == "none" else args.lora
    if mode != "edit" or args.ratio:  # an edit keeps the original size unless a ratio is asked for
        body["ratio"] = args.ratio or "1:1"
    if mode != "generate":
        if len(args.image) > MAX_REFERENCES:
            fail(f"ใช้ภาพอ้างอิงได้สูงสุด {MAX_REFERENCES} ภาพ (ส่งมา {len(args.image)})")
        body["refs"] = [data_url(p) for p in args.image]
    if getattr(args, "mask", None):
        mask_file = Path(args.mask).expanduser()
        if not mask_file.is_file():
            fail(f"ไม่พบไฟล์ภาพ: {args.mask}")
        size = png_size(mask_file)
        if size is None:
            fail("มาสก์ต้องเป็นไฟล์ PNG (ขาว = ส่วนที่จะแก้ ดำ = คงเดิม) สร้างด้วย `segment`")
        body.update(mask=data_url(str(mask_file)), mask_shape=args.mask_shape, mask_grow=round(args.mask_grow / 100 * max(size)))
    ensure_server()
    resp = call("/api/generate", body)
    if "id" not in resp:
        return {"status": "error", "error": resp.get("error", "สั่งงานไม่สำเร็จ")}
    return finish(resp, args)


def continue_command(args) -> dict:
    """Earlier pictures, drawn on in detail by the full model: each keeps its people, pose and scene."""
    pictures = [picture_path(p) for p in args.image]
    ensure_server()
    inside = lambda p: Path(p).resolve().parent == (ROOT / "outputs").resolve()   # by name: the server knows its prompt and seed
    resp = call("/api/continue", {"refs": [Path(p).name if inside(p) else data_url(p) for p in pictures], "prompt": args.prompt, "seed": args.seed})
    if "id" not in resp:
        return {"status": "error", "error": resp.get("error", "สั่งงานไม่สำเร็จ")}
    return finish(resp, args)


def common_out(path_arg: str | None, default: Path) -> Path:
    return Path(path_arg).expanduser() if path_arg else default


def grid_command(args) -> dict:
    need_imaging()
    from PIL import Image, ImageDraw, ImageFont, ImageOps
    src = Path(args.image).expanduser()
    if not src.is_file():
        fail(f"ไม่พบไฟล์ภาพ: {args.image}")
    img = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    full = list(img.size)
    scale = min(1.0, 1400 / max(img.size))
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=max(14, max(img.size) // 55))
    for i in range(1, 10):
        x, y = round(i / 10 * img.width), round(i / 10 * img.height)
        draw.line([(x, 0), (x, img.height)], fill=(255, 230, 0), width=1)
        draw.line([(0, y), (img.width, y)], fill=(255, 230, 0), width=1)
        draw.text((x + 3, 2), f"{i / 10:.1f}", fill=(255, 230, 0), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        draw.text((3, y + 2), f"{i / 10:.1f}", fill=(255, 230, 0), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    out = common_out(args.out, WORK / f"{src.stem}-grid.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return {"status": "ok", "path": str(out.resolve()), "image_size": full, "note": "เส้นทุก 0.1 ของความกว้าง (แนวตั้ง) และความสูง (แนวนอน) ใช้พิกัด \"x,y\" แบบ 0–1 ในคำสั่งอื่น"}


def segment_command(args) -> dict:
    need_imaging()
    if not args.object:
        fail("ต้องระบุวัตถุ: --object \"x,y\"")
    if (err := check_server_ready()):
        return err
    mask, info = select_mask(args.image, args.object, args.minus or [], args.level)
    stem = Path(args.image).stem
    mask_path = common_out(args.out_mask, WORK / f"{stem}-mask.png")
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    Image.fromarray(mask.astype("uint8") * 255).save(mask_path)
    overlay = save_overlay(args.image, mask, common_out(args.out_overlay, WORK / f"{stem}-selection.png"))
    return {"status": "ok", "mask": str(mask_path.resolve()), "overlay": str(Path(overlay).resolve()), **info,
            "note": "ดู overlay (สีเขียว = ที่เลือก) ถ้าขาด เพิ่ม --object อีกอัน หรือเพิ่มจุดในวัตถุเดิม (;) ถ้าเกิน ใช้ --minus \"x,y\" หรือ --level 1 (เลือกเป็นชิ้นส่วนแทนทั้งตัว)"}


def mask_for(args):
    """The region to work on: a mask file, or a click-selection. Returns (mask, details, mask_path)."""
    import numpy as np
    from PIL import Image
    if args.mask:
        path = Path(args.mask).expanduser()
        if not path.is_file():
            fail(f"ไม่พบไฟล์ภาพ: {args.mask}")
        mask = np.asarray(Image.open(path).convert("L")) > 127
        if not mask.any():
            fail("เลือกไม่ได้เลย (มาสก์ว่าง)")
        return mask, {"size": [mask.shape[1], mask.shape[0]], "selected_pct": round(100 * float(mask.mean()), 1), "from": "mask file"}, path
    if not args.object:
        fail("ต้องระบุวัตถุ: --object \"x,y\" หรือ --mask ไฟล์.png")
    mask, info = select_mask(args.image, args.object, args.minus or [], args.level)
    path = WORK / f"{Path(args.image).stem}-mask.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype("uint8") * 255).save(path)
    return mask, info, path


def remove_command(args) -> dict:
    need_imaging()
    if (err := check_server_ready()):
        return err
    mask, info, mask_path = mask_for(args)
    h, w = mask.shape
    grow_px = round(args.grow / 100 * max(w, h))
    stem = Path(args.image).stem
    extra = {"mask": str(mask_path.resolve()), "selection_overlay": save_overlay(args.image, mask, WORK / f"{stem}-selection.png"), "selected_pct": info["selected_pct"]}
    preview = call("/api/mask/preview", {"mask": mask_url(mask), "grow": grow_px, "shape": args.shape})   # the exact region the job will repaint
    if "mask" in preview:
        extra["repaint_overlay"] = save_overlay(args.image, decode_mask(preview["mask"]), WORK / f"{stem}-repaint.png", color=(255, 210, 40))
    if args.dry_run:
        return {"status": "ok", "dry_run": True, **extra, "note": "ยังไม่ได้ลบ ดู repaint_overlay (สีเหลือง = พื้นที่ที่จะถูกวาดใหม่) ต้องครอบทั้งวัตถุ และไม่ทับสิ่งที่อยากเก็บ ถ้าพอใจรันซ้ำโดยไม่ใส่ --dry-run"}
    body = {"mode": "edit", "prompt": REMOVE_RECIPE.format(name=args.name), "refs": [data_url(args.image)], "mask": mask_url(mask),
            "mask_shape": args.shape, "mask_grow": grow_px, "seed": args.seed, "count": args.count}
    resp = call("/api/generate", body)
    if "id" not in resp:
        return {"status": "error", "error": resp.get("error", "สั่งงานไม่สำเร็จ")}
    return finish(resp, args, extra)


def cutout_command(args) -> dict:
    need_imaging()
    if (err := check_server_ready()):
        return err
    mask, info, mask_path = mask_for(args)
    reply = call("/api/cutout", {"ref": data_url(args.image), "mask": mask_url(mask), "background": args.bg}, timeout=120)
    if "name" not in reply:
        return {"status": "error", "error": reply.get("error", "ตัดพื้นหลังไม่สำเร็จ")}
    path = ROOT / "outputs" / reply["name"]
    if args.out:
        target = Path(args.out).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        path = target.resolve()
    return {"status": "done", "path": str(path), "size": [reply["width"], reply["height"]], "selected_pct": info["selected_pct"], "mask": str(mask_path.resolve()),
            "note": "ภาพโปร่งใส (PNG) ถ้า --bg transparent · วัตถุโปร่งใสอย่างแก้วจะเสียความโปร่งใส (มาสก์ทึบ)"}


def wait_command(args) -> dict:
    """Block for at most --timeout seconds (default 100: inside a 2-minute tool timeout); a job that is still going is reported with progress and an estimate."""
    result = wait(args.id, args.timeout, args.out)
    if result.get("status") != "timeout":
        return result
    job = call(f"/api/job/{args.id}")
    progress = float(job.get("progress") or 0)
    elapsed = round(time.time() - job["created"]) if job.get("created") else None
    eta = round(elapsed / progress * (1 - progress)) if elapsed and progress >= 0.05 else None
    return {"status": job.get("status", "running"), "job": args.id, "progress": round(progress, 2), "elapsed_s": elapsed, "eta_s": eta,
            "note": f"ยังไม่เสร็จ เรียก `imagestudio.py wait {args.id}` อีกครั้ง" + (f" (เหลือราว {eta} วินาที)" if eta else "")}


def main() -> None:
    parser = Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def common(p, image: bool):
        p.add_argument("prompt", nargs="?", default="")
        p.add_argument("--template", default="", help="id จาก `templates` เช่น cine, bw, anime")
        p.add_argument("--ratio", choices=RATIOS, help="อัตราส่วนภาพ (โหมด edit: ไม่ใส่ = ขนาดเดิม)")
        p.add_argument("--tier", type=int, help="ขนาดโดยประมาณ ด้านละกี่พิกเซล: 256 จิ๋ว (เร็วสุด ไว้ทำภาพตัวอย่าง) / 512 เล็ก / 768 กลาง / 1024 ใหญ่ (ไม่ใส่ = ตาม LoRA ที่ใช้ หรือ 768)")
        p.add_argument("--quality", choices=("quick", "standard", "high"),
                       help="quick (ค่าเริ่มต้น) 6 สเต็ป เร็วราว 5 เท่า ใช้กับ --lora --steps --guidance --negative --step-cache ไม่ได้ / standard โมเดลเต็ม 25 สเต็ป / "
                            "high โมเดลเต็มที่ ~1344 px (ไม่ดู --tier); ไม่ใส่ = quick หรือ standard ถ้าใช้ตัวเลือกที่ quick ไม่มี หรือมี --mask")
        p.add_argument("--negative", default="")
        p.add_argument("--step-cache", choices=("on", "off"), help="เร่งความเร็ว (ไม่ใส่ = ตาม defaults.json)")
        p.add_argument("--steps", type=int)
        p.add_argument("--guidance", type=float)
        p.add_argument("--seed", type=int)
        p.add_argument("--count", type=int, choices=range(1, 9), default=1, metavar="1-8", help="กี่ภาพ (หนึ่ง seed ต่อภาพ นับต่อจาก --seed); รอครบทุกภาพ หรือ --no-wait ได้รหัสทั้งหมดใน jobs")
        p.add_argument("--lora", default=None, help="id จาก `loras`; `none` = ไม่ใช้; ไม่ใส่ = ตามค่าเริ่มต้นใน defaults.json")
        p.add_argument("--lora-scale", type=float, help="น้ำหนัก LoRA 0–2 (ไม่ใส่ = ค่าแนะนำของ LoRA นั้นจากผลทดสอบ ดูใน `loras`)")
        p.add_argument("--out", help="คัดลอกผลลัพธ์ไปที่ path นี้")
        p.add_argument("--no-wait", action="store_true", help="สั่งแล้วคืน job id ทันที")
        p.add_argument("--timeout", type=int, default=540)
        if image:
            p.add_argument("--image", action="append", required=True, help="ไฟล์ภาพ (ใส่ซ้ำได้)")

    common(sub.add_parser("gen", help="สร้างภาพจาก prompt"), image=False)
    edit = sub.add_parser("edit", help="แก้ภาพ 1 รูปด้วยคำสั่ง")
    common(edit, image=True)
    edit.add_argument("--strength", type=float, help="ความแรงการแก้ 0.1–1.0")
    edit.add_argument("--mask", help="มาสก์ PNG (ขาว = แก้ ดำ = คงเดิม) เช่นจาก `segment` แก้เฉพาะบริเวณนั้น")
    edit.add_argument("--mask-grow", type=float, default=0, help="ขยายขอบมาสก์เป็น %% ของด้านยาว (ลบวัตถุ 8)")
    edit.add_argument("--mask-shape", choices=("outline", "box"), default="outline", help="outline = ตามขอบมาสก์, box = กรอบสี่เหลี่ยมรอบมาสก์")
    common(sub.add_parser("ref", help="ภาพอ้างอิงหลายรูป + prompt"), image=True)
    co = sub.add_parser("continue", help="ทำภาพที่ชอบต่อแบบละเอียด: ภาพเดิม ใหญ่ขึ้น คมขึ้น (~1.5 นาทีต่อภาพ)")
    co.add_argument("--image", action="append", required=True, help="ภาพที่เคยสร้าง (ใส่ซ้ำได้ ไม่เกิน 8)")
    co.add_argument("--prompt", default="", help="บรรยายทั้งภาพตามที่เห็น: จำเป็นเฉพาะภาพที่ไม่ได้สร้างจากที่นี่ หรือภาพที่แก้มา (ส่งทีละภาพ)")
    co.add_argument("--seed", type=int)
    co.add_argument("--out", help="คัดลอกผลลัพธ์ไปที่ path นี้")
    co.add_argument("--no-wait", action="store_true")
    co.add_argument("--timeout", type=int, default=540)
    def select_args(p, needs_image=True):
        p.add_argument("--image", required=needs_image, help="ไฟล์ภาพ")
        p.add_argument("--object", action="append", help="วัตถุหนึ่งชิ้น: \"x,y\" หรือหลายจุดคั่นด้วย ; (ใส่ซ้ำได้ = หลายวัตถุ) พิกัด 0–1 หรือพิกเซล")
        p.add_argument("--minus", action="append", help="เอาบริเวณใต้จุดนี้ออกจากที่เลือก (ใส่ซ้ำได้)")
        p.add_argument("--level", type=int, choices=(0, 1, 2), help="ขนาดที่เลือกต่อการคลิก 0 เล็ก / 1 ชิ้นส่วน / 2 ทั้งชิ้น (ไม่ใส่ = โมเดลเลือกเอง มักได้ทั้งตัว)")
        p.add_argument("--mask", help="ใช้มาสก์ PNG ที่มีอยู่แทนการคลิกเลือก")

    gd = sub.add_parser("grid", help="ภาพตารางกำกับพิกัด")
    gd.add_argument("--image", required=True)
    gd.add_argument("--out")
    sg = sub.add_parser("segment", help="คลิกเลือกวัตถุ ได้ mask + overlay")
    select_args(sg)
    sg.add_argument("--out-mask")
    sg.add_argument("--out-overlay")
    rm = sub.add_parser("remove", help="ลบวัตถุ (สูตรที่ผ่านการทดสอบ)")
    select_args(rm)
    rm.add_argument("--name", required=True, help="ชื่อสิ่งที่จะลบ เป็นคำนามสั้นๆ เช่น the man / the bicycle / the glass jar (ไม่ใส่คำบอกสีหรือเสื้อผ้า)")
    rm.add_argument("--shape", choices=("box", "outline"), default="box", help="box (ค่าเริ่มต้น) = วาดใหม่ทั้งกรอบรอบวัตถุ ผลทดสอบดีที่สุด")
    rm.add_argument("--grow", type=float, default=8, help="ขอบเผื่อเป็น %% ของด้านยาว (ค่าเริ่มต้น 8)")
    rm.add_argument("--dry-run", action="store_true", help="ไม่ลบ แค่ทำ overlay ให้ตรวจพื้นที่ที่จะวาดใหม่")
    rm.add_argument("--seed", type=int)
    rm.add_argument("--count", type=int, default=1)
    rm.add_argument("--out")
    rm.add_argument("--no-wait", action="store_true")
    rm.add_argument("--timeout", type=int, default=540)
    co = sub.add_parser("cutout", help="ตัดพื้นหลัง (ไม่ใช้ AI วาดใหม่)")
    select_args(co)
    co.add_argument("--bg", choices=("transparent", "white", "black", "grey"), default="transparent")
    co.add_argument("--out")
    tx = sub.add_parser("add-text", help="เขียนข้อความบนภาพด้วยแบบสำเร็จ (ดูแบบทั้งหมด: text-templates)")
    tx.add_argument("--image", required=True, help="ไฟล์ภาพ หรือชื่อภาพในแกลเลอรี (ภาพเดิมไม่ถูกแก้)")
    tx.add_argument("--template", required=True)
    tx.add_argument("--title", required=True, help="ข้อความหลัก · \\n ขึ้นบรรทัดใหม่ · *คำ* ได้สีเน้น")
    for name in ("subtitle", "label", "detail"):
        tx.add_argument(f"--{name}")
    tx.add_argument("--point", action="append", help="รายการหนึ่งข้อ (ใส่ซ้ำได้)")
    tx.add_argument("--position", help="ไม่ใส่ = โปรแกรมเลือกที่ที่ไม่บังคนหรือวัตถุหลัก")
    tx.add_argument("--color", help="สีเน้น: ชื่อสี หรือ #RRGGBB")
    tx.add_argument("--by-user", action="store_true", help="คนเลือกข้อความเองและเห็นผลแล้ว: ไม่บังคับให้ย่อ")
    tx.add_argument("--preview", metavar="FILE.jpg", help="วาดตัวอย่างเล็กลงไฟล์นี้ ไม่เก็บเข้าแกลเลอรี (- = ใส่ภาพมาใน JSON)")
    tx.add_argument("--out", help="คัดลอกผลลัพธ์ไปที่ path นี้")
    de = sub.add_parser("design", help="วาดภาพจาก HTML/CSS ที่ออกแบบเองทั้งหมด (คู่มือ: text-templates --guide)")
    de.add_argument("--html", help="ไฟล์ .html ของงานใหม่")
    de.add_argument("--width", type=int)
    de.add_argument("--height", type=int)
    de.add_argument("--image", action="append", help="ภาพที่ใช้ในงาน เรียกในไฟล์ว่า image1, image2, ... (ไม่เกิน 4)")
    de.add_argument("--change-of", help="แก้งานเดิม: ภาพที่ได้จาก design หรือ draft-... ที่ข้อความแจ้งไว้")
    de.add_argument("--change", nargs=2, action="append", metavar=("OLD", "NEW"), help="เปลี่ยนข้อความในโค้ดเดิม (ใส่ซ้ำได้)")
    de.add_argument("--out", help="คัดลอกผลลัพธ์ไปที่ path นี้")
    tt = sub.add_parser("text-templates", help="แบบข้อความทั้งหมด")
    tt.add_argument("--guide", action="store_true", help="คำอธิบายสำหรับ agent รวมคู่มือ design และคำแนะนำฟอนต์")
    wt = sub.add_parser("wait", help="รองานจนเสร็จหรือครบเวลา")
    wt.add_argument("id")
    wt.add_argument("--timeout", type=int, default=100)
    wt.add_argument("--out")
    mod = sub.add_parser("models", help="โมเดล: list | download ID | cancel ID | delete ID (ไปถังขยะ)")
    mod.add_argument("action", nargs="?", default="list", choices=("list", "download", "cancel", "delete", "use"))
    mod.add_argument("id", nargs="?", default="")
    for name in ("status", "templates", "loras"):
        sub.add_parser(name)
    sub.add_parser("jobs", help="งานล่าสุดของเซิร์ฟเวอร์ (รหัส สถานะ ไฟล์ผลลัพธ์)")
    gl = sub.add_parser("gallery", help="ภาพที่เคยสร้าง (ล่าสุดก่อน) ไว้ใช้เป็น --image ต่อในงานแก้")
    gl.add_argument("--limit", type=int, default=10)
    for name in ("job", "cancel"):
        sub.add_parser(name).add_argument("id")
    sub.add_parser("stop")
    args = parser.parse_args()

    if args.cmd == "stop":
        result = stop_program()
    elif args.cmd in ("grid", "segment", "remove", "cutout", "wait"):
        result = {"grid": grid_command, "segment": segment_command, "remove": remove_command, "cutout": cutout_command, "wait": wait_command}[args.cmd](args)
    elif args.cmd == "add-text":
        result = add_text_command(args)
    elif args.cmd == "design":
        result = design_command(args)
    elif args.cmd == "text-templates":
        use_venv()
        import picture_text
        result = picture_text.guide() if args.guide else picture_text.templates()
    elif args.cmd == "continue":
        result = continue_command(args)
    elif args.cmd in ("gen", "edit", "ref"):
        result = submit(args, {"gen": "generate", "edit": "edit", "ref": "reference"}[args.cmd])
    else:
        ensure_server()
        if args.cmd == "models":
            result = call("/api/models") if args.action == "list" else call("/api/models", {"action": args.action, "id": args.id})
            result = {"status": "ok" if result.get("ok") else "error", **result}
        elif args.cmd == "status":
            state = call("/api/state")
            result = {k: state[k] for k in ("model_ready", "edit_ready", "quick_ready", "busy")} | {"loras": [l["id"] for l in state["loras"]]}
        elif args.cmd == "templates":
            result = [{"id": t["id"], "name": t["name"], "tone": t["tone"]} for t in call("/api/templates")]
        elif args.cmd == "loras":
            result = call("/api/state")["loras"]
        elif args.cmd == "jobs":
            result = [{**{k: j.get(k) for k in ("id", "status", "mode", "prompt", "seconds", "group", "error")}, "progress": round(j.get("progress") or 0, 2),
                       **({"path": str(ROOT / "outputs" / j["result"])} if j.get("result") else {})} for j in call("/api/jobs")]
        elif args.cmd == "gallery":
            result = [{"path": str(ROOT / "outputs" / g["name"]), **{k: v for k, v in g.items() if k != "name"}} for g in call("/api/state")["gallery"][:max(1, args.limit)]]
        elif args.cmd == "job":
            result = call(f"/api/job/{args.id}") or {"status": "error", "error": "ไม่พบ job id นี้ (server รีสตาร์ตแล้ว job เก่าจะหายไป)"}
        else:
            result = call(f"/api/cancel/{args.id}", {})
    failed = isinstance(result, dict) and result.get("status") in ("error", "timeout", "cancelled")
    if failed:  # the next session may not remember this tool, so every failure says how to use it
        result["hint"] = hint_for(" ".join(str(result.get(k) or "") for k in ("error", "status")))
    elif isinstance(result, dict) and result.get("error"):  # API-level refusals (e.g. bad job id) have no status
        result["hint"] = hint_for(str(result["error"]))
    print(json.dumps(result, ensure_ascii=False, indent=1))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
