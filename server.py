#!/usr/bin/env python3
"""HaloImageStudio: a local web UI for text-to-image and instruction-based editing.

Runs mflux's Qwen Image 2.1 CLIs as one subprocess per job (the model loads for the
job and is released when the process exits, so the Mac's memory is free again after
each image). Binds to 127.0.0.1 only.

    .venv/bin/python server.py            # http://127.0.0.1:8095
"""
from __future__ import annotations

import base64
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

import idle_exit
import model_manager

IDLE = idle_exit.Idle()     # ends the server after 24 hours without use

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
UPLOADS = ROOT / "uploads"
STATIC = ROOT / "index.html"
STATIC_KINDS = {".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".webp": "image/webp"}      # the files in static/
BIN = ROOT / ".venv" / "bin"
# Weights live outside the repository: $HALO_MODELS_DIR/ImageStudio (default ~/Models/ImageStudio), shared with the other Halo studios.
MODELS_ROOT = Path(os.environ.get("HALO_MODELS_DIR", "~/Models")).expanduser() / "ImageStudio"
MODEL_DIR = Path(os.environ.get("IMAGESTUDIO_MODEL", str(MODELS_ROOT / "Qwen-Image-2.1-MLX-4bit-mflux"))).expanduser()
# Same weights, two layouts: editing needs the vision tower and unquantized modulation layers
# (see add_mflux_metadata.py --keep-vision).
EDIT_MODEL_DIR = Path(os.environ.get("IMAGESTUDIO_EDIT_MODEL",
                                     str(MODELS_ROOT / "Qwen-Image-2.1-MLX-4bit-mflux-edit"))).expanduser()
# LoRAs: any `*.safetensors` the user puts in LORA_DIR (default $HALO_MODELS_DIR/ImageStudio/loras) is offered in the page and the CLI.
# Nothing is bundled or downloaded for you; check each LoRA's own licence before using it.
LORA_DIR = Path(os.environ.get("IMAGESTUDIO_LORAS", str(MODELS_ROOT / "loras"))).expanduser()


def discover_loras() -> dict[str, dict]:
    """{id: {label, file, scale, note, preset}} for every LoRA file found in LORA_DIR (id = file name without extension)."""
    found: dict[str, dict] = {}
    if LORA_DIR.is_dir():
        for path in sorted(LORA_DIR.glob("*.safetensors")):
            found[path.stem[:24]] = {"label": path.stem, "file": path.name, "scale": 1.0, "note": "", "preset": None}
    return found


def effective_lora_scale(params: dict, lora: dict | None) -> float | None:
    """The weight a job runs at: what was asked (0 is a real weight), else the LoRA's recommended one, else 1.0. None when no LoRA is used."""
    if not lora:
        return None
    return params["lora_scale"] if params.get("lora_scale") is not None else lora.get("scale", 1.0)


def available_loras() -> dict[str, dict]:
    return discover_loras()


# How a picture is drawn (`quality`, measured in docs/NOTES.md, "Quality modes"): "quick" = the distilled LoRA Lightning in 6 steps, no CFG;
# "standard" = the full model with the settings of defaults.json; "high" = the same at ~1.8 megapixels with every step computed.
QUALITIES = ("quick", "standard", "high")
HIGH_PX = 1344   # a multiple of 32, as the edit pipeline needs
QUICK_LORA = Path(os.environ.get("IMAGESTUDIO_QUICK_LORA", MODELS_ROOT / "Qwen-Image-2.1-Lightning/pytorch_lora_weights.safetensors")).expanduser()
QUICK_LORA_BYTES = 67_144_280
CONTINUE_START = 0.76   # a continued picture joins the full model's steps here: earlier drifts from the picture, later adds little detail
CONTINUES = ("generate", "continue")   # the sidecar's prompt of these describes the whole picture; an edit's is an instruction


def quick_ready() -> bool:
    try:
        return QUICK_LORA.stat().st_size == QUICK_LORA_BYTES
    except OSError:
        return False


def choose_quality(asked: str, full_model_only: list[str], mask: bool) -> str:
    """The quality of an order. Nothing asked = the default, but "standard" when the order needs the full model (`full_model_only`: a LoRA,
    steps, CFG ...), when a mask is given (removal and outfits were tested with the full model) or when the add-on is not downloaded."""
    if asked and asked not in QUALITIES:
        raise BadRequest(f"quality ต้องเป็น {', '.join(QUALITIES)} (ได้ {asked[:20]!r})")
    if asked == "quick":
        if full_model_only:
            raise BadRequest(f"โหมด quick ใช้ร่วมกับ {', '.join(full_model_only)} ไม่ได้ (มีสูตรตายตัวของตัวเอง 6 สเต็ป): เอาออก หรือใช้ quality standard")
        if not quick_ready():
            raise BadRequest("ยังไม่ได้โหลดไฟล์เสริมของโหมด quick (67 MB): กดปุ่ม โมเดล แล้วดาวน์โหลด qwen-image-quick หรือใช้ quality standard")
    if asked:
        return asked
    usual = defaults()["quality"]
    return "standard" if usual == "quick" and (full_model_only or mask or not quick_ready()) else usual


def defaults() -> dict:
    """Settings used when a request leaves them out. Read on every call, so editing defaults.json needs no restart."""
    fallback = {"quality": "quick", "lora": "", "steps": 40, "guidance": 1.0, "tier": 768, "negative": ""}
    try:
        return {**fallback, **json.loads((ROOT / "defaults.json").read_text())}
    except (OSError, ValueError):
        return fallback


def templates() -> list[dict]:
    return json.loads((ROOT / "templates.json").read_text())


def dims_for(ratio: str, tier: int) -> tuple[int, int]:
    """Width and height (multiples of 32) for an aspect ratio such as '16:9' at roughly tier² pixels."""
    w, h = (int(x) for x in ratio.split(":"))
    scale = math.sqrt(tier * tier / (w * h))
    return tuple(max(128, round(v * scale / 32) * 32) for v in (w, h))   # 128: at tier 256 a wide ratio must keep its shape


def compose_prompt(prompt: str, template_id: str, edit: bool) -> str:
    """Same rule as the web UI: a template adds its tone, and stands in for an empty prompt when generating."""
    tpl = next((t for t in templates() if t["id"] == template_id), None)
    if not tpl:
        return prompt
    if edit:
        return ". ".join(x for x in (prompt, "Apply this look to the image: " + tpl["tone"]) if x)
    return ", ".join((prompt or tpl["subject"], tpl["tone"]))
HOST, PORT ="127.0.0.1", int(os.environ.get("IMAGESTUDIO_PORT", "8095"))

LOWRAM = ROOT / "lowram.py"
# Every job runs through lowram.py (docs/NOTES.md section 18). Measured footprint at 1024 px: generate 6.4 GiB, edit of one picture 14.9,
# LoRA 11.8, "use reference pictures" (mode "reference": up to 4 pictures read at REFERENCE_PX, K/V cache on) 12.75 for two. Whether that
# fits next to other programs is the user's call: the server never refuses a job on memory grounds.
MAX_REFERENCES = 4    # pictures per job; more is refused with a message (the K/V cache grows ~4.5 GiB per 1024 px picture)
REFERENCE_PX = {"quick": 768, "standard": 512, "high": 1024}   # mode "reference": every picture is read at this size (mflux
# --output-resolution); the result keeps its own size. Only "standard" has the K/V cache on, which is what the pictures' size costs there


def runner_command(edit: bool) -> list[str]:
    """The launcher every mflux job goes through (lowram.py wraps mflux's own Qwen Image 2.1 CLIs)."""
    return [str(BIN / "python"), str(LOWRAM), "edit" if edit else "generate"]

MAX_BODY = 1024 * 1024 * 1024   # a big original is shrunk for the model, never refused; this only guards against a runaway upload
try:   # Pillow's "decompression bomb" guard would refuse a very large photo: here it is shrunk instead (a JPEG is decoded at reduced size)
    from PIL import Image as _PilImage
    _PilImage.MAX_IMAGE_PIXELS = None
except ImportError:
    pass
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
DATA_URL = re.compile(r"^data:image/(png|jpeg|webp);base64,(.+)$", re.DOTALL)
# only the denoising bar ("17/40 [01:12<01:35, 4.14s/it]"); loading bars also print n/m and made progress jump to 100%
PROGRESS = re.compile(r"(\d+)/(\d+) \[[^\]]*(?:s/it|it/s)")

jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()
work: "queue.Queue[str]" = queue.Queue()
procs: dict[str, subprocess.Popen] = {}


class BadRequest(Exception):
    """The client sent something unusable: answered as a JSON 400 (never a dropped connection)."""


def public_job(job: dict) -> dict:
    """A job as the API shows it. dict(job) copies in one C call, so the worker thread adding keys cannot break the iteration."""
    shown = {k: v for k, v in dict(job).items() if k not in ("refs", "mask")}
    if shown["status"] == "running":
        try:   # the picture after the step just done (lowram.py writes it); the time in the address makes a browser load each new one
            shown["preview"] = f"/api/preview/{shown['id']}?t={preview_path(shown['id']).stat().st_mtime_ns}"
        except OSError:
            pass
    params = shown.get("params") or {}
    shown["continues"] = shown["status"] == "done" and (params.get("mode") or "generate") in CONTINUES and params.get("quality") != "high" and bool(params.get("prompt"))
    return shown


def preview_path(job_id: str) -> Path:
    return UPLOADS / f"preview-{job_id}.jpg"


def is_busy() -> bool:
    """Is anything queued or running? A snapshot of the values: handler threads add jobs while this runs."""
    return any(j["status"] in ("queued", "running") for j in list(jobs.values()))


def number(body: dict, key: str, cast, low, high):
    value = body.get(key)
    if value in (None, ""):
        return None
    try:
        return max(low, min(high, cast(value)))
    except (TypeError, ValueError):
        raise BadRequest(f"พารามิเตอร์ {key} ต้องเป็นตัวเลข (ได้ {str(value)[:30]!r})") from None


def queue_jobs(orders: list[tuple[dict, list[str], str]]) -> list[str]:
    """One job per (parameters, pictures, mask); several of one order share a group."""
    group, ids = secrets.token_hex(4) if len(orders) > 1 else None, []
    for params, refs, mask in orders:
        job_id = secrets.token_hex(8)
        jobs[job_id] = {"id": job_id, "status": "queued", "progress": 0.0, "log": [], "params": params, "refs": refs, "mask": mask,
                        "group": group, "created": time.time()}
        work.put(job_id)
        ids.append(job_id)
    prune_jobs()
    return ids


def drop_temp(paths) -> None:
    """Remove the temporary files a request wrote to uploads/ (decoded data URLs and the grown mask)."""
    for path in paths:
        try:
            if path.parent == UPLOADS:
                path.unlink(missing_ok=True)
        except OSError:
            pass


def purge_uploads(max_age_hours: float = 24) -> None:
    """Leftovers of a crashed run or an old server version."""
    cutoff = time.time() - max_age_hours * 3600
    for path in UPLOADS.glob("*"):
        try:
            if path.is_file() and path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            pass


def prune_jobs(keep: int = 300) -> None:
    """Finished jobs are only history: keep the newest `keep`, so the dict (and its logs) cannot grow for ever."""
    finished = sorted((j for j in list(jobs.values()) if j["status"] in ("done", "error", "cancelled")), key=lambda j: j["created"])
    for job in finished[:max(0, len(finished) - keep)]:
        jobs.pop(job["id"], None)


def model_ready(edit: bool = False) -> bool:
    """Is the model that draws (or the one that edits) here? The conversion gives a folder its name only when it is complete."""
    folder = EDIT_MODEL_DIR if edit else MODEL_DIR
    return all(any((folder / part).glob("*.safetensors")) for part in ("transformer", "text_encoder", "vae"))


def resolve_ref(ref: str) -> Path:
    """A reference is either an uploaded data URL or the file name of a gallery image."""
    match = DATA_URL.match(ref)
    if match:
        data = base64.b64decode(match.group(2))
        path = UPLOADS / f"{secrets.token_hex(6)}.{'jpg' if match.group(1) == 'jpeg' else match.group(1)}"
        path.write_bytes(data)
        return path
    path = OUT / Path(ref).name
    if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file():
        return path
    raise ValueError(f"ไม่พบภาพอ้างอิง: {ref[:40]}")


TEXT_UPLOAD = re.compile(r"text-[0-9a-f]{16}\.(png|jpg|webp)")


def text_picture(ref: str) -> Path:
    """The picture below the words: a gallery name, `upload:<name>` of an earlier one, or a data URL. An uploaded picture is kept under
    the hash of its content (the page sends it with every preview, and the words can still be changed later)."""
    match = DATA_URL.match(ref)
    if match:
        data = base64.b64decode(match.group(2))
        path = UPLOADS / f"text-{hashlib.sha256(data).hexdigest()[:16]}.{'jpg' if match.group(1) == 'jpeg' else match.group(1)}"
        if not path.is_file():
            path.write_bytes(data)
        return path
    name = ref.removeprefix("upload:")
    if name != ref:
        if TEXT_UPLOAD.fullmatch(name) and (UPLOADS / name).is_file():
            return UPLOADS / name
        raise ValueError("ไม่พบภาพต้นฉบับแล้ว")
    return resolve_ref(ref)


def clean_mask(mask, min_frac: float = 0.001):
    """Drop tiny islands and fill tiny holes (SAM leaves speckles in textured areas). The biggest region always stays."""
    import cv2
    import numpy as np
    mask = (mask > 0).astype("uint8")
    limit = max(int(mask.size * min_frac), 1)

    def drop_small(binary):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if count <= 1:
            return binary
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = [i + 1 for i, a in enumerate(areas) if a >= limit or a == areas.max()]
        return np.isin(labels, keep).astype("uint8")

    mask = drop_small(mask)                 # islands
    return 1 - drop_small(1 - mask) if mask.any() else mask   # holes: small background islands inside the region


def shape_mask(arr, pixels: int, shape: str):
    """Widen a 0/1 mask by `pixels` so the repainted area also covers an object's soft edge, shadow and anti-aliasing halo.
    shape "box": every separate part of the mask (parts closer than ~3 % of the long side count as one object) is replaced by its
    bounding rectangle plus `pixels` of margin. Study stage 5: a mask hugging the object's outline makes the model redraw the
    outline (silhouette ghosts, seams); a roomier region lets it rebuild what the object hid. Returns a 0/255 uint8 array."""
    import cv2
    import numpy as np
    arr = (arr > 0).astype("uint8")
    if shape == "box":
        link = max(3, round(0.03 * max(arr.shape)))
        _, labels = cv2.connectedComponents(cv2.dilate(arr, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * link + 1, 2 * link + 1))))
        out = np.zeros_like(arr)
        for label in range(1, labels.max() + 1):
            ys, xs = np.where((labels == label) & (arr > 0))
            if len(ys):
                out[max(ys.min() - pixels, 0):ys.max() + pixels + 1, max(xs.min() - pixels, 0):xs.max() + pixels + 1] = 1
        return (out * 255).astype("uint8")
    if not pixels:
        return arr * 255
    return cv2.dilate(arr * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pixels + 1, 2 * pixels + 1)))


def grow_mask(path: Path, pixels: int, shape: str = "outline") -> Path:
    import numpy as np
    from PIL import Image
    result = shape_mask(np.asarray(Image.open(path).convert("L")) > 127, pixels, shape)
    out_path = UPLOADS / f"{secrets.token_hex(6)}.png"
    Image.fromarray(result).save(out_path)
    return out_path


EDIT_WORK_PX = 1024   # an edit of one picture is worked on at about 1024 x 1024 pixels at most (the size docs/NOTES.md section 18 measured)


def edit_px(params: dict) -> int:
    return HIGH_PX if params.get("quality") == "high" else EDIT_WORK_PX


def keeps_original_size(params: dict, refs: list) -> bool:
    """An edit without a size of its own ("same size as the original": no width/height, not mode "reference"): a picture within the
    largest size (EDIT_WORK_PX squared) must end at its exact pixel size; a bigger one is shrunk to that size and the result stays there."""
    return bool(refs) and params.get("mode") != "reference" and not (params.get("width") and params.get("height"))


def area_of(size: tuple[int, int]) -> int:
    return size[0] * size[1]


def original_dims(path: Path) -> tuple[int, int]:
    from PIL import Image, ImageOps
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).size   # mflux reads pictures upright too


def work_dims(size: tuple[int, int], px: int = EDIT_WORK_PX) -> tuple[int, int]:
    """The size (multiples of 32) a picture of `size` is worked on: the picture itself up to about px squared (small pictures stay
    small, so they are faster and need less memory), the same shape scaled down to that area beyond it."""
    import math
    width, height = size
    if width * height > px ** 2:
        scaled = math.sqrt(px ** 2 * width / height)   # mflux's own default for this ratio
        width, height = scaled, scaled * height / width
    return max(32, round(width / 32) * 32), max(32, round(height / 32) * 32)


def shrunk_inputs(params: dict, refs: list[Path], mask: Path | None, temps: list[Path]) -> tuple[list[Path], Path | None]:
    """The pictures the model gets are never bigger than the program's largest size (edit_px squared; REFERENCE_PX squared for the
    pictures of mode "reference"): a huge file is decoded and shrunk here, once, instead of being opened at full size by mflux (and never
    refused for its size). Pictures already within the limit are passed on as they are. The originals stay with the caller:
    restore_original_size needs those of the pictures that are within the limit."""
    from PIL import Image, ImageOps
    limit = REFERENCE_PX[params.get("quality") or "standard"] if params.get("mode") == "reference" else edit_px(params)
    out, last_size = [], None
    for ref in refs:
        width, height = original_dims(ref)
        if width * height <= limit ** 2:
            out.append(ref); last_size = None
            continue
        target = work_dims((width, height), limit)
        with Image.open(ref) as image:
            if image.format == "JPEG":
                image.draft("RGB", (target[0] * 2, target[1] * 2))   # a JPEG can be decoded at 1/2, 1/4, 1/8 size: far less memory
            image = ImageOps.exif_transpose(image)
            small = (image if image.mode in ("RGB", "RGBA") else image.convert("RGB")).resize(target, Image.LANCZOS)
        copy = UPLOADS / f"{secrets.token_hex(6)}.png"
        small.save(copy); temps.append(copy)
        out.append(copy); last_size = target
    if mask and last_size:   # the mask belongs to the last picture (the one that is edited)
        with Image.open(mask) as m:
            small_mask = m.convert("L").resize(last_size, Image.BILINEAR)
        mask_copy = UPLOADS / f"{secrets.token_hex(6)}.png"
        small_mask.save(mask_copy); temps.append(mask_copy)
        mask = mask_copy
    return out, mask


def fitted_picture(picture: Path, size: tuple[int, int], temps: list[Path]) -> Path:
    """The picture to continue, enlarged to exactly this size (a hair is cropped, nothing is stretched). lowram.py puts its latents beside it."""
    from PIL import Image, ImageOps
    copy = UPLOADS / f"{secrets.token_hex(6)}.png"
    temps += [copy, copy.with_suffix(".safetensors")]
    with Image.open(picture) as image:
        upright = ImageOps.exif_transpose(image)
        if "A" in upright.getbands() or "transparency" in upright.info:
            upright = Image.alpha_composite(Image.new("RGBA", upright.size, "white"), upright.convert("RGBA"))
        ImageOps.fit(upright.convert("RGB"), size, Image.LANCZOS).save(copy)
    return copy


def sidecar(name: str) -> dict:
    try:
        return json.loads((OUT / name).with_suffix(".json").read_text())
    except (OSError, ValueError):
        return {}


def continue_order(ref: str, prompt: str, seed: int | None) -> tuple[dict, str]:
    """(parameters, picture) of "continue in detail": prompt, seed and LoRA come from the picture's sidecar. A copy of a gallery picture
    (`--out`, a project's media) is found again by its content."""
    name = Path(ref).name if not DATA_URL.match(ref) else ""
    if not name:
        data = base64.b64decode(DATA_URL.match(ref).group(2))
        for path in OUT.glob("*.png"):
            if path.stat().st_size == len(data) and path.read_bytes() == data:
                name = ref = path.name
                break
    elif not ((OUT / name).suffix.lower() in IMAGE_SUFFIXES and (OUT / name).is_file()):
        raise BadRequest(f"ไม่พบภาพ: {name[:60]}")
    made = sidecar(name) if name else {}
    if not prompt:
        if made.get("mode") == "design":
            raise BadRequest("ภาพนี้วาดจาก HTML/CSS คมชัดอยู่แล้ว ไม่ต้องทำต่อ")
        if made.get("text"):
            raise BadRequest("ภาพนี้มีข้อความเขียนทับอยู่: ทำภาพต้นฉบับที่ไม่มีข้อความต่อก่อน แล้วใส่ข้อความใหม่")
        if made.get("mode") not in CONTINUES or not made.get("prompt"):
            raise BadRequest("ไม่รู้คำอธิบายของภาพนี้ (ภาพจากที่อื่น หรือภาพที่แก้มา): ส่งทีละภาพ พร้อม prompt ที่บรรยายทั้งภาพตามที่เห็น")
        prompt = made["prompt"]
    try:
        size = original_dims(resolve_ref(ref)) if name else original_dims_of(data)
    except Exception:   # noqa: BLE001 - whatever Pillow says about a broken file
        raise BadRequest("อ่านภาพไม่ได้ ใช้ได้เฉพาะ PNG / JPEG / WebP") from None
    grown = tuple(side * 100 for side in size)   # the shape only: work_dims brings any size down to the high one
    width, height = work_dims(grown, HIGH_PX)
    return {"prompt": prompt, "negative": made.get("negative") or "", "width": width, "height": height, "mode": "continue", "quality": "high",
            "seed": seed if seed is not None else made.get("seed"), "lora": made.get("lora") or "", "lora_scale": made.get("lora_scale")}, ref


def original_dims_of(data: bytes) -> tuple[int, int]:
    import io
    return original_dims(io.BytesIO(data))


def restore_original_size(output: Path, original: Path, mask: Path | None) -> None:
    """Resample the result to the original's pixel size. With a mask, everything outside it is taken from the original itself
    (mflux keeps those pixels identical only at its own working size)."""
    from PIL import Image, ImageOps, PngImagePlugin
    with Image.open(original) as src:
        base = ImageOps.exif_transpose(src).convert("RGB")
    with Image.open(output) as res:
        result, text = res.convert("RGB"), getattr(res, "text", {})
    if result.size == base.size:
        return
    result = result.resize(base.size, Image.LANCZOS)
    if mask:
        with Image.open(mask) as m:
            result = Image.composite(result, base, m.convert("L").resize(base.size, Image.BILINEAR))
    info = PngImagePlugin.PngInfo()
    for key, value in text.items():
        info.add_text(key, value)
    result.save(output, pnginfo=info)


def preview_mask(mask_url: str, pixels: int, shape: str) -> str:
    """The region a job would really repaint, as a PNG data URL (same code path as the job, so the page shows the truth)."""
    import io
    import numpy as np
    from PIL import Image
    match = DATA_URL.match(mask_url)
    if not match:
        raise ValueError("mask ต้องเป็น PNG")
    arr = np.asarray(Image.open(io.BytesIO(base64.b64decode(match.group(2)))).convert("L")) > 127
    buf = io.BytesIO()
    Image.fromarray(shape_mask(arr, pixels, shape)).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def refine_alpha(rgb, keep):
    """Soft alpha around the edge of a binary mask: a guided filter (He et al.) with the picture itself as the guide pulls the
    edge onto the real hair / fur strands. Only a narrow band around the edge is changed; deep inside and far outside stay 0/1."""
    import cv2
    import numpy as np
    h, w = keep.shape
    r = max(3, round(0.005 * max(h, w)))
    guide = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("float32") / 255.0
    p = (keep > 0).astype("float32")
    box = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1))
    mean_i, mean_p = box(guide), box(p)
    cov_ip = box(guide * p) - mean_i * mean_p
    var_i = box(guide * guide) - mean_i * mean_i
    a = cov_ip / (var_i + 1e-4)
    b = mean_p - a * mean_i
    q = np.clip(box(a) * guide + box(b), 0.0, 1.0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    band = (cv2.dilate(p, kernel) - cv2.erode(p, kernel)) > 0
    return (np.where(band, q, p) * 255).astype("uint8")


def decontaminate(rgb, alpha):
    """Colour of the edge pixels: inside the soft band a pixel is part old background, so on a new background it shows as a pale
    halo. Replace the band's colour with the colour of the solid foreground next to it (weighted blur of the interior)."""
    import cv2
    import numpy as np
    h, w = alpha.shape
    r = max(3, round(0.005 * max(h, w)))
    core = (alpha >= 250).astype("float32")
    core = cv2.erode(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    sigma = float(r)
    weight = cv2.GaussianBlur(core, (0, 0), sigma)
    colour = cv2.GaussianBlur(rgb.astype("float32") * core[..., None], (0, 0), sigma) / (weight[..., None] + 1e-4)
    band = ((alpha > 0) & (alpha < 250) & (weight > 1e-3))[..., None]
    return np.where(band, colour, rgb.astype("float32")).clip(0, 255).astype("uint8")


CUT_BACKGROUNDS = {"white": (255, 255, 255), "black": (0, 0, 0), "grey": (128, 128, 128)}


def cutout(ref: str, mask_url: str, background: str) -> dict:
    """Background removal without any generative model: keep what the mask covers, make the rest transparent or a flat colour."""
    import cv2
    import numpy as np
    from PIL import Image, ImageOps
    if background != "transparent" and background not in CUT_BACKGROUNDS:
        raise ValueError("พื้นหลังต้องเป็น transparent / white / black / grey")
    temps: list[Path] = []
    try:
        source = resolve_ref(ref)
        temps.append(source)
        image = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
        mask_path = resolve_ref(mask_url)
        temps.append(mask_path)
        mask = Image.open(mask_path).convert("L")
    finally:
        drop_temp(temps)   # both pictures are fully decoded now; the names below only need source.name for the sidecar
    if mask.size != image.size:
        mask = mask.resize(image.size, Image.LANCZOS)
    keep = clean_mask((np.asarray(mask) > 127).astype("uint8"), 0.0005) * 255
    if not keep.any():
        raise ValueError("ยังไม่ได้เลือกวัตถุที่จะเก็บไว้")
    rgb = np.asarray(image)
    # shrink the cut by one pixel (no colour fringe from the old background), then pull the edge onto the real hair / fur strands
    alpha = refine_alpha(rgb, cv2.erode(keep, np.ones((3, 3), "uint8")))
    rgb = decontaminate(rgb, alpha)
    if background == "transparent":
        out = Image.fromarray(np.dstack([rgb, alpha]), "RGBA")
    else:
        weight = alpha[..., None] / 255.0
        out = Image.fromarray((rgb * weight + np.array(CUT_BACKGROUNDS[background]) * (1 - weight)).astype("uint8"))
    name = f"{time.strftime('%Y%m%d-%H%M%S')}-cut{secrets.token_hex(1)}.png"
    out.save(OUT / name)
    (OUT / name).with_suffix(".json").write_text(json.dumps(
        {"prompt": f"ตัดพื้นหลัง ({background})", "mode": "cutout", "edit_of": [source.name], "masked": True, "group": None}, ensure_ascii=False))
    return {"name": name, "width": out.size[0], "height": out.size[1]}


# ---- click-to-select regions (SAM 2.1 Tiny): the page asks "which region is under this point" and gets a mask back ----
SAM_DIR = Path(os.environ.get("IMAGESTUDIO_SAM", str(MODELS_ROOT / "sam2.1-hiera-tiny"))).expanduser()
sam_lock = threading.Lock()          # one request at a time: the model is shared and the GPU is too
sam_state: dict = {}                 # model, processor, device, torch (filled on first use)
sam_images: dict[str, dict] = {}     # token -> {"image": PIL, "emb": image embeddings}; the 2 most recent images are kept


def sam_load() -> dict:
    if sam_state:
        return sam_state
    if not (SAM_DIR / "model.safetensors").is_file():
        raise RuntimeError(f"ยังไม่มีโมเดลเลือกพื้นที่ ({SAM_DIR}) กดปุ่ม โมเดล แล้วดาวน์โหลด SAM 2.1 Tiny")
    try:
        import torch
        import torchvision  # noqa: F401  (the SAM image processor refuses to load without it)
        from transformers import Sam2Model, Sam2Processor
    except ImportError as exc:
        raise RuntimeError(f"ขาดแพ็กเกจสำหรับเลือกพื้นที่ ({exc.name}) รัน: .venv/bin/pip install -r requirements.txt") from exc
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    sam_state.update(torch=torch, device=device, processor=Sam2Processor.from_pretrained(str(SAM_DIR)),
                     model=Sam2Model.from_pretrained(str(SAM_DIR)).to(device).eval())
    return sam_state


def sam_start(ref: str) -> dict:
    """Load the image and compute its embedding once; every click on it afterwards is a cheap decode."""
    import hashlib
    import io
    from PIL import Image, ImageOps
    token = hashlib.sha1(ref.encode()).hexdigest()[:16]
    with sam_lock:
        if token in sam_images:
            width, height = sam_images[token]["image"].size
            return {"token": token, "width": width, "height": height}
        match = DATA_URL.match(ref)
        source = io.BytesIO(base64.b64decode(match.group(2))) if match else resolve_ref(ref)
        # same orientation the browser shows, so click coordinates and the mask canvas agree
        image = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
        st = sam_load()
        inputs = st["processor"](images=image, return_tensors="pt").to(st["device"])
        with st["torch"].no_grad():
            emb = st["model"].get_image_embeddings(inputs["pixel_values"])
        while len(sam_images) >= 2:
            sam_images.pop(next(iter(sam_images)))
        sam_images[token] = {"image": image, "emb": emb}
        return {"token": token, "width": image.size[0], "height": image.size[1]}


def sam_segment(token: str, points: list[list[float]], level: int | None = None) -> dict:
    """points: [x, y, label] with x, y as fractions of the image width/height and label 1 = inside, 0 = outside.
    SAM answers with 3 candidate masks (sub-part, part, whole object). level None = the best-scoring one (often the whole object);
    level 0 / 1 / 2 = the smallest / middle / largest candidate by area, so one click can mean "this jacket", not "this person"."""
    import io
    from PIL import Image
    with sam_lock:
        entry = sam_images.get(token)
        if not entry:
            raise KeyError(token)
        st, image = sam_state, entry["image"]
        width, height = image.size
        coords = [[[[min(max(x, 0.0), 1.0) * width, min(max(y, 0.0), 1.0) * height] for x, y, _ in points]]]
        labels = [[[int(label) for _, _, label in points]]]
        inputs = st["processor"](images=image, input_points=coords, input_labels=labels, return_tensors="pt").to(st["device"])
        with st["torch"].no_grad():
            out = st["model"](image_embeddings=entry["emb"], input_points=inputs["input_points"],
                              input_labels=inputs["input_labels"], multimask_output=True)
        masks = st["processor"].post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0]   # [objects, 3, H, W]
        scores = out.iou_scores.cpu()[0, 0]
        areas = [float(masks[0, i].sum()) for i in range(masks.shape[1])]
        best = int(scores.argmax()) if level is None else sorted(range(len(areas)), key=areas.__getitem__)[max(0, min(level, len(areas) - 1))]
        buf = io.BytesIO()
        Image.fromarray(clean_mask(masks[0, best].numpy()) * 255, "L").save(buf, "PNG")
        return {"mask": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), "score": round(float(scores[best]), 3),
                "areas": [round(a / masks.shape[-1] / masks.shape[-2], 4) for a in areas]}



def build_command(job: dict, refs: list[Path], output: Path, mask: Path | None = None) -> list[str]:
    p = job["params"]
    quality, source = p.get("quality") or "standard", refs[0] if p.get("mode") == "continue" else None
    edit = bool(refs) and not source
    cmd = runner_command(edit) + ["--model", str(EDIT_MODEL_DIR if edit else MODEL_DIR), "--prompt", p["prompt"], "--output", str(output)]
    # lowram.py adds --low-ram, tiled decode
    # and, for edit, --no-use-kv-cache; none of it changes the picture, only the memory it needs
    if quality == "quick":   # steps, CFG and schedule belong to the add-on: lowram.py brings them
        cmd += ["--quick-lora", str(QUICK_LORA)]
    lora = available_loras().get(p.get("lora") or "") if quality != "quick" else None
    preset = (lora or {}).get("preset") or {}
    d = {**defaults(), **({"steps": None, "guidance": None, "negative": ""} if quality == "quick" else {})}
    steps = p.get("steps") or preset.get("steps") or d["steps"]
    guidance = p["guidance"] if p.get("guidance") is not None else preset.get("guidance", d["guidance"])
    negative = p.get("negative") or preset.get("negative") or d["negative"]
    if guidance is not None and guidance > 1 and not negative:
        negative = " "  # mflux runs true CFG only with a non-empty negative prompt; a single space is enough
    if negative:
        cmd += ["--negative-prompt", negative]
    if p.get("seed") is not None:
        cmd += ["--seed", str(p["seed"])]
    if steps:
        cmd += ["--steps", str(steps)]
    if guidance is not None:
        cmd += ["--guidance", str(guidance)]
    if source:
        cmd += ["--continue-from", str(source), "--start-step", str(round(steps * CONTINUE_START))]
    if p.get("width") and p.get("height"):  # omitted for "same size as the original" edits
        cmd += ["--width", str(p["width"]), "--height", str(p["height"])]
    if edit:
        cmd += ["--image-paths", *map(str, refs)]
        if keeps_original_size(p, refs):   # worked on at the picture's own size (capped), restored to it exactly in run_job
            try:
                work_w, work_h = work_dims(original_dims(refs[-1]), edit_px(p))
                cmd += ["--width", str(work_w), "--height", str(work_h)]
                if quality == "high" and work_w * work_h > EDIT_WORK_PX ** 2:   # mflux reads the picture at 1024 x 1024 unless told
                    cmd += ["--output-resolution", str(HIGH_PX)]
            except Exception:   # an unreadable picture: mflux reports it with its own message
                pass
        if p.get("mode") == "reference" and p.get("width") and p.get("height"):   # always true for the page and the CLI; without a
            cmd += ["--output-resolution", str(REFERENCE_PX[quality])]           # result size this flag would also shrink the result
        # K/V cache in "standard" is ON (mflux default, kept by lowram.py); defaults.json "edit_kv_cache": false turns it off (-5 GiB, +50-80 % time,
        # docs/NOTES.md section 18), true forces it on; anything else ("auto") leaves the default
        if quality != "standard":   # quick gains little from it in 6 steps, high would need too much memory
            cmd += ["--no-use-kv-cache"]
        elif d.get("edit_kv_cache") is True:
            cmd += ["--use-kv-cache"]
        elif d.get("edit_kv_cache") is False:
            cmd += ["--no-use-kv-cache"]
        if p.get("strength"):
            cmd += ["--strength", str(p["strength"])]
        if p.get("step_cache"):  # skips transformer work on similar steps: faster, output differs slightly
            cmd += ["--use-step-cache"]
        # inpainting: white = repaint, black = keep; pixels outside the mask stay identical to the source
        if mask:
            cmd += ["--mask-image", str(mask)]
        elif p.get("auto_mask"):
            cmd += ["--auto-mask", p["auto_mask"]]
    if p.get("step_cache") and not edit:
        cmd += ["--step-cache-ratio", str(p["step_cache"])]
    if lora:   # baked (mflux default), as in every LoRA study of docs/NOTES.md; runtime adapters would differ by ~1.3/255 for -5 GiB
        cmd += ["--lora", str(LORA_DIR / lora["file"]), str(effective_lora_scale(p, lora))]
    return cmd


def run_job(job_id: str) -> None:
    job = jobs[job_id]
    if job["status"] == "cancelled":
        job["refs"], job["mask"] = [], ""
        return
    job["status"] = "running"
    started = time.time()
    temps: list[Path] = []
    output: Path | None = None
    try:
        if not model_ready():
            raise RuntimeError("โมเดลยังโหลดไม่เสร็จ")
        refs = [resolve_ref(r) for r in job["refs"]]
        temps += refs
        mask = resolve_ref(job["mask"]) if job.get("mask") and refs else None
        if mask:
            temps.append(mask)
        if mask and (job["params"].get("mask_grow") or job["params"].get("mask_shape") == "box"):
            mask = grow_mask(mask, job["params"].get("mask_grow") or 0, job["params"].get("mask_shape") or "outline")
            temps.append(mask)
        if job["status"] == "cancelled":   # cancelled while the pictures were being prepared: there is no process to stop yet
            return
        output = OUT / f"{time.strftime('%Y%m%d-%H%M%S')}-{job_id[:4]}.png"
        if job["params"].get("mode") == "continue":
            model_refs, model_mask = [fitted_picture(refs[0], (job["params"]["width"], job["params"]["height"]), temps)], None
        else:
            model_refs, model_mask = shrunk_inputs(job["params"], refs, mask, temps)   # the model never sees more than the largest size
        cmd = build_command(job, model_refs, output, model_mask)
        job["command"] = " ".join(cmd[:1] + cmd[1:3])
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                cwd=str(ROOT), env={**os.environ, "STEP_PREVIEW": str(preview_path(job_id))})
        procs[job_id] = proc
        if job["status"] == "cancelled":   # the cancel arrived between the check above and the process existing
            proc.terminate()
        for line in proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            job["log"] = (job["log"] + [line[-300:]])[-40:]
            hit = PROGRESS.findall(line)
            if hit:
                done, total = map(int, hit[-1])
                if total and done <= total:
                    job["progress"] = round(done / total, 3)
        code = proc.wait()
        if job["status"] == "cancelled":
            return
        if code != 0 or not output.exists():
            raise RuntimeError(f"mflux จบด้วย code {code}: " + " | ".join(job["log"][-3:]))
        if keeps_original_size(job["params"], refs) and area_of(original_dims(refs[-1])) <= edit_px(job["params"]) ** 2:   # a bigger original stays at the shrunk size
            restore_original_size(output, refs[-1], mask)
        meta = {"prompt": job["params"]["prompt"], "negative": job["params"].get("negative", ""),
                "seed": job["params"].get("seed"), "edit_of": [r.name for r in refs],
                "seconds": round(time.time() - started, 1), "mode": "continue" if job["params"].get("mode") == "continue" else "edit" if refs else "generate",
                "quality": job["params"].get("quality"),
                "lora": job["params"].get("lora") or None, "lora_scale": effective_lora_scale(job["params"], available_loras().get(job["params"].get("lora") or "")),
                "masked": bool(mask) or bool(job["params"].get("auto_mask")), "group": job.get("group")}
        output.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False))
        job.update(status="done", progress=1.0, result=output.name, seconds=meta["seconds"])
    except Exception as exc:  # report to the UI instead of killing the worker thread
        if job["status"] != "cancelled":
            job.update(status="error", error=str(exc))
    finally:
        procs.pop(job_id, None)
        temps += [preview_path(job_id), preview_path(job_id).with_suffix(".part")]
        if job["status"] == "cancelled" and output is not None:
            output.unlink(missing_ok=True)   # a render that finished after the cancel would otherwise sit in the gallery without a sidecar
        drop_temp(temps)
        job["refs"], job["mask"] = [], ""     # the data URLs (several MB each) are not needed once the job is over


def preload_models() -> None:
    """Load the click-selection model in the background at start-up and keep them. They cost 0.4-1 GB while the program runs
    (the generation model itself is loaded per job by mflux and released after it); closing the program frees all of it."""
    try:
        if (SAM_DIR / "model.safetensors").is_file():
            with sam_lock:
                sam_load()
    except Exception as exc:  # noqa: BLE001 - the models also load on first use, so a failure here only costs the first click some waiting
        print(f"preload skipped: {type(exc).__name__}: {str(exc)[:120]}", file=sys.stderr, flush=True)


def quit_now() -> None:
    """Close the program: the process exits, so every byte it held (helper models included) goes back to the system."""
    time.sleep(0.4)   # let the HTTP answer reach the page first
    os._exit(0)


def worker() -> None:
    while True:
        run_job(work.get())


def gallery() -> list[dict]:
    items, listed = [], []
    for path in OUT.glob("*.png"):
        try:
            listed.append((path.stat().st_mtime, path))
        except OSError:   # deleted between the listing and the stat (the delete button vs the page polling)
            continue
    for _, path in sorted(listed, key=lambda entry: entry[0], reverse=True)[:200]:
        meta = {}
        try:
            meta = json.loads(path.with_suffix(".json").read_text())
        except (OSError, ValueError):
            pass
        meta.pop("design", None)   # the HTML of a design: long, and the page does not need it
        meta["continues"] = meta.get("mode") in CONTINUES and meta.get("quality") != "high" and bool(meta.get("prompt"))   # the page's button
        items.append({"name": path.name, **meta})
    return items


class Handler(BaseHTTPRequestHandler):
    server_version = "HaloImageStudio"

    def log_message(self, *args) -> None:  # keep the terminal quiet
        pass

    def reply(self, status: int, body: bytes, ctype: str = "application/json", cache: str = "no-store") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(body)

    def json(self, payload, status: int = 200) -> None:
        self.reply(status, json.dumps(payload, ensure_ascii=False).encode())

    def same_origin(self) -> bool:
        origin = self.headers.get("Origin")
        return origin is None or urlparse(origin).netloc in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")

    def do_GET(self) -> None:
        """Same safety net as POST: an unexpected error is a JSON 500, not a dropped connection."""
        try:
            self.get()
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            self.json({"error": f"เซิร์ฟเวอร์ผิดพลาด: {type(exc).__name__}: {str(exc)[:160]}"}, 500)

    def get(self) -> None:
        path = unquote(urlparse(self.path).path)
        if path == "/":
            IDLE.used()
            return self.reply(200, STATIC.read_bytes(), "text/html; charset=utf-8")
        if (kind := STATIC_KINDS.get(Path(path).suffix)) and path == f"/static/{Path(path).name}" and (ROOT / path[1:]).is_file():
            return self.reply(200, (ROOT / path[1:]).read_bytes(), kind)
        if path == "/models.js":
            return self.reply(200, (ROOT / "models.js").read_bytes(), "text/javascript; charset=utf-8")
        if path == "/api/models":
            return self.json(model_manager.overview())
        if path == "/api/defaults":
            return self.json(defaults())
        if path == "/api/templates":
            return self.json(templates())
        if path == "/api/state":
            return self.json({"model_ready": model_ready(), "edit_ready": model_ready(edit=True), "model": MODEL_DIR.name, "quick_ready": quick_ready(),
                              "loras": [{"id": k, "label": v["label"], "preset": v["preset"], "scale": v.get("scale"), "note": v.get("note", "")}
                                        for k, v in available_loras().items()], "gallery": gallery(),
                              "busy": is_busy()})
        if path == "/api/jobs":  # recent jobs for the UI's task panel
            rows = sorted(list(jobs.values()), key=lambda j: j["created"], reverse=True)[:30]
            return self.json([{"id": j["id"], "status": j["status"], "progress": j["progress"],
                               "prompt": j["params"]["prompt"][:90], "mode": j["params"].get("mode"),
                               "created": j["created"], "result": j.get("result"), "error": j.get("error"),
                               "seconds": j.get("seconds"), "group": j.get("group")} for j in rows])
        if path.startswith("/api/job/"):
            job = jobs.get(path.rsplit("/", 1)[1])
            return self.json(public_job(job)) if job else self.json({}, 404)
        if path.startswith("/api/preview/"):
            job = jobs.get(path.rsplit("/", 1)[1])
            try:
                return self.reply(200, preview_path(job["id"]).read_bytes(), "image/jpeg") if job else self.json({}, 404)
            except OSError:   # finished meanwhile
                return self.json({}, 404)
        if path == "/api/text/templates":
            import picture_text
            return self.json(picture_text.templates())
        if path == "/text_panel.js":
            return self.reply(200, (ROOT / "text_panel.js").read_bytes(), "text/javascript; charset=utf-8")
        if path.startswith("/uploads/") and TEXT_UPLOAD.fullmatch(Path(path).name) and (UPLOADS / Path(path).name).is_file():
            file = UPLOADS / Path(path).name
            return self.reply(200, file.read_bytes(), "image/" + {".jpg": "jpeg"}.get(file.suffix, file.suffix[1:]))
        if path.startswith("/template_previews/"):   # the sample picture on each tone card (made with the program itself, docs/NOTES.md section 20)
            file = ROOT / "template_previews" / Path(path).name
            if file.suffix == ".jpg" and file.is_file():
                return self.reply(200, file.read_bytes(), "image/jpeg", "public, max-age=3600")
        if path.startswith("/outputs/"):
            file = OUT / Path(path).name
            if file.suffix.lower() in IMAGE_SUFFIXES and file.is_file():
                return self.reply(200, file.read_bytes(), "image/png" if file.suffix == ".png" else "image/jpeg",
                                  "public, max-age=3600")
        self.json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        """Safety net: whatever goes wrong inside a handler becomes a JSON answer (the client used to get a dropped connection)."""
        IDLE.used()
        try:
            self.post()
        except BadRequest as exc:
            self.json({"error": str(exc)}, 400)
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            self.json({"error": f"เซิร์ฟเวอร์ผิดพลาด: {type(exc).__name__}: {str(exc)[:160]}"}, 500)

    def post(self) -> None:
        if not self.same_origin():
            return self.json({"error": "origin"}, 403)
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise BadRequest("Content-Length ไม่ถูกต้อง")
        if length > MAX_BODY:
            return self.json({"error": "ข้อมูลใหญ่เกินไป"}, 413)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            return self.json({"error": "JSON ไม่ถูกต้อง"}, 400)
        if not isinstance(body, dict):
            raise BadRequest("ข้อมูลต้องเป็น JSON object เช่น {\"prompt\": \"...\"}")
        path = urlparse(self.path).path

        if path == "/api/models":
            if not model_manager.own_page(self.headers):
                return self.json({"error": "origin"}, 403)
            answer = model_manager.request(body, busy=is_busy())
            return self.json(answer, 200 if answer["ok"] else 409)
        if path == "/api/generate":
            raw_refs = body.get("refs") or []
            if not isinstance(raw_refs, list):
                raise BadRequest("refs ต้องเป็นรายการ (list) ของภาพ")
            if len(raw_refs) > MAX_REFERENCES:
                raise BadRequest(f"ใช้ภาพอ้างอิงได้สูงสุด {MAX_REFERENCES} ภาพ (ส่งมา {len(raw_refs)})")
            refs = [str(r) for r in raw_refs]
            for ref in refs:   # fail now, with the way out, instead of after the job waited in the queue
                if not DATA_URL.match(ref) and not ((OUT / Path(ref).name).suffix.lower() in IMAGE_SUFFIXES and (OUT / Path(ref).name).is_file()):
                    return self.json({"error": "อ่านภาพอ้างอิงไม่ได้ ใช้ได้เฉพาะ PNG / JPEG / WebP หรือภาพในแกลเลอรี (ไฟล์ HEIC ให้แปลงเป็น JPEG ก่อน)"}, 400)
            if not model_ready(edit=bool(refs)):
                return self.json({"error": f"ยังไม่มีโมเดล{'แก้ภาพ' if refs else 'สร้างภาพ'}ในเครื่อง กดปุ่ม โมเดล แล้วดาวน์โหลด {'qwen-image-edit' if refs else 'qwen-image'}"}, 409)
            mask = str(body.get("mask") or "")
            prompt = compose_prompt(str(body.get("prompt", "")).strip(), str(body.get("template") or ""), bool(refs))
            if not prompt:
                return self.json({"error": "ใส่ prompt หรือเลือกเทมเพลตก่อน"}, 400)

            num = functools.partial(number, body)
            width, height = num("width", int, 128, 2048), num("height", int, 128, 2048)
            ratio, chosen = str(body.get("ratio") or ""), str(body["lora"] if "lora" in body else defaults()["lora"] or "")[:24]
            # a single space means "no negative prompt" (an empty box would fall back to the default one)
            negative = " " if body.get("negative") == " " else str(body.get("negative") or "").strip()
            quality = choose_quality(str(body.get("quality") or "").strip().lower(), [name for name, given in (
                ("LoRA", chosen), ("steps", num("steps", int, 2, 100)), ("guidance (CFG)", num("guidance", float, 0, 20)), ("negative", negative),
                ("step cache", body.get("step_cache"))) if given], bool(mask or body.get("auto_mask")))
            if quality == "high" and body.get("step_cache"):
                raise BadRequest("quality high คำนวณเต็มทุกสเต็ป ใช้ step cache ไม่ได้")
            if (width is None or height is None) and re.fullmatch(r"[1-9]\d?:[1-9]\d?", ratio):
                lora_tier = ((available_loras().get(chosen) or {}).get("preset") or {}).get("tier")
                width, height = dims_for(ratio, HIGH_PX if quality == "high" else num("tier", int, 256, 1536) or lora_tier or defaults()["tier"])
            if quality != "standard":
                step_cache = None
            elif "step_cache" in body:  # an explicit 0 / null turns it off for this job
                step_cache = num("step_cache", float, 0.05, 0.6) if body["step_cache"] else None
            else:
                step_cache = defaults().get("step_cache") or None
            params = {"prompt": prompt, "negative": negative, "quality": quality,
                      "width": width, "height": height,
                      "strength": num("strength", float, 0.05, 1.0), "mode": str(body.get("mode", ""))[:12],
                      "steps": num("steps", int, 2, 100), "guidance": num("guidance", float, 0, 20),
                      "seed": num("seed", int, 0, 2**32 - 1),
                      "lora": chosen,
                      "lora_scale": num("lora_scale", float, 0, 2),   # omitted -> the LoRA's recommended weight, filled in below
                      "auto_mask": str(body.get("auto_mask") or "").strip()[:200],
                      "mask_shape": "box" if body.get("mask_shape") == "box" else "outline",
                      "mask_grow": num("mask_grow", int, 0, 400) or 0,   # px added around a mask (removal: covers shadow/halo)
                      "step_cache": step_cache}
            if mask and not mask.startswith("data:image/png;base64,"):
                return self.json({"error": "mask ต้องเป็น PNG"}, 400)
            count = num("count", int, 1, 8) or 1  # variations: one queued job per seed, same settings
            base_seed = params["seed"]
            seeds = [(base_seed + i) % 2**32 if base_seed is not None else secrets.randbelow(10**9) for i in range(count)]
            ids = queue_jobs([({**params, "seed": seed}, refs, mask) for seed in seeds])
            return self.json({"id": ids[0], "ids": ids, "quality": quality})
        if path == "/api/continue":   # finish earlier pictures in detail: the same picture, larger, drawn on by the full model
            pictures = body.get("refs")
            if not isinstance(pictures, list) or not 1 <= len(pictures) <= 8:
                raise BadRequest("refs ต้องเป็นรายการของภาพ 1–8 ภาพ")
            prompt, seed = str(body.get("prompt") or "").strip(), number(body, "seed", int, 0, 2**32 - 1)
            if prompt and len(pictures) > 1:
                raise BadRequest("prompt ใช้ได้เมื่อส่งทีละภาพ (แต่ละภาพมีคำอธิบายของตัวเอง)")
            if not model_ready():
                return self.json({"error": "ยังไม่มีโมเดลสร้างภาพในเครื่อง กดปุ่ม โมเดล แล้วดาวน์โหลด qwen-image"}, 409)
            orders = []
            for picture in pictures:   # all are checked before the first one is queued
                params, ref = continue_order(str(picture), prompt, seed)
                orders.append(({**params, "seed": params["seed"] if params["seed"] is not None else secrets.randbelow(10**9)}, [ref], ""))
            ids = queue_jobs(orders)
            return self.json({"id": ids[0], "ids": ids, "quality": "high"})
        if path == "/api/text":   # words over a picture; the person chose everything on the page and sees the result
            import picture_text
            words, points = body.get("words"), body.get("points") or []
            if not isinstance(words, dict) or not isinstance(points, list):
                raise BadRequest("words ต้องเป็น object และ points ต้องเป็น list")
            try:
                picture = text_picture(str(body.get("ref") or ""))
            except ValueError as exc:
                raise BadRequest(str(exc)) from None
            result = picture_text.add_text(str(picture), str(body.get("template") or ""), words, points, str(body.get("position") or ""),
                                           str(body.get("color") or ""), by_user=True, preview=bool(body.get("preview")))
            return self.json(result, 400 if result["status"] == "error" else 200)
        if path == "/api/mask/preview":
            try:
                grow = max(0, min(400, int(body.get("grow") or 0)))
                return self.json({"mask": preview_mask(str(body.get("mask") or ""), grow, "box" if body.get("shape") == "box" else "outline")})
            except Exception as exc:
                return self.json({"error": str(exc)[:200]}, 400)
        if path == "/api/cutout":
            mask = str(body.get("mask") or "")
            if not mask.startswith("data:image/png;base64,"):
                return self.json({"error": "mask ต้องเป็น PNG"}, 400)
            try:
                return self.json(cutout(str(body.get("ref") or ""), mask, str(body.get("background") or "transparent")))
            except ValueError as exc:
                return self.json({"error": str(exc)}, 400)
            except Exception as exc:
                return self.json({"error": f"ตัดพื้นหลังไม่สำเร็จ: {str(exc)[:200]}"}, 500)
        if path in ("/api/segment/start", "/api/segment"):
            points, level = [], None
            if not path.endswith("/start"):
                try:
                    points = [[float(x), float(y), int(label)] for x, y, label in (body.get("points") or [])][:20]
                    level = int(body["level"]) if body.get("level") is not None else None
                except (TypeError, ValueError):
                    raise BadRequest("points ต้องเป็น [[x, y, 1|0], ...] และ level ต้องเป็นตัวเลข") from None
                if not points:
                    return self.json({"error": "ไม่มีจุดที่คลิก"}, 400)
            try:
                if path.endswith("/start"):
                    return self.json(sam_start(str(body.get("ref") or "")))
                return self.json(sam_segment(str(body.get("token") or ""), points, level))
            except KeyError:
                return self.json({"error": "token"}, 404)   # server restarted or image evicted: the page starts again
            except Exception as exc:
                return self.json({"error": f"เลือกพื้นที่ไม่สำเร็จ: {str(exc)[:200]}"}, 500)
        if path == "/api/quit":
            if is_busy():
                return self.json({"ok": False, "error": "กำลังสร้างภาพอยู่หรือมีงานรอคิว รอให้เสร็จก่อนจึงปิดโปรแกรมได้"}, 409)
            threading.Thread(target=quit_now, daemon=True).start()
            return self.json({"ok": True})
        if path == "/api/delete":
            name = str(body.get("name") or "")
            if not re.fullmatch(r"[\w.-]+\.png", name) or not (OUT / name).is_file():
                return self.json({"error": "ไม่พบภาพ"}, 404)
            (OUT / name).unlink()
            (OUT / name).with_suffix(".json").unlink(missing_ok=True)
            return self.json({"ok": True})
        if path.startswith("/api/cancel/"):
            job_id = path.rsplit("/", 1)[1]
            job = jobs.get(job_id)
            if job and job["status"] in ("queued", "running"):
                job["status"] = "cancelled"
                proc = procs.get(job_id)
                if proc:
                    proc.terminate()
            return self.json({"ok": True})
        self.json({"error": "not found"}, 404)


class LocalServer(ThreadingHTTPServer):
    """ThreadingHTTPServer without the host-name lookup: its server_bind() calls socket.getfqdn(), a network (DNS) lookup that can take
    half a minute with a slow resolver; the studio talks to 127.0.0.1 and needs no name."""

    request_queue_size = 128      # a page asks for many files at once; with the usual 5 some were refused and a button was missing

    def server_bind(self) -> None:
        import socketserver

        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = str(self.server_address[0]), int(self.server_address[1])


def main() -> None:
    OUT.mkdir(exist_ok=True)
    UPLOADS.mkdir(exist_ok=True)
    purge_uploads()
    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=preload_models, daemon=True).start()
    print(f"HaloImageStudio http://{HOST}:{PORT}  model={MODEL_DIR}", flush=True)
    server = LocalServer((HOST, PORT), Handler)
    IDLE.watch(server, lambda: any(j["status"] in ("queued", "running") for j in list(jobs.values())))
    server.serve_forever()


if __name__ == "__main__":
    sys.exit(main())
