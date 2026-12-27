"""Words over a picture (ready templates) and free designs in HTML and CSS, drawn by a headless browser: no model, no GPU, no network,
about a second. The work is done by pictext/ (the same files as MCP-ImageGen); this is the door for the page (server.py) and the
command line (imagestudio.py)."""

from __future__ import annotations

import asyncio
import base64
import io
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pictext"))

import free_design  # noqa: E402
import image_runtime  # noqa: E402
import text_overlay  # noqa: E402


FIELDS = ("title", "subtitle", "label", "detail")
TOO_LONG = "ข้อความยาวเกินกว่าที่แบบนี้ใส่ได้ ลองย่อข้อความ หรือเลือกแบบอื่น"
INSTALL = "ยังไม่ได้ติดตั้งตัววาดข้อความ: .venv/bin/pip install -r requirements.txt && .venv/bin/python -m playwright install --only-shell chromium"
_one_browser = threading.Lock()  # however fast someone types


def templates() -> dict:
    """What the page and the app need to build their form."""
    return {
        "colors": text_overlay.COLORS, "max_points": text_overlay.MAX_POINTS,
        "templates": [
            {"id": name, "name": about.get("th", {}).get("name", name), "use": about.get("th", {}).get("use", about["use"]),
             "fields": {**about["fields"], **about.get("th", {}).get("fields", {})}, "good_length": text_overlay.field_limits(name),
             "positions": about["positions"], "color": about["color"]}
            for name, about in text_overlay.TEMPLATES.items()
        ],
    }


def guide() -> dict:
    """For an agent on the command line: what each template is for, and how a design of its own is written."""
    return {"templates": text_overlay.template_guide().split("\n"), "colors": list(text_overlay.COLORS), "design": _here(free_design.GUIDE)}


def _here(message: str) -> str:
    """The modules speak to a caller of MCP tools; here the same things are commands."""
    for tool, command in (("add_text", "add-text"), ("design_image", "design"), ("generate_image", "gen"), ("edit_image", "edit"),
                          ("image_path=", "--image "), ("change_of", "--change-of"), ("with changes", "with --change OLD NEW"),
                          ("and changes = only", "and --change OLD NEW, only"), ("+ changes", "+ --change OLD NEW")):
        message = message.replace(tool, command)
    return message


def _failed(error: dict, by_user: bool) -> dict:
    if by_user and error.get("too_long"):
        return {"status": "error", "error": TOO_LONG}
    if error.get("error_type") == "dependency_error":
        return {"status": "error", "error": INSTALL}
    return {"status": "error", "error": _here(str(error["error"]))}


def _data_url(png: bytes, side: int = 1100) -> str:
    from PIL import Image
    small = Image.open(io.BytesIO(png)).convert("RGB")
    small.thumbnail((side, side))
    buffer = io.BytesIO()
    small.save(buffer, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def add_text(image: str, template: str, words: dict, points: list | None = None, position: str | None = None, color: str | None = None,
             *, by_user: bool = False, preview: bool = False) -> dict:
    """Write `words` over the picture. `preview` stores nothing and answers with a small picture. `by_user`: a person looks at the result
    and decides alone, so long text only gets smaller; an agent is asked to shorten it."""
    fields = {name: words.get(name) or None for name in FIELDS}
    with _one_browser:
        if preview:
            png, laid, error = asyncio.run(text_overlay.compose(image, template, fields, points, position or None, color or None, by_user=by_user))
            if error is not None:
                return _failed(error, by_user)
            return {"status": "ok", "image": _data_url(png), **{key: laid[key] for key in ("position", "small", "covers_person")}}
        result = asyncio.run(text_overlay.add_text(image, template, **fields, points=points, position=position or None, color=color or None, by_user=by_user))
    if not result.get("ok"):
        return _failed(result, by_user)
    return _done(result, "text", str(words.get("title") or ""), {"template": template}, [image], ("position", "note"))


def design(html: str | None = None, width: int | None = None, height: int | None = None, images: list[str] | None = None,
           change_of: str | None = None, changes: dict | None = None) -> dict:
    """Draw the caller's own HTML and CSS; small faults are repaired, what cannot be drawn well is refused with its place."""
    with _one_browser:
        result = asyncio.run(free_design.design_image(html, width, height, images, change_of, changes))
    if not result.get("ok"):
        return _failed(result, False)
    title = str(image_runtime.read_record(str(result["output_path"])).get("title") or "")
    return _done(result, "design", title, {}, images or [], ("put_right", "note"))


def _done(result: dict, mode: str, prompt: str, params: dict, sources: list, keys: tuple) -> dict:
    path = Path(str(result["output_path"]))
    return {"status": "done", "path": str(path), "name": path.name, "size": [result["width"], result["height"]],
            **{key: _here(result[key]) if isinstance(result[key], str) else result[key] for key in keys if key in result}}
