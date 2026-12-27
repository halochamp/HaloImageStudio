"""What the four modules beside this file ask of their host, answered for this studio.

drawing_page.py, free_design.py, html_repair.py, text_overlay.py and text_templates/ are the same files as in MCP-ImageGen: change them
there and copy them (`tests/test_picture_text.py` runs them here). Only this file belongs to the studio: pictures go to outputs/ like every
other result, with the .json beside them that the gallery reads; refused designs wait in work/drafts/ for a correction by its pieces."""

from __future__ import annotations

import json
import secrets
import time
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path

from PIL import Image, ImageOps

STUDIO = Path(__file__).resolve().parent.parent
OUT = STUDIO / "outputs"
SEND_FILE_HINT = "Look at the picture ({path}) before you hand it over."
INPUT_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
MAX_INPUT_PIXELS = 50_000_000
MIN_INPUT_SIDE = 64
MAX_INPUT_ASPECT = 4.0
ProgressReporter = Callable[[float, str], Awaitable[None]]


def _error(error_type: str, message: str) -> dict[str, object]:
    return {"ok": False, "status": "error", "error_type": error_type, "error": message}


async def _report(progress: ProgressReporter | None, value: float, message: str) -> None:
    if progress is not None:
        await progress(value, message)


def _safe_unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def open_picture(image_path: str) -> tuple[Image.Image | None, dict[str, object] | None]:
    """The picture as RGB pixels, upright, transparency on white; or an error."""

    source = Path(image_path).expanduser().resolve()
    if source.suffix.lower() not in INPUT_EXTENSIONS:
        return None, _error("validation_error", "the picture must be a PNG, JPEG or WebP file.")
    if not source.is_file():
        return None, _error("validation_error", f"no such picture: {source}")
    try:
        with Image.open(source) as opened:
            if opened.width * opened.height > MAX_INPUT_PIXELS:
                return None, _error("validation_error", "the picture has more than 50 megapixels.")
            image = ImageOps.exif_transpose(opened)
            if image.mode in ("RGBA", "LA", "P"):
                rgba = image.convert("RGBA")
                image = Image.new("RGB", rgba.size, (255, 255, 255))
                image.paste(rgba, mask=rgba.getchannel("A"))
            else:
                image = image.convert("RGB")
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return None, _error("validation_error", "the picture could not be read as an image.")
    if min(image.size) < MIN_INPUT_SIDE:
        return None, _error("validation_error", f"the picture is smaller than {MIN_INPUT_SIDE} px.")
    if max(image.size) / min(image.size) > MAX_INPUT_ASPECT:
        return None, _error("validation_error", "the picture's aspect ratio is more extreme than 4:1.")
    return image, None


def allocate_output_path() -> Path:
    OUT.mkdir(exist_ok=True)
    return OUT / f"{time.strftime('%Y%m%d-%H%M%S')}-txt{secrets.token_hex(2)}.png"


def cleanup_generated_files() -> None:
    """The gallery belongs to the person: nothing is ever dropped here."""


def store_record(output_path: Path, record: Mapping[str, object]) -> None:
    """The .json of the gallery. `text_on` = the picture below the words, so that they can be changed later."""

    meta: dict[str, object] = {"group": None, "masked": False}
    if "design" in record:
        images = [str(path) for path in record.get("images") or []]  # type: ignore[union-attr]
        meta |= {"mode": "design", "prompt": f"งานออกแบบ: {record.get('title') or ''}", "edit_of": [Path(path).name for path in images], **record}
    else:
        text, original = dict(record["text"]), Path(str(record["original_path"]))  # type: ignore[call-overload]
        meta |= {"mode": "text", "prompt": "ข้อความ: " + str(text.get("title", "")).replace("*", ""), "edit_of": [original.name], "text": text}
        for folder, prefix in ((OUT, ""), (STUDIO / "uploads", "upload:")):
            if original.parent.resolve() == folder.resolve():
                meta["text_on"] = prefix + original.name
    output_path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def read_record(picture: str) -> dict[str, object]:
    path = Path(picture).expanduser().resolve()
    if path.parent != OUT.resolve():
        return {}
    try:
        record = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def _records_dir() -> Path:
    return STUDIO / "work"
