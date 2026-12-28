#!/usr/bin/env python3
"""Make the sample picture of each tone card (template_previews/<id>.jpg) with the program itself.

usage: make_template_previews.py [id ...]      (no id = every template in templates.json)

Each sample is the template alone (its own subject and tone), 4:3 at tier 256 (288 x 224, ~12 s), saved as JPEG. Seed 1 unless SEEDS says
otherwise (picked by looking at the results: "dark" at seed 1 was too black to see anything). Run it again after changing a template.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = {"dark": 3}


def main(ids: list[str]) -> int:
    from PIL import Image   # the project's venv has it: .venv/bin/python make_template_previews.py
    templates = [t["id"] for t in json.loads((ROOT / "templates.json").read_text())]
    (ROOT / "template_previews").mkdir(exist_ok=True)
    failed = 0
    for tid in ids or templates:
        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / f"{tid}.png"
            run = subprocess.run([sys.executable, str(ROOT / "imagestudio.py"), "gen", "--template", tid, "--tier", "256", "--ratio", "4:3", "--quality", "standard",
                                  "--seed", str(SEEDS.get(tid, 1)), "--out", str(png), "--timeout", "300"], capture_output=True, text=True)
            if not png.is_file():
                print(tid, "FAILED", run.stdout[-200:])
                failed += 1
                continue
            Image.open(png).convert("RGB").save(ROOT / "template_previews" / f"{tid}.jpg", quality=88, optimize=True)
            print(tid, "ok")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
