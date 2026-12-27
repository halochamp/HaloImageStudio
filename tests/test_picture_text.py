"""Words over a picture and free designs (picture_text.py + pictext/), really drawn by the headless browser; nothing touches outputs/.
Run: .venv/bin/python tests/test_picture_text.py"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

TMP = Path(tempfile.mkdtemp())
os.environ.setdefault("IMAGESTUDIO_PORT", "8299")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import picture_text  # noqa: E402
import image_runtime  # noqa: E402
import server  # noqa: E402
from PIL import Image  # noqa: E402

image_runtime.OUT, image_runtime.STUDIO = TMP / "outputs", TMP
server.OUT, server.UPLOADS = TMP / "outputs", TMP / "uploads"
for folder in (server.OUT, server.UPLOADS):
    folder.mkdir()
PICTURE = server.OUT / "sky.png"
Image.new("RGB", (640, 360), (40, 90, 160)).save(PICTURE)
PAGE = ("<style>body{margin:0;width:1080px;height:1080px;background:#102030;color:#fff;font-family:Kanit;display:flex;align-items:center;"
        "justify-content:center}h1{font-size:120px}</style><h1>เมนูวันนี้</h1>")


class PictureText(unittest.TestCase):
    def test_every_template_draws_and_can_be_changed_later(self):
        setup = picture_text.templates()
        self.assertEqual(len(setup["templates"]), 9)
        for template in setup["templates"]:
            words = {name: "ทดสอบ" for name in template["fields"] if name != "points"}
            points = ["หนึ่ง", "สอง"] if "points" in template["fields"] else []
            shown = picture_text.add_text(str(PICTURE), template["id"], words, points, by_user=True, preview=True)
            self.assertEqual((template["id"], shown["status"]), (template["id"], "ok"), shown)
            self.assertTrue(shown["image"].startswith("data:image/jpeg;base64,"))
        done = picture_text.add_text(str(PICTURE), "cover", {"title": "ทะเล *สวย*"}, color="gold")
        self.assertEqual((done["status"], min(done["size"])), ("done", 1080), done)
        item = next(g for g in server.gallery() if g["name"] == done["name"])
        self.assertEqual((item["mode"], item["prompt"], item["text_on"], item["text"]["title"]), ("text", "ข้อความ: ทะเล สวย", "sky.png", "ทะเล *สวย*"))

    def test_an_agent_shortens_a_person_decides(self):
        long = {"title": "ก" * 80}
        asked = picture_text.add_text(str(PICTURE), "cover", long)
        self.assertEqual(asked["status"], "error")
        self.assertIn("add-text", asked["error"])
        self.assertNotIn("add_text", asked["error"])
        self.assertEqual(picture_text.add_text(str(PICTURE), "cover", long, by_user=True, preview=True)["status"], "ok")

    def test_a_design_and_its_correction_by_pieces(self):
        done = picture_text.design(PAGE)
        self.assertEqual((done["status"], done["size"]), ("done", [1080, 1080]), done)
        again = picture_text.design(change_of=done["path"], changes={"เมนูวันนี้": "เมนูพิเศษ"})
        self.assertEqual(again["status"], "done", again)
        item = next(g for g in server.gallery() if g["name"] == again["name"])
        self.assertEqual((item["mode"], item["prompt"], "design" in item), ("design", "งานออกแบบ: เมนูพิเศษ", False))
        self.assertIn("เมนูพิเศษ", json.loads(Path(again["path"]).with_suffix(".json").read_text())["design"])
        refused = picture_text.design(PAGE.replace("เมนูวันนี้", "ข้อความยาวมาก " * 60))
        self.assertEqual(refused["status"], "error")
        self.assertIn("--change-of", refused["error"])
        self.assertTrue(list((TMP / "work" / "drafts").glob("draft-*.json")))

    def test_the_picture_below_the_words(self):
        import base64
        url = "data:image/png;base64," + base64.b64encode(PICTURE.read_bytes()).decode()
        first, second = server.text_picture(url), server.text_picture(url)
        self.assertEqual(first, second)   # sent with every preview, stored once
        done = picture_text.add_text(str(first), "meme", {"title": "ฮา"}, by_user=True)
        item = next(g for g in server.gallery() if g["name"] == done["name"])
        self.assertEqual(server.text_picture(item["text_on"]), first)
        self.assertEqual(server.text_picture("sky.png"), PICTURE)
        for bad in ("upload:../server.py", "upload:text-0000000000000000.png", "../../server.py", "nothing.png"):
            with self.assertRaises(ValueError):
                server.text_picture(bad)


if __name__ == "__main__":
    unittest.main()
