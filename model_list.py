"""The models of HaloImageStudio (see model_manager.py). Weights live in $HALO_MODELS_DIR/ImageStudio (default ~/Models/ImageStudio)."""
import os
from pathlib import Path

STUDIO = "HaloImageStudio"
ROOT = Path(__file__).resolve().parent
FOLDER = Path(os.environ.get("HALO_MODELS_DIR", "~/Models")).expanduser() / "ImageStudio"
MADE = "Qwen-Image-2.1-MLX-4bit-mflux"
TOOLS = []


def place(where: str) -> str:
    known = "~/Models/ImageStudio"
    return str(FOLDER) + where[len(known):] if where == known or where.startswith(known + "/") else where


def converted(title: str, folder: str, size_gb: float, *options: str) -> dict:
    return {"kind": "made", "title": title, "size_gb": size_gb, "check": [str(FOLDER / folder / "model_index.json")], "remove": [str(FOLDER / folder)],
            "run": [str(ROOT / ".venv/bin/python"), "add_mflux_metadata.py", *options]}


PARTS = {
    "qwen-source": {"kind": "files", "title": "ไฟล์ต้นทาง Qwen Image 2.1", "manifest": "weights/manifest_qwen_image.txt"},
    "qwen-draw": converted("แปลงสำหรับสร้างภาพ", MADE, 9.6),
    "qwen-edit": converted("แปลงสำหรับแก้ภาพ", MADE + "-edit", 10.6, "--keep-vision"),
    "qwen-quick": {"kind": "files", "title": "ไฟล์เสริม Lightning", "manifest": "weights/manifest_qwen_quick.txt"},
    "sam": {"kind": "files", "title": "โมเดล SAM 2.1", "manifest": "weights/manifest_sam.txt"},
}

QWEN = {"license": "Qwen Research License: ห้ามใช้เชิงพาณิชย์", "license_url": "https://huggingface.co/Qwen/Qwen-Image-2.1",
        "where": "~/Models/ImageStudio"}

MODELS = [
    {"id": "qwen-image", "title": "Qwen Image 2.1 · สร้างภาพ", "about": "สร้างภาพจากข้อความ", "ram_gib": 7, "parts": ["qwen-source", "qwen-draw"], **QWEN},
    {"id": "qwen-image-edit", "title": "Qwen Image 2.1 · แก้ภาพและใช้ภาพอ้างอิง", "about": "แก้ภาพ ลบวัตถุ และรวมภาพอ้างอิง (ไฟล์ต้นทาง 10.5 GB ใช้ร่วมกับตัวสร้างภาพ)",
     "ram_gib": 15, "parts": ["qwen-source", "qwen-edit"], **QWEN},
    {"id": "qwen-image-quick", "title": "ไฟล์เสริมโหมดเร็ว · Lightning", "about": "วาดและแก้ภาพใน 6 สเต็ป สร้างราวครึ่งนาที แก้ราวหนึ่งนาที ใช้คู่กับโมเดลด้านบน", "ram_gib": 9,
     "parts": ["qwen-quick"], "license": "ไฟล์ต่อยอดจาก Qwen Image 2.1: ใช้ตาม Qwen Research License ห้ามใช้เชิงพาณิชย์",
     "license_url": "https://huggingface.co/lightx2v/Qwen-Image-2.1-Lightning", "where": "~/Models/ImageStudio/Qwen-Image-2.1-Lightning"},
    {"id": "sam", "title": "SAM 2.1 Tiny · เลือกวัตถุ", "about": "คลิกเลือกวัตถุในภาพเพื่อแก้ ลบ หรือตัดพื้นหลัง", "ram_gib": 1, "parts": ["sam"],
     "license": "Apache-2.0", "license_url": "https://huggingface.co/facebook/sam2.1-hiera-tiny", "where": "~/Models/ImageStudio/sam2.1-hiera-tiny"},
]
