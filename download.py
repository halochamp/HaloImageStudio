"""Download the Qwen Image 2.1 4-bit weights, resuming and retrying until complete."""
import os, time
from huggingface_hub import snapshot_download

REPO, REV = "mlx-community/Qwen-Image-2.1-MLX-4bit", "4db4e8c0c0e7a1debf0320415bec8388e888494c"
DEST = os.path.join(os.path.expanduser(os.environ.get("HALO_MODELS_DIR", "~/Models")), "ImageStudio", "Qwen-Image-2.1-MLX-4bit")
for attempt in range(1, 200):
    try:
        print("DONE", snapshot_download(REPO, revision=REV, local_dir=DEST, max_workers=2), flush=True)
        break
    except Exception as exc:  # dropped connection: resume from the .incomplete files
        print(f"attempt {attempt} failed: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
        time.sleep(15)
