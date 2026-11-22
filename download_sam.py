"""Download SAM 2.1 Tiny (the click-to-select tool in the edit page), pinned to a revision, retrying on dropped connections."""
import os, sys, time
from huggingface_hub import HfApi, snapshot_download

repo = "facebook/sam2.1-hiera-tiny"
rev = HfApi().model_info(repo).sha
dest = os.path.join(os.path.expanduser(os.environ.get("HALO_MODELS_DIR", "~/Models")), "ImageStudio", "sam2.1-hiera-tiny")
print("revision", rev, flush=True)
for attempt in range(1, 100):
    try:
        print("DONE", snapshot_download(repo, revision=rev, local_dir=dest, allow_patterns=["*.json", "model.safetensors", "README.md"]), flush=True)
        break
    except Exception as exc:
        print(f"attempt {attempt}: {type(exc).__name__}: {str(exc)[:100]}", flush=True)
        time.sleep(10)
