"""Convert the mlx-community Qwen-Image-2.1 4-bit checkpoint into the layout mflux loads.

Two differences, both in the safetensors *header* only (tensor bytes are copied unchanged):
  * mflux treats a file as already MLX-converted only if the header metadata has `mflux_version`;
    mlx-community writes just {"format": "mlx"}, so mflux transposed the conv weights a second time.
  * a few parameter names differ (transformer modulation / timestep embedder, text-encoder prefix).

    python add_mflux_metadata.py [--keep-vision]        (model_manager.py runs it after the download)
"""
import importlib.metadata, json, os, shutil, struct, sys
from pathlib import Path

ROOT = Path(os.environ.get("HALO_MODELS_DIR", "~/Models")).expanduser() / "ImageStudio"

SRC = ROOT / "Qwen-Image-2.1-MLX-4bit"
LEVEL = {"transformer": "4", "text_encoder": "4", "vae": "None"}
MFLUX_VERSION = importlib.metadata.version("mflux")
KEEP_VISION = "--keep-vision" in sys.argv
DST = ROOT / ("Qwen-Image-2.1-MLX-4bit-mflux" + ("-edit" if KEEP_VISION else ""))


def rename(component: str, key: str) -> str | None:
    """New tensor name, or None to drop the tensor."""
    if component == "transformer":
        if key.startswith("modulation.0."):
            return "modulation.layers.1." + key[len("modulation.0."):]
        if key.startswith("time_text_embed.linear_"):
            return "time_text_embed.timestep_embedder." + key[len("time_text_embed."):]
        return key
    if component == "text_encoder" and not KEEP_VISION:
        if key.startswith(("vision_tower.", "language_model.lm_head.")):
            return None
        return key.removeprefix("language_model.model.")
    if component == "text_encoder":  # edit model: QwenImage21TextEncoder = language_model + visual + lm_head
        if key.startswith("vision_tower."):
            return "visual." + key[len("vision_tower."):]
        if key.startswith("language_model.lm_head."):
            return key[len("language_model."):]
        return key.replace("language_model.model.", "language_model.", 1)
    return key


# The edit pipeline leaves these layers unquantized (the text-to-image one quantizes them).
EDIT_FLOAT_LAYERS = ("modulation.layers.1", "norm_out.linear",
                     "time_text_embed.timestep_embedder.linear_1", "time_text_embed.timestep_embedder.linear_2")


def rewrite_dequantized(src: Path, dst: Path, meta: dict) -> None:
    import mlx.core as mx
    tensors, renamed = mx.load(str(src)), {}
    for key, value in tensors.items():
        renamed[rename("transformer", key)] = value
    for layer in EDIT_FLOAT_LAYERS:
        w, s, b = (renamed.pop(f"{layer}.{n}") for n in ("weight", "scales", "biases"))
        renamed[f"{layer}.weight"] = mx.dequantize(w, s, b, group_size=64, bits=4).astype(s.dtype)
    mx.save_safetensors(str(dst), renamed, metadata={"format": "mlx", **meta})
    print(f"rewrote transformer (dequantized {len(EDIT_FLOAT_LAYERS)} layers): {len(renamed)} tensors", flush=True)


def rewrite_text_encoder_edit(src: Path, dst: Path, meta: dict) -> None:
    import mlx.core as mx
    renamed = {rename("text_encoder", k): v for k, v in mx.load(str(src)).items()}
    patch = "visual.patch_embed.proj.weight"  # conv3d kept as (O, I, T, H, W); MLX wants (O, T, H, W, I)
    renamed[patch] = renamed[patch].transpose(0, 2, 3, 4, 1)
    mx.save_safetensors(str(dst), renamed, metadata={"format": "mlx", **meta})
    print(f"rewrote text_encoder (patch_embed transposed): {len(renamed)} tensors", flush=True)


def rewrite(src: Path, dst: Path, component: str) -> None:
    meta = {"mflux_version": MFLUX_VERSION, "quantization_level": LEVEL[component]}
    if KEEP_VISION and component == "transformer":
        return rewrite_dequantized(src, dst, meta)
    if KEEP_VISION and component == "text_encoder":
        return rewrite_text_encoder_edit(src, dst, meta)
    with src.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
        base = 8 + size
        meta = {**header.pop("__metadata__", {}), "mflux_version": MFLUX_VERSION, "quantization_level": LEVEL[component]}
        kept, offset = [], 0
        for key, info in header.items():
            new = rename(component, key)
            if new is None:
                continue
            if any(new == k for k, *_ in kept):
                raise ValueError(f"duplicate tensor after rename: {new}")
            length = info["data_offsets"][1] - info["data_offsets"][0]
            kept.append((new, info, length, offset))
            offset += length
        out_header = {"__metadata__": meta}
        for new, info, length, start in kept:
            out_header[new] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [start, start + length]}
        raw = json.dumps(out_header, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)
        with dst.open("wb") as out:
            out.write(struct.pack("<Q", len(raw)) + raw)
            for _, info, length, _ in kept:
                f.seek(base + info["data_offsets"][0])
                remaining = length
                while remaining:
                    chunk = f.read(min(remaining, 64 * 1024 * 1024))
                    out.write(chunk)
                    remaining -= len(chunk)
    print(f"rewrote {component}: kept {len(kept)} of {len(header)} tensors", flush=True)


WORK = DST.with_name(DST.name + ".making")     # gets its real name only when it is complete
shutil.rmtree(WORK, ignore_errors=True)
for path in sorted(SRC.rglob("*")):
    rel = path.relative_to(SRC)
    if ".cache" in rel.parts or not path.is_file():
        continue
    target = WORK / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".safetensors":
        rewrite(path, target, rel.parts[0])
    elif rel.name == "model.safetensors.index.json":
        continue  # the index names the original tensors; mflux then reads the directory instead
    else:
        shutil.copy2(path, target)
if DST.exists():
    shutil.rmtree(DST)
WORK.rename(DST)
print("done ->", DST)
