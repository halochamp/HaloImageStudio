#!/usr/bin/env python3
"""Low-RAM launcher for mflux's Qwen Image 2.1 CLIs (same images, much less memory).

usage: lowram.py generate|edit [--quick-lora FILE | --continue-from PICTURE --start-step N] <the mflux CLI arguments>

server.py starts this instead of ``mflux-generate-qwen-2.1[-edit]``. It changes how much
memory a job needs, never what it renders (measured: docs/NOTES.md section 18):

* the prompt embeddings are evaluated right after encoding (both the prompt and the CFG
  negative). mflux frees the text encoder afterwards, but a lazy embedding graph still
  references its weights, so the 4-5 GB encoder stayed alive next to the 4 GB transformer;
* flags added when the caller did not pass them: ``--low-ram`` (frees the transformer before the
  decode, MLX cache cap) and ``--vae-tile-size`` (tiled decode; the untiled decode of a 1024 px
  picture needs ~19 GiB, the tiled one barely changes the picture).

The edit K/V cache is what keeps an edit as fast as stock (+4 % with it, +82 % without). It stays ON (mflux's
default; this launcher never turns it off): it costs ~4.5 GiB per 1024 px reference picture, so server.py
reads the pictures of a "use reference pictures" job at 512 px (``--output-resolution 512``, cache ~1.1 GiB
each): 2 pictures 12.75 GiB. A caller's ``--no-use-kv-cache`` still wins.
The reference picture is encoded in one pass: tiling that encode saved no peak and changed the
edit measurably (mean diff 3.9/255 against 1.1 for everything else together).

Two ways of drawing that mflux's CLIs do not have (the same recipes as ENDEAVOR_AGENTIC/MCP-imageGen worker.py):

* ``--quick-lora FILE``: the distilled LoRA Qwen-Image-2.1-Lightning in 6 even steps, weaker than trained. No CFG, never baked: 4-bit
  weights would round most of its small update away;
* ``--continue-from PICTURE --start-step N`` (generate only): the picture, already at the output size, is encoded, noised as far as
  step N and drawn on from there. Its encode is one piece in a process of its own: in tiles the latents are far off (milky eyes),
  and inside this process its memory would stay.

Environment (for experiments): LOWRAM_TILE (decode tile px, default 512), LOWRAM_ENCODE_TILE
(reference encode tile px; 0 = one pass, default), LOWRAM_CACHE_GB (MLX cache cap), LOWRAM_OFF=1
runs the stock CLI untouched. STEP_PREVIEW=<file.jpg> writes the picture as it looks after every step there (step_preview.py).
A final ``[lowram]`` line reports the job's real footprint.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import subprocess
import sys
import threading
import time

DECODE_TILE_PX = int(os.environ.get("LOWRAM_TILE", "512"))
ENCODE_TILE_PX = int(os.environ.get("LOWRAM_ENCODE_TILE", "0"))   # 0 = mflux's own single pass (exact); see docs/NOTES.md section 18
ENCODE_OVERLAP_PX = 64
GIB = 2**30
# Trained on 4 steps at full strength, the Lightning LoRA leaves double edges and a haze in fine parts (hair, leaves) and slides an edited
# picture to the left, less the weaker it is. Six even steps are clear at 0.8, and an edit moves less than 1 % at 0.4. CFG or a step cache break it.
QUICK_STEPS = 6
QUICK_LORA_SCALE = {"generate": "0.8", "edit": "0.4"}


def _start_footprint_monitor() -> list[float]:
    """Peak phys_footprint (what Activity Monitor calls memory) of this process; ru_maxrss
    misses the GPU buffers of an MLX job."""
    peak = [0.0]
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    buffer = (ctypes.c_uint64 * 20)()

    def sample() -> None:
        while True:
            if libproc.proc_pid_rusage(os.getpid(), 0, ctypes.byref(buffer)) == 0:
                peak[0] = max(peak[0], buffer[9] / GIB)
            time.sleep(0.05)

    threading.Thread(target=sample, daemon=True).start()
    return peak


def _patch_generate() -> None:
    import mlx.core as mx
    from mflux.models.qwen21.variants.txt2img import qwen_image_21

    original = qwen_image_21.QwenImage21._encode_prompt

    def encode(self, prompt):
        result = original(self, prompt)
        mx.eval(*result)
        return result

    qwen_image_21.QwenImage21._encode_prompt = encode


def _patch_edit() -> None:
    import mlx.core as mx
    from mflux.models.common.vae.vae_tiler import VAETiler
    from mflux.models.qwen21.variants.edit import qwen_image_21_edit

    edit = qwen_image_21_edit.QwenImage21Edit
    original_encode_prompt = edit._encode_prompt

    def encode_prompt(self, prompt, images):
        result = original_encode_prompt(self, prompt, images)
        mx.eval(*result)  # the CFG negative too: mflux itself only evaluates the positive one
        return result

    edit._encode_prompt = encode_prompt

    if ENCODE_TILE_PX <= 0:   # LOWRAM_ENCODE_TILE=0: keep mflux's single untiled reference encode (experiments)
        return

    original_init = edit.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        vae = self.vae
        encode_fn = vae.encode

        def encode_tiled(pixels):
            result = VAETiler.encode_image_tiled(
                image=pixels,
                encode_fn=encode_fn,
                latent_channels=getattr(vae, "latent_channels", 16),
                tile_size=(ENCODE_TILE_PX, ENCODE_TILE_PX),
                tile_overlap=(ENCODE_OVERLAP_PX, ENCODE_OVERLAP_PX),
                spatial_scale=getattr(vae, "spatial_scale", 8),
            )
            mx.eval(result)
            return result

        vae.encode = encode_tiled

    edit.__init__ = init


def _use_quick_lora(lora: str, kind: str) -> list[str]:
    """Teaches mflux the LoRA's schedule and its key names; returns the CLI flags that go with it."""
    import mlx.core as mx
    from mflux.models.qwen21.model.qwen21_scheduler import ViggleTurboScheduler
    from mflux.models.qwen21.weights.qwen21_lora_mapping import Qwen21LoRAMapping

    def step(self, noise, timestep, latents, **_kwargs):   # few, large steps: add in float32, then cast back
        dt = self._sigmas[timestep + 1] - self._sigmas[timestep]
        return (latents.astype(mx.float32) + noise.astype(mx.float32) * dt).astype(latents.dtype)

    # mflux has this kind of schedule (raw nodes, the resolution shift, no terminal rescale) for one other LoRA, and both CLIs know its name
    ViggleTurboScheduler.SIGMA_NODES = tuple(round(1 - n / QUICK_STEPS, 4) for n in range(QUICK_STEPS))
    ViggleTurboScheduler.step = step

    mapping = Qwen21LoRAMapping.get_mapping()   # mflux reads "lora_A"/"lora_B" names only; this file says "lora.down"/"lora.up"
    for target in mapping:
        for patterns, theirs, ours in ((target.possible_down_patterns, ".lora_A.weight", ".lora.down.weight"),
                                       (target.possible_up_patterns, ".lora_B.weight", ".lora.up.weight")):
            patterns += [name.replace(theirs, ours) for name in patterns if name.endswith(theirs)]
    Qwen21LoRAMapping.get_mapping = staticmethod(lambda: mapping)
    return ["--scheduler", "viggle_turbo", "--steps", str(QUICK_STEPS), "--guidance", "1", "--lora", lora, QUICK_LORA_SCALE[kind], "--no-bake-lora"]


def _source_latents(picture: str) -> str:
    return os.path.splitext(picture)[0] + ".safetensors"


def encode_picture(model: str, picture: str) -> int:
    """The process of ``--continue-from`` that turns the picture into latents (only the VAE is ever loaded)."""
    import mlx.core as mx
    import numpy as np
    from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21
    from PIL import Image

    mx.set_cache_limit(GIB // 2)
    with Image.open(picture) as image:
        pixels = mx.array(np.asarray(image.convert("RGB")).astype(np.float32) / 127.5 - 1).transpose(2, 0, 1)[None]
    mx.save_safetensors(_source_latents(picture), {"latents": QwenImage21(model_path=model).vae.encode(pixels), "size": mx.array(pixels.shape[-2:])})
    return 0


def _continue_picture(picture: str, start: int, argv: list[str]) -> list[str]:
    import mlx.core as mx
    from mflux.models.common.latent_creator.latent_creator import LatentCreator

    subprocess.run([sys.executable, os.path.abspath(__file__), "encode", argv[argv.index("--model") + 1], picture], check=True)
    stored = mx.load(_source_latents(picture))
    mx.eval(*stored.values())
    os.unlink(_source_latents(picture))

    def encode_image(vae, image_path, height, width, tiling_config=None):
        if [height, width] != stored["size"].tolist():
            raise RuntimeError(f"the picture was encoded at {stored['size'].tolist()}, mflux asks for {[height, width]}")
        return stored["latents"]

    LatentCreator.encode_image = staticmethod(encode_image)
    steps = int(argv[argv.index("--steps") + 1])
    return ["--image-path", picture, "--image-strength", str((start + 0.5) / steps)]   # mflux: first step = int(steps * strength)


def _taken(argv: list[str], flag: str) -> str | None:
    """The value of a flag of this program, taken out of the arguments mflux gets."""
    if flag not in argv:
        return None
    at = argv.index(flag)
    value = argv[at + 1]
    del argv[at:at + 2]
    return value


def _patch_preview(kind: str, path: str) -> None:
    from step_preview import StepPreview

    if kind == "generate":
        from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21 as model
    else:
        from mflux.models.qwen21.variants.edit.qwen_image_21_edit import QwenImage21Edit as model
    original_init = model.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.callbacks.register(StepPreview(path))

    model.__init__ = init


def _with_flags(kind: str, argv: list[str]) -> list[str]:
    extra: list[str] = []
    if "--low-ram" not in argv:
        extra.append("--low-ram")
    if "--vae-tile-size" not in argv:
        extra += ["--vae-tile-size", str(DECODE_TILE_PX)]
    if os.environ.get("LOWRAM_CACHE_GB") and "--mlx-cache-limit-gb" not in argv:
        extra += ["--mlx-cache-limit-gb", os.environ["LOWRAM_CACHE_GB"]]
    return argv + extra


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "encode":
        return encode_picture(*sys.argv[2:])
    if len(sys.argv) < 2 or sys.argv[1] not in ("generate", "edit"):
        print(__doc__)
        return 2
    kind, rest = sys.argv[1], sys.argv[2:]
    quick, source, start = _taken(rest, "--quick-lora"), _taken(rest, "--continue-from"), _taken(rest, "--start-step")
    if kind == "generate":
        from mflux.models.qwen21.cli.qwen21_generate import main as cli_main
    else:
        from mflux.models.qwen21.cli.qwen21_edit_generate import main as cli_main
    if os.environ.get("LOWRAM_OFF") != "1":
        (_patch_generate if kind == "generate" else _patch_edit)()
        rest = _with_flags(kind, rest)
    if quick:
        rest += _use_quick_lora(quick, kind)
    if source:
        rest += _continue_picture(source, int(start or 0), rest)
    if os.environ.get("STEP_PREVIEW"):
        _patch_preview(kind, os.environ["STEP_PREVIEW"])
    peak = _start_footprint_monitor()

    def report() -> None:
        import mlx.core as mx

        print(f"[lowram] kind={kind} footprint_peak_gib={peak[0]:.2f} mlx_peak_gib={mx.get_peak_memory() / GIB:.2f}", flush=True)

    atexit.register(report)
    sys.argv = [f"mflux-generate-qwen-2.1{'-edit' if kind == 'edit' else ''}", *rest]
    return cli_main() or 0


if __name__ == "__main__":
    raise SystemExit(main())
