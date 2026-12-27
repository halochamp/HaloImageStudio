#!/usr/bin/env python3
"""Low-RAM launcher for mflux's Qwen Image 2.1 CLIs (same images, much less memory).

usage: lowram.py generate|edit <the mflux CLI arguments>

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

Environment (for experiments): LOWRAM_TILE (decode tile px, default 512), LOWRAM_ENCODE_TILE
(reference encode tile px; 0 = one pass, default), LOWRAM_CACHE_GB (MLX cache cap), LOWRAM_OFF=1
runs the stock CLI untouched. STEP_PREVIEW=<file.jpg> writes the picture as it looks after every step there (step_preview.py).
A final ``[lowram]`` line reports the job's real footprint.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import sys
import threading
import time

DECODE_TILE_PX = int(os.environ.get("LOWRAM_TILE", "512"))
ENCODE_TILE_PX = int(os.environ.get("LOWRAM_ENCODE_TILE", "0"))   # 0 = mflux's own single pass (exact); see docs/NOTES.md section 18
ENCODE_OVERLAP_PX = 64
GIB = 2**30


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
    if len(sys.argv) < 2 or sys.argv[1] not in ("generate", "edit"):
        print(__doc__)
        return 2
    kind, rest = sys.argv[1], sys.argv[2:]
    if kind == "generate":
        from mflux.models.qwen21.cli.qwen21_generate import main as cli_main
    else:
        from mflux.models.qwen21.cli.qwen21_edit_generate import main as cli_main
    if os.environ.get("LOWRAM_OFF") != "1":
        (_patch_generate if kind == "generate" else _patch_edit)()
        rest = _with_flags(kind, rest)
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
