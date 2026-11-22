"""Cut-out edge quality on a synthetic picture (no GPU, no server needed): a red disc with a soft rim on a WHITE field, cut out
and put on BLACK. Failures it guards: a pale halo (old white background left in the edge pixels), a soft zone wider than a few
pixels, a hard staircase (no soft pixels at all), or damage inside the object.  Run: .venv/bin/python tests/test_cutout_edges.py"""
import base64, io, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import server

N = 512
yy, xx = np.mgrid[:N, :N]
rim = np.clip((150 - np.hypot(xx - N / 2, yy - N / 2)) / 3.0, 0, 1)            # ~3 px soft rim of a r=150 disc
field = np.ones((N, N, 3)) * 255
pic = (field * (1 - rim[..., None]) + np.array([200, 30, 30]) * rim[..., None]).astype("uint8")
name = "zz-test-cutout-src.png"; Image.fromarray(pic).save(server.OUT / name)
hard = np.hypot(xx - N / 2, yy - N / 2) < 150                                     # what SAM would hand over: a binary mask
buf = io.BytesIO(); Image.fromarray((hard * 255).astype("uint8")).save(buf, "PNG")
url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
made = []
try:
    r = server.cutout(name, url, "transparent"); made.append(r["name"])
    out = np.asarray(Image.open(server.OUT / r["name"]).convert("RGBA"), float)
    alpha = out[..., 3] / 255.0
    on_black = out[..., :3] * alpha[..., None]
    dist = np.hypot(xx - N / 2, yy - N / 2)
    ring = (alpha > 0.02) & (alpha < 0.98)
    bad = []
    soft_width = ring.sum() / (2 * np.pi * 150)
    if ring.sum() < 200: bad.append("no soft edge pixels at all (hard staircase)")
    if soft_width > 8: bad.append(f"soft edge zone is {soft_width:.1f} px wide on average (limit 8)")
    halo = on_black[ring][:, 1].mean() if ring.any() else 0                        # green channel: white leaves it high, red disc keeps it ~30
    if halo > 35: bad.append(f"pale halo: mean green of edge pixels on black = {halo:.0f} (clean: ~15, old white background left in: ~60)")
    if alpha[dist < 120].min() < 0.99: bad.append("holes inside the object")
    if alpha[dist > 175].max() > 0.01: bad.append("object leaked outside")
    print(f"soft-edge width {soft_width:.1f}px, mean green of edge on black {halo:.0f}, inside min alpha {alpha[dist < 120].min():.2f}")
finally:
    for f in [name] + made:
        for ext in (".png", ".json"):
            (server.OUT / f.replace(".png", ext)).unlink(missing_ok=True)
print("FAIL" if bad else "OK")
for b in bad: print("  -", b)
sys.exit(1 if bad else 0)
