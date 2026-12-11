"""Cut the man out of v2_K1 in pieces, so the hand and the hair get the model's whole picture. python -I matte_k.py <root>"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from rembg import new_session, remove

root = Path(sys.argv[1])
im = Image.open(root / "Raw/photos/playstation/v2_K1.jpg").convert("RGB")
out = root / "playstation-toys/data/mattes"
s = new_session("birefnet-general")
full = np.zeros((1198, 1800), np.float32)
w = np.zeros_like(full)
for x0, y0, size in [(560, 190, 420), (560, 330, 480), (520, 520, 560), (480, 600, 598), (560, 190, 900)]:
    c = im.crop((x0, y0, x0 + size, min(1198, y0 + size)))
    k = 1024 / c.width
    m = remove(c.resize((1024, round(c.height * k)), Image.LANCZOS), session=s, only_mask=True).convert("L").resize(c.size, Image.LANCZOS)
    m.save(out / f"k_{x0}_{y0}.png")
    a = np.asarray(m, np.float32) / 255
    h, wd = a.shape
    yy, xx = np.mgrid[0:h, 0:wd]
    f = np.minimum(np.minimum(xx, wd - 1 - xx) / 60, np.minimum(yy + (99 if y0 + size >= 1198 else 0), h - 1 - yy + (99 if y0 + size >= 1198 else 0)) / 60).clip(0.02, 1)
    if size > 600:
        f = f * 0.05
    full[y0 : y0 + h, x0 : x0 + wd] += a * f
    w[y0 : y0 + h, x0 : x0 + wd] += f
full = full / np.maximum(w, 1e-6)
Image.fromarray((full * 255).astype(np.uint8)).save(out / "k_matte.png")
rgb = np.asarray(im, np.float32) / 255
show = rgb * full[..., None] + np.array([0.55, 0.1, 0.5]) * (1 - full[..., None])
Image.fromarray((show[180:1198, 540:1060] * 255).astype(np.uint8)).resize((1040, 2036), Image.LANCZOS).save(out / "k_show.jpg", quality=90)
