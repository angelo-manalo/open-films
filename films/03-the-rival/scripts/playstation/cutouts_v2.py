"""Cut out the V2 archive props (studio shots on plain backgrounds) and prepare the archive prints.

Usage: python -I cutouts_v2.py <project root>
- C1, N1, S3: rembg (BiRefNet) on the white studio background, cleaned matte, tight crop.
- M1: the Commons file already has a transparent background; cropped only.
- K1, P5, P6: prints (photos lying on the desk), resized to 1400 px.
Writes public/img/ps/v2_<code>.png (cutouts) and public/img/ps/v2_<code>.jpg (prints),
and prints the natural sizes for theme.ts IMG.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(sys.argv[1]).resolve()
RAW = ROOT / "Raw" / "photos" / "playstation"
PUB = ROOT / "public" / "img" / "ps"
PUB.mkdir(parents=True, exist_ok=True)
MAX_SIDE = 1800
REMBG = ["C1", "N1", "S3"]
ALPHA = ["M1"]
PRINTS = ["K1", "P5", "P6"]


def clean_alpha(alpha: np.ndarray) -> np.ndarray:
    solid = alpha > 128
    lab, n = ndimage.label(solid)
    if n > 1:
        sizes = ndimage.sum(solid, lab, range(1, n + 1))
        keep = np.isin(lab, 1 + np.flatnonzero(sizes >= sizes.max() * 0.04))
        alpha = np.where(ndimage.binary_dilation(keep, iterations=6), alpha, 0)
    a = np.clip((alpha.astype(np.float32) / 255 - 0.06) / 0.88, 0, 1)
    return (a * 255).astype(np.uint8)


def finish(img: Image.Image, code: str):
    a = np.asarray(img.getchannel("A"))
    ys, xs = np.nonzero(a > 8)
    img = img.crop((max(xs.min() - 6, 0), max(ys.min() - 6, 0), min(xs.max() + 6, img.width), min(ys.max() + 6, img.height)))
    s = MAX_SIDE / max(img.size)
    if s < 1:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    img.save(PUB / f"v2_{code}.png", optimize=True)
    print(f'  "ps/v2_{code}": {{ w: {img.width}, h: {img.height} }},')


from rembg import new_session, remove  # noqa: E402

session = new_session("birefnet-general")
for code in REMBG:
    im = Image.open(RAW / f"v2_{code}.jpg").convert("RGB")
    s = 2400 / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    alpha = clean_alpha(np.asarray(remove(im, session=session, post_process_mask=False).getchannel("A")))
    out = im.convert("RGBA")
    out.putalpha(Image.fromarray(alpha))
    finish(out, code)
for code in ALPHA:
    im = Image.open(RAW / f"v2_{code}.png").convert("RGBA")
    s = 2400 / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    finish(im, code)
for code in PRINTS:
    im = Image.open(RAW / f"v2_{code}.jpg").convert("RGB")
    im.thumbnail((1400, 1400), Image.LANCZOS)
    im.save(PUB / f"v2_{code}.jpg", quality=92)
    print(f"  print v2_{code}.jpg {im.size}")
