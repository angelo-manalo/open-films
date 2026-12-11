"""The act's pictures, from the photographs in Raw/photos and the opening's own print.
Usage: python -I scripts/playstation-toys/prep.py . [man] [half] [paper] [new] [bosses] [backs] [wood] [chairs] [toy] [key]   (from the workspace root; all by default)
Writes public/img/pst/<name>. Sizes are in desk units, as the opening's print is (880 x 1512 of them)."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage as ni
from scipy.signal import fftconvolve

Image.MAX_IMAGE_PIXELS = None
R = Path(sys.argv[1]).resolve()
ONLY = set(sys.argv[2:])
RAW, RAW2 = R / "Raw/photos/playstation", R / "Raw/photos/playstation-toys"
PUB = R / "public"
OUT = PUB / "img/pst"
DATA = R / "playstation-toys/data"
OUT.mkdir(parents=True, exist_ok=True)
G = ni.gaussian_filter
rng = np.random.default_rng(7)
ease = lambda v, lo, hi: (lambda k: k * k * (3 - 2 * k))(np.clip((v - lo) / (hi - lo), 0, 1))
fl = lambda im: np.asarray(im, np.float32) / 255
u8 = lambda a: (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)


def save(name, rgb, a=None, q=None):
    im = Image.fromarray(u8(rgb if a is None else np.concatenate([rgb, a[..., None]], -1)))
    if q:
        im.save(OUT / f"{name}.jpg", quality=q, subsampling=0)
    else:
        im.save(OUT / f"{name}.png", compress_level=6)
    print(name, im.size)


def polygon(size, pts, ss=2):
    m = Image.new("L", (size[0] * ss, size[1] * ss), 0)
    ImageDraw.Draw(m).polygon([(x * ss, y * ss) for x, y in pts], fill=255)
    return fl(m.resize(size, Image.BOX))


def own_edge(rgb, a, deep=2.5):
    """What's on the outline takes the colour from inside it: nothing of the old background is left there."""
    sure = ni.binary_erosion(a > 0.97, iterations=max(1, int(deep)))
    i = ni.distance_transform_edt(~sure, return_distances=False, return_indices=True)
    inner = np.stack([G(rgb[..., c], 0.8)[i[0], i[1]] for c in range(3)], -1)
    k = ease(a, 0.6, 1.0)[..., None] * ni.uniform_filter(sure.astype(np.float32), 3)[..., None]
    return rgb * k + inner * (1 - k)


def round_by(a, radius, power=0.5):
    """Which way a shape looks, rounded from its outline in: x right, y down, z to us."""
    d = np.minimum(ni.distance_transform_edt(a > 0.5) / radius, 1)
    z = G(np.sqrt(1 - (1 - d) ** 2) * radius, 0.05 * radius + 1)
    gy, gx = np.gradient(z)
    n = np.stack([-gx * power, -gy * power, np.ones_like(z)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


# ---------------------------------------------------------------------------------------------------------------- paper and ink
def fibre(h, w, seed=1, warm=(0.925, 0.913, 0.882), deep=0.03):
    """Bare paper: cloudy, with short fibres in it."""
    g = np.random.default_rng(seed)
    n = lambda s: (lambda v: v / v.std())(G(g.normal(0, 1, (h, w)).astype(np.float32), s))
    f = 0.45 * n(0.7) + 0.35 * n(2.2) + 0.3 * n(9) + 0.35 * n(45)
    lines = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(lines)
    for _ in range(int(w * h / 900)):
        x, y, t, l = g.uniform(0, w), g.uniform(0, h), g.uniform(0, 6.28), g.uniform(5, 22)
        d.line([(x, y), (x + l * np.cos(t), y + l * np.sin(t))], fill=int(g.uniform(40, 170)))
    f = f + 1.1 * (fl(lines) - 0.12)
    return np.array(warm, np.float32) * (1 + deep * f[..., None]), f


def ink(rgb, f, m, color=(0.085, 0.08, 0.078), soak=1.1, wear=0.16):
    """Letters printed on it: the edge runs along the fibres, the black is thinner where the paper stands up."""
    m = G(m, soak)
    k = ease(m + 0.075 * f / max(1e-6, np.abs(f).max()) * 3 * 0.33, 0.34, 0.66)
    k = k * (1 - wear * ease(f, 0.6, 2.2) - 0.05)
    return rgb * (1 - k[..., None]) + np.array(color, np.float32) * k[..., None]


def lettering(size, items, ss=3):
    """items: text, x, y (baseline), px, font file, spacing, anchor, how wide."""
    W, H = size
    out = Image.new("L", (W * ss, H * ss), 0)
    for text, x, y, px, font, track, anchor, wide in items:
        f = ImageFont.truetype(str(font), round(px * ss))
        w = sum(f.getlength(c) for c in text) + track * ss * (len(text) - 1)
        # drawn as a line, so its kerning stays; tracked text letter by letter
        t = Image.new("L", (int(w + px * ss), int(2 * px * ss)), 0)
        d = ImageDraw.Draw(t)
        if track:
            cx = 0.25 * px * ss
            for i, c in enumerate(text):
                d.text((cx, 1.4 * px * ss), c, font=f, fill=255, anchor="ls")
                cx += f.getlength(c) + track * ss
        else:
            d.text((0.25 * px * ss, 1.4 * px * ss), text, font=f, fill=255, anchor="ls")
            w = f.getlength(text)
        t = t.resize((max(1, int(t.width * wide)), t.height), Image.LANCZOS)
        w *= wide
        left = x * ss - 0.25 * px * ss * wide - (w if anchor == "r" else w / 2 if anchor == "m" else 0)
        out.paste(255, (int(left), int(y * ss - 1.4 * px * ss)), t)
    return fl(out.resize(size, Image.BOX))


# ---------------------------------------------------------------------------------------------------------------- tears
SCAN = dict(across=473, along=2560, mid=246)
CREAM = np.array([0.96, 0.875, 0.73], np.float32)


def tear(h, w, res, side, stock, mid, k, slide):
    """One half's shape, its printed face and the light on its core (src/gl/torn.tsx `tear`, which the opening's print went through).
    mid: where it's torn, units from the left, a number or one for each row."""
    scan = fl(Image.open(PUB / f"stocks/{stock}.png").convert("RGB"))
    n = 0 if side == "left" else 1
    rows = (n + slide) * SCAN["along"] + (np.arange(h) + 0.5) / res / k
    mid = np.broadcast_to(np.asarray(mid, np.float32), (h,))
    cols = ((np.arange(w)[None] + 0.5) / res - mid[:, None]) / k + SCAN["mid"]
    yy = np.broadcast_to(rows[:, None], cols.shape)
    ch = [ni.map_coordinates(scan[..., c], [yy - 0.5, np.clip(cols, 0, SCAN["across"] - 1)], order=1, mode="nearest") for c in range(3)]
    if side == "left":
        here = np.where(cols < 2, 1, np.where(cols > SCAN["across"] - 2, 0, ch[0]))
        face = np.where(cols < 2, 1, np.where(cols > SCAN["across"] - 2, 0, ch[1]))
        light = 0.26 + 0.68 * np.maximum(0, ch[2] - 0.08) ** 0.9
    else:
        here = np.where(cols < 2, 0, np.where(cols > SCAN["across"] - 2, 1, ch[0]))
        left = ni.map_coordinates(scan[..., 1], [yy - 0.5 - SCAN["along"], np.clip(cols, 0, SCAN["across"] - 1)], order=1, mode="nearest")
        face = 1 - np.where(cols < 2, 1, np.where(cols > SCAN["across"] - 2, 0, left))
        light = np.full_like(here, 0.96)
    return here, np.clip(face, 0, 1), light


def fibrous(light):
    """The core is paper: fibres, some of them standing up."""
    g = np.random.default_rng(5)
    n = lambda s: (lambda v: v / v.std())(G(g.normal(0, 1, light.shape).astype(np.float32), s))
    return light * (1 + 0.05 * n(1) + 0.06 * n(3) + 0.04 * n(10))


def on(rgb, t):
    here, face, light = t
    light = fibrous(light)
    return rgb * face[..., None] + CREAM * light[..., None] * (1 - face[..., None]), here


PRINT = dict(w=880, h=1512, border=34)
PRINT_WHITE = np.array([0xF1, 0xEC, 0xE2], np.float32) / 255
RES = 2160 / (880 - 68)
HALF_W = 560  # units of the print the left half's picture has


def clean_print():
    a = fl(Image.open(DATA / "print/print_hi.png").convert("RGB"))
    # the specks the film's own finish put on it at this size
    near = np.stack([ni.median_filter(a[..., c], 13) for c in range(3)], -1)
    flat = ni.maximum_filter(np.abs(ni.median_filter(a[..., 1], 25) - near[..., 1]), 15) < 0.02
    speck = ni.binary_dilation((np.abs(a - near).max(-1) > 0.012) & flat, iterations=2)
    return np.where(speck[..., None], near + rng.normal(0, 0.004, a.shape[:2])[..., None], a)


def strong_play(p, by=(0.86, 0.5, 0.5)):
    """The lamp in the opening burnt the red "Play" out to a pink. By day it's the red it was printed: the same letters, more of them."""
    x0, y0, x1, y1 = [round(v * RES) for v in (300, 690, 560, 800)]
    r = p[y0:y1, x0:x1]
    bg = np.stack([ni.percentile_filter(r[..., c], 80, 61) for c in range(3)], -1)
    ink_ = np.clip((bg - r)[..., 1] / bg[..., 1], 0, 1)
    k = ease(ink_, 0.05, 0.2) * ease((bg - r)[..., 2] / bg[..., 2], 0.04, 0.16) * (r[..., 0] > 0.62)
    k = G(k, 0.6)[..., None]
    f = np.minimum(1, np.minimum.reduce([ease(np.arange(y1 - y0), 0, 30)[:, None], ease(y1 - y0 - np.arange(y1 - y0), 0, 30)[:, None]]))[..., None]
    p[y0:y1, x0:x1] = r * (1 - k * f) + r * np.array(by) * k * f
    return p


def half():
    W, H = round(PRINT["w"] * RES), round(PRINT["h"] * RES)
    b = round(PRINT["border"] * RES)
    p = np.ones((H, W, 3), np.float32) * PRINT_WHITE
    im = clean_print()[: H - 2 * b, : W - 2 * b]
    p[b : b + im.shape[0], b : b + im.shape[1]] = im
    w = round(HALF_W * RES)
    p = strong_play(p[:, :w])
    t = tear(H, w, RES, "left", "tear-1", PRINT["w"] / 2, PRINT["w"] / 1080, 0.1)
    rgb, a = on(p, t)
    save("half", rgb, a)
    # for the end: at "Play" the core is torn off again close to the letters, so the new print's "Station" can start right behind them
    far_ = ni.distance_transform_edt(t[1] <= 0.5) / RES
    ys_ = (np.arange(H) + 0.5) / RES
    wob = (lambda v: v / v.std())(G(np.random.default_rng(14).normal(0, 1, H), 2.2 * RES))
    most = 4.6 + 0.5 * wob + 70 * ease(np.abs(ys_ - 752), 34, 70)
    t = (t[0] * ease(most[:, None] - far_, -0.5, 0.5), t[1], t[2])
    # and its letters are lit by the sun now, close up: deeper
    p = strong_play(p, (0.80, 0.52, 0.55)) ** 1.12 * 0.93
    rgb, a = on(p, t)
    save("half_end", rgb, a)
    # the second tear: above SONY, under the cartridge; what's below keeps the core
    up = lambda v: np.rot90(v, -1)  # its top to the right
    x = (np.arange(w) + 0.5) / RES
    mid = (H / RES - (34 + (612 + 0.112 * (x - 34) * 1.33) * 0.752))[:: 1]  # units from the bottom, one for each column
    low = tear(w, H, RES, "left", "tear-2", mid, 0.62, 0.22)
    top = tear(w, H, RES, "right", "tear-2", mid, 0.62, 0.22)
    r2, a2 = on(up(p), low)
    back = lambda v: np.rot90(v, 1)
    first = lambda: t
    here, face, light = first()
    light = fibrous(light)
    r_low = back(r2) * face[..., None] + CREAM * light[..., None] * (1 - face[..., None])
    save("half_low", r_low, back(a2) * here)
    r3, a3 = on(up(p), top)
    r_top = back(r3) * face[..., None] + CREAM * light[..., None] * (1 - face[..., None])
    a_top = back(a3) * here
    keep = round(760 * RES)
    save("half_top", r_top[:keep], a_top[:keep])
    strips(r_low.astype(np.float32), (back(a2) * here).astype(np.float32))
    # its back: bare paper, seen from behind, with the clipping pasted on
    bp, f = fibre(H, w, 3, (0.90, 0.885, 0.85), 0.022)
    ys = np.linspace(0, 1, H)[:, None]
    bp = bp * (1 - 0.05 * G(rng.normal(0, 1, (H, w)), 90)[..., None] * 60)
    ab = a[:, ::-1]
    rim = np.exp(-(ni.distance_transform_edt(ab > 0.5) / 7) ** 2)[..., None]
    bp = bp * (1 - 0.16 * rim)
    bp = bp * (1 - 0.30 * made_by(w, H, RES, 32, 19, 1800, 14, 150)[..., None])
    c, ca = clipping()
    ch, cw = ca.shape
    off = w - round((PRINT["w"] / 2) * RES)  # the half's own width is 440 of these 560
    x0, y0 = off + round(50 * RES), round(396 * RES)
    sh = np.zeros((H, w), np.float32)
    sh[y0 : y0 + ch, x0 : x0 + cw] = ca
    # glued in its middle: its rim stands off the print a little. The sun's from the left and from this side of the table
    for s, dx, dy, o in ((2.0, 2, -2, 0.55), (7, 9, -9, 0.42), (16, 16, -15, 0.2)):
        bp = bp * (1 - o * ni.shift(G(sh, s), (dy, dx), order=1)[..., None] * (1 - sh[..., None]))
    reg = bp[y0 : y0 + ch, x0 : x0 + cw]
    bp[y0 : y0 + ch, x0 : x0 + cw] = reg * (1 - ca[..., None]) + c * ca[..., None]
    save("half_back", bp, ab)


# what's left of the half is torn twice more, over "Play" and under it: x, then where (units of the print)
OVER, UNDER = ([0, 240, 331, 420], [616, 676, 699, 723]), ([0, 240, 331, 420], [702, 726, 744, 773])


def strips(r, a):
    """The strip with the name keeps the core on both its edges; what's torn off it lies over that core until it goes."""
    H, w = a.shape
    x = (np.arange(w) + 0.5) / RES
    wob = lambda s_, seed: (lambda v: v / v.std())(G(np.random.default_rng(seed).normal(0, 1, w), s_ * RES))

    def along(turn, goal, side, stock, at):
        """One side of a tear across it, its own small bites kept, where it wanders off not."""
        goal = np.rot90(goal[None], turn)[:, 0] if turn < 0 else goal[::-1]
        first = tear(w, H, RES, "left", stock, goal, 0.4, at)
        fix = G(goal - (first[1] > 0.5).sum(1) / RES, 5 * RES)
        here, face, light = tear(w, H, RES, side, stock, goal + fix, 0.4, at)
        light = fibrous(light)
        return [np.rot90(v, -turn) for v in (here, face, light)]

    def cut(*sides):
        rgb, al = r, a
        for here, face, light in sides:
            rgb = rgb * face[..., None] + CREAM * light[..., None] * (1 - face[..., None])
            al = al * here
        return rgb, al

    over = np.interp(x, *OVER) + 1.6 * wob(26, 3) + 0.7 * wob(7, 4)
    under = np.interp(x, *UNDER) + 1.6 * wob(30, 5) + 0.7 * wob(8, 6)
    A, B = (-1, H / RES - over), (1, under)  # turned so that what's over the one and under the other lies on the right
    # the strip is short, and torn at its far end too: with the print's straight white margin on it, it's a lit slot in the new machine's lid
    far = 168 + 0.42 * ((np.arange(H) + 0.5) / RES - 690)
    goal = w / RES - far
    for _ in range(2):  # where the scan wanders off, not
        c = tear(H, w, RES, "left", "tear-3", goal, 0.4, -0.45)  # so that the strip's rows are inside the scan
        goal = goal + G(w / RES - far - (c[1] > 0.5).sum(1) / RES, 12 * RES)
    C = [v[:, ::-1] for v in c]
    C[2] = fibrous(C[2])
    for name, sides, y0, y1 in (("half_sony", [(*A, "right", "tear-2", 0.46)], 470, 760), ("half_name", [(*A, "left", "tear-2", 0.46), (*B, "left", "tear-3", 0.3)], 580, 800), ("half_rest", [(*B, "right", "tear-3", 0.3)], 670, 1512), ("half_under", [(*A, "left", "tear-2", 0.46)], 580, 1512)):
        rgb, al = cut(*(along(*s) for s in sides), *([C] if name == "half_name" else []))
        if name in ("half_name", "half_under"):  # no core in the way of the new machine's mark and its "S"
            yy, xx = np.mgrid[0:H, 0:w] / RES
            al = al * (1 - ease(xx, 372, 392) * ease(over[None] - 4.5 + 0.8 * wob(3, 8)[None] - yy, -0.5, 0.5))
            al = al * np.maximum(ease(410 + 0.8 * wob(3, 9)[:1] - xx, -0.5, 0.5), (yy > under[None]) * (name == "half_under"))
        save(name, rgb[round(y0 * RES) : round(y1 * RES)], al[round(y0 * RES) : round(y1 * RES)])


WIN = Path("C:/Windows/Fonts")
FONTS = PUB / "fonts"


def clipping():
    """The New York Times' own headline of June 3, 1991, set by us and torn out close round it."""
    u = RES
    w, h = round(384 * u), round(340 * u)
    base, f = fibre(h, w, 11, (0.70, 0.67, 0.60), 0.05)
    g = np.random.default_rng(12)
    n = lambda s_: (lambda v: v / v.std())(G(g.normal(0, 1, (h, w)).astype(np.float32), s_))
    base = base * (1 + 0.022 * n(1.1) + 0.02 * n(3.5) + 0.016 * n(30))[..., None]
    # cheap newsprint: wood specks in it, and the press's grey all over
    speck = np.clip(n(1.3) - 3.1, 0, 1)
    base = base * (1 - 0.3 * speck[..., None])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    q = 2 * np.pi / (2.5 * u) * np.sqrt(0.5)
    dots = np.cos((xx + yy) * q) * np.cos((xx - yy) * q)
    base = base * (1 - 0.075 * ease(dots + 0.25 * n(2), 0.45, 0.95))[..., None]
    serif = WIN / "georgiab.ttf"
    items = [("THE NEW YORK TIMES, MONDAY, JUNE 3, 1991", 192 * u, 54 * u, 11.6 * u, serif, 0.3 * u, "m", 0.88)]
    for i, line in enumerate(["Nintendo-Philips", "Deal Is a Slap", "at Sony"]):
        items.append((line, 41 * u, (132 + 68 * i) * u, 63 * u, serif, 0, "l", 0.54))
    m = np.maximum(lettering((w, h), items[1:]), np.clip(1.9 * G(lettering((w, h), items[:1]), 0.9), 0, 1))  # small type fills in, it doesn't break up
    d = Image.new("L", (w, h), 0)
    r = ImageDraw.Draw(d)
    r.rectangle([0, 65 * u, w, 66.6 * u], fill=255)  # the page's own rules, torn through with it
    r.rectangle([0, 37 * u, w, 37.8 * u], fill=255)
    r.rectangle([41 * u, 296 * u, 111 * u, 297.2 * u], fill=255)
    rgb = ink(base, f, np.maximum(m, fl(d)), (0.115, 0.108, 0.105), 1.4, 0.24)
    # torn out by hand: the same scanned tears as the print's, thinner, as newsprint is
    wob = lambda n_, s_, seed: (lambda v: v / v.std())(G(np.random.default_rng(seed).normal(0, 1, n_), s_))
    U, V = w / u, h / u

    def edge(H_, W_, goal, stock, at):
        """One side of it, torn along goal (units): the scan's own small bites stay, where it wanders off doesn't."""
        first = tear(H_, W_, u, "left", stock, goal, 0.3, at)
        is_ = (first[1] > 0.5).sum(1) / u
        return tear(H_, W_, u, "left", stock, goal + G(goal - is_, 5 * u), 0.3, at)

    right = edge(h, w, U - 27 + 2.6 * wob(h, 150, 1) + 1.1 * wob(h, 34, 2), "tear-1", 0.05)
    left = [v[:, ::-1] for v in edge(h, w, U - 27 + 2.4 * wob(h, 160, 3) + 1.1 * wob(h, 30, 4), "tear-3", 0.2)]
    low = [np.rot90(v, -1) for v in edge(w, h, V - 25 + np.linspace(-7, 6, w) + 2.6 * wob(w, 170, 5) + 1.2 * wob(w, 36, 6), "tear-2", 0.1)]
    up = [np.rot90(v, 1) for v in edge(w, h, V - 22 + 2.2 * wob(w, 180, 7) + 1.1 * wob(w, 30, 8), "tear-1", 0.5)]
    here, face, light = np.ones((h, w), np.float32), np.ones((h, w), np.float32), np.ones((h, w), np.float32)
    for t in (right, left, low, up):
        here, face, light = here * t[0], face * t[1], np.minimum(light, np.where(t[1] < 0.9, t[2], 1))
    rim = np.array([0.93, 0.905, 0.85]) * (0.8 + 0.2 * fibrous(light))[..., None]
    rgb = rgb * face[..., None] + rim * (1 - face[..., None])
    # folded once, across
    cr = np.exp(-(((yy - 0.02 * xx - 150 * u) / 2.4) ** 2))[..., None]
    rgb = rgb * (1 - 0.13 * cr) + 0.04 * np.roll(cr, 4, 0)
    return rgb.astype(np.float32), here.astype(np.float32)


def paper():
    """JUNE 1992 on a sheet, and KEN KUTARAGI on a folded card."""
    s = 1.9
    w, h = round(1000 * s), round(1300 * s)
    rgb, f = fibre(h, w, 21, (0.925, 0.91, 0.872), 0.022)
    m = lettering((w, h), [
        ("BOARD OF DIRECTORS", 500 * s, 452 * s, 48 * s, FONTS / "CourierPrime-Bold.ttf", 4 * s, "m", 1),
        ("JUNE 1992", 500 * s, 812 * s, 340 * s, FONTS / "BebasNeue-Regular.ttf", 8 * s, "m", 0.7),
    ])
    d = Image.new("L", (w, h), 0)
    ImageDraw.Draw(d).rectangle([104 * s, 500 * s, w - 104 * s, 505 * s], fill=255)
    save("june", ink(rgb, f, np.maximum(m, fl(d)), soak=1.3), q=93)
    w, h = round(1180 * s), round(330 * s)
    rgb, f = fibre(h, w, 31, (0.93, 0.918, 0.885), 0.018)
    m = lettering((w, h), [("KEN KUTARAGI", 590 * s, 256 * s, 250 * s, FONTS / "BebasNeue-Regular.ttf", 3 * s, "m", 0.93)])
    save("card", ink(rgb, f, m, soak=1.3), q=93)
    rgb, f = fibre(900, 1200, 41, (0.90, 0.885, 0.85), 0.022)
    save("back", rgb, q=92)


# ---------------------------------------------------------------------------------------------------------------- the new machine
# v2_C1, px. Its name lies at 17 degrees, the old one's at 20: it's turned by the difference. WORD: where its P begins, on the baseline;
# AT: where that is in the print. The whole machine's in it, and half its pad: what came in the box in 1994.
NEW = dict(w=3200, h=2000, border=56, foot=206, res=1.5, k=0.715, turn=3.0, word=(3187, 1098), at=(1520, 850))


def new():
    """A print of the new machine under a lamp of its own. The strip with the old "Play" comes to lie where its own "Play" is."""
    im = Image.open(RAW / "v2_C1.jpg").convert("RGB")
    # its own "Play" is never seen: while the print comes, the strip isn't there yet
    r = fl(im)
    x0, y0, x1, y1 = 3060, 1050, 3340, 1170
    c = r[y0:y1, x0:x1]
    gone = polygon((x1 - x0, y1 - y0), [(x - x0, y - y0) for x, y in ((3176, 1072), (3206, 1064), (3262, 1086), (3313, 1102), (3308.5, 1114), (3293, 1123), (3272, 1140), (3250, 1140), (3176, 1110))]) > 0.5
    i = ni.distance_transform_edt(gone, return_distances=False, return_indices=True)
    smooth = np.stack([G(c[..., n][i[0], i[1]], 9) for n in range(3)], -1)
    k = G(gone.astype(np.float32), 1)[..., None]
    r[y0:y1, x0:x1] = c * (1 - k) + (smooth + 0.006 * rng.normal(0, 1, gone.shape)[..., None]) * k
    im = Image.fromarray(u8(r))
    W, H = round(NEW["w"] * NEW["res"]), round(NEW["h"] * NEW["res"])
    s = NEW["k"] * NEW["res"]  # px of the print a px of the photo
    t = np.radians(NEW["turn"])
    ax, ay = [v * NEW["res"] for v in NEW["at"]]
    c, n = np.cos(t) / s, np.sin(t) / s
    m = (c, n, NEW["word"][0] - c * ax - n * ay, -n, c, NEW["word"][1] + n * ax - c * ay)
    r = fl(im.transform((W, H), Image.AFFINE, m, Image.BICUBIC, fillcolor=(255, 255, 255)))
    # the white it was photographed on, between the cable and the machine too
    white = r.mean(-1) > 0.975
    lab, n = ni.label(white)
    size = ni.sum_labels(white, lab, np.arange(n + 1))
    out = ni.binary_opening(size[lab] * white > 260, iterations=1)
    a = 1 - G(out.astype(np.float32), 1.2)
    lin = own_edge(r, a) ** 2.2
    yy, xx = np.mgrid[0:H, 0:W] / NEW["res"]
    ox, oy = NEW["at"]
    xx, yy = xx - ox, yy - oy
    # a lamp from over its left shoulder, on the lid and the name; its sides and its back fall off, and nothing of it is lost
    lamp = 0.15 + 0.40 * np.exp(-(((xx - 160) / 1050) ** 2 + ((yy + 60) / 760) ** 2))
    lin = (lin * lamp[..., None] * np.array([1.0, 0.985, 0.95])) ** 1.12
    # where it stands: the same dark as in the old print
    floor = np.array([0.052, 0.05, 0.047]) * (0.9 * np.exp(-(((xx - 100) / 1500) ** 2 + ((yy - 560) / 620) ** 2)))[..., None] + 0.0015
    shade = np.maximum(0.85 * G(ni.shift(a, (40, 26), order=1), 24), G(ni.shift(a, (9, 5), order=1), 6))
    floor = floor * (1 - 0.88 * shade)[..., None]
    pic = np.clip(lin * a[..., None] + floor * (1 - a[..., None]), 0, 1) ** (1 / 2.2)
    b = round(NEW["border"] * NEW["res"])
    p = np.ones((H, W, 3), np.float32) * np.array([0.945, 0.937, 0.915])
    foot = round(NEW["foot"] * NEW["res"])
    p[b:-foot, b:-b] = pic[b:-foot, b:-b]
    # a wide margin at its foot, as a press print has, with when it came out: in Japan on 3 December
    u = NEW["res"]
    m = lettering((W, H), [("DECEMBER 1994", 985 * u, (NEW["h"] - 48) * u, 158 * u, FONTS / "BebasNeue-Regular.ttf", 5 * u, "l", 0.85)])
    save("new", ink(p, G(rng.normal(0, 1, (H, W)).astype(np.float32), 1.1), m, soak=1.2), q=94)


def bosses():
    """The prints at the bosses' places: the same machine, as the old photographs have it, and its pad."""
    P5, P6, S3 = [Image.open(RAW / f"v2_{n}.jpg").convert("RGB") for n in ("P5", "P6", "S3")]
    w, h, b = 900, 680, 30


    # the whole machine, alone in a pool of lamp light
    iw, ih = w - 2 * b, h - 2 * b
    p = np.ones((h, w, 3), np.float32) * PRINT_WHITE
    yy, xx = np.mgrid[0:ih, 0:iw]
    pool = np.exp(-(((xx - 380) / 430) ** 2) - ((yy - 430) / 210) ** 2) * ease(yy, 150, 330) + 0.25 * np.exp(-(((xx - 420) / 460) ** 2) - ((yy - 120) / 260) ** 2)
    pic = (np.array([0.135, 0.105, 0.088]) * pool[..., None] + 0.0015).astype(np.float32)
    k = 0.268
    over = []
    for n in ("toy", "toy_cart"):
        t = Image.open(OUT / f"{n}.png")
        t = t.resize((round(t.width * k), round(t.height * k)), Image.LANCZOS)
        f = Image.new("RGBA", (iw, ih))
        f.paste(t, (92, 92))
        over.append(fl(f))
    shade = np.maximum(G(ni.shift(over[0][..., 3], (16, 22), order=1), 12), 0.9 * G(ni.shift(over[0][..., 3], (5, 3), order=1), 4))
    pic = pic * (1 - 0.92 * shade * ease(yy, 200, 300))[..., None]
    fall = (np.exp(-(((xx - 330) / 520) ** 2) - ((yy - 230) / 330) ** 2) * 0.98)[..., None]
    for f in over:
        pic = pic * (1 - f[..., 3:]) + f[..., :3] ** 2.2 * f[..., 3:] * fall * np.array([1.0, 0.95, 0.86])
    p[b:-b, b:-b] = np.clip(pic, 0, 1) ** (1 / 2.2)
    save("b1", p, q=92)
    for n, (im, box, lift) in {"b2": (P6, (1040, 1640, 4260, 3800), 0.8), "b3": (P5, (2000, 60, 4700, 1880), 0.9), "b4": (S3, (240, 190, 3880, 2650), 0.74)}.items():
        c = im.crop(box)
        iw, ih = w - 2 * b, h - 2 * b
        k = max(iw / c.width, ih / c.height)
        c = c.resize((round(c.width * k), round(c.height * k)), Image.LANCZOS)
        x, y = (c.width - iw) // 2, (c.height - ih) // 2
        p = np.ones((h, w, 3), np.float32) * PRINT_WHITE
        p[b:-b, b:-b] = np.clip(fl(c.crop((x, y, x + iw, y + ih))) * lift, 0, 1) ** 1.12
        save(n, p, q=92)


BACK = 1.5  # px a unit of a print's back


def made_by(w, h, res, rot, px, size=1300, rows=9, step=168):
    """What Kodak printed all over the back of its papers, about 1972 to the early 1990s."""
    f = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", round(px * res))
    im = Image.new("L", (round(size * res),) * 2, 0)
    d = ImageDraw.Draw(im)
    for i in range(-1, rows):
        for j in range(3):
            d.text((round((j * 30 * px + (i % 2) * 15 * px - 180) * res), round((i * step + 60) * res)), "THIS PAPER MANUFACTURED BY KODAK", font=f, fill=255)
    im = im.rotate(rot, Image.BICUBIC)
    x, y = (im.width - w) // 2, (im.height - h) // 2
    return G(fl(im.crop((x, y, x + w, y + h))), 0.5)


class Back:
    """The back of a print, 900 x 680 units: old paper, and what's been done to it. Ink soaks in, rubber prints unevenly, wax skips."""

    def __init__(self, seed, tone, deep=0.02):
        self.w, self.h = round(900 * BACK), round(680 * BACK)
        self.g = np.random.default_rng(seed)
        self.rgb, self.f = fibre(self.h, self.w, seed, tone, deep)
        self.yy, self.xx = np.mgrid[0 : self.h, 0 : self.w] / BACK
        n = self.noise
        self.rgb = self.rgb * (1 - 0.03 * n(160) - 0.016 * n(40))[..., None]
        # a year of hands: greyer towards its edges
        d = np.minimum(np.minimum(self.xx, 900 - self.xx), np.minimum(self.yy, 680 - self.yy))
        e = np.clip(0.6 * np.exp(-d / 40) * (1 + 0.5 * np.tanh(n(50))) + 0.7 * np.exp(-d / 4), 0, 1)[..., None]
        self.rgb = self.rgb * (1 - e * np.array([0.085, 0.095, 0.115]))

    def noise(self, s):
        v = G(self.g.normal(0, 1, (self.h, self.w)).astype(np.float32), s * BACK, mode="nearest")
        return v / v.std()

    def lay(self, m, color, how=0.9):
        self.rgb = self.rgb * (1 - how * m[..., None]) + np.array(color, np.float32) * how * m[..., None]

    def turned(self, m, at, rot):
        """A mask drawn upright, its middle at a point, turned."""
        im = Image.fromarray(u8(m)).rotate(rot, Image.BICUBIC, expand=True)
        out = Image.new("L", (self.w, self.h), 0)
        out.paste(im, (round(at[0] * BACK - im.width / 2), round(at[1] * BACK - im.height / 2)))
        return fl(out)

    def rubber(self, draw, size, at, rot, color, how=0.8):
        """A rubber stamp: draw(d, u) on a sheet of `size` units, 4 px each."""
        im = Image.new("L", [round(v * 4) for v in size], 0)
        draw(ImageDraw.Draw(im), 4)
        m = fl(im.resize([round(v * BACK) for v in size], Image.LANCZOS))
        m = G(self.turned(m, at, rot), 0.7)
        # pressed harder on one side; where the paper's low it takes none; the ink runs to the edges
        lean = 0.86 + 0.14 * np.sin((self.xx - at[0]) / size[0] * 2.4 + self.g.uniform(0, 6))
        wear = ease(0.55 * self.noise(0.8) + 0.5 * self.noise(5) + 0.35 * self.noise(22), -1.9, -0.5)
        self.lay(m * lean * wear * (0.8 + 0.2 * ease(m - G(m, 3), 0, 0.35)), color, how)

    def wax(self, lines, color, wide=5.5, how=0.8):
        """A grease pencil: it skips on the paper's low places, and no line is ruled."""
        im = Image.new("L", (self.w * 2, self.h * 2), 0)
        d = ImageDraw.Draw(im)
        for pts in lines:
            p = np.array(pts, np.float32)
            t = np.linspace(0, len(p) - 1, 40 * (len(p) - 1) + 1)
            q = np.stack([np.interp(t, np.arange(len(p)), p[:, i]) for i in (0, 1)], -1)
            q = q + G(self.g.normal(0, 1, q.shape), (9, 0)) * 3.2
            for a, b, k in zip(q[:-1], q[1:], self.g.uniform(0.8, 1.15, len(q))):
                d.line([tuple(a * 2 * BACK), tuple(b * 2 * BACK)], fill=255, width=round(wide * k * 2 * BACK))
        m = G(fl(im.resize((self.w, self.h), Image.BOX)), 0.8)
        self.lay(m * ease(self.noise(0.9) + 0.4 * self.noise(3), -1.1, 0.5), color, how)

    def hand(self, text, at, px, rot, color, how=0.75):
        """Written by hand, in pencil or wax."""
        f = ImageFont.truetype(str(WIN / "Inkfree.ttf"), round(px * BACK))
        im = Image.new("L", (round(f.getlength(text) + px * BACK), round(1.7 * px * BACK)), 0)
        ImageDraw.Draw(im).text((0.4 * px * BACK, 0.2 * px * BACK), text, font=f, fill=255, stroke_width=max(1, round(px / 34)), stroke_fill=255)
        m = G(self.turned(fl(im), at, rot), 0.7)
        self.lay(m * ease(self.noise(0.9) + 0.4 * self.noise(3), -1.3, 0.3), color, how)

    def made_by(self, rot=32, px=27):
        self.lay(made_by(self.w, self.h, BACK, rot, px), (0.24, 0.245, 0.26), 0.5)

    def slip(self, lines, at, rot, size, tone=(0.74, 0.715, 0.64), px=48):
        """A typed slip, stuck on: its own older paper, its glue come through."""
        w, h = round(size[0] * BACK), round(size[1] * BACK)
        c, f = fibre(h, w, int(at[0]), tone, 0.03)
        m = lettering((w, h), [(t, 26 * BACK, (1.45 + 1.22 * i) * px * BACK, px * BACK, FONTS / "CourierPrime-Bold.ttf", 0.02 * px * BACK, "l", 1) for i, t in enumerate(lines)])
        c = ink(c, f, m, (0.08, 0.075, 0.07), 1.0, 0.25)
        yy, xx = np.mgrid[0:h, 0:w]
        glue = np.exp(-(((np.minimum(xx, w - xx) - 13 * BACK) / (7 * BACK)) ** 2))
        c = c * (1 - 0.09 * glue * np.array([0.6, 1, 1.6])[:, None, None]).transpose(1, 2, 0)
        full = np.ones((h, w), np.float32)
        a = self.turned(full, at, rot)
        big = np.stack([self.turned(c[..., i], at, rot) for i in range(3)], -1)
        for s_, dx, dy, o in ((1.2, 1, 1, 0.5), (5, 3, 4, 0.3)):
            self.rgb = self.rgb * (1 - o * ni.shift(G(a, s_ * BACK), (dy, dx), order=1)[..., None] * (1 - a[..., None]))
        k = ease(a, 0.4, 0.9)[..., None]
        self.rgb = self.rgb * (1 - k) + big / np.maximum(a, 0.4)[..., None] * k

    def tape(self, at, rot, size):
        """Sticky tape gone yellow, or only where it was."""
        w, h = size
        im = Image.new("L", (round(w * 2 * BACK), round(h * 2 * BACK)), 255)
        d = ImageDraw.Draw(im)
        for side in (0, 1):  # the teeth it was cut with
            for i in range(0, round(h / 5) + 1):
                x = 0 if side == 0 else im.width
                d.polygon([(x, (i * 5 - 2.5) * 2 * BACK), (x + (1 if side == 0 else -1) * 5 * BACK, i * 5 * 2 * BACK), (x, (i * 5 + 2.5) * 2 * BACK)], fill=0)
        m = self.turned(fl(im.resize((round(w * BACK), round(h * BACK)), Image.BOX)), at, rot)
        edge = np.clip(m - G(m, 4 * BACK), 0, 1)
        self.rgb = self.rgb * (1 - m[..., None] * np.array([0.08, 0.125, 0.23]) * (0.9 + 0.12 * self.noise(9))[..., None]) * (1 - 0.2 * edge[..., None])

    def steps(self, at, rot, size, secs):
        """The printer's test strip, stuck on: the same grey, longer and longer under the lamp, and how long."""
        w, h = round(size[0] * BACK), round(size[1] * BACK)
        i = np.minimum((np.arange(w) / w * len(secs)).astype(int), len(secs) - 1)
        v = np.array([0.74, 0.60, 0.43, 0.27, 0.15, 0.08])[i]
        c = np.broadcast_to(v[None, :, None] * np.array([1.0, 0.985, 0.95]), (h, w, 3)).astype(np.float32)
        c = c * (1 + 0.02 * self.g.normal(0, 1, (h, w, 1)))
        a = self.turned(np.ones((h, w), np.float32), at, rot)
        big = np.stack([self.turned(np.clip(c[..., n], 0, 1), at, rot) for n in range(3)], -1)
        for s_, dx, dy, o in ((1.2, 1, 1, 0.5), (5, 3, 4, 0.3)):
            self.rgb = self.rgb * (1 - o * ni.shift(G(a, s_ * BACK), (dy, dx), order=1)[..., None] * (1 - a[..., None]))
        k = ease(a, 0.4, 0.9)[..., None]
        self.rgb = self.rgb * (1 - k) + big / np.maximum(a, 0.4)[..., None] * k
        c_, s_ = np.cos(np.radians(rot)), np.sin(np.radians(rot))
        for n, t in enumerate(secs):
            x, y = (n + 0.5) / len(secs) * size[0] - size[0] / 2, size[1] / 2 + 50
            self.hand(str(t), (at[0] + x * c_ + y * s_, at[1] - x * s_ + y * c_), 74, rot, PENCIL, 0.8)

    def ring(self, at, r):
        """Where a cup stood."""
        d = np.hypot(self.xx - at[0], self.yy - at[1]) + 1.4 * self.noise(16)
        a = np.arctan2(self.yy - at[1], self.xx - at[0])
        m = (np.exp(-(((d - r) / 2.6) ** 2)) + 0.4 * np.exp(-(((d - r + 7) / 6) ** 2)) + 0.12 * (d < r)) * (0.62 + 0.38 * np.sin(a * 1.0 + 1.2))
        self.rgb = self.rgb * (1 - 0.42 * np.clip(m, 0, 1)[..., None] * np.array([0.55, 0.8, 1.1]))

    def clip_(self, at, rot):
        """A paper clip's rust."""
        im = Image.new("L", (round(60 * 4), round(150 * 4)), 0)
        d = ImageDraw.Draw(im)
        for box in ((10, 8, 46, 140), (17, 24, 39, 128)):
            d.rounded_rectangle([v * 4 for v in box], radius=16 * 4, outline=255, width=13)
        m = self.turned(fl(im.resize((round(60 * BACK), round(150 * BACK)), Image.LANCZOS)), at, rot)
        m = (0.8 * G(m, 1) + 0.9 * G(m, 4 * BACK)) * ease(self.noise(4), -1.2, 0.8)
        self.lay(np.clip(m, 0, 1), (0.42, 0.24, 0.12), 0.7)

    def crease(self, a, b, deep=0.12):
        a, b = np.array(a, np.float32), np.array(b, np.float32)
        u = (b - a) / np.hypot(*(b - a))
        px, py = self.xx - a[0], self.yy - a[1]
        off, along = px * -u[1] + py * u[0] + 1.6 * self.noise(40), px * u[0] + py * u[1]
        on_ = ease(along, 0, 30) * (1 - ease(along, np.hypot(*(b - a)) - 60, np.hypot(*(b - a))))
        self.rgb = self.rgb * (1 - on_ * deep * np.exp(-((off / 1.4) ** 2)) + on_ * 0.6 * deep * np.exp(-(((off - 3) / 2) ** 2)))[..., None]

    def save(self, name, over=False):
        r = self.rgb[::-1, ::-1] if over else self.rgb
        save(name, r, q=92)


RED, BLUE, VIOLET, WAX, PENCIL = (0.47, 0.06, 0.045), (0.075, 0.12, 0.29), (0.22, 0.11, 0.30), (0.04, 0.13, 0.42), (0.13, 0.13, 0.14)
GOTHIC = "C:/Windows/Fonts/YuGothB.ttc"


def seal(text, px, pad=16, line=5, track=1.12):
    """A boxed office stamp, as a stationer sells it."""
    size = (px * track * len(text) + 2 * pad, px + 2 * pad)

    def draw(d, u):
        d.rounded_rectangle([line * u / 2, line * u / 2, size[0] * u - line * u / 2, size[1] * u - line * u / 2], radius=7 * u, outline=255, width=round(line * u))
        f = ImageFont.truetype(GOTHIC, round(px * u))
        for i, c in enumerate(text):
            d.text(((pad + px * track * (i + 0.5)) * u, size[1] / 2 * u), c, font=f, fill=255, anchor="mm", stroke_width=round(0.018 * px * u), stroke_fill=255)

    return draw, size


def passed_round(d, u):
    """Who it goes round to, and a box for each one's seal. Nobody has put theirs in."""
    w, h, top = 196, 260, 74
    f = ImageFont.truetype(GOTHIC, round(50 * u))
    for i, t in enumerate(("部長", "次長", "課長", "担当")):
        x = 3 + i * w
        d.rectangle([x * u, 3 * u, (x + w) * u, (h - 3) * u], outline=255, width=round(5.5 * u))
        d.text(((x + w / 2) * u, (top / 2 + 4) * u), t, font=f, fill=255, anchor="mm")
    d.line([(3 * u, top * u), ((3 + 4 * w) * u, top * u)], fill=255, width=round(5 * u))


def backs():
    """The backs of the bosses' prints. What's on them is what's on the back of any print that has been through a lab, a studio and an office:
    whose paper it is, what's on its front, how big to print it, how long it was under the lamp, for this company only, pass it round.
    Nothing on them is from that meeting. They're darker than paper is: the sun is three times as strong as a lamp, and a white sheet in it is only white."""
    # the one that's turned over in front of us
    b = Back(61, (0.60, 0.585, 0.545))
    b.made_by(24)
    b.wax([[(112, 40), (104, 640)], [(60, 92), (850, 84)], [(806, 36), (812, 644)], [(52, 600), (852, 606)]], WAX, 8)
    b.slip(["COMPLETE UNIT,", "CARTRIDGE IN PLACE"], (455, 420), -2.2, (640, 176), px=52)
    b.hand("1", (720, 220), 190, -4, WAX, 0.85)
    b.tape((170, 70), 41, (190, 60))
    b.save("k1", over=True)
    # left, the first: not for anybody outside
    b = Back(62, (0.62, 0.55, 0.43))
    draw, size = seal("社外秘", 150, 24, 9)
    b.rubber(draw, size, (470, 190), 4, RED, 0.86)
    b.slip(["FRONT,", "DISC DRIVE CLOSED"], (400, 520), -1.6, (560, 172), (0.70, 0.69, 0.655))
    b.tape((70, 60), 44, (200, 60))
    b.clip_((820, 560), 8)
    b.save("k2")
    # right, the first: how the studio wanted it printed
    b = Back(63, (0.505, 0.51, 0.505))
    b.wax([[(96, 60), (96, 630)], [(40, 112), (860, 104)], [(802, 56), (806, 632)], [(40, 576), (862, 582)]], WAX, 10)
    b.wax([[(190, 500), (712, 496)], [(240, 460), (190, 500), (242, 534)], [(664, 456), (712, 496), (662, 532)]], WAX, 11)
    b.hand("60%", (452, 310), 270, 3, WAX, 0.88)
    b.save("k3", over=True)
    # left, the second: it's been round, and nobody's put their seal to it
    b = Back(64, (0.56, 0.575, 0.50))
    b.rubber(passed_round, (790, 260), (470, 190), 1.2, BLUE, 0.82)
    draw, size = seal("回覧", 110, 18, 7)
    b.rubber(draw, size, (200, 500), -3, RED, 0.84)
    b.slip(["CONTROLLER"], (610, 520), 1.4, (400, 110), (0.72, 0.69, 0.60))
    b.save("k4")
    # right, the second: how it was printed
    b = Back(65, (0.53, 0.52, 0.49))
    b.steps((430, 210), 2, (680, 170), (2, 4, 8, 16, 32, 64))
    b.hand("16", (640, 520), 220, -5, PENCIL, 0.8)
    b.tape((86, 600), 45, (190, 60))
    b.save("k5", over=True)
    # left, the third: somebody's cup
    b = Back(66, (0.585, 0.575, 0.55))
    b.made_by(-20)
    b.ring((610, 330), 170)
    b.tape((300, 44), 1, (300, 66))
    b.save("k6")
    # right, the third
    b = Back(67, (0.61, 0.535, 0.41))
    b.slip(["FRONT,", "DISC DRIVE CLOSED"], (400, 190), 2, (560, 172), (0.72, 0.70, 0.65))
    draw, size = seal("返却", 130, 22, 8)
    b.rubber(draw, size, (640, 510), -6, VIOLET, 0.84)
    b.save("k7", over=True)
    # the one the toy walks past
    b = Back(68, (0.575, 0.56, 0.52))
    b.slip(["FRONT,", "DISC DRIVE CLOSED"], (350, 520), -2, (560, 172), (0.70, 0.66, 0.565))
    draw, size = seal("複写禁止", 120, 20, 8)
    b.rubber(draw, size, (540, 170), 4, RED, 0.84)
    b.tape((62, 70), 42, (190, 60))
    b.save("k8")
    # the last one, far down
    b = Back(69, (0.54, 0.525, 0.48))
    b.hand("7", (640, 260), 300, 4, WAX, 0.85)
    b.wax([[(640 + 150 * np.cos(a), 250 + 165 * np.sin(a)) for a in np.linspace(0.3, 6.9, 15)]], WAX, 10)
    b.clip_((130, 130), -6)
    b.tape((820, 600), 43, (190, 60))
    b.save("k9")


def wood():
    """The table's walnut: its grain goes down the table. Shaded in the room's own light."""
    im = Image.open(RAW2 / "D4.jpg").convert("RGB").rotate(90, expand=True)
    im.crop((0, 0, 5460, 8192)).resize((4096, 6145), Image.LANCZOS).save(OUT / "wood.jpg", quality=90, subsampling=0)
    print("wood")


# ---------------------------------------------------------------------------------------------------------------- the man
HAND = [(616, 312), (620, 310.4), (623.6, 315), (624.4, 322), (626, 327.5), (633, 325.5), (640, 324), (649, 320.8), (653, 322), (654.6, 326), (652.6, 330), (645, 334.2), (656, 336.6), (664, 334.2),
        (669, 336.6), (670, 341), (667, 344.4), (660, 346.6), (646, 349.6), (655, 350.4), (662, 355.4), (664.4, 360), (662, 363.4), (656, 363.8), (648, 365), (645.6, 368.4), (650, 374), (656, 383), (661, 392),
        (663, 400), (661.4, 410), (662, 430), (632.6, 430), (633, 406), (628, 392), (620, 379), (614, 368), (613.4, 350), (611.4, 338), (612.2, 322)]
AWARD = [(580, 256), (635, 226), (729, 367), (727, 372), (668, 406), (645, 372)]
MAN = dict(box=(566, 222, 1006, 1198), s=2.6)


def man():
    """Ken Kutaragi, with the prize out of his hand and the glasses off his pocket; his hand again on its own, to go in front of the print."""
    x0, y0, x1, y1 = MAN["box"]
    s = MAN["s"]
    im = Image.open(RAW / "v2_K1.jpg").convert("RGB")
    r = fl(im)
    H, W = r.shape[:2]
    al = fl(Image.open(DATA / "mattes/k_matte.png").convert("L"))
    hand = polygon((W, H), HAND, 8)
    prize = polygon((W, H), AWARD, 4)
    yy, xx = np.mgrid[0:H, 0:W]
    top = yy < 404
    a = np.where(top & (xx < 690), hand, al * (1 - prize))
    a = np.where((xx < 690) & (yy >= 404) & (yy < 430), np.maximum(hand, 0), a)
    a = np.where((yy >= 427) & (xx < 690), al, a)
    # the glasses' arm on his breast pocket: the cloth beside it
    gl = G(polygon((W, H), [(881, 637), (893, 637), (897, 660), (898, 694), (894, 708), (872, 720), (868, 714), (885, 700), (888, 690), (886, 660)], 4), 0.8)
    out = np.clip(gl * 3, 0, 1)
    cloth = np.stack([G(r[..., c] * (out < 0.02), 7) / np.maximum(G((out < 0.02).astype(np.float32), 7), 1e-3) for c in range(3)], -1)
    cloth = cloth + (np.roll(r, 34, 1) - np.stack([G(np.roll(r, 34, 1)[..., c], 4) for c in range(3)], -1))
    r = r * (1 - out[..., None]) + cloth * out[..., None]
    # the stage's blue light off the cloth and the hair
    grey = r.mean(-1, keepdims=True)
    blue = ease(r[..., 2] - r[..., 0], -0.01, 0.05)[..., None]
    r = r * (1 - 0.85 * blue) + 0.85 * blue * grey * 0.92
    # and its orange off his skin
    grey = r.mean(-1, keepdims=True)
    skin = ease(r[..., 0] - r[..., 2], 0.12, 0.3)[..., None]
    r = r * (1 - 0.3 * skin) + 0.3 * skin * grey * np.array([1.06, 1.0, 0.93])
    # the stage's lamps off his hair: it's the room's sun that lights it now
    hair = (yy < 486) & (xx > 690) & (xx < 848) & (((xx - 766) / 47) ** 2 + ((yy - 458) / 60) ** 2 > 1)
    hair = G((hair * (1 - ease(r[..., 0] - r[..., 2], 0.05, 0.16))).astype(np.float32), 1.2)[..., None]
    r = r * (1 - hair) + hair * (0.5 * r / (1 + 0.8 * r))
    size = (round((x1 - x0) * s), round((y1 - y0) * s))
    up = lambda v: fl(Image.fromarray(u8(v)).crop((x0, y0, x1, y1)).resize(size, Image.LANCZOS))
    c, a2, h2 = up(own_edge(r, a, 1.6)), up(a), up(np.where(top, hand, 0))
    a2 = ease(a2, 0.12, 0.92)
    h2 = ease(h2, 0.12, 0.92)
    sharp = c + 0.55 * (c - np.stack([G(c[..., i], 2.2) for i in range(3)], -1))
    g = np.random.default_rng(4).normal(0, 1, c.shape[:2]).astype(np.float32)
    g = G(g, 0.9)
    c = np.clip(sharp + 0.011 * (g / g.std())[..., None], 0, 1)
    save("man", c, a2)
    # his hand, with its own shade round it, so that it holds the print and doesn't hover
    shade = 0.62 * G(np.roll(h2, (7, 5), (0, 1)), 6) + 0.3 * G(h2, 16)
    ha = h2 + np.clip(shade, 0, 0.75) * (1 - h2)
    hy, hx = slice(round((296 - y0) * s), round((404 - y0) * s)), slice(round((590 - x0) * s), round((700 - x0) * s))
    fade = ease(404 - (np.arange(hy.stop - hy.start) / s + 296), 0, 8)[:, None]
    save("hand", (c * (h2 / np.maximum(ha, 1e-3))[..., None])[hy, hx], ha[hy, hx] * fade)
    # which way he looks, and how far he comes forward: for the light and the bars
    yy, xx = np.mgrid[0 : size[1], 0 : size[0]]
    px, py = xx / s + x0, yy / s + y0
    solid = np.maximum(a2, 0)
    d = ni.distance_transform_edt(solid > 0.5) / s
    body = np.sqrt(1 - (1 - np.clip(d / 62, 0, 1)) ** 2) * 62
    q = np.clip(1 - ((px - 766) / 57) ** 2 - ((py - 452) / 84) ** 2, 0, 1)
    face = np.sqrt(q) * 62 + 22
    z = np.where(q > 0, np.maximum(body, face), body)
    z = G(z, 5 * s)
    gy, gx = np.gradient(z * s)
    n = np.stack([-gx * 0.75, -gy * 0.75, np.ones_like(z)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    nn = np.concatenate([n[..., :2] * 0.5 + 0.5, (z / 100)[..., None]], -1)
    Image.fromarray(u8(nn)).resize((size[0] // 2, size[1] // 2), Image.LANCZOS).save(OUT / "man_n.png")
    print("man_n")


def chairs():
    """Black leather, from the row along a real council table. Only what stands above the table is used."""
    im, a = fl(Image.open(DATA / "mattes/chair_l_im.png").convert("RGB")), fl(Image.open(DATA / "mattes/chair_l.png").convert("L"))
    k = 998 / 600
    one = [(40, 70), (75, 40), (130, 34), (205, 36), (217, 50), (224, 122), (207, 146), (216, 180), (262, 290), (290, 330), (300, 345), (300, 520), (150, 560), (80, 300)]
    m = G(polygon(im.shape[1::-1], [(x * k, y * k) for x, y in one]), 1.2)
    h = round(560 * k)
    w = round(330 * k)
    a = (a * m)[:h, :w]
    c = own_edge(im[:h, :w], a, 3)
    # the council's daylight down to a gleam: black leather in a dark room
    c = np.clip(c, 0, 1) ** 1.5 * 0.5
    c = np.clip(c + 0.006, 0, 1) * np.array([1.0, 0.97, 0.95])
    save("chair", c, a)


# ---------------------------------------------------------------------------------------------------------------- the toy: v2_P6, at 1600 wide
TOY = dict(box=(590, 580, 1270, 956), k=3.6)
T_UNIT = [(600.7, 694), (603, 690.5), (639, 686), (641, 682), (705, 671.8), (917, 665.5), (951, 666), (976, 669.6), (1008.6, 676), (1080, 690.4), (1151, 705), (1246, 722.3), (1256, 725.6), (1260, 733),
          (1258.8, 784), (1253.4, 799), (1253.4, 873), (1151, 889.6), (1008.6, 912.9), (858.6, 938), (830, 943), (812, 941), (794, 935.5), (723, 898.6), (651, 859), (607, 832.5), (600.7, 813)]
T_CART = [(705, 688), (704.6, 604), (706, 600.6), (710, 599.6), (760, 597), (898, 592.8), (914, 593), (918, 597), (918, 675.6), (830, 680)]
T_PANEL = [(985, 872), (986, 862), (992, 853), (1002, 848.4), (1100, 829), (1228, 802.5), (1238, 806), (1243, 816), (1244, 838), (1238, 849), (1226, 855), (1100, 881), (1006, 899), (994, 896), (987, 886)]
T_PLUGS = [[(1012, 880), (1016, 856), (1030, 848), (1094, 845), (1124, 860), (1134, 870), (1136, 890), (1150, 945), (1120, 925), (1100, 899), (1056, 903), (1014, 892)],
           [(1132, 862), (1134, 844), (1146, 836), (1205, 828), (1240, 838), (1247, 846), (1250, 868), (1262, 905), (1232, 892), (1215, 884), (1180, 887), (1136, 874)]]


def refocus(r, rad, n=32, lam=0.004):
    """What was a little in front of the lens's focus, brought back: each point was spread over a disc, rad px wide, and that's undone (Richardson-Lucy)."""
    m = int(rad) + 3
    y, x = np.mgrid[-m : m + 1, -m : m + 1]
    p = G(np.clip(rad + 0.5 - np.hypot(x, y), 0, 1).astype(np.float32), 0.8)
    p /= p.sum()
    out = []
    for c in range(3):
        a = np.pad(r[..., c] ** 2.2, 48, mode="reflect")
        u = a.copy()
        for _ in range(n):
            q = fftconvolve(a / np.maximum(fftconvolve(u, p, mode="same"), 1e-4), p, mode="same")
            gy, gx = np.gradient(u)
            g = np.sqrt(gx * gx + gy * gy + 1e-5)
            u = np.clip(u * q / (1 - lam * (np.gradient(gy / g)[0] + np.gradient(gx / g)[1])), 1e-5, 2)
        out.append(u[48:-48, 48:-48])
    return np.clip(np.stack(out, -1), 0, 1) ** (1 / 2.2)


def toy():
    """The machine as the opening's hall shows it, to be thrown back onto a box of its own shape. Its pads are unplugged."""
    im = Image.open(RAW / "v2_P6.jpg").convert("RGB")
    x0, y0, x1, y1 = TOY["box"]
    k = TOY["k"]
    r = fl(im.crop([round(v * k) for v in (x0, y0, x1, y1)]))
    h, w = r.shape[:2]
    sh = lambda pts, ss=2: polygon((w, h), [((x - x0) * k, (y - y0) * k) for x, y in pts], ss)
    yy, xx = np.mgrid[0:h, 0:w]
    px, py = xx / k + x0, yy / k + y0
    unit, cart, panel = sh(T_UNIT), sh(T_CART), sh(T_PANEL)
    # its front was nearer than what the lens was on
    lamp = G(ni.binary_dilation((r[..., 1] - r[..., 0] > 0.08) & (py > 760) & (py < 800), iterations=16).astype(np.float32), 4)  # its green light burnt out: that isn't undone
    near = (ease(px, 800, 850) * ease(py, 700, 760) * (1 - lamp))[..., None]
    r = r * (1 - near) + refocus(r, 7) * near
    over = lambda a, b, m: a * (1 - m[..., None]) + b * m[..., None]

    def filled(bad, s):
        good = ((bad < 0.01) & ni.binary_erosion(unit > 0.99, iterations=8)).astype(np.float32)
        return np.stack([G(r[..., c] * good, s) for c in range(3)], -1) / np.maximum(G(good, s), 1e-4)[..., None]

    # the plugs, out: the panel goes on under them, and its two sockets are dark
    plugs = np.clip(sum(G(sh(p), 10) * 1.6 for p in T_PLUGS), 0, 1)
    dark = ni.binary_dilation((r.mean(-1) < 0.42) & (px > 1004) & (py > 858 - 0.2 * (px - 1100)) & (panel < 0.5), iterations=9)
    plugs = np.clip(plugs * 1.5 + G(dark.astype(np.float32), 5) * 1.6, 0, 1)
    out = r.copy()
    skin = np.array([0.80, 0.745, 0.585])
    glow = (0.94 + 0.08 * ease(px, 990, 1240) + 0.05 * ease(-(py - (872 - (px - 985) * 0.22)), -16, 14))[..., None]
    base = np.median(r[(px > 900) & (px < 975) & (py > 893) & (py < 912)], 0)
    below = np.broadcast_to(base * (1 - 0.05 * ease(px, 1000, 1250))[..., None], r.shape)
    plugs = np.maximum(plugs, np.clip(G(((py > 903 - (px - 1000) * 0.22) & (px > 1010) & (panel < 0.02)).astype(np.float32), 7) * 1.2, 0, 1))
    out = over(out, below, plugs * (1 - G(panel, 5)))
    out = over(out, skin * glow, np.clip(plugs, 0, 1) * G(panel, 5))
    for cx, cy in ((1056, 866), (1172, 842)):
        ang = np.radians(-11.6)
        u, v = (px - cx) * np.cos(ang) + (py - cy) * np.sin(ang), -(px - cx) * np.sin(ang) + (py - cy) * np.cos(ang)
        box = lambda W_, H_, R_: np.hypot(np.maximum(np.abs(u) - W_ + R_, 0), np.maximum(np.abs(v) - H_ + R_, 0)) - R_
        ring = G(np.clip(0.5 - (box(45, 16, 13) - 0), 0, 1), 2)
        hole = G(np.clip(0.5 - box(41, 12.5, 10), 0, 1), 2.2)
        out = over(out, skin * 0.78 * glow, ring)
        out = over(out, np.array([0.12, 0.112, 0.10]), hole)
        for i in range(7):  # its pins
            d = np.hypot(u - (-30 + 10 * i + (5 if i > 3 else 0)), v)
            out = out + 0.07 * G(np.exp(-((d / 2.6) ** 2)), 1.5)[..., None]
    # thirty years of yellow off its lower half: it's new
    g = out.mean(-1, keepdims=True)
    yel = ease((out[..., 0] - out[..., 2]), 0.12, 0.36)[..., None] * ease(py, 775, 800)[..., None]
    out = out * (1 - 0.72 * yel) + 0.72 * yel * np.clip(g * np.array([1.12, 1.075, 0.955]), 0, 1)
    side = (1 - ease(px, 838, 858))[..., None] * ease(py, 700, 712)[..., None]
    g = out.mean(-1, keepdims=True)
    out = out * (1 - 0.6 * side) + 0.6 * side * np.clip(g * np.array([1.0, 0.975, 0.91]), 0, 1)
    out = out * (1 - 0.2 * side)
    # the moulding in the plastic, the marks of hands on it: what's there already, twice as strong
    for s_, k_ in ((2.2, 0.7), (9, 0.55)):
        low = np.stack([G(out[..., c], s_ * 2.4) for c in range(3)], -1)
        out = out + k_ * np.clip(np.stack([G(out[..., c], s_ * 0.35) for c in range(3)], -1) - low, -0.05, 0.05)
    # no maker's years on what moves in close: the light on it goes out with the light
    deck = filled(G(cart, 6) * 2 + (py > 700) + (py < 660), 40)
    unit_rgb = over(out, deck, np.clip(G(cart, 3) * 1.4, 0, 1))
    save("toy", own_edge(unit_rgb, unit, 3), unit)
    save("toy_cart", own_edge(r, cart, 3), cart)


KEY = [(60, 680), (520, 672), (640, 650), (740, 610), (810, 540), (860, 460), (888, 380), (895, 280), (905, 190), (960, 100), (1050, 55), (1130, 45), (1220, 60), (1310, 120), (1365, 200), (1385, 300), (1380, 420), (1380, 560),
       (1400, 680), (1430, 830), (1480, 950), (1530, 1050), (1540, 1130), (1520, 1220), (1460, 1310), (1370, 1370), (1290, 1385), (1200, 1368), (1130, 1320), (1065, 1240), (1030, 1140), (1000, 1060), (950, 985), (880, 920), (800, 870),
       (700, 830), (590, 815), (440, 835), (60, 845)]


def key():
    """The stamped steel key, without the glass it lay under. Its shaft's axis runs level, at the middle of the picture."""
    im = Image.open(RAW2 / "W1.jpg").convert("RGB").crop((2110, 2490, 2910, 3200)).resize((1600, 1420), Image.LANCZOS)
    r = fl(im)
    h, w = r.shape[:2]
    pts = KEY
    for _ in range(3):  # its outline is bent, not cut
        pts = [(u[0] * k + v[0] * (1 - k), u[1] * k + v[1] * (1 - k)) for u, v in zip(pts, pts[1:] + pts[:1]) for k in (0.75, 0.25)]
    a = polygon((w, h), pts, 3)
    yy, xx = np.mgrid[0:h, 0:w]
    for cx, cy, R_ in ((1142, 277, 77), (1275, 1117, 82)):
        hexa = [(cx + R_ * np.cos(t), cy + R_ * np.sin(t)) for t in np.arange(6) * np.pi / 3 + 0.2]
        a = a * (1 - polygon((w, h), hexa, 3))
    a = G(a, 1.6)
    lum = r.mean(-1)
    good = a > 0.97
    lo, hi = np.percentile(lum[good], [1.5, 99])
    print("key levels", lo, hi)
    # the glass's haze is a veil that's wide and soft: take it down to one level
    veil = G(np.where(good, lum, 0), 90) / np.maximum(G(good.astype(np.float32), 90), 1e-3)
    d = (lum - veil) / (hi - lo)
    seam = np.exp(-(((yy - 1262) / 26) ** 2))
    d = d * (1 - 0.8 * seam)
    tone = 0.34 + 0.62 * d
    warm = np.stack([tone * 1.06, tone * 0.985, tone * 0.89], -1)
    rust = G(rng.normal(0, 1, (h, w)), 22)
    rust = ease(rust / rust.std(), 0.3, 1.9)[..., None]
    warm = warm * (1 - 0.35 * rust) + 0.35 * rust * warm * np.array([0.95, 0.66, 0.42])
    c = own_edge(np.clip(warm, 0.03, 1), a, 4)
    # turned so that the shaft is level
    t = np.degrees(np.arctan2(710 - 765, 1110 - 60))
    p = Image.fromarray(u8(np.concatenate([c, a[..., None]], -1)))
    p = p.rotate(t, center=(1110, 710), resample=Image.BICUBIC, expand=False, translate=(0, 0))
    p = p.crop((40, 710 - 720, 1640, 710 + 720)).resize((1200, 1080), Image.LANCZOS)
    p.save(OUT / "key.png")
    print("key", p.size)


def polish():
    """What a board's table gets on its lacquer: rings, wiped hands, fine scratches. Red: how dull it is there; green: how much light a scratch catches."""
    n = 2048
    g = np.random.default_rng(12)
    dull, scr = Image.new("L", (n, n), 0), Image.new("L", (n, n), 0)
    d, e = ImageDraw.Draw(dull), ImageDraw.Draw(scr)
    for x, y, r_ in ((420, 610, 92), (560, 700, 92), (1500, 1330, 84), (1180, 260, 98)):  # cups
        for i in range(3):
            a0 = g.uniform(0, 360)
            d.arc([x - r_ + g.uniform(-2, 2), y - r_, x + r_, y + r_ + g.uniform(-2, 2)], a0, a0 + g.uniform(90, 250), fill=int(g.uniform(110, 200)), width=int(g.uniform(2, 6)))
    for _ in range(520):
        x, y, t, l = g.uniform(0, n), g.uniform(0, n), g.normal(1.57, 0.5), g.uniform(20, 260)
        e.line([(x, y), (x + l * np.cos(t), y + l * np.sin(t))], fill=int(g.uniform(30, 150)), width=1)
    a = fl(dull.filter(ImageFilter.GaussianBlur(1.6)))
    cloud = lambda s_: (lambda v: v / v.std())(G(g.normal(0, 1, (n, n)), s_, mode="wrap"))
    wipe = G(g.normal(0, 1, (n, n)), (14, 70), mode="wrap")
    a = np.clip(a * 0.8 + 0.22 + 0.1 * cloud(120) + 0.07 * cloud(26) + 0.06 * wipe / wipe.std(), 0, 1)
    b_ = fl(scr.filter(ImageFilter.GaussianBlur(0.6)))
    save("polish", np.stack([a, b_, np.zeros_like(a)], -1))


def main():
    want = lambda n: not ONLY or n in ONLY
    for n, fn in list(globals().items()):
        if callable(fn) and n in ("man", "half", "paper", "new", "bosses", "backs", "wood", "polish", "chairs", "toy", "key") and want(n):
            fn()


if __name__ == "__main__":
    main()
