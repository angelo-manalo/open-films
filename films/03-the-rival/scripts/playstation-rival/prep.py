"""The last part's pictures: the film's own papers as houses, the signs, the new machine's print with its lid cut free, cartridges, machines, cards.
Usage: python -I scripts/playstation-rival/prep.py . [walls] [signs] [cards] [print] [cart] [machines] [solids] [road] [toy]   (from the workspace root; all by default)
Writes public/img/psr/<name>. Sizes are in table px, as in the rooms (scenes/playstation-rival/*.tsx)."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage as ni

Image.MAX_IMAGE_PIXELS = None
R = Path(sys.argv[1]).resolve()
ONLY = set(sys.argv[2:])
RAW = R / "Raw/photos/playstation"
PUB = R / "public"
OUT = PUB / "img/psr"
OUT.mkdir(parents=True, exist_ok=True)
G = ni.gaussian_filter
ease = lambda v, lo, hi: (lambda k: k * k * (3 - 2 * k))(np.clip((v - lo) / (hi - lo), 0, 1))
fl = lambda im: np.asarray(im, np.float32) / 255
u8 = lambda a: (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)
MONO, SANS = PUB / "fonts/CourierPrime-Bold.ttf", PUB / "fonts/BebasNeue-Regular.ttf"


def save(name, rgb, a=None, q=93):
    im = Image.fromarray(u8(rgb if a is None else np.concatenate([rgb, a[..., None]], -1)))
    if a is None:
        im.save(OUT / f"{name}.jpg", quality=q, subsampling=0)
    else:
        im.save(OUT / f"{name}.png", compress_level=6)
    print(name, im.size)


# ---------------------------------------------------------------------------------------------------------------- paper and ink (as in scripts/playstation-toys/prep.py)
def fibre(h, w, seed=1, warm=(0.925, 0.913, 0.882), deep=0.03):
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
    m = G(m, soak)
    k = ease(m + 0.075 * f / max(1e-6, np.abs(f).max()), 0.34, 0.66)
    k = k * (1 - wear * ease(f, 0.6, 2.2) - 0.05)
    return rgb * (1 - k[..., None]) + np.array(color, np.float32) * k[..., None]


def typed(size, rows, seed=3):
    """rows: (text, x, baseline y, px, font, right=False). Letter by letter, each a hair off, as a machine hits it."""
    g = np.random.default_rng(seed)
    m = Image.new("L", size, 0)
    d = ImageDraw.Draw(m)
    for text, x, y, px, font, *right in rows:
        f = ImageFont.truetype(str(font), px)
        wide = sum(f.getlength(c) for c in text)
        x0 = x - wide if right and right[0] else x
        wob = font == MONO
        for c in text:
            d.text((x0 + (g.normal(0, 0.012 * px) if wob else 0), y + (g.normal(0, 0.012 * px) if wob else 0)), c, font=f, fill=int(g.uniform(205, 255)) if wob else 250, anchor="ls")
            x0 += f.getlength(c)
    return fl(m)


# ---------------------------------------------------------------------------------------------------------------- the two houses (house.tsx: BAY, FLOOR, BASE, HEAD)
S = 1.4  # px a table px
BAY, FLOOR, HEAD = 300, 250, 230
BASE = {7: 400, 21: 640}  # the ground floor: under the old agreement's windows there's room for who signed it
TOP = lambda floors: BASE[floors] + floors * FLOOR + HEAD
DEAL = ["1. THE PRODUCT. The parties shall", "together develop a disc drive for", "use with a home video game system.", "2. CARTRIDGES. Nothing in this", "Agreement shall affect any game", "supplied on a cartridge.", "3. OPTICAL MEDIA. The party of", None,
        "the first part is granted", "exclusive worldwide rights in all", "games published on CD-ROM optical", "media for use with the Product.", "4. TERM. This Agreement takes", "effect on signature and goes on", "until it is ended in writing.", "5. WHOLE AGREEMENT. This document",
        "sets out the whole agreement", "between the parties, and replaces", "every earlier understanding,", "whether written or spoken."]
NOTE = ["NEW PARTNER:|PHILIPS", "DATE:|1991", "PRODUCT:|DISC DRIVE", "FOR USE WITH:|SUPER NES", "FORMAT:|CD-ROM", "PAGES:|1"]


def wall(name, floors, rows, seed, warm, head):
    """rows: one for each line between two floors, from the top down; "a|b" goes to both margins"""
    w, h = round(5 * BAY * S), round(TOP(floors) * S)
    rgb, f = fibre(h, w, seed, warm)
    z = lambda up: h - up * S  # px down the picture, from how high it is on the house
    M = 74 * S
    out = []
    for i, r in enumerate(rows):
        if r is None:
            continue
        y = z(BASE[floors] + (floors - 1 - i) * FLOOR) + 17 * S
        if "|" in r:
            a, b = r.split("|")
            out += [(a, M, y, round(78 * S), MONO), (b, w - M, y, round(78 * S), MONO, True)]
        else:
            out.append((r, M, y, round(64 * S), MONO))
    out += head(w, z)
    rgb = ink(rgb, f, typed((w, h), out, seed), soak=1.2)
    return rgb, f, w, h, z


def glue(rgb, lines, seed):
    """Where one sheet is pasted over the next: a step, and its thin shade."""
    for y, side in lines:
        h, w = rgb.shape[:2]
        g = np.random.default_rng(seed + int(y))
        line = y + 3 * G(g.normal(0, 1, w), 60) * 8 + 1.2 * G(g.normal(0, 1, w), 2)
        yy = np.arange(h)[:, None] - line[None]
        rgb *= (1 - 0.30 * np.exp(-np.clip(yy, 0, None) / 5) * (yy >= 0) - 0.10 * np.exp(-np.clip(yy, 0, None) / 22) * (yy >= 0))[..., None]
        rgb *= (1 + 0.10 * np.exp(-((yy + 2) ** 2) / 4))[..., None]
    return rgb


def aged(rgb, seed, k=0.045):
    h, w = rgb.shape[:2]
    g = np.random.default_rng(seed)
    low = ni.zoom(G(g.normal(0, 1, (h // 16 + 2, w // 16 + 2)), 9), 16, order=1)[:h, :w]
    low = low / low.std()
    xx = np.minimum(np.arange(w), w - 1 - np.arange(w))[None] / w
    edge = np.exp(-xx / 0.03)
    return rgb * (1 - k * 0.35 * np.clip(low, -1.5, 2.2)[..., None] * np.array([0.6, 0.8, 1.25]) - 0.14 * edge[..., None] * np.array([0.8, 1.0, 1.3]))


def walls():
    # what Nintendo kept: the sheet from 14 s, its own words, one line to a floor
    def head(w, z):
        f = ImageFont.truetype(str(SANS), round(212 * S))
        wide = f.getlength("NINTENDO")
        return [("NINTENDO", (w - wide) / 2, z(BASE[7] + 7 * FLOOR) - 40 * S, round(212 * S), SANS)]

    rgb, f, w, h, z = wall("n", 7, NOTE, 11, (0.93, 0.92, 0.895), head)
    y = round(z(BASE[7] + 7 * FLOOR) - 14 * S)
    rgb[y : y + round(5 * S), round(74 * S) : w - round(74 * S)] *= 0.3
    save("n_front", aged(rgb, 4))

    # what it tore up: the old agreement from 16 s
    def head2(w, z):
        f, y = ImageFont.truetype(str(SANS), round(212 * S)), z(BASE[21] + 21 * FLOOR) - 40 * S
        return [("PLAYSTATION", (w - f.getlength("PLAYSTATION")) / 2, y, round(212 * S), SANS), ("AGREEMENT", 74 * S, y, round(30 * S), MONO), ("PAGE 1 OF 1", w - 74 * S, y, round(30 * S), MONO, True)]

    rgb, f, w, h, z = wall("t", 21, DEAL, 12, (0.905, 0.875, 0.80), head2)
    y = round(z(BASE[21] + 21 * FLOOR) - 14 * S)
    rgb[y : y + round(5 * S), round(74 * S) : w - round(74 * S)] *= 0.3
    # where it was signed: two names, as big as there's room for over the machine
    names = [("SIGNED FOR", 74 * S, z(598), round(40 * S), MONO), ("SIGNED FOR", w - 74 * S, z(598), round(40 * S), MONO, True), ("SONY", 74 * S, z(452), round(172 * S), SANS), ("NINTENDO", w - 74 * S, z(452), round(172 * S), SANS, True)]
    rgb = ink(rgb, f, typed((w, h), names, 8), soak=1.2)
    for a, b in ((74, 560), (900, 1426)):
        y = round(z(436))
        rgb[y : y + round(4 * S), round(a * S) : round(b * S)] *= 0.35
    rgb = glue(rgb, [(z(BASE[21] + 14 * FLOOR + 4), 0), (z(BASE[21] + 7 * FLOOR + 8), 0)], 5)
    rgb = aged(rgb, 6)
    # the line that counts, on its own torn strip, as it came off the page in the film
    sw, sh = w - round(40 * S), round(138 * S)
    srgb, sf = fibre(sh, sw, 31, (0.955, 0.945, 0.915))
    text = "DISC GAMES: SONY CONTROLS"
    px = round(92 * S)
    ft = ImageFont.truetype(str(MONO), px)
    srgb = ink(srgb, sf, typed((sw, sh), [(text, (sw - ft.getlength(text)) / 2, sh * 0.5 + 27 * S, px, MONO)], 9), soak=1.1)
    g = np.random.default_rng(77)
    edge = lambda n, amp: amp * (0.7 * G(g.normal(0, 1, n), 14) * 5 + 0.5 * G(g.normal(0, 1, n), 2.4) * 2)
    top, low = 7 * S + edge(sw, 3.0 * S) * 0.6, sh - 7 * S + edge(sw, 3.0 * S) * 0.6
    yy = np.arange(sh)[:, None]
    a = np.clip(np.minimum(yy - top[None], low[None] - yy) + 0.5, 0, 1)
    core = np.clip(1 - np.minimum(yy - top[None], low[None] - yy) / (5 * S), 0, 1)
    srgb = srgb * (1 - core[..., None]) + core[..., None] * np.array([0.975, 0.965, 0.935])
    x0, y0 = round(20 * S), round(z(BASE[21] + 13 * FLOOR) - sh / 2)
    shade = G(np.pad(a, 40), 7)
    rgb[y0 - 40 + 9 : y0 + sh + 40 + 9, max(0, x0 - 40) : x0 + sw + 40] *= 1 - 0.55 * shade[:, 40 - min(40, x0) :][:, : rgb[:, max(0, x0 - 40) : x0 + sw + 40].shape[1], None]
    rgb[y0 : y0 + sh, x0 : x0 + sw] = rgb[y0 : y0 + sh, x0 : x0 + sw] * (1 - a[..., None]) + srgb * a[..., None]
    save("t_front", rgb)
    # a side: the paper's back, what's typed on the front showing through it the wrong way round
    for name, floors, seed in (("n_side", 7, 21), ("t_side", 21, 22)):
        sw, sh = round(620 * S / 2), round(TOP(floors) * S / 2)
        srgb, sf = fibre(sh, sw, seed, (0.80, 0.785, 0.745))
        src = Image.open(OUT / ("n_front.jpg" if floors == 7 else "t_front.jpg")).convert("L").resize((round(5 * BAY * S / 2), sh), Image.LANCZOS).transpose(Image.FLIP_LEFT_RIGHT)
        t = G(1 - fl(src)[:, 90 : 90 + sw], 2.0)
        save(name, aged(srgb * (1 - 0.20 * np.clip(t - 0.1, 0, 1)[..., None]), seed))


def signs():
    for name, rows in (("sign33", [("33", 860)]), ("sign100", [("100", 860), ("MILLION", 396)])):
        k = 1.4
        ims = []
        for text, cap in rows:
            f = ImageFont.truetype(str(SANS), round(cap * k / 0.7))
            b = f.getbbox(text)
            m = Image.new("L", (b[2] - b[0] + 24, b[3] - b[1] + 24), 0)
            if text == "MILLION":  # as wide as it was, a little lower, and with air between its letters
                f = ImageFont.truetype(str(SANS), round(cap * k / 0.7 * 0.9))
                air = (b[2] - b[0] - f.getlength(text)) / (len(text) - 1)
                x = 12
                for ch in text:
                    ImageDraw.Draw(m).text((x - f.getbbox(ch)[0], m.height - 12), ch, font=f, fill=255, anchor="ls")
                    x += f.getlength(ch) + air
            else:
                ImageDraw.Draw(m).text((12 - b[0], 12 - b[1]), text, font=f, fill=255)
            ims.append(fl(m))
        W = max(i.shape[1] for i in ims)
        gap = 40
        H = sum(i.shape[0] for i in ims) + gap * (len(ims) - 1)
        a = np.zeros((H, W), np.float32)
        y = 0
        for i in ims:
            x = (W - i.shape[1]) // 2
            a[y : y + i.shape[0], x : x + i.shape[1]] = i
            y += i.shape[0] + gap
        # cut by hand: the corners are a little soft, the straights not quite straight
        g = np.random.default_rng(len(name))
        dy, dx = (1.6 * (lambda v: v / v.std())(G(g.normal(0, 1, (H, W)), 22)) for _ in range(2))
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        a = ni.map_coordinates(G(a, 2.4), [yy + dy, xx + dx], order=1)
        a = ease(a, 0.40, 0.60)
        save(name, np.ones((H, W, 3), np.float32), a)


# ---------------------------------------------------------------------------------------------------------------- the two machines, cut out
def own_edge(rgb, a, deep=2.5):
    """What's on the outline takes the colour from inside it: nothing of the old background is left there."""
    sure = ni.binary_erosion(a > 0.97, iterations=max(1, int(deep)))
    i = ni.distance_transform_edt(~sure, return_distances=False, return_indices=True)
    inner = np.stack([G(rgb[..., c], 0.8)[i[0], i[1]] for c in range(3)], -1)
    k = ease(a, 0.6, 1.0)[..., None] * ni.uniform_filter(sure.astype(np.float32), 3)[..., None]
    return rgb * k + inner * (1 - k)


def relief(a, rgb, radius):
    """Which way the print seems to look: round at its outline, and a little by its own light and dark."""
    d = np.minimum(ni.distance_transform_edt(a > 0.5) / radius, 1)
    z = G(np.sqrt(1 - (1 - d) ** 2) * radius, 0.06 * radius + 1) + 26 * G(rgb.mean(-1), 3)
    gy, gx = np.gradient(z)
    n = np.stack([-gx, gy, np.ones_like(z)], -1)
    return (n / np.linalg.norm(n, axis=-1, keepdims=True)) * 0.5 + 0.5


def machines():
    W = 2400
    im = Image.open(RAW / "v2_M1.png")
    im = im.resize((W, round(im.height * W / im.width)), Image.LANCZOS)
    r = fl(im)
    a = ease(r[..., 3], 0.90, 0.985)  # its own soft shadow stays behind
    lab, n = ni.label(a > 0.5)
    a *= np.isin(lab, 1 + np.argsort(ni.sum_labels(np.ones_like(lab), lab, np.arange(1, n + 1)))[-1:]) | (a < 0.5)
    c = own_edge(r[..., :3], a, 2)
    # its pad lies nearer to us than it does, so it's a card of its own
    line = [(0, 480), (180, 480), (482, 548), (620, 548), (790, 590), (838, 655), (884, 715), (928, 790), (948, 850), (975, 960), (1000, 1292), (0, 1292)]
    m = Image.new("L", a.shape[::-1], 0)
    ImageDraw.Draw(m).polygon(line, fill=255)
    pad = G(fl(m), 0.8)
    save("n64_pad", c, a * pad)
    save("n64", c, a * (1 - pad))
    save("n64_n", relief(a, c, 46))
    im = Image.open(RAW / "v2_C1.jpg").convert("RGB")
    im = im.resize((W, round(im.height * W / im.width)), Image.LANCZOS)
    r = fl(im)
    white = r.mean(-1) > 0.965
    lab, n = ni.label(white)
    size = ni.sum_labels(white, lab, np.arange(n + 1))
    a = 1 - G(ni.binary_opening(size[lab] * white > 120, iterations=1).astype(np.float32), 0.9)
    c = own_edge(r, ease(a, 0.35, 0.9), 3)
    save("ps", c, ease(a, 0.35, 0.9))
    save("ps_n", relief(a, c, 46))


# ---------------------------------------------------------------------------------------------------------------- the same two as solids, wearing their photographs
# mm: wide, deep, high, how round its upright corners are; then where the corners of that box are in the photograph (left or right, front or back, up or down)
BOX = dict(
    ps=dict(size=(270, 188, 56), r=9, at={(0, 0, 1): (741, 462), (1, 0, 1): (1992, 819), (1, 1, 1): (2357, 350), (0, 1, 1): (1180, 32), (0, 0, 0): (746, 651), (1, 0, 0): (1984, 1010), (1, 1, 0): (2361, 522)}),
    n64=dict(size=(260, 190, 73), r=26, at={(0, 0, 1): (868, 421), (1, 0, 1): (2032, 856), (1, 1, 1): (2374, 332), (0, 1, 1): (1416, 22), (0, 0, 0): (866, 704), (1, 0, 0): (2016, 1138), (1, 1, 0): (2368, 590)}),
)


def eye_of(box):
    """The photograph's own eye: from mm on the machine to its px (3 x 4), from the seven corners that can be seen."""
    S, rows = np.array(box["size"], float), []
    for c, (u, v) in box["at"].items():
        X = np.append(np.array(c) * S / 100, 1)
        rows += [np.concatenate([X, 0 * X, -u / 1000 * X]), np.concatenate([0 * X, X, -v / 1000 * X])]
    P = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 4)
    P = np.diag([1000, 1000, 1]) @ P @ np.diag([0.01, 0.01, 0.01, 1])
    return P / P[2, 3]


def seen(P, X):
    q = np.concatenate([np.asarray(X, float), np.ones((len(X), 1))], 1) @ P.T
    return q[:, :2] / q[:, 2:]


def solids():
    import json

    out = {}
    for name, box in BOX.items():
        P = eye_of(box)
        W, D, H = box["size"]
        miss = max(np.hypot(*(seen(P, [np.array(c) * box["size"]])[0] - p)) for c, p in box["at"].items())
        im = Image.open(OUT / f"{name}.png")
        r = fl(im)
        c, a = r[..., :3].copy(), r[..., 3]
        h, w = a.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        poly = lambda pts, soft=1.2: (lambda m: (ImageDraw.Draw(m).polygon([tuple(p) for p in pts], fill=255), G(fl(m), soft))[1])(Image.new("L", (w, h), 0))
        take = lambda dx, dy: np.stack([ni.map_coordinates(c[..., i], [yy + dy, xx + dx], order=1, mode="nearest") for i in range(3)], -1)
        if name == "ps":
            # its pad, without its cord, is a card of its own
            pad = poly([(0, 380), (733, 380), (733, 500), (736, 548), (740, 590), (752, 625), (766, 662), (776, 690), (788, 722), (800, 765), (811, 800), (812, 1043), (0, 1043)], 0.8)
            save("ps_pad", c[:, :840], (a * pad)[:, :840])
            save("ps_pad_n", relief((a * pad)[:, :840], c[:, :840], 40))
            # the pad's plug out of port 1: what's there is what's at port 2
            m = poly([(1062, 618), (1310, 690), (1310, 812), (1062, 740)])[..., None]
            c = c * (1 - m) + take(310, 89) * m
            m = poly([(1020, 660), (1063, 670), (1063, 760), (1020, 748)])[..., None] * (yy > 676 + 0.29 * (xx - 1030))[..., None]
            c = c * (1 - m) + take(0, -44) * m
            # and the pad itself from before its left end
            m = poly([(700, 440), (742, 440), (742, 540), (796, 672), (700, 672)])[..., None] * (yy > 474)[..., None]
            c = c * (1 - m) + take(58, 16.5) * m
            good = a > 0.97
            good &= ~((xx < 812) & (yy > 655 + 0.29 * (xx - 770))) & ~((xx > 1015) & (xx < 1320) & (yy > 668 + 0.29 * (xx - 770)) & (yy > 740))
            good |= poly([(700, 440), (800, 440), (800, 664), (700, 635)]) > 0.5
        else:
            good = a > 0.97
            good &= ~(poly([(930, 590), (1150, 590), (1160, 700), (1110, 770), (1000, 830), (930, 840)]) > 0.3) & (xx > 858)
        good = ni.binary_erosion(good, iterations=2)
        c = spread(c, good)
        if name == "n64":
            # where the plug was it's as dark as the front beside it, and so it is under its belly
            k = poly([(935, 575), (1015, 575), (1160, 610), (1160, 790), (1020, 775), (1020, 660)], 5)
            k = np.maximum(k, poly([(1020, 700), (1110, 768), (1800, 1018), (1800, 1292), (1020, 1292)], 4))[..., None]
            c = c * (1 - k) + np.array([0.105, 0.102, 0.104]) * k
            k = G((np.hypot(xx - 1081, yy - 677) < 56).astype(np.float32), 1.5)[..., None]
            c = c * (1 - k) + take(137, 48) * k
        # it was lit from above: its front and its side have had less, and they get our light now
        q = {k: seen(P, [np.array(k) * box["size"]])[0] for k in [(0, 0, 0), (1, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 0), (1, 1, 1)]}
        front = poly([q[0, 0, 1], q[1, 0, 1], q[1, 0, 0] + [0, 60], q[0, 0, 0] + [0, 60]], 5)
        side = poly([q[1, 0, 1], q[1, 1, 1] + [60, -60], q[1, 1, 0] + [60, 60], q[1, 0, 0] + [0, 60]], 5)
        lin = c**2.2
        g = dict(ps=(1.45, 2.3), n64=(1.5, 1.3))[name]
        lin *= (1 + (g[0] - 1) * front + (g[1] - 1) * side)[..., None]
        save(f"{name}_skin", np.clip(lin, 0, 1) ** (1 / 2.2), q=95)
        out[name] = dict(size=box["size"], r=box["r"], px=[w, h], P=[[float(f"{v:.8g}") for v in row] for row in P])
        if name == "n64":
            # the cartridge in it: where it comes out of the lid, and how high it stands
            M = P[:, [0, 1, 3]] + P[:, 2:3] * np.array([[0, 0, H]])
            on = lambda u, v: (lambda s: s[:2] / s[2])(np.linalg.solve(M, np.array([u, v, 1.0])))
            l, r_ = on(1487, 250), on(2030, 405)
            up = np.mean([min(np.linspace(0, 90, 901), key=lambda z: abs(seen(P, [[*p, H + z]])[0][1] - y)) for p, y in ((l, 72), (r_, 262))])
            mid = (l[1] + r_[1]) / 2
            out[name]["cart"] = [round(float(v), 1) for v in (l[0], r_[0], mid, mid + 18, up)]
            # its label: what can be seen of it over the lid, flat on its front
            lw, lh, lk = 60, 40, 12  # mm, and px a mm
            paper, f = fibre(round(lh * lk), lw * lk, 55, (0.93, 0.915, 0.87))
            ft = ImageFont.truetype(str(SANS), round(19 * lk))
            text = "MARIO 64"
            paper = ink(paper, f, typed((lw * lk, round(lh * lk)), [(text, (lw * lk - ft.getlength(text)) / 2, round(0.5 * lh * lk + 0.35 * 19 * lk), round(19 * lk), SANS)], 56), soak=0.9)
            dst = [(1603, 112), (1852, 198), (1852, 392), (1603, 303)]  # the panel that's moulded for it, as it's seen
            A, b = [], []
            for (x, y), (u_, v_) in zip(dst, [(0, 0), (lw * lk, 0), (lw * lk, lh * lk), (0, lh * lk)]):
                A += [[x, y, 1, 0, 0, 0, -u_ * x, -u_ * y], [0, 0, 0, x, y, 1, -v_ * x, -v_ * y]]
                b += [u_, v_]
            hom = tuple(np.linalg.solve(np.array(A, float), np.array(b, float)))
            lab = fl(Image.fromarray(u8(paper)).filter(ImageFilter.GaussianBlur(1.5)).transform((w, h), Image.PERSPECTIVE, hom, Image.BICUBIC))
            yl, xl = np.mgrid[0 : lh * lk, 0 : lw * lk]
            half = lw * lk / 2
            bow = 44 * ((xl - half) / half) ** 2 + 8
            m = Image.fromarray(u8(np.clip(0.5 - (np.hypot(np.maximum(np.abs(xl - half) - half + 36, 0), np.maximum(bow + 36 - yl, 0)) - 34), 0, 1)))
            m = fl(m.transform((w, h), Image.PERSPECTIVE, hom, Image.BICUBIC))
            m = G(m, 0.7)[..., None]
            now = fl(Image.open(OUT / "n64_skin.jpg"))
            near = now[(m[..., 0] > 0.9)]
            light = np.clip(G(now.mean(-1), 8) / np.median(near), 0.6, 1.15)[..., None]  # the light that's on the plastic there
            save("n64_skin", now * (1 - m) + np.clip(lab * 0.92 * light, 0, 1) * m, q=95)
        dbg = Image.open(OUT / f"{name}_skin.jpg").convert("RGB")
        d = ImageDraw.Draw(dbg)
        K = lambda X: tuple(seen(P, [X])[0])
        for e in [((0, 0, 0), (W, 0, 0)), ((W, 0, 0), (W, D, 0)), ((0, 0, H), (W, 0, H)), ((W, 0, H), (W, D, H)), ((0, 0, H), (0, D, H)), ((0, D, H), (W, D, H)), ((0, 0, 0), (0, 0, H)), ((W, 0, 0), (W, 0, H)), ((W, D, 0), (W, D, H))]:
            d.line([K(e[0]), K(e[1])], fill=(255, 40, 40), width=2)
        if name == "n64":
            x0, x1, y0, y1, up = out[name]["cart"]
            for e in [((x0, y0, H), (x1, y0, H)), ((x0, y0, H + up), (x1, y0, H + up)), ((x0, y0, H), (x0, y0, H + up)), ((x1, y0, H), (x1, y0, H + up)), ((x0, y1, H + up), (x1, y1, H + up)), ((x1, y0, H + up), (x1, y1, H + up))]:
                d.line([K(e[0]), K(e[1])], fill=(40, 255, 40), width=2)
        dbg.save(R / f"playstation-rival/data/drafts/skin_{name}.png")
        print(name, f"the corners miss by {miss:.1f} px", out[name].get("cart"))
    (R / "scenes/playstation-rival/solids.json").write_text(json.dumps(out), "utf-8")


# ---------------------------------------------------------------------------------------------------------------- the new machine's print, its lid cut free
LID = dict(at=(1791.4, 753.4), r=(698.7, 393.6), turn=4.39)  # the printed lid's outline, in the print's units (3200 x 2000, y down), fitted to its edge


def lid_at(w, h, k, x0=0, y0=0):
    """where each px is in the lid: 0 to 1 is inside; and which way"""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = np.radians(LID["turn"])
    dx, dy = (xx + 0.5) / k + x0 - LID["at"][0], (yy + 0.5) / k + y0 - LID["at"][1]
    return (dx * np.cos(t) + dy * np.sin(t)) / LID["r"][0], (-dx * np.sin(t) + dy * np.cos(t)) / LID["r"][1]


def lid():
    im = fl(Image.open(PUB / "img/pst/new.jpg"))
    H, W = im.shape[:2]
    u, v = lid_at(W, H, 1.5)
    r = np.hypot(u, v)
    inside = np.clip((1 - r) * 560, 0, 1)  # a px or so
    # what's under it: a round well in the same plastic, its far wall in the light, its floor dark, and what the disc sits on
    lin = lambda c: np.array(c, np.float32)
    v2 = v - 0.075
    rf = np.hypot(u / 0.955, v2 / 0.93)
    g = np.random.default_rng(3)
    grain = G(g.normal(0, 1, (H, W)).astype(np.float32), 1.0) * 0.012
    wall_ = 0.125 + 0.15 * ease(-v, 0.1, 1.0) * ease(u, -1.0, 0.4) + 0.05 * ease(v, 0.5, 1.0)
    floor = 0.085 + 0.05 * ease(u, -0.8, 0.8) + 0.03 * ease(v, -0.6, 0.8)
    shade = 1 - 0.55 * np.exp(-np.clip(1 - rf, 0, None) / 0.05)
    well = np.where(rf < 1, floor * shade, wall_)
    well = G(well, 1.2)
    q = np.hypot(u, (v2 - 0.0) * 1.0)
    hub = ease(0.175 - q, 0, 0.006)
    well = well * (1 - hub) + hub * (0.03 + 0.10 * ease(-(u + v), 0.02, 0.2))
    well += ease(0.06 - q, 0, 0.006) * 0.22
    well = (well + grain)[..., None] * lin([1.0, 0.985, 0.955])
    # the cut: the paper's own pale core along the near edge, and its shade on what's under it
    core = np.exp(-((r - 0.9975) / 0.0016) ** 2) * ease(v, -0.35, 0.5)
    cast = 1 - 0.5 * np.exp(-np.clip(1 - r, 0, None) / 0.018)
    out = im * (1 - inside[..., None]) + (well * cast[..., None]) * inside[..., None]
    out = out * (1 - core[..., None]) + core[..., None] * 0.86
    save("new_open", out)
    # the lid by itself: its back is the print's back
    x0, y0, x1, y1 = [round(c) for c in (LID["at"][0] - 720, LID["at"][1] - 420, LID["at"][0] + 720, LID["at"][1] + 420)]
    c = im[round(y0 * 1.5) : round(y1 * 1.5), round(x0 * 1.5) : round(x1 * 1.5)]
    a = inside[round(y0 * 1.5) : round(y1 * 1.5), round(x0 * 1.5) : round(x1 * 1.5)]
    save("lid", c, a)
    h, w = a.shape
    back, f = fibre(h, w, 41, (0.66, 0.655, 0.635), 0.025)
    show = G(1 - c.mean(-1), 5)[:, ::-1]
    show = np.clip((show - np.percentile(show, 4)) / (np.percentile(show, 98) - np.percentile(show, 4)), 0, 1)
    back = back * (1 - 0.17 * show[..., None])
    # photographic paper has its maker's name on its back, over and over, and somebody has numbered the print
    m = Image.new("L", (w * 2, h * 2), 0)
    d = ImageDraw.Draw(m)
    f2 = ImageFont.truetype(str(PUB / "fonts/CourierPrime-Bold.ttf"), 30)
    for j, y in enumerate(range(0, h * 2, 190)):
        for x in range(-400 + 260 * (j % 2), w * 2, 700):
            d.text((x, y), "PHOTOGRAPHIC PAPER", font=f2, fill=255)
    m = fl(m.rotate(-24, Image.BICUBIC).crop((w // 2, h // 2, w // 2 + w, h // 2 + h)))
    back = back * (1 - 0.16 * m[..., None])
    # and whoever sent it out has stamped it: the right way up when the lid hangs open
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    for text, y, px in (("PRESS PHOTOGRAPH", -14, 216), ("PLEASE RETURN", 142, 128)):
        d.text((w / 2, h / 2 + y + 0.35 * px), text, font=ImageFont.truetype(str(SANS), px), fill=255, anchor="ms")
    wide = ImageFont.truetype(str(SANS), 216).getlength("PRESS PHOTOGRAPH") / 2 + 46
    d.rounded_rectangle((w / 2 - wide, h / 2 - 128, w / 2 + wide, h / 2 + 222), 26, outline=255, width=13)
    m = fl(m.rotate(180 + 7, Image.BICUBIC))
    g = np.random.default_rng(8)
    worn = G(g.normal(0, 1, (h, w)), 2.2)
    patch = G(g.normal(0, 1, (h, w)), 70)
    m = G(m, 1.3) * np.clip(0.86 + 0.16 * worn / worn.std() - 0.10 * patch / patch.std(), 0, 1)  # rubber, unevenly inked
    back = back * (1 - 0.84 * m[..., None]) + 0.84 * m[..., None] * np.array([0.06, 0.10, 0.34])
    save("lid_back", back, a[:, ::-1])


# ---------------------------------------------------------------------------------------------------------------- a Nintendo 64 cartridge, from its photograph
PM, ORG = 12, (-66, 88)  # px a mm, and where the picture's top left corner is


def flat(im, mm, org, dst, src, k=2):
    A, b = [], []
    for (x, y), (u, v) in zip(dst, src):
        x, y, u, v = (x - org[0]) * PM, (org[1] - y) * PM, u * k, v * k
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        b += [u, v]
    h = np.linalg.lstsq(np.array(A, float), np.array(b, float), rcond=None)[0]
    return im.transform((round(mm[0] * PM), round(mm[1] * PM)), Image.PERSPECTIVE, tuple(h), Image.BICUBIC)


def spread(rgb, good):
    """what isn't plastic takes the nearest plastic's colour"""
    i = ni.distance_transform_edt(~good, return_distances=False, return_indices=True)
    return np.where(good[..., None], rgb, np.stack([G(rgb[..., c], 2)[i[0], i[1]] for c in range(3)], -1))


TAPES = ["YOSHI'S STORY", "PILOTWINGS 64", "WAVE RACE 64", "STAR FOX 64", "SUPER MARIO 64  8 MB"]  # from the foot of the pile up


def cart():
    im = Image.open(RAW / "v2_N1.jpg").convert("RGB")
    shut = fl(flat(im, (132, 100), ORG, [(-33, 0), (33, 0), (33, 70), (-33, 70)], [(975, 455), (1378, 810), (1795, 465), (1398, 110)]))
    good = ni.binary_erosion(ni.binary_opening((shut.max(-1) < 0.86) & (shut.max(-1) > 0.3), iterations=2), iterations=7)
    lab, n = ni.label(good)
    good = lab == 1 + np.argmax(ni.sum_labels(good, lab, np.arange(1, n + 1)))
    good[round(88.6 * PM) :] = False
    raw, shut = shut, spread(shut, good)
    # the label on its front, and the strips somebody has stuck on the ends so they can be told apart in a pile
    u, v = np.meshgrid(np.arange(132 * PM), np.arange(100 * PM))
    x0, x1, y0, y1 = 474, 1106, 236, 984  # the panel that's there for it
    bow = 26 * ((u - (x0 + x1) / 2) / ((x1 - x0) / 2)) ** 2
    q = np.maximum(np.abs(u - (x0 + x1) / 2) - (x1 - x0) / 2 + 30, np.abs(v - (y0 + bow + y1) / 2) - (y1 - y0 - bow) / 2 + 30)
    both = np.hypot(np.maximum(np.abs(u - (x0 + x1) / 2) - (x1 - x0) / 2 + 30, 0), np.maximum(np.abs(v - (y0 + bow + y1) / 2) - (y1 - y0 - bow) / 2 + 30, 0)) + np.minimum(q, 0) - 30
    on = G(np.clip(0.5 - both, 0, 1), 0.7)[..., None]
    mid = (x0 + x1) / 2
    shade = G(on[..., 0], 5)[..., None]
    bare = shut * (1 - 0.35 * shade * (1 - on))
    for name, big in (("cart_shut", ("MARIO", "KART 64")), ("cart_plain", ("GAME", "PAK"))):
        paper, f = fibre(100 * PM, 132 * PM, 51, (0.93, 0.915, 0.87))
        rows = [(text, mid - ImageFont.truetype(str(SANS), 236).getlength(text) / 2, y, 236, SANS) for text, y in zip(big, (530, 740))]
        rows += [(text, mid - ImageFont.truetype(str(MONO), 46).getlength(text) / 2, y, 46, MONO) for text, y in (("NINTENDO 64 GAME PAK" if name == "cart_shut" else "NINTENDO 64", 312), ("PROPERTY OF", 846), ("NINTENDO", 904))]
        paper = ink(paper, f, typed((132 * PM, 100 * PM), rows, 52), soak=0.9)
        save(name, bare * (1 - on) + 0.9 * paper * on, q=94)
    W, H = 1024, 160
    tapes = []
    for i, text in enumerate(TAPES):
        paper, f = fibre(H, W, 60 + i, (0.93, 0.915, 0.87))
        px = 116 if len(text) < 16 else 82
        tapes.append(ink(paper, f, typed((W, H), [(text, (W - ImageFont.truetype(str(MONO), px).getlength(text)) / 2 + (i % 3 - 1) * 14, 80 + 0.28 * px + (i % 2) * 5, px, MONO)], 70 + i), soak=0.9, wear=0.22))
    save("cart_tape", np.concatenate(tapes), q=94)
    open_ = fl(flat(im, (132, 100), ORG, [(-58, 0), (58, 0), (58, 57), (-58, 57)], [(60, 510), (700, 1110), (1095, 765), (430, 188)]))
    save("cart_open", open_, q=95)
    # its long edge with the contacts in it: from above, the photograph has it as a narrow strip
    h, w = 19 * PM, 132 * PM
    g = np.random.default_rng(5)
    base = np.array([0.545, 0.553, 0.565], np.float32) * (1 + 0.035 * G(g.normal(0, 1, (h, w)), 1.1)[..., None] * 1.5 + 0.02 * G(g.normal(0, 1, (h, w)), 14)[..., None] * 25)
    yy = np.arange(h)[:, None] / PM  # mm from the top
    line = np.exp(-((yy - 9.3) / 0.16) ** 2)
    base = base * (1 - 0.62 * line[..., None]) * (1 + 0.10 * np.exp(-((yy - 9.75) / 0.18) ** 2))[..., None]
    k = 1.0989
    strip = Image.fromarray(u8(raw)).crop((round(372 * k), round(966 * k), round(1112 * k), round(1012 * k))).resize((round(66 * PM), round(8.4 * PM)), Image.LANCZOS)
    strip = strip.transform(strip.size, Image.AFFINE, (1, 0, 0, 0.030, 1, -11), Image.BICUBIC)  # it was taken a little from the side
    x0, y0 = round((66 - 33) * PM), round(4.6 * PM)
    hole = np.zeros((h, w), np.float32)
    hole[y0 - 14 : y0 + strip.height + 10, x0 - 8 : x0 + strip.width + 8] = 1
    hole = G(hole, 1.0)
    e = base * (1 - hole[..., None]) + 0.02 * hole[..., None]
    e[y0 : y0 + strip.height, x0 : x0 + strip.width] = fl(strip) * np.clip(np.linspace(0.35, 1.15, strip.height), 0, 1)[:, None, None]
    save("cart_edge", e, q=94)


# ---------------------------------------------------------------------------------------------------------------- the game makers: folded cards, their name on both sides
CARDS = dict(enix=("ENIX", 1000), capcom=("CAPCOM", 1150), namco=("NAMCO", 1100), ff=("FINAL FANTASY", 1900))
LEAF = 520


def cards():
    for i, (name, (text, wide)) in enumerate(CARDS.items()):
        k = 1.1
        w, h = round(wide * k), round(LEAF * k)
        rgb, f = fibre(h, w, 60 + i, (0.935, 0.925, 0.895), 0.028)
        px = round(400 * k)
        px = round(px * min(1, (w - 150 * k) / ImageFont.truetype(str(SANS), px).getlength(text)))
        ft = ImageFont.truetype(str(SANS), px)
        tw = ft.getlength(text)
        rgb = ink(rgb, f, typed((w, h), [(text, (w - tw) / 2, h * 0.5 + 0.35 * px + 6, px, SANS)], i), soak=1.0)
        m = round(24 * k)
        t = round(4 * k)
        for a, b, c, d in ((m, m + t, m, w - m), (h - m - t, h - m, m, w - m), (m, h - m, m, m + t), (m, h - m, w - m - t, w - m)):
            rgb[a:b, c:d] *= 0.4
        save(f"card_{name}", aged(rgb, 70 + i, 0.03))


# ---------------------------------------------------------------------------------------------------------------- the listing it all stands on
CODE = """/* stream.c  --  read the next part of the level while the player is still in this one */
#include "disc.h"
#include "level.h"

#define SECTOR      2048
#define AHEAD       48          /* sectors kept in front of the player */
#define SLOTS       3

static unsigned char  ring[AHEAD][SECTOR];
static int            head, tail, want;
static long           next_lba;

static int free_sectors(void)
{
    int n = tail - head - 1;
    return n < 0 ? n + AHEAD : n;
}

void stream_open(const struct level *lv)
{
    head = tail = want = 0;
    next_lba = lv->first_sector;
    disc_seek(next_lba);
}

/* called once a frame. never waits: if the head isn't there yet, the old part is drawn again */
void stream_tick(void)
{
    int n = free_sectors();

    while (n-- > 0 && disc_ready()) {
        if (disc_read(ring[head], SECTOR) != SECTOR) {
            disc_seek(next_lba);        /* a scratch: go back and try once more */
            return;
        }
        head = (head + 1) % AHEAD;
        next_lba++;
    }
}

int stream_take(void *to, int sectors)
{
    int i;

    for (i = 0; i < sectors; i++) {
        if (tail == head)
            return i;                   /* ran dry */
        copy_words((long *)to + i * (SECTOR / 4), ring[tail], SECTOR / 4);
        tail = (tail + 1) % AHEAD;
    }
    return sectors;
}

void load_part(int slot, int part)
{
    struct part_head h;

    if (slot < 0 || slot >= SLOTS)
        return;
    stream_take(&h, 1);
    textures_up(slot, h.tex, h.tex_count);
    mesh_set(slot, h.mesh, h.mesh_count);
    music_cue(h.track);
    part_now[slot] = part;
}

/* on a cartridge this whole file is one line. there's just nowhere to put the level */""".splitlines()


def road():
    LINE, ROWS, WIDE = 42, 66, 2413  # 240 mm of paper, six lines an inch, eleven inches to a page; a tenth of a mm a px
    w, h = LINE * ROWS, WIDE
    rgb, f = fibre(w, h, 91, (0.915, 0.92, 0.885), 0.026)  # as it's printed: lines across, then turned
    for r in range(0, ROWS, 6):
        rgb[r * LINE : (r + 3) * LINE, 120 : h - 120] *= np.array([0.80, 0.93, 0.83])
    rows = [(f"{i + 1:4d}  {t}"[:88], 190, (i + 1) * LINE - 11, 40, MONO) for i, t in enumerate(CODE[:ROWS])]
    rgb = ink(rgb, f, 0.9 * typed((h, w), rows, 17), (0.13, 0.13, 0.15), soak=0.7, wear=0.4)
    yy, xx = np.mgrid[0:w, 0:h]
    for x in (62, h - 62):
        d = np.hypot(xx - x, (yy + 63) % 127 - 63)
        hole = np.clip(20 - d, 0, 1)
        rgb = rgb * (1 - hole[..., None]) + 0.03 * hole[..., None]
        rgb *= 1 - 0.18 * (np.exp(-((np.abs(d - 21)) / 1.5) ** 2))[..., None]
    for x in (120, h - 120):
        dots = np.exp(-((xx - x) / 1.6) ** 2) * (yy % 12 < 7)
        rgb *= 1 - 0.28 * dots[..., None]
    fold = np.minimum(yy, w - yy)
    rgb *= (1 - 0.30 * np.exp(-(fold / 2.0) ** 2) * (xx % 14 < 9))[..., None]
    rgb = np.transpose(rgb, (1, 0, 2))[::-1]  # the paper runs to the right, its lines away from us
    save("road", rgb, q=91)
    # the same on somebody's screen, behind
    W, H = 1280, 960
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    ft = ImageFont.truetype(str(MONO), 27)
    for i, t in enumerate(CODE[27:60]):
        d.text((46, 34 + 27 * i), t[:74], font=ft, fill=230)
    g = fl(m)
    g = g + 0.55 * G(g, 5)
    out = np.array([0.35, 1.0, 0.55]) * g[..., None] + np.array([0.012, 0.03, 0.02])
    save("screen", out * (0.82 + 0.18 * np.cos(np.arange(H) * np.pi))[:, None, None], q=92)
    # what's printed on the disc: one black ink on bare silver, what it holds left open in it. White is ink; the middle is the hub's
    W = 2048
    m = Image.new("L", (W, W), 0)
    d = ImageDraw.Draw(m)
    R_ = W / 2
    at = lambda x, y: (R_ * (1 + x), R_ * (1 - y))
    text = lambda x, y, t, px, fill=255, anchor="ms", f=SANS: d.text(at(x, y), t, font=ImageFont.truetype(str(f), px), fill=fill, anchor=anchor)
    d.ellipse((*at(-0.955, 0.955), *at(0.955, -0.955)), fill=255)
    d.rectangle((0, 0, W, at(0, -0.285)[1]), fill=0)  # its upper half is bare
    text(0, -0.71, "650 MB", 500, 0)
    text(0, -0.845, "MADE IN JAPAN", 100, 0)
    text(0, 0.66, "COMPACT DISC", 190)
    text(0, 0.55, "DATA STORAGE", 112)
    text(-0.655, 0.02, "PRE-", 84)
    text(-0.655, -0.07, "PRODUCTION", 84)
    text(-0.655, -0.16, "COPY", 84)
    text(0.655, 0.02, "NOT", 84)
    text(0.655, -0.07, "FOR", 84)
    text(0.655, -0.16, "SALE", 84)
    d.rectangle((*at(-0.62, 0.505), *at(0.62, 0.493)), fill=255)
    g = np.random.default_rng(31)
    a = G(fl(m), 0.8)
    a *= 1 - 0.5 * (G(g.normal(0, 1, (W, W)), 1.1) * 3.9 > 3.1)  # a few pinholes in the ink
    Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).convert("RGB").save(OUT / "disc_face.png")
    print("disc_face", m.size)


# ---------------------------------------------------------------------------------------------------------------- the toy, for where it stands nearest
def toy():
    """Its photograph wasn't sharp where its front says SONY. The same word is sharp on the lid of the machine from the film's first picture: it goes where the smudge is."""
    import json

    T = json.loads((R / "scenes/playstation-toys/toy.json").read_text("utf-8"))
    r = fl(Image.open(PUB / "img/pst/toy.png"))
    rgb, a = r[..., :3].copy(), r[..., 3]
    h, w = a.shape
    x0, y0, x1, y1 = T["box"]
    Rm, t = np.array(T["R"]), np.array(T["t"])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    ray = np.stack([((xx + 0.5) / w * (x1 - x0) + x0 - T["c"][0]) / T["f"], ((yy + 0.5) / h * (y1 - y0) + y0 - T["c"][1]) / T["f"], np.ones_like(xx)], -1) @ Rm  # into the box's own axes
    eye = -Rm.T @ t
    k = -eye[1] / ray[..., 1]
    u, v = eye[0] + k * ray[..., 0], eye[2] + k * ray[..., 2]  # along its front, and up it
    at = lambda px, py: (u[py, px], v[py, px])
    l, b = at(908, 1238)
    r_, b1 = at(1068, 1222)
    wide = r_ - l
    high = wide / 5.6
    base = lambda q: b + (b1 - b) * (q - l) / wide
    # the smudge out: the plastic round it, carried over
    near = ((u > l - 0.22 * wide) & (u < r_ + 0.2 * wide) & (v - base(u) > -0.8 * high) & (v - base(u) < 2.1 * high)).astype(np.float32)
    word = ((u > l - 0.10 * wide) & (u < r_ + 0.08 * wide) & (v - base(u) > -0.45 * high) & (v - base(u) < 1.55 * high)).astype(np.float32)
    good = near * (1 - word)
    fill = np.stack([G(rgb[..., c] * good, 16) for c in range(3)], -1) / np.maximum(G(good, 16), 1e-4)[..., None]
    fill = fill + 0.006 * np.random.default_rng(3).normal(0, 1, (h, w))[..., None]
    soft = G(word, 4)[..., None]
    rgb = rgb * (1 - soft) + fill * soft
    # and the word in
    m = fl(Image.open(PUB / "img/psp/machine.png").convert("L"))
    quad = [(590 + x / 4, 650 + y / 4) for x, y in ((218, 114), (1298, 482), (1203, 534), (125, 172))]  # its corners there: top left, and on round
    A, B = [], []
    for (p, q), (X, Y) in zip([(0, 1), (1, 1), (1, 0), (0, 0)], quad):
        A += [[p, q, 1, 0, 0, 0, -p * X, -q * X], [0, 0, 0, p, q, 1, -p * Y, -q * Y]]
        B += [X, Y]
    H = np.append(np.linalg.solve(np.array(A, float), np.array(B, float)), 1).reshape(3, 3)
    ink_ = np.zeros((h, w), np.float32)
    for dx in (-0.33, 0, 0.33):
        for dy in (-0.33, 0, 0.33):
            p, q = (u + dx * np.gradient(u, axis=1) - l) / wide, (v + dy * np.gradient(v, axis=0) - base(u)) / high
            g = np.stack([p, q, np.ones_like(p)], -1) @ H.T
            X, Y = g[..., 0] / g[..., 2], g[..., 1] / g[..., 2]
            inside = (p > -0.02) & (p < 1.02) & (q > -0.08) & (q < 1.08)
            ink_ += inside * np.clip((0.72 - ni.map_coordinates(m, [np.where(inside, Y, 0), np.where(inside, X, 0)], order=1)) / 0.42, 0, 1) / 9
    rgb = rgb * (1 - 0.86 * ink_[..., None]) + 0.86 * ink_[..., None] * np.array([0.17, 0.155, 0.14])
    save("toy", rgb, a)


JOBS = dict(walls=walls, signs=signs, machines=machines, solids=solids, lid=lid, cart=cart, cards=cards, road=road, toy=toy)
if __name__ == "__main__":
    for k, job in JOBS.items():
        if not ONLY or k in ONLY:
            job()
