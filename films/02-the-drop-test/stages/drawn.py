"""What is pinned to the wall in the film's second half: two of Nokia's own patents, a photograph of the phone it did bring out, the stamp that goes over that, and what is left when there are none.

The patents are not pictures of the two phones the story tells of. Nobody has published those. They are what Nokia had filed by then, and each says so on its label.
"""
import functools

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, binary_opening, gaussian_filter
from scipy.ndimage import label as label_

from stage_core import pictures, props
from stage_core.kit import rounded

PAPER = .088, .124
HIGH = 2048
WIDE = round(HIGH * PAPER[0] / PAPER[1])
PER = HIGH / PAPER[1]                       # pixels to a metre


def paper(seed, tone=(.70, .685, .635)):
    n, fine = props.noise(HIGH, WIDE, 3, seed), props.noise(HIGH, WIDE, 420, seed + 1, 2)
    it = np.float32(tone) * (.94 + .07 * n + .06 * (fine - .5))[..., None]
    yy, xx = np.mgrid[:HIGH, :WIDE]
    edge = np.minimum(np.minimum(xx, WIDE - 1 - xx), np.minimum(yy, HIGH - 1 - yy))
    return it * (1 - .12 * np.exp(-edge / 18))[..., None]


def filed(code, *parts):
    """The ink of one of its sheets. `parts`: (what of the scan, in its pixels; the middle and how wide it is on ours, in metres)."""
    im = pictures.photo(code)[0].convert("L")
    ink = np.zeros((HIGH, WIDE), np.float32)
    for (a, b, c, d), (x, y), wide in parts:
        w = round(wide * PER)
        h = round(w * (d - b) / (c - a))
        one = 1 - np.asarray(im.crop((a, b, c, d)).resize((w, h), Image.Resampling.LANCZOS), np.float32) / 255
        x0, y0 = round(x * PER - w / 2), round(y * PER - h / 2)
        ink[y0:y0 + h, x0:x0 + w] = np.maximum(ink[y0:y0 + h, x0:x0 + w], one)
    return np.clip((ink - .06) * 1.15, 0, 1)


def label(im, text, y=.1155, seed=7):
    """A typed strip, stuck on at its foot: what it is and when it was filed."""
    over, size = 2, 92
    font = props.mono(size * over)
    w, h = round(font.getlength(text) / over) + 76, 136
    strip = Image.new("L", (w * over, h * over))
    ImageDraw.Draw(strip).text((w * over / 2, h * over * .52), text, font=font, fill=255, anchor="mm")
    ink = np.asarray(strip.resize((w, h), Image.Resampling.BOX), np.float32) / 255
    x0, y0 = (WIDE - w) // 2, round(y * PER - h / 2)
    shade = np.zeros((HIGH, WIDE), np.float32)
    shade[y0 + 4:y0 + h + 7, x0 + 2:x0 + w + 4] = .5
    im = im * (1 - gaussian_filter(shade, 5))[..., None]
    card = np.float32([.86, .84, .77]) * (.96 + .06 * props.noise(h, w, 30, seed, 3))[..., None]
    ink = (ink * (.80 + .25 * props.noise(h, w, 60, seed + 1, 3)))[..., None]
    im[y0:y0 + h, x0:x0 + w] = card * (1 - ink) + ink * np.float32([.06, .055, .06])
    return im


def lies(ink, base):
    return base * (1 - .92 * ink[..., None]) + .92 * ink[..., None] * np.float32([.045, .045, .055])


ONE = ((251, 190, 2117, 290), (.044, .0085), .078), ((380, 380, 1980, 3070), (.0440, .0600), .0554)     # its head, and its first figure
TWO = ((328, 205, 2194, 300), (.044, .0085), .078), ((300, 360, 2130, 1690), (.0435, .0590), .0800)     # its head, and its second


def filed98():
    """US 6,415,138 B2, sheet 1 of 3: a phone whose whole front is a screen that is touched."""
    return props.opaque(np.clip(label(lies(filed("US6415138", *ONE), paper(311)), "NOKIA PATENT, FILED 1998"), 0, 1))


def filed04():
    """US 2005/0237310 A1, sheet 2 of 3: a finger on a screen of squares."""
    return props.opaque(np.clip(label(lies(filed("US20050237310", *TWO), paper(331)), "NOKIA PATENT, FILED 2004", seed=17), 0, 1))


# ---- the two drawings, off their pages -------------------------------------------------------------------------------

#       what of each scan is lifted, in its pixels, and how many metres one of those is on our sheet
LIFT98 = (612, 396, 1708, 3070), .0554 / 1600
LIFT04 = (600, 380, 1980, 1690), .0800 / 1830
FIG98, FIG04 = 2905, 1556                  # and what the drawing is called is under these rows
MARGIN, DEEP, ROUND = .0050, .0046, .0030   # each is on a plate of clear acrylic: how much there is round the drawing, how thick, and how round its corners
HOLE = -.0235, -.0105, .0017                # in the second one, for its price: from its middle, and how wide
AIR = .0060                                 # round what it throws on its page


def spot98():
    """The middle of what is lifted, from the middle of the sheet; and how big it is."""
    return lifted_from(LIFT98, ONE[1])


def spot04():
    return lifted_from(LIFT04, TWO[1])


def lifted_from(lift, part):
    (a, b, c, d), per = lift
    (x0, y0, x1, y1), (x, y), _ = part
    return np.array([x - PAPER[0] / 2 + ((a + c) / 2 - (x0 + x1) / 2) * per, PAPER[1] / 2 - y - ((b + d) / 2 - (y0 + y1) / 2) * per, 0]), ((c - a) * per, (d - b) * per)


def ink_of(code, lift):
    return 1 - np.asarray(pictures.photo(code)[0].convert("L").crop(lift[0]), np.float32) / 255


def poly(shape, pts):
    """A mask of it. `pts` in its pixels."""
    im = Image.new("L", shape[::-1])
    ImageDraw.Draw(im).polygon([tuple(p) for p in pts], fill=255)
    return np.asarray(im, np.float32) / 255


def heavier(ink):
    """A cut is wider than the pen's line it goes along."""
    return np.clip(gaussian_filter(ink, 1.7) * 2.6 - .12, 0, 1)


@functools.lru_cache
def ink98():
    """The phone of the first patent: all its outline holds, without the numbers' lines that run into it."""
    ink = ink_of("US6415138", LIFT98)
    (a, b, _, _), _ = LIFT98
    at = lambda x, y: (x * 2.32 - a, y * 2.4102 - b)                             # from a sheet 1000 wide
    free, _ = label_(np.pad(ink, 4) < .35)                                      # the lines to its numbers cut what is round it into pieces, so it is joined up again outside
    inside = binary_opening((free != free[0, 0])[4:-4, 4:-4], iterations=14)
    some, n = label_(inside)
    inside = some == 1 + np.argmax([np.sum(some == i) for i in range(1, n + 1)])
    inside = gaussian_filter(binary_dilation(inside, iterations=3).astype(np.float32), 1.0)
    for x0, y0, x1, y1 in ((598, 736, 650, 768), (604, 832, 650, 880), (676, 734, 699, 768), (676, 872, 698, 930), (707, 500, 722, 530), (707, 742, 722, 762), (707, 915, 722, 956), (276, 728, 297, 748), (301, 738, 314, 772)):
        (u0, v0), (u1, v1) = at(x0, y0), at(x1, y1)
        ink[round(v0):round(v1), round(u0):round(u1)] = 0
    inside[FIG98 - b:] = 1
    return heavier(ink * inside)


@functools.lru_cache
def ink04():
    """The one of the second, and the finger on it."""
    ink = ink_of("US20050237310", LIFT04)
    h, w = ink.shape
    (a, b, _, _), _ = LIFT04
    at = lambda x, y: (x * 2.56 - a, y * 2.3338 - b)
    finger = poly((h, w), [at(*p) for p in ((494, 448), (498, 424), (512, 403), (532, 392), (552, 392), (572, 401), (584, 416), (674, 614), (640, 622), (632, 655), (606, 666), (584, 662), (495, 476))])
    im = Image.new("L", (w, h))
    ImageDraw.Draw(im).rounded_rectangle((*at(245, 177), *at(761, 516)), 46 * 2.4, fill=255)
    its = np.maximum(finger, gaussian_filter(np.asarray(im, np.float32) / 255, 4) > .02)
    its[FIG04 - b:] = 1
    return heavier(ink * its)


def sized(ink, lift, air=0.0):
    """It on its plate, with `air` round that: its ink, how far each point is inside the plate (metres; less than nothing is outside), where from its middle, and how many pixels a metre is."""
    per = lift[1]
    w, h = ink.shape[1] * per + 2 * (MARGIN + air), ink.shape[0] * per + 2 * (MARGIN + air)
    P = min(2040 / max(w, h), 1 / per)
    W, H = round(w * P), round(h * P)
    small = np.asarray(Image.fromarray(ink).resize((round(ink.shape[1] * per * P), round(ink.shape[0] * per * P)), Image.Resampling.BOX)).clip(0, 1)
    on = np.zeros((H, W), np.float32)
    y0, x0 = (H - small.shape[0]) // 2, (W - small.shape[1]) // 2
    on[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
    x, y = (np.arange(W) - (W - 1) / 2)[None] / P, ((H - 1) / 2 - np.arange(H))[:, None] / P
    qx, qy = abs(x) - (w / 2 - air - ROUND), abs(y) - (h / 2 - air - ROUND)
    return on, ROUND - np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) - np.minimum(np.maximum(qx, qy), 0), x, y, P


def line(far, at, wide, P):
    """A line `wide` metres wide, as far in as `at`."""
    return np.clip((wide / 2 - abs(far - at)) * P + .5, 0, 1)


def over(*layers):
    """Layers of (colour, how much of it covers), the first at the bottom, as one picture."""
    rgb, a = 0.0, 0.0
    for c, k in layers:
        k = k[..., None] if np.ndim(k) == 2 else k
        rgb, a = np.float32(c) * k + rgb * (1 - k), k + a * (1 - k)
    return np.dstack([rgb / np.maximum(a, 1e-4), a]).clip(0, 1).astype(np.float32)


def holed(x, y, hole):
    """How far each point is inside a hole's edge. Without a hole, far from one."""
    return HOLE[2] - np.hypot(x - HOLE[0], y - HOLE[1]) if hole else np.full(np.broadcast(x, y).shape, -1.0, np.float32)


def etched(ink, lift):
    """What is cut into the back of the plate and filled with black: the drawing, as it was on the page."""
    on = sized(ink, lift)[0]
    return np.dstack([np.full((*on.shape, 3), np.float32([.016, .015, .017])), np.clip((on - .04) * 1.35, 0, .985)]).astype(np.float32)


def front(ink, lift, hole=False):
    """The plate itself, from its front: the polished bevel all round, brighter where it looks up at the lamp, and what little a clean sheet of acrylic gives back of the room."""
    _, far, x, y, P = sized(ink, lift)
    inside, gap = np.clip(far * P + .5, 0, 1), holed(x, y, hole)
    up = .5 + .5 * np.clip((y + .35 * x) / max(y.max(), 1e-6), -1, 1)
    lean = x * .80 - y * .42
    band = np.exp(-((lean - .010) / .0075) ** 4) + .6 * np.exp(-((lean - .0225) / .0022) ** 4)
    run = .72 + .28 * np.sin(2 * np.pi * (x * 43 + y * 31)) * np.sin(2 * np.pi * (x * 17 - y * 23) + 1)
    warm = np.float32([1.0, .80, .54])
    return over((np.float32([1, .97, .90]), inside * (.006 + .045 * band * np.clip(.35 + y / (2 * y.max()), 0, 1))),
                (warm * .30, line(far, .0009, .0018, P) * .34), (warm * (.40 + .60 * up * run)[..., None], line(far, .00026, .00052, P) * .95), (warm * (.30 + .50 * up * run)[..., None], line(far, .00185, .00020, P) * .8),
                (warm * .85, line(-gap, .00022, .00044, P) * .9 * (gap < 0)))


def back(ink, lift, hole=False):
    """Its far face, which only shows at its edge."""
    _, far, x, y, P = sized(ink, lift)
    return over((np.float32([.62, .48, .32]), line(far, .00022, .00044, P) * .75), (np.float32([.5, .4, .3]), line(-holed(x, y, hole), .0002, .0004, P) * .7))


def falls(ink, lift, hole=False):
    """What the lamp throws on the page through it: the ink's shadow, its edges' shadow, and beside those the light the edges took from there, gathered into a thin bright line."""
    on, far, x, y, P = sized(ink, lift, AIR)
    n = props.noise(*on.shape, 13, 341, 2)
    shade = np.clip(gaussian_filter(np.clip((on - .05) * 1.2, 0, 1), .00034 * P) * 1.15, 0, 1)
    rim = gaussian_filter(line(far, .0012, .0026, P), .00045 * P)
    gathered = gaussian_filter(line(far + .0007 * (n - .5), -.0008, .0005, P), .00022 * P) * (.18 + .82 * np.clip((.1 - y / y.max()) * 1.3, 0, 1)) * np.clip(2.6 * (n - .30), 0, 1)
    soft = gaussian_filter(line(far, -.0012, .0022, P), .0006 * P)
    ring = gaussian_filter(line(-holed(x, y, hole), .0004, .0008, P), .0002 * P)
    return over((np.float32([.10, .075, .055]), np.clip(.07 * np.clip(far * P + .5, 0, 1) + .42 * rim + .40 * ring, 0, 1)), (np.float32([.075, .060, .050]), .52 * shade), (np.float32([1.0, .86, .62]), np.clip(.14 * soft + .80 * gathered, 0, 1)))


def polish():
    """Its side: a polished edge, which holds more light than its faces do, in streaks along it."""
    h, w = 1024, 64
    y, x = np.mgrid[:h, :w]
    n = gaussian_filter(np.random.default_rng(343).normal(0, 1, (h, w)), (60, 2.2))
    v = .52 + .16 * n / n.std() + .40 * np.exp(-np.minimum(x, w - 1 - x) / 3.0)
    return np.dstack([np.clip(v, .05, 1)[..., None] * np.float32([1.0, .82, .58]), np.full((h, w), .80)]).clip(0, 1).astype(np.float32)


LIFTED = {"98.ink": lambda: etched(ink98(), LIFT98), "98.front": lambda: front(ink98(), LIFT98), "98.back": lambda: back(ink98(), LIFT98), "98.falls": lambda: falls(ink98(), LIFT98),
          "04.ink": lambda: etched(ink04(), LIFT04), "04.front": lambda: front(ink04(), LIFT04, True), "04.back": lambda: back(ink04(), LIFT04, True), "04.falls": lambda: falls(ink04(), LIFT04, True), "polish": polish}


def left(code, part, seed, words, lift, label_seed):
    """A page once its drawing is gone from it: where the pen was pressed there is hardly a mark."""
    ink = filed(code, *part)
    (a, b, c, d), per = lift
    (x0, y0, x1, y1), (x, y), _ = part[1]
    u0, v0 = (x + (a - (x0 + x1) / 2) * per) * PER, (y + (b - (y0 + y1) / 2) * per) * PER
    m = np.zeros_like(ink)
    m[max(round(v0), 0):round(v0 + (d - b) * per * PER), max(round(u0), 0):round(u0 + (c - a) * per * PER)] = 1
    return props.opaque(np.clip(label(lies(ink * (1 - .90 * gaussian_filter(m, 3)), paper(seed)), words, seed=label_seed), 0, 1))


def left98():
    return left("US6415138", ONE, 311, "NOKIA PATENT, FILED 1998", LIFT98, 7)


def left04():
    return left("US20050237310", TWO, 331, "NOKIA PATENT, FILED 2004", LIFT04, 17)


def away():
    """The first of them with its face to the wall: plain, but for what shows through."""
    through = gaussian_filter(filed("US6415138", *ONE)[:, ::-1], 3.2)
    return props.opaque(np.clip(paper(321, (.67, .655, .605)) * (1 - .17 * through)[..., None], 0, 1))


def shop08():
    """A photograph of the one they did bring out: the 5800, printed with a white border."""
    im = np.asarray(pictures.photo("N5800")[0].rotate(-33, Image.Resampling.BICUBIC, expand=True, fillcolor=(255, 255, 255)), np.float32) / 255
    im = im ** 2.2
    here = np.argwhere(im.min(2) < .80)
    (y0, x0), (y1, x1) = here.min(0), here.max(0)
    im = im[y0:y1, x0:x1]
    h = round(.0960 * PER)
    w = round(h * im.shape[1] / im.shape[0])
    if w > .0740 * PER:
        w, h = round(.0740 * PER), round(.0740 * PER * im.shape[0] / im.shape[1])
    im = np.dstack([np.asarray(Image.fromarray(im[..., i]).resize((w, h), Image.Resampling.LANCZOS)) for i in range(3)]).clip(0, 1)
    border = .0042 * PER
    ground = np.ones((HIGH, WIDE, 3), np.float32) * np.float32([.86, .86, .84])
    inside = rounded(WIDE, HIGH, (border, border, WIDE - border, .1065 * PER), 2)[..., None]
    y = np.linspace(0, 1, HIGH)[:, None, None]
    studio = np.float32([.60, .62, .64]) * (1.12 - .50 * y)                     # the white it was cut out on, as grey paper, with a light on it
    out = ground * (1 - inside) + inside * studio
    x0, y0 = (WIDE - w) // 2, round(.0555 * PER - h / 2)
    shade = np.zeros((HIGH, WIDE), np.float32)
    shade[y0:y0 + h, x0:x0 + w] = im.min(2) < .72
    out *= (1 - .42 * gaussian_filter(np.roll(shade, (26, 14), (0, 1)), 26) * inside[..., 0])[..., None]
    part = out[y0:y0 + h, x0:x0 + w]
    part[:] = np.where(gaussian_filter((im.min(2) < .86).astype(np.float32), 1.0)[..., None] > .5, im, part)
    return props.opaque(np.clip(label(out * (.985 + .02 * props.noise(HIGH, WIDE, 300, 351, 2))[..., None], "NOKIA 5800, NOV 2008", seed=27), 0, 1))


def stamp():
    """DELAYED, off a rubber stamp: more ink at the letters' edges than in them, and not everywhere."""
    w, h, over = 1100, 330, 2
    im = Image.new("L", (w * over, h * over))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((24 * over, 24 * over, (w - 24) * over, (h - 24) * over), 26 * over, outline=255, width=17 * over)
    size = 10
    while props.face(size + 2).getlength("DELAYED") < (w - 150) * over:
        size += 2
    d.text((w * over / 2, h * over / 2 + 6), "DELAYED", font=props.face(size), fill=255, anchor="mm")
    ink = np.asarray(im.resize((w, h), Image.Resampling.BOX), np.float32) / 255
    thin, worn, fine = np.clip(ink - .55 * gaussian_filter(ink, 9), 0, 1), props.noise(h, w, 7, 361, 4), props.noise(h, w, 150, 362, 2)
    a = ink * np.clip(.50 + .55 * thin + 1.1 * (worn - .42) + .9 * (fine - .5), .10, 1)
    return np.dstack([np.full((h, w, 3), np.float32([.60, .045, .035])), np.clip(a, 0, .93)]).astype(np.float32)
