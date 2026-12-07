"""Film 2's pictures: each a function that gives back its colours, 0 to 1, and how much of it is there."""
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from stage_core import props
from stage_core.kit import rounded

PHONE, ROUND, RIM = (.0610, .1150, .0116), .0092, .0021                         # the 2007 phone, in metres: wide, high, deep; its corners; its rim
ROLL, FOOT = .0046, .0236                                                        # its back comes round to the rim in one curve of that radius; how much of its lower end is black plastic
PER = 2048 / PHONE[1]                                                           # pixels to a metre on it
SCREEN = (.0494, .0741)
FRONT = PHONE[0] - 1.8 * RIM, PHONE[1] - 1.8 * RIM                                # the glass, inside the rim


def sheet(w, h):
    return round(w * PER), round(h * PER)


def glass():
    """The whole front: black under glass, a slot to listen at, one button."""
    w, h = sheet(*FRONT)
    black = np.ones((h, w, 3), np.float32) * np.float32([.034, .035, .040])
    mid = w / 2
    slot = rounded(w, h, (mid - 98, 128, mid + 98, 150), 11)[..., None]
    black = black * (1 - slot) + slot * np.float32([.16, .16, .165]) * (.6 + .4 * (np.indices((h, w)).sum(0) % 9 > 3))[..., None]
    y = h - (PHONE[1] - SCREEN[1]) / 4 * PER + RIM * PER * .4
    r = .0053 * PER
    yy, xx = np.mgrid[:h, :w]
    far = np.hypot(xx - mid, yy - y)
    dish = np.clip((r - far) / 2, 0, 1)[..., None]
    lean = .5 + .5 * (yy - y) / r                                               # it is hollow: dark at its top, where the light can't get, pale at its foot
    black = black * (1 - dish) + dish * (np.float32([.020, .020, .023]) + .055 * np.clip(lean, 0, 1)[..., None] ** 2)
    edge = np.exp(-((far - r) / 2.6) ** 2)[..., None]
    black = black + edge * (.04 + .14 * np.clip(lean, 0, 1)[..., None])
    s = .0019 * PER
    line = np.clip(rounded(w, h, (mid - s, y - s, mid + s, y + s), s * .42) - rounded(w, h, (mid - s + 5, y - s + 5, mid + s - 5, y + s - 5), s * .42 - 4), 0, 1)[..., None]
    black = black * (1 - line) + line * np.float32([.50, .50, .52])
    return np.dstack([np.clip(black, 0, 1), rounded(w, h, (0, 0, w - 1, h - 1), (ROUND - .9 * RIM) * PER)]).astype(np.float32)


def sign(i, n):
    """What is on the square `i`, as a child would draw it: a letter, a sun, a clock. They are the film's own."""
    k, o = n * 4 / 100, 4
    im = Image.new("L", (n * o, n * o))
    d = ImageDraw.Draw(im)
    S = lambda *v: [a * k for a in v]
    line = lambda *v, w=7: d.line(S(*v), fill=255, width=round(w * k), joint="curve")
    ring = lambda x, y, r, w=7: d.ellipse(S(x - r, y - r, x + r, y + r), outline=255, width=round(w * k))
    full = lambda x, y, r: d.ellipse(S(x - r, y - r, x + r, y + r), fill=255)
    box_ = lambda a, b, c, e, r=6, w=7: d.rounded_rectangle(S(a, b, c, e), r * k, outline=255, width=round(w * k))
    if i == 0:                                                                  # a word said
        d.rounded_rectangle(S(20, 24, 80, 64), 18 * k, fill=255), d.polygon(S(32, 58, 30, 80, 52, 62), fill=255)
    elif i == 1:                                                                # a month
        box_(22, 22, 78, 78), d.rectangle(S(22, 22, 78, 38), fill=255)
        for y in 50, 64:
            for x in 36, 50, 64:
                full(x, y, 4)
    elif i == 2:                                                                # a hill and the sun
        box_(18, 24, 82, 76), d.polygon(S(26, 70, 44, 46, 56, 60, 64, 52, 76, 70), fill=255), full(66, 40, 6)
    elif i == 3:                                                                # a camera
        d.rounded_rectangle(S(18, 34, 82, 76), 8 * k, fill=255), d.rectangle(S(38, 26, 62, 36), fill=255), d.ellipse(S(37, 42, 63, 68), fill=0), full(50, 55, 7)
    elif i == 4:                                                                # a film running
        d.polygon(S(34, 24, 34, 76, 78, 50), fill=255)
    elif i == 5:                                                                # a line going up
        line(22, 24, 22, 78, 80, 78), line(30, 66, 44, 50, 56, 58, 76, 30, w=8)
    elif i == 6:                                                                # a place
        d.polygon(S(31, 50, 69, 50, 50, 82), fill=255), full(50, 40, 21), d.ellipse(S(42, 32, 58, 48), fill=0)
    elif i == 7:                                                                # the sun
        full(50, 50, 15)
        for a in np.radians(np.arange(0, 360, 45)):
            line(50 + 23 * np.cos(a), 50 + 23 * np.sin(a), 50 + 33 * np.cos(a), 50 + 33 * np.sin(a))
    elif i == 8:                                                                # a clock
        ring(50, 50, 30), line(50, 32, 50, 51, 64, 58, w=6)
    elif i == 9:                                                                # sums
        for x in 34, 50, 66:
            for y in 34, 50, 66:
                d.rounded_rectangle(S(x - 6, y - 6, x + 6, y + 6), 2 * k, fill=255)
    elif i == 10:                                                               # a note
        for y in 32, 45, 58, 71:
            line(26, y, 74 if y < 70 else 56, y, w=5)
    elif i == 11:                                                               # what is set
        ring(50, 50, 17, 9)
        for a in np.radians(np.arange(0, 360, 45)):
            line(50 + 20 * np.cos(a), 50 + 20 * np.sin(a), 50 + 31 * np.cos(a), 50 + 31 * np.sin(a), w=10)
    elif i == 12:                                                               # to ring
        d.arc(S(6, -10, 94, 78), 42, 138, fill=255, width=round(13 * k))
        for a in (42, 138):
            x, y = 50 + 37.5 * np.cos(np.radians(a)), 34 + 37.5 * np.sin(np.radians(a))
            d.ellipse(S(x - 10, y - 10, x + 10, y + 10), fill=255)
    elif i == 13:                                                               # a letter
        box_(18, 28, 82, 72, 5), line(20, 32, 50, 54, 80, 32)
    elif i == 14:                                                               # the world
        ring(50, 50, 30, 6), d.ellipse(S(36, 20, 64, 80), outline=255, width=round(5 * k)), line(20, 50, 80, 50, w=5)
    else:                                                                       # a tune
        full(36, 68, 10), full(67, 62, 10), line(43, 68, 43, 30, 74, 24, 74, 62, w=7), line(43, 37, 74, 31, w=9)
    return np.asarray(im.resize((n, n), Image.Resampling.BOX), np.float32) / 255



def screen():
    """It is on: rows of plain round squares, the way that phone's were, and nobody's drawings on them."""
    w, h = sheet(*SCREEN)
    y = np.linspace(0, 1, h)[:, None, None]
    out = np.zeros((h, w, 3), np.float32) + np.float32([.012, .013, .018])
    size, gap = .0089 * PER * 1.0, (w - 4 * .0089 * PER) / 5
    rng = np.random.default_rng(7)
    tones = np.float32([[.30, .62, .30], [.88, .90, .92], [.32, .55, .80], [.80, .62, .30], [.24, .38, .62], [.90, .82, .60], [.60, .64, .68], [.84, .42, .22], [.20, .50, .76],
                        [.92, .92, .90], [.42, .44, .48], [.36, .66, .46], [.22, .60, .32], [.36, .60, .86], [.40, .62, .88], [.90, .56, .24]])
    for i in range(16):
        row, col = divmod(i, 4)
        x = gap + col * (size + gap)
        top = .062 * h + row * size * 1.50 if row < 3 else h - size * 1.34
        if row == 3 and col == 0:
            plate = np.clip((np.arange(h) - (h - size * 1.72)) / 3, 0, 1)[:, None, None]
            out = out * (1 - plate) + plate * np.float32([.17, .18, .20]) * (1.25 - .5 * y)
        a = rounded(w, h, (x, top, x + size, top + size), size * .19)[..., None]
        fall = np.clip((np.arange(h) - top) / size, 0, 1)[:, None, None]
        tone = tones[i] * (1.16 - .46 * fall) + .12 * (fall < .5) * (1 - fall)  # they bulged: a pale upper half
        out = out * (1 - a) + a * tone
        mark = np.zeros((h, w), np.float32)
        x0, y0 = round(x), round(top)
        g = sign(i, round(size))
        mark[y0:y0 + g.shape[0], x0:x0 + g.shape[1]] = g[:h - y0, :w - x0]
        pale = tones[i].mean() > .62
        out = out * (1 - .92 * mark[..., None]) + .92 * mark[..., None] * np.float32([.16, .18, .22] if pale else [.97, .98, 1.0])
        tag = rounded(w, h, (x + size * .18, top + size * 1.10, x + size * (.62 + .2 * rng.random()), top + size * 1.17), 3)[..., None] * (row < 4)
        out = out * (1 - tag) + tag * .62
    bar = (np.arange(h) < .038 * h)[:, None, None]
    out = np.where(bar, np.float32([.05, .05, .055]), out)
    for x0, x1 in ((.03, .13), (.44, .56), (.90, .965)):
        a = rounded(w, h, (x0 * w, .012 * h, x1 * w, .027 * h), 4)[..., None]
        out = out * (1 - a) + a * .66
    return props.opaque(np.clip(out, 0, 1))


def back():
    """What is flat of it: blasted aluminium, the black plastic the aerial is under, and the camera's hole."""
    w, h = sheet(PHONE[0] - 2 * ROLL, PHONE[1] - 2 * ROLL)
    n, fine = props.noise(h, w, 3, 11), props.noise(h, w, 500, 12, 2)
    v = (.47 + .03 * (n - .5) + .06 * (fine - .5))[..., None] * np.float32([1.0, 1.017, 1.036])
    y = h - (FOOT - ROLL) * PER
    seam = np.exp(-((np.arange(h) - y) / 1.6) ** 2)[:, None, None]
    foot = np.clip((np.arange(h) - y) / 1.5, 0, 1)[:, None, None]
    v = (v * (1 - foot) + foot * np.float32([.016, .0165, .018])) * (1 - .6 * seam)
    yy, xx = np.mgrid[:h, :w]
    far = np.hypot(xx - .105 * w, yy - .055 * h)
    v = v * (1 - .96 * np.clip((58 - far) / 2, 0, 1))[..., None] + (.14 * np.exp(-((far - 60) / 3) ** 2) + .07 * np.exp(-((far - 24) / 5) ** 2))[..., None]
    return np.dstack([np.clip(v, 0, 1), rounded(w, h, (0, 0, w - 1, h - 1), (ROUND - ROLL) * PER)]).astype(np.float32)


def side():
    """Its plain side: the same metal, a little brighter where it turns towards the front."""
    n = 512
    fine = props.noise(n, n, 160, 13, 2)
    return props.opaque((.25 + .06 * (fine - .5))[..., None] * np.float32([.97, .985, 1.0]))


# ---- what the corner does to the glass -------------------------------------------------------------------------------

def broken(seed=11):
    """The cracks from its lower left corner, as lines of (x, y) pixels on the glass, each with how thick it is. A crack never crosses another: it stops where it meets one."""
    w, h = sheet(*FRONT)
    g, start, most = np.random.default_rng(seed), np.array([.050 * w, h - .030 * w]), np.hypot(w, h)
    taken, lines = np.zeros((h // 2 + 2, w // 2 + 2), np.int32), []

    def grow(p, a, far, thick, wander=.022, own=0):
        """One crack from `p`, at first in the way of `a`, until it has gone `far`, is off the glass or has met another."""
        me, way, turn, gone, marks = len(lines) + 1, [p.copy()], 0.0, 0.0, []
        while gone < far:
            turn = .90 * turn + g.normal(0, wander * .30)
            a += turn * .42
            p = p + 5 * np.array([np.cos(a), -np.sin(a)])
            gone += 5
            way.append(p.copy())
            y, x = int(p[1]) // 2, int(p[0]) // 2
            if not (0 <= x < taken.shape[1] and 0 <= y < taken.shape[0]):
                break
            if gone > 26 and np.linalg.norm(p - start) > 70 and taken[max(y - 1, 0):y + 2, max(x - 1, 0):x + 2].max() not in (0, own):
                break
            if taken[y, x] and gone > 26 and np.linalg.norm(p - start) > 70 and taken[y, x] != own:
                break
            marks.append((y, x))
        for y, x in marks:
            taken[y, x] = me
        lines.append((np.array(way), thick))
        return me, np.array(way)

    rays = []
    for a in np.radians([47, 73, 21, 60, 8, 34, 84, 54, 14, 27, 66, 40, 78, 3]):
        rays.append(grow(start.copy(), a + g.normal(0, .02), g.choice([.18, .35, .62, 1.3], p=[.2, .25, .3, .25]) * h, g.uniform(1.0, 2.6)))
    for me, way in list(rays):                                                  # a crack that is going fast splits
        for _ in range(g.integers(1, 4)):
            if len(way) > 60:
                i = g.integers(40, len(way) - 8)
                d = way[i] - way[i - 6]
                rays.append(grow(way[i].copy(), np.arctan2(-d[1], d[0]) + g.choice([-1, 1]) * g.uniform(.22, .60), g.uniform(.08, .42) * h, g.uniform(.7, 1.6), own=me))
    for far in .026, .041, .060, .088, .13, .19, .27, .40, .56:                 # and round the corner it is bent till it goes across, in pieces
        for me, way in list(rays):
            d = np.linalg.norm(way - start, axis=1)
            i = int(np.argmax(d > far * h * g.uniform(.90, 1.12)))
            if i and g.random() < .74 - .75 * far:
                q = way[i] - start
                grow(way[i].copy(), np.arctan2(-q[1], q[0]) + np.pi / 2 * g.choice([-1, 1]) + g.normal(0, .16), g.uniform(.5, 1.5) * far * h, g.uniform(.6, 1.7), .030, own=me)
    return lines, start, most


def cracks():
    """How far from the corner each bit is in its red, 0 to 1, so they can run; how much crack there is in what it covers.
    The glass is a millimetre thick and the crack goes down through it, so beside its bright edge there is the broken face, which shows here and there."""
    w, h = sheet(*FRONT)
    lines, start, most = broken()
    edge, wall = Image.new("L", (w * 2, h * 2)), np.zeros((h, w), np.float32)
    d = ImageDraw.Draw(edge)
    g = np.random.default_rng(3)
    down = np.array([.55, -.83])                                                # which way its thickness is seen
    for way, thick in lines:
        n = len(way)
        near = np.clip(1 - np.linalg.norm(way - start, axis=1) / most, 0, 1)
        wave = lambda many: np.interp(np.arange(n), np.linspace(0, n, many), g.random(many))
        bright = np.clip(.18 + 1.0 * wave(max(n // 9, 3)) ** 1.5, 0, 1) * (.45 + .65 * near)
        deep = 15 * wave(max(n // 30, 3)) * (thick / 2) * np.clip(np.arange(n) / 12, 0, 1) * np.clip((n - np.arange(n)) / 12, 0, 1)
        shows = .55 * wave(max(n // 16, 3)) ** 2.2 * (.4 + .8 * near)
        for i in range(n - 1):
            d.line([*(way[i] * 2), *(way[i + 1] * 2)], fill=round(255 * min(bright[i], 1)), width=max(round(2 * thick * (.40 + .75 * near[i])), 1))
        part = Image.new("L", (w, h))
        q = ImageDraw.Draw(part)
        for i in range(n - 1):
            if deep[i] > 1:
                q.polygon([tuple(way[i]), tuple(way[i + 1]), tuple(way[i + 1] + down * deep[i + 1]), tuple(way[i] + down * deep[i])], fill=round(255 * min(shows[i], 1)))
        wall = np.maximum(wall, np.asarray(part, np.float32) / 255)
    for _ in range(2600):                                                       # where it hit, it is powder
        far, a = g.exponential(.016 * h), g.uniform(-.1, np.pi / 2 + .1)
        p = (start + far * np.array([np.cos(a), -np.sin(a)])) * 2
        s = g.uniform(.8, 7) * np.exp(-far / (.035 * h))
        d.polygon([tuple(p + s * g.normal(0, 1, 2)) for _ in range(3)], fill=int(g.uniform(60, 255)))
    ink = np.asarray(edge.resize((w, h), Image.Resampling.BOX), np.float32) / 255
    yy, xx = np.mgrid[:h, :w]
    far = np.hypot(xx - start[0], yy - start[1]) / most
    a = np.clip(ink + gaussian_filter(wall, .7) + .22 * gaussian_filter(ink, 4), 0, 1)
    return np.dstack([far, far, far, a * rounded(w, h, (2, 2, w - 3, h - 3), (ROUND - .9 * RIM) * PER)]).astype(np.float32)


def facets():
    """Every bit of glass between the cracks leans a little its own way, so each is a little lighter or darker than the next."""
    from scipy.ndimage import label
    w, h = sheet(*FRONT)
    lines, start, most = broken()
    im = Image.new("L", (w, h))
    d = ImageDraw.Draw(im)
    for way, _ in lines:
        d.line([tuple(p) for p in way], fill=255, width=5)
    which, many = label(np.asarray(im) == 0)
    tone = np.random.default_rng(9).random(many + 1) ** 2.2
    tone[0] = .1
    yy, xx = np.mgrid[:h, :w]
    far = np.hypot(xx - start[0], yy - start[1]) / most
    a = .17 * gaussian_filter(tone[which], 1.0) * np.clip(1.15 - 1.3 * far, 0, 1)
    return np.dstack([far, far, far, a * rounded(w, h, (2, 2, w - 3, h - 3), (ROUND - .9 * RIM) * PER)]).astype(np.float32)


def gleam():
    """A long soft box seen in the glass: hard at its edges, not quite even."""
    h, w = 512, 256
    y, x = np.linspace(0, 1, h)[:, None], np.linspace(0, 1, w)[None]
    edge = np.clip(np.minimum(y, 1 - y) / .035, 0, 1)
    a = edge * edge * (3 - 2 * edge) * (.75 + .25 * np.sin(3.1 * y + .6)) * np.ones_like(x)
    return np.dstack([np.ones((h, w, 3)), a]).astype(np.float32)


# ---- the floor -------------------------------------------------------------------------------------------------------

@props.fills
def concrete():
    """A floor that was poured and floated: sand, stones that show through, pinholes, the sweep of the float, one hair crack."""
    n = 2048
    rng = np.random.default_rng(21)

    def grit(size, seed):
        g = gaussian_filter(np.random.default_rng(seed).standard_normal((n, n)).astype(np.float32), size, mode="wrap")
        return g / g.std()
    big, mid = props.noise(n, n, 2, 22), props.noise(n, n, 8, 23, 5)
    sand, fine = grit(1.1, 24), grit(.5, 25)
    v = .40 + .13 * (big - .5) + .10 * (mid - .5) + .022 * sand + .016 * fine
    yy, xx = np.mgrid[:n, :n]
    stones = np.zeros((n, n), np.float32)
    for _ in range(420):
        cx, cy, s = *rng.uniform(0, n, 2), rng.uniform(4, 22) * rng.random() + 3
        part = props.about(n, n, cx, cy, 2 * s)
        a, k = rng.uniform(0, 3.14), rng.uniform(.5, 1)
        dx, dy = xx[part] - cx, yy[part] - cy
        q = np.hypot(dx * np.cos(a) + dy * np.sin(a), (dy * np.cos(a) - dx * np.sin(a)) / k) / s + .5 * (mid[part] - .5)
        stones[part] = np.where(q < 1, rng.choice([-1, 1], p=[.62, .38]) * rng.uniform(.3, 1) * np.clip((1 - q) * 5, 0, 1), stones[part])
    v = v + .085 * stones
    pits = np.zeros((n, n), np.float32)
    for _ in range(700):
        cx, cy, s = *rng.uniform(0, n, 2), rng.exponential(1.8) + 1.0
        part = props.about(n, n, cx, cy, 4 * s)
        pits[part] = np.maximum(pits[part], np.exp(-((xx[part] - cx) ** 2 + (yy[part] - cy) ** 2) / s ** 2))
    v = v * (1 - .62 * pits)
    hair = np.abs(props.noise(n, n, 2, 27, 6) - .5)
    v = v * (1 - .45 * np.clip(1 - hair / .0012, 0, 1) * np.clip((big - .42) * 6, 0, 1))
    return props.opaque(np.clip(v, .02, 1)[..., None] * np.float32([1.0, .985, .955]))


# ---- the report ------------------------------------------------------------------------------------------------------

A4 = .210, .297
SLIDE = .172, .172 * 540 / 780              # two to a sheet, as slides are printed to be handed out
PT = 2048 / 780                             # the real one's slides are 780 points wide, and so are these: pixels to a point
UPPER, LOWER = .0735, .2105                 # how far down the sheet their middles are
BLUE, INK = np.float32([.004, .030, .520]), np.float32([.026, .026, .030])
TYPE = {False: "arial.ttf", True: "arialbd.ttf"}
MEANS = 384, 98, 750, 330                    # the one that says it, on the second slide: from x and y to x and y, in points
SAYS = {  # its two halves: from how far down the cell to how far, and what they say, word for word
    "urgent": (0, 98, ["User interface has been a big strength for Nokia –", "consumer research indicates this is in decline.", "*Urgent action needed* to prevent further erosion", "of this position"]),
    "touch": (98, 232, ["Appoint Nokia Head of UI i.e. not tied to BG or", "platform", "", "_Nokia needs to develop touch UI to fight back._ S60", "should be focus, but Maemo platform can be a", "critical strength due to openness."]),
}


def type_(size, bold=False):
    return ImageFont.truetype(TYPE[bold], size)


class Print:
    """A picture a laser printer lays on paper: each colour where it is, and how much of it."""

    def __init__(self, w, h, k):
        self.w, self.h, self.k = round(w * k), round(h * k), k
        self.im = np.ones((self.h, self.w, 3), np.float32)

    def box(self, x0, y0, x1, y1, tone):
        k = self.k
        self.im[max(round(y0 * k), 0):round(y1 * k), max(round(x0 * k), 0):round(x1 * k)] = tone

    def lay(self, mask, tone):
        a = np.asarray(mask, np.float32)[..., None] / 255
        self.im = self.im * (1 - a) + a * np.float32(tone)

    def text(self, x, y, words, size, tone=INK, bold=False, anchor="ls"):
        m = Image.new("L", (self.w, self.h))
        ImageDraw.Draw(m).text((x * self.k, y * self.k), words, font=type_(round(size * self.k), bold), fill=255, anchor=anchor)
        self.lay(m, tone)

    def arrow(self, x, y, s=5.0):
        m = Image.new("L", (self.w, self.h))
        ImageDraw.Draw(m).polygon([(x * self.k, (y - s) * self.k), ((x + s) * self.k, y * self.k), (x * self.k, (y + s) * self.k)], fill=255)
        self.lay(m, BLUE)


def inked(ink, seed):
    """Type as a ribbon leaves it: not quite even, and a little into the paper beside it."""
    h, w = ink.shape
    return np.clip(ink * (.74 + .30 * props.noise(h, w, 40, seed, 4)) + .10 * gaussian_filter(ink, 2.2), 0, 1)


def toner(im, seed):
    """What the printer makes of it: the black has a grain and faint bands, and a little of it lies beside every letter."""
    h, w = im.shape[:2]
    fine = props.noise(h, w, 420, seed, 2)
    band = .5 + .5 * np.sin(np.arange(h) / h * 2 * np.pi * 23 + 2 * props.noise(h, 8, 5, seed + 1, 3)[:, 0])
    dark = 1 - im
    dark = dark * (.965 + .040 * (fine - .2) + .010 * (band - .5)[:, None])[..., None].clip(0, 1)
    soft = np.dstack([gaussian_filter(dark[..., i], .8) for i in range(3)])
    return np.clip(1 - .55 * dark - .45 * soft, 0, 1)


def foot(p, page):
    """What stands at the foot of every one of its slides."""
    p.text(22, 509, "Company Confidential", 11.5)
    p.text(22, 527, f"{page}     © 2005  Nokia          Apple iPhone was launched / 2007-01-10 / RÖ (editor)", 7.2)
    p.text(757, 514, "NOKIA", 25, BLUE, True, "rs")
    p.text(757, 527, "Connecting People", 10.5, BLUE, False, "rs")


def first():
    """Its first slide: what it is, who wrote it, and the day."""
    p = Print(780, 540, PT)
    p.box(0, 0, 780, 487, (.018, .018, .021))
    white = (.93, .93, .92)
    p.text(26, 48, "Apple iPhone was launched", 33, white, True)
    p.text(26, 88, "(yes, it is “iPhone” *)", 33, white, True)
    for i, who in enumerate(("Peter Bryer (CS),", "Scott Cooper (M),", "Gordon Murray-Smith (M),", "Timo Partanen (MP),", "Peter Richardson (CS),", "Jussi Välimäki (CMO) &", "Riku Österman (CS)")):
        p.text(26, 150 + 29.5 * i, who, 22, white, True)
    p.text(26, 388, "2007-01-10", 23, white, True)
    p.text(8, 462, "Additional contributors: David Evans (CS) & Sanna Puha (TP)", 16.5, white, True)
    foot(p, 1)
    p.text(380, 505, "*) Apple has agreed with Cisco on using", 10.5)
    p.text(380, 518, "the name, details not known", 10.5)
    return props.opaque(toner(p.im, 401))


GREY = np.float32([.70, .70, .705])


def second():
    """Its second: what they made of it, in a table. Its upper right cell comes apart from it, so the camera can go in on that."""
    p = Print(780, 540, PT)
    p.text(22, 30, "EXECUTIVE SUMMARY:", 24, BLUE, True)
    p.text(22, 57, "Apple iPhone is a serious high-end contender", 24, BLUE, True)
    across, down = ((30, 168), (170, 382), (384, 750)), ((68, 96), (98, 330), (332, 478))
    for a, b in ((30, 382), (384, 750)):
        p.box(a, *(down[0][:1]), b, down[0][1], BLUE)
    p.text(206, 88, "Conclusions", 18, (1, 1, 1), True, "ms")
    p.text(567, 88, "Nokia’s Implications", 18, (1, 1, 1), True, "ms")
    for a, b in across:
        for c, d in down[1:]:
            p.box(a, c, b, d, GREY)
    rows = ((98, ("1. iPhone touch", "screen UI may set", "a new standard", "of state-of-art"), ("3.5 inc touch screen display,", "only one hardware button", "", "New UI paradigm that has a", "promise of unparalleled", "ease-of-use", "", "Cool, seamlessly integrated", "internet applications on top", "of OS X"), ()),
            (332, ("3. The market", "share impact will", "be felt in 2008"), ("The US launch – June 2007", "", "European launch – Q4 2007", "", "Asian launch – 2008", "", "2008 mkt share target 1%", "(10 M units)"), ("The 1% volume share target could translate", "into 4% value share, taking ~ 30% share of", "the >300 € price band")))
    for top, name, said, means in rows:
        for i, t in enumerate(name):
            p.text(37, top + 20 + 17.5 * i, t, 14, INK, True)
        for x, lines, size in ((177, said, 13.5), (391, means, 15.0)):
            y, new = top + 20, True
            for t in lines:
                if not t:
                    y, new = y + 6, True
                    continue
                if new:
                    p.arrow(x, y - 4.6)
                p.text(x + 10, y, t, size)
                y, new = y + size * 1.27, False
    foot(p, 2)
    return props.opaque(toner(p.im, 411))


def marker(h, w, boxes, seed):
    """A yellow marker over words: it goes back once, its ends are darker, and it creeps into the paper."""
    a = np.zeros((h, w), np.float32)
    for k, (x0, y0, x1, y1) in enumerate(boxes):
        yy, xx = np.mgrid[:h, :w]
        wave = 3.0 * np.sin(xx / 170 + k) + 2.2 * np.sin(xx / 61 + 2 * k)
        edge = np.clip(np.minimum(yy - y0 - wave, y1 + .8 * wave - yy) / 3.2, 0, 1) * np.clip(np.minimum(xx - x0 + 9 * np.sin(yy / 15), x1 + 8 * np.sin(yy / 12 + 1) - xx) / 4, 0, 1)
        ends = .25 * (np.exp(-np.clip(xx - x0, 0, None) / 26) + np.exp(-np.clip(x1 - xx, 0, None) / 34))
        a = np.maximum(a, edge * (.74 + ends + .10 * (yy > (y0 + y1) / 2)))
    return np.clip(a * (.90 + .16 * props.noise(h, w, 60, seed, 3)), 0, 1)


def half(name):
    """Half of that cell, as large as a picture can be. What somebody marked in it is under the words; the pen's line is over them."""
    top, low, lines = SAYS[name]
    k = 2048 / (MEANS[2] - MEANS[0])
    p = Print(MEANS[2] - MEANS[0], low - top, k)
    p.im[:] = GREY
    words, size, y, new, yellow, red = [], 15.0, 20 if top == 0 else 14, True, [], []
    on = None
    for t in lines:
        if not t:
            y, new = y + 6, True
            continue
        if new or t.startswith("Appoint"):
            p.arrow(7, y - 4.6)
        x = 17.0
        for bit in re.split(r"([*_])", t):
            if bit in ("*", "_"):
                on = None if on else bit
                continue
            wide = type_(round(size * k)).getlength(bit) / k
            if bit.strip() and on:
                gap = (len(bit) - len(bit.lstrip())) * 4
                (yellow if on == "*" else red).append((x + gap, y - 13.2, x + wide, y + 4.4))
            words.append((x, y, bit))
            x += wide
        y, new = y + size * 1.27, False
    a = marker(p.h, p.w, [(b[0] * k - 12, b[1] * k, b[2] * k + 12, b[3] * k) for b in yellow], 431)[..., None] if yellow else 0
    p.im = p.im * (1 - a) + a * p.im * np.float32([1.36, 1.26, .10])
    for x, y, bit in words:
        p.text(x, y, bit, size)
    im = toner(np.clip(p.im, 0, 1), 421)
    for x0, _, x1, y1 in red:                                                   # twice under it, in a hurry
        m = Image.new("L", (p.w, p.h))
        g = np.random.default_rng(5)
        for d, lean in ((1.2, -1.0), (4.0, .9)):
            x = np.linspace(x0 - 3, x1 + 4, 60)
            w = np.interp(x, np.linspace(x[0], x[-1], 12), g.normal(0, .45, 12))
            ImageDraw.Draw(m).line([(a * k, (y1 - 1.2 + d + lean * i / 60 + b) * k) for i, (a, b) in enumerate(zip(x, w))], fill=235, width=round(1.25 * k), joint="curve")
        a = (np.asarray(m, np.float32) / 255 * (.75 + .3 * props.noise(p.h, p.w, 90, 433, 3)))[..., None].clip(0, 1)
        im = im * (1 - a) + a * np.float32([.56, .018, .022])
    return props.opaque(im.clip(0, 1))


SHARES = ("1. Nokia", "34.2%"), ("2. Motorola", "21.1%"), ("3. Samsung", "11.8%"), ("4. Sony Ericsson", "6.9%"), ("5. LG Electronics", "6.5%"), ("~10. Apple, a potential top 10 by 2008", "0.0%")


def eighth():
    """Its eighth: who sold how many of the world's phones in 2006."""
    p = Print(780, 540, PT)
    p.text(22, 34, "Apple’s potential position in the handset,", 24, BLUE, True)
    p.text(22, 62, "smartphone, and mobile platforms markets.", 24, BLUE, True)
    sand = (.98, .64, .33)
    p.box(60, 92, 720, 172, sand)
    for i, t in enumerate(("Strategy Analytics", "Top 5 Handset vendors", "and Market Share and Projections")):
        p.text(68, 114 + 24 * i, t, 20)
    p.text(712, 162, "2006", 20, INK, False, "rs")
    for i, (who, much) in enumerate(SHARES):
        y = 172 + 50 * i
        p.box(590, y, 720, y + 50, sand)
        if i == 5:
            p.box(60, y, 720, y + 50, (.98, .95, .02))
        p.text(68, y + 35, who, 30 if i < 5 else 27, INK, i in (0, 5))
        p.text(712, y + 35, much, 30, INK, i in (0, 5), "rs")
    foot(p, 8)
    return props.opaque(toner(p.im, 441))


def sheet_of_paper(seed=33, worn=1.0):
    """Copier paper: its fibres, a little curl of light across it, its edges."""
    h, w = 2048, round(2048 * A4[0] / A4[1])
    n, fine, fibre = props.noise(h, w, 3, seed), props.noise(h, w, 420, seed + 1, 2), props.noise(h, w, 130, seed + 2, 4)
    paper = np.float32([.84, .835, .815]) * (.955 + .035 * n + .05 * (fine - .5) + .05 * (fibre - .5))[..., None]
    yy, xx = np.mgrid[:h, :w]
    edge = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy))
    return paper * (1 - .10 * worn * np.exp(-edge / 22))[..., None], h, w


def printed(seed, *slides):
    """A sheet with slides on it: (which, how far down)."""
    paper, h, w = sheet_of_paper(seed)
    k = h / A4[1]
    for im, y in slides:
        a, b = round(SLIDE[0] * k), round(SLIDE[1] * k)
        small = np.dstack([np.asarray(Image.fromarray(im[..., i]).resize((a, b), Image.Resampling.BOX)) for i in range(3)])
        x0, y0 = (w - a) // 2, round(y * k - b / 2)
        paper[y0:y0 + b, x0:x0 + a] *= small
        paper[[y0, y0 + b - 1], x0:x0 + a] *= .35                               # and the line that goes round each
        paper[y0:y0 + b, [x0, x0 + a - 1]] *= .35
    for x, d in ((.016, 1.0), (.0185, .5)):                                     # where it has been bent back at its staple
        yy, xx = np.mgrid[:h, :w]
        paper *= (1 - .10 * d * np.exp(-((xx + yy - (x + .030) * k) / 5.0) ** 2))[..., None]
    return props.opaque(np.clip(paper, 0, 1))


def report():
    """Its first sheet, from where it can be seen whole. It is ours: the words are Nokia's, the page is not a picture of theirs."""
    return printed(33, (first()[..., :3], UPPER), (with_cell()[..., :3], LOWER))


def with_cell():
    im = second()
    for name, (top, low, _) in SAYS.items():
        if name == "urgent":                                                    # the other half is for later
            put(im, half(name), top, low)
    return im


def put(im, part, top, low):
    x0, x1, y0, y1 = round(MEANS[0] * PT), round(MEANS[2] * PT), round((MEANS[1] + top) * PT), round((MEANS[1] + low) * PT)
    for i in range(3):
        im[y0:y1, x0:x1, i] = np.asarray(Image.fromarray(part[..., i]).resize((x1 - x0, y1 - y0), Image.Resampling.BOX))


def later():
    """The sheet with the eighth slide on it."""
    return printed(61, (eighth()[..., :3], UPPER))


def under():
    """The sheets below it: more of the same, seen at their edges."""
    paper, h, w = sheet_of_paper(41, 1.6)
    return props.opaque(np.clip(paper * .93, 0, 1))


def folder():
    """The file it lies in: dark blue board, rubbed at its edges."""
    h, w = 2048, 1480
    n, fine = props.noise(h, w, 4, 451), props.noise(h, w, 300, 452, 3)
    yy, xx = np.mgrid[:h, :w]
    edge = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy))
    rub = np.exp(-edge / 7) * np.clip(props.noise(h, w, 60, 453, 4) * 2 - .5, 0, 1)
    tone = np.float32([.020, .030, .060]) * (.85 + .3 * n + .45 * (fine - .5))[..., None]
    return np.dstack([np.clip(tone + .10 * rub[..., None], 0, 1), rounded(w, h, (0, 0, w - 1, h - 1), 22)]).astype(np.float32)


def stain():
    """What a cup leaves."""
    n = 700
    yy, xx = (np.mgrid[:n, :n] - n / 2 + .5) / (n / 2)
    far, a = np.hypot(xx, yy), np.arctan2(yy, xx)
    g = props.noise(n, n, 5, 461, 4)
    ring_ = np.exp(-((far - .86 - .010 * np.sin(3 * a)) / (.014 + .012 * g)) ** 2) * np.clip(.2 + 1.5 * (g - .25), 0, 1)
    return np.dstack([np.full((n, n, 3), np.float32([.13, .065, .025])), np.clip(.55 * ring_ + .06 * (far < .85), 0, 1)]).astype(np.float32)


def steam(seed=471):
    """What goes up from it."""
    h, w = 768, 384
    y, x = np.linspace(0, 1, h)[:, None], np.linspace(-1, 1, w)[None]
    n, m = props.noise(h, w, 3, seed, 4), props.noise(h, w, 2, seed + 1, 3)
    bend = .9 * (props.noise(h, 8, 3, seed + 2, 3)[:, :1] - .5) * (1 - y)
    wisp = sum(np.exp(-((x - c - bend * k - .5 * (n - .5)) / (.05 + .16 * (1 - y))) ** 2) for c, k in ((-.16, 1.0), (.14, 1.5), (.02, .6)))
    a = wisp * np.clip(1.6 * m - .25, 0, 1) * np.clip(y * 2.2, 0, 1) * np.clip((1 - y) * 9, 0, 1) * np.clip((1 - abs(x)) * 4, 0, 1)
    return np.dstack([np.ones((h, w, 3)), np.clip(.42 * a, 0, 1)]).astype(np.float32)


@props.fills
def desk():
    """A dark desk: one veneer, its grain running from us, years of polish on it."""
    n = 2048
    long = np.asarray(Image.fromarray(props.noise(n, n, 40, 51, 4).astype(np.float32)).resize((n, 10 * n), Image.Resampling.BICUBIC))[:n]
    long = .5 * (long + long[::-1])
    fig, fine = props.noise(n, n, 3, 52, 4), props.noise(n, n, 300, 53, 2)
    x = np.linspace(0, 1, n)[None]
    wave = .5 + .5 * np.sin(2 * np.pi * (9 * x + 1.6 * (fig - .5) + .7 * (long - .5)))
    v = .120 + .050 * (wave - .5) + .075 * (long - .5) + .020 * (fine - .5) + .03 * (fig - .5)
    return props.opaque(np.clip(v, .02, 1)[..., None] * np.float32([1.0, .66, .42]))


# ---- what is in it ---------------------------------------------------------------------------------------------------

PANEL, BOARD, CELL = (.0530, .0790, .0022), (.0500, .0470, .0010), (.0440, .0580, .0040)     # the display, the board and the battery: wide, long, thick


def metal(h, w, seed, light=.42, tone=(.97, .985, 1.0), brushed=True):
    n = props.noise(h, w, 4, seed)
    fine = props.noise(h, w, 300, seed + 1, 2)
    if brushed:
        fine = np.asarray(Image.fromarray(props.noise(h, 64, 60, seed + 1, 3)[:, :64].astype(np.float32)).resize((w, h), Image.Resampling.BICUBIC))
    return (light * (1 + .16 * (n - .5) + .22 * (fine - .5)))[..., None] * np.float32(tone)


def cell_of(im, box, light, r=0, w=None, h=None):
    a = rounded(w, h, box, r)[..., None]
    return im * (1 - a) + a * np.float32(light)


def panel():
    """The display out of its glass: dark, in a tin frame, with its ribbon folded over at the foot."""
    k = 1700 / PANEL[1]
    h, w = 1700, round(PANEL[0] * k)
    im = metal(h, w, 61, .40)
    put = lambda im, x0, y0, x1, y1, light, r=0: cell_of(im, (x0 * k, y0 * k, x1 * k, y1 * k), light, r * k, w, h)
    im = put(im, .0016, .0016, .0514, .0720, (.05, .05, .055), .0004)
    im = put(im, .0020, .0020, .0510, .0716, (.018, .020, .026), .0003)
    im = put(im, .0150, .0735, .0400, .0770, (.30, .19, .06), .0003)
    for i in range(26):
        im = put(im, .0158 + .00092 * i, .0737, .0162 + .00092 * i, .0768, (.46, .30, .10))
    for x in (.004, .049):
        im = put(im, x - .0009, .0745, x + .0009, .0763, (.06, .06, .06), .0009)
    return props.opaque(np.clip(im, 0, 1))


def board():
    """The board: dark lacquer, gold where it is bare, small parts in rows and what is left of the solder round the tins."""
    k = 1900 / BOARD[0]
    w, h = 1900, round(BOARD[1] * k)
    g = np.random.default_rng(71)
    n, fine = props.noise(h, w, 5, 72), props.noise(h, w, 200, 73, 3)
    im = np.float32([.020, .060, .045]) * (.9 + .4 * (n - .5) + .3 * (fine - .5))[..., None]
    traces = Image.new("L", (w, h))
    d = ImageDraw.Draw(traces)
    for _ in range(150):                                                        # copper under the lacquer, in bundles that turn together
        x, y, a = g.uniform(0, w), g.uniform(0, h), g.integers(0, 8)
        many = g.integers(2, 7)
        way = [(x, y)]
        for _ in range(g.integers(2, 5)):
            step, a = g.uniform(40, 330), a + g.choice([-1, 0, 1])
            x, y = x + step * np.cos(a * np.pi / 4), y + step * np.sin(a * np.pi / 4)
            way.append((x, y))
        for i in range(many):
            d.line([(px + 9 * i, py + 9 * i) for px, py in way], fill=150, width=4)
    im = im + (np.asarray(traces, np.float32) / 255 * .55)[..., None] * np.float32([.04, .13, .085])
    put = lambda im, x0, y0, x1, y1, light, r=0: cell_of(im, (x0, y0, x1, y1), light, r, w, h)
    parts = Image.new("RGB", (w, h))
    mask = Image.new("L", (w, h))
    p, m = ImageDraw.Draw(parts), ImageDraw.Draw(mask)

    def lay(x, y, a, b, colour):
        p.rectangle((x, y, x + a, y + b), fill=tuple(int(255 * c) for c in colour))
        m.rectangle((x, y, x + a, y + b), fill=255)
    for _ in range(46):                                                         # rows of little ones, tinned at both their ends
        x, y, long = g.uniform(30, w - 260), g.uniform(30, h - 120), g.integers(3, 11)
        up = g.random() < .5
        body = [(.28, .20, .13), (.05, .05, .055), (.34, .30, .24)][g.integers(3)]
        for i in range(long):
            a, b = (x + 30 * i, y) if not up else (x, y + 30 * i)
            s, t = (18, 36) if not up else (36, 18)
            lay(a, b, s, t, (.62, .62, .60))
            lay(a + (0 if not up else 9), b + (9 if not up else 0), s - (0 if not up else 18), t - (18 if not up else 0), body)
    for x, y, a, b in ((1240, 90, 300, 300), (1270, 470, 230, 330), (1590, 500, 210, 210), (90, 1300, 360, 250), (1180, 1180, 420, 420)):     # chips, black, with a dot where they start
        lay(x - 8, y - 8, a + 16, b + 16, (.34, .33, .28))
        lay(x, y, a, b, (.030, .031, .034))
        m.ellipse((x + 20, y + 20, x + 42, y + 42), fill=255)
        p.ellipse((x + 20, y + 20, x + 42, y + 42), fill=(28, 28, 30))
    for i in range(22):                                                         # what the ribbons went into
        lay(620 + 22 * i, 30, 12, 60, (.80, .60, .24))
    lay(600, 92, 510, 22, (.78, .76, .70))
    a = np.asarray(mask, np.float32)[..., None] / 255
    im = im * (1 - a) + a * np.asarray(parts, np.float32) / 255
    for x, y in ((60, 60), (w - 60, 60), (60, h - 60), (w - 60, h - 60)):
        yy, xx = np.mgrid[:h, :w]
        far = np.hypot(xx - x, yy - y)
        im = np.where((far < 36)[..., None], np.float32([.70, .54, .24]), im)
        im = np.where((far < 22)[..., None], np.float32([.01, .01, .01]), im)
    edge = rounded(w, h, (0, 0, w - 1, h - 1), 30)
    return np.dstack([np.clip(im, 0, 1), edge]).astype(np.float32)


def tin():
    """The lid over the radio: stamped, with holes to let its heat out, and a seam."""
    h, w = 900, 1100
    im = metal(h, w, 81, .46, (1.0, .985, .955))
    yy, xx = np.mgrid[:h, :w]
    for i in range(9):
        for j in range(7):
            far = np.hypot(xx - (150 + 100 * i), yy - (150 + 100 * j))
            im = im * (1 - .93 * np.clip(20 - far, 0, 1))[..., None] + (.14 * np.exp(-((far - 21) / 2.5) ** 2) * (yy > 150 + 100 * j))[..., None]
    edge = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy))
    im = im * (1 - .35 * np.exp(-((edge - 34) / 5.0) ** 2))[..., None] + .10 * np.exp(-((edge - 44) / 5.0) ** 2)[..., None]
    return props.opaque(np.clip(im, 0, 1))


def cell():
    """The battery: a flat pouch in silver, taped black along its edges, its leads soldered at the top."""
    k = 1500 / CELL[1]
    h, w = 1500, round(CELL[0] * k)
    n = props.noise(h, w, 7, 91, 4)
    lean = gaussian_filter(n, 14)
    im = (.36 + .75 * (np.roll(lean, 8, 1) - np.roll(lean, -8, 1)) + .95 * (np.roll(lean, 8, 0) - np.roll(lean, -8, 0)))[..., None] * np.float32([.96, .975, 1.0])      # soft foil, never flat
    put = lambda im, x0, y0, x1, y1, light, r=0: cell_of(im, (x0 * k, y0 * k, x1 * k, y1 * k), light, r * k, w, h)
    im = put(im, 0, 0, .0030, 1, (.028, .028, .030))
    im = put(im, CELL[0] - .0030, 0, CELL[0], 1, (.028, .028, .030))
    im = put(im, 0, 0, 1, .0052, (.20, .13, .045))
    for i, c in enumerate(((.42, .03, .03), (.02, .02, .02), (.50, .46, .36))):
        im = put(im, .010 + .006 * i, .0008, .0135 + .006 * i, .0044, (.60, .58, .55), .0004)
        im = put(im, .0107 + .006 * i, 0, .0128 + .006 * i, .0026, c)
    return props.opaque(np.clip(im, .01, 1))


def shell():
    """The back from inside, as far as its rim: a pocket milled into it, with its posts; and at its foot the black piece the aerial is in."""
    a, b = FRONT[0], FRONT[1]
    k = 1900 / b
    h, w = 1900, round(a * k)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    n, fine = props.noise(h, w, 4, 95), props.noise(h, w, 420, 96, 2)
    v = .225 + .05 * (n - .5) + .05 * (fine - .5)
    pocket = rounded(w, h, (.0016 * k, .0016 * k, w - .0016 * k, .0862 * k), .0045 * k)
    deep = gaussian_filter(pocket, 1.2)
    walls = np.clip(gaussian_filter(pocket, .0022 * k) * 2 - 1, 0, 1)                       # darker towards its walls
    v = v * (1 - deep) + deep * (.028 + .085 * walls ** 1.4 + .02 * (fine - .5))
    v = v + .30 * np.clip(gaussian_filter(pocket, 1.4) - np.roll(gaussian_filter(pocket, 1.4), -4, 0), 0, 1)                         # its edge, where the cutter left it bright
    im = v[..., None] * np.float32([.97, .985, 1.0])
    for x, y in ((.0062, .0070), (a - .0062, .0070), (.0062, .0440), (a - .0062, .0440), (.0062, .0800), (a - .0062, .0800)):
        far = np.hypot(xx - x * k, yy - y * k) / k
        im = np.where((far < .0019)[..., None], np.float32([.34, .35, .36]), im)
        im = np.where((far < .0008)[..., None], np.float32([.012, .012, .012]), im)
    foot = np.clip((yy - .0885 * k) / 2, 0, 1)[..., None]
    im = im * (1 - foot) + foot * (.017 + .012 * (fine - .5))[..., None] * np.float32([1, 1.02, 1.07])
    return np.dstack([np.clip(im, 0, 1), rounded(w, h, (0, 0, w - 1, h - 1), (ROUND - .9 * RIM) * k)]).astype(np.float32)


def aerial():
    """What is under the black end of its back: a moulded black carrier, two broad leaves of foil folded over it, the two springs they touch, a screw at each end."""
    h, w = 420, 1100
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    on = lambda box_, r, soft=1.2: gaussian_filter(rounded(w, h, box_, r), soft)
    lip = lambda m, s=3.0: gaussian_filter(m, s) - np.roll(gaussian_filter(m, s), (5, 4), (0, 1))          # lit from its upper left
    n, fine = props.noise(h, w, 14, 97, 4), props.noise(h, w, 300, 98, 2)
    body = on((14, 14, w - 15, h - 15), 46)
    v = .020 + .010 * (fine - .5) + .10 * lip(body)
    for box_, r in (((70, 60, 1030, 118), 14), ((430, 300, 690, 372), 14)):                              # two ribs
        v = v + .055 * lip(on(box_, r))
    rgb = np.dstack([v, v * 1.02, v * 1.08])
    leaf = np.maximum(on((120, 148, 610, 286), 12), np.maximum(on((120, 148, 196, 384), 12), on((560, 148, 980, 202), 10)))
    leaf = np.maximum(leaf, on((800, 148, 980, 330), 12))
    leaf = leaf * (1 - on((250, 206, 560, 226), 8)) * (1 - on((858, 240, 922, 330), 8))                     # slots
    crease = gaussian_filter(np.abs(n - .5), 1.5)
    foil = (.40 + .30 * (n - .5) + .25 * (crease - .1) + .10 * (fine - .5) + .12 * (1 - yy / h))[..., None] * np.float32([1.0, .84, .62])
    under = np.roll(gaussian_filter(leaf, 3), (4, 3), (0, 1))
    rgb = rgb * (1 - .75 * under)[..., None]
    rgb = rgb * (1 - leaf[..., None]) + (foil + .30 * lip(leaf, 1.5)[..., None]) * leaf[..., None]
    for x, y in ((158, 344), (890, 290)):                                                                # the springs
        m = on((x - 24, y - 15, x + 24, y + 15), 8)
        rgb = rgb * (1 - m[..., None]) + (np.float32([.80, .66, .40]) * (.6 + .8 * lip(m, 3)[..., None] * 3).clip(.2, 1.2)) * m[..., None]
    for x, y in ((66, 342), (1036, 342)):
        far = np.hypot(xx - x, yy - y)
        head = np.clip(27 - far, 0, 1)
        turned = .50 + .18 * np.sin(far * 1.9) + .20 * np.cos(2 * np.arctan2(yy - y, xx - x) + .7)
        slot = np.clip(3.6 - np.minimum(abs(xx - x), abs(yy - y)), 0, 1) * np.clip(15 - far, 0, 1)
        rgb = rgb * (1 - head[..., None]) + (turned * (1 - .93 * slot))[..., None] * np.float32([.92, .95, 1.0]) * head[..., None]
    return np.dstack([rgb, body]).clip(0, 1).astype(np.float32)


@props.fills
def mat():
    """The rubber mat on a bench where phones are opened: grey, a fine grain in it, scratched."""
    n = 2048
    fine, big = props.noise(n, n, 500, 101, 2), props.noise(n, n, 3, 102)
    v = .105 + .035 * (big - .5) + .050 * (fine - .5)
    im = Image.new("L", (n, n))
    d, g = ImageDraw.Draw(im), np.random.default_rng(103)
    for _ in range(90):
        x, y, a, long = *g.uniform(0, n, 2), g.uniform(0, 3.14), g.exponential(150)
        for ox in (-n, 0, n):
            for oy in (-n, 0, n):
                d.line((x + ox, y + oy, x + ox + long * np.cos(a), y + oy + long * np.sin(a)), fill=int(g.uniform(25, 130)), width=1)
    v = v + .055 * np.asarray(im, np.float32) / 255
    return props.opaque(np.clip(v, .01, 1)[..., None] * np.float32([.92, .98, 1.06]))
