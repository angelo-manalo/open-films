"""The wall: nine of Nokia's phones, each in a glass case with a brass plate and its own lamp, and a tenth place. The film comes back to it: for the two phones that never hung there, for the iPhone, and when the cases
are empty. It is never seen from its front."""
import functools
import math

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from stage_core import acts, pictures, props
from stage_core.acts import Plan, Q, Said, box, end, lamp, out, ramp, word
from stage_core.kit import slab
from stage_core.solve import rot

from captions import Captions
import drawn
import pieces
import rig
import tag

#           its cut-out, its middle on the wall, how wide or high it is in metres, and what its label says. As they came out, row by row
PHONES = [("communicator", (-.082, .262), ("w", .178), "9000"), ("5125", (.122, .258), ("h", .165), "5125"),
          ("3210", (-.150, .080), ("h", .124), "3210"), ("3310", (.0, .080), ("h", .113), "3310"), ("6310", (.150, .080), ("h", .129), "6310"),
          ("n-gage", (-.092, -.078), ("w", .134), "N-GAGE"), ("1100", (.108, -.078), ("h", .106), "1100"),
          ("6600", (-.150, -.232), ("h", .109), "6600"), ("n73", (.0, -.232), ("h", .110), "N73")]
EMPTY = .150, -.232                         # the tenth place
LABELS = .159, -.006, -.156, -.311          # how high each row's labels are
OFF, THICK = .0150, .0090                   # how far their fronts are from the wall, and how much of that is phone
WIDE, TALL = .46, .74                       # what is painted on it, round (0, MID)
MID = .010
BANDS = (-.013, .380), (-.360, -.013)       # and that is in two pictures, one over the other: from where to where each is
PER = 4400                                  # their pixels to a metre
DEEP = .036                                 # how far the cases stand out
ROWS = (.172, .350), (.014, .152), (-.140, -.018), (-.297, -.168)           # from where to where, up the wall, each row's go
PLATE = .0400, .0118
CLOTH = .52                                 # how wide one piece of the cloth is; there are four, and no seams


def size(name, by, long):
    k = pictures.aspect(name)
    return (long, long / k) if by == "w" else (long * k, long)


def cut(name, most=1500):
    """A phone out of its photograph, no larger than it will ever be seen."""
    a = pictures.cutout(name)
    k = min(1, most / max(a.shape[:2]))
    to = round(a.shape[1] * k), round(a.shape[0] * k)
    return np.dstack([np.asarray(Image.fromarray(a[..., i]).resize(to, Image.Resampling.LANCZOS)) for i in range(4)]).clip(0, 1)


# ---- the wall itself -------------------------------------------------------------------------------------------------

@props.fills
def linen():
    """A gallery's wall: dark cloth, its threads not quite even."""
    n, pitch = 2048, 8.0                                                        # 256 threads each way
    yy, xx = np.mgrid[:n, :n].astype(np.float32)
    slub = lambda seed, across: np.asarray(Image.fromarray(props.noise(160, 160, 40, seed, 3).astype(np.float32)).resize((n, n) if across else (n, n), Image.Resampling.BICUBIC))
    bend = props.noise(n, n, 24, 301, 3) - .5
    u, v = (xx + 5 * bend) / pitch, (yy + 5 * bend[::-1]) / pitch
    warp, weft = np.abs(np.sin(np.pi * u)), np.abs(np.sin(np.pi * v))
    over = (np.floor(u) + np.floor(v)) % 2
    cloth = np.where(over > .5, warp * (.55 + .45 * weft), weft * (.55 + .45 * warp)) ** .7
    uneven, big, fine = slub(302, 1), props.noise(n, n, 2, 303), props.noise(n, n, 400, 304, 2)
    tone = .150 + .105 * (cloth - .6) + .050 * (uneven - .5) + .020 * (big - .5) + .020 * (fine - .5)
    return props.opaque(np.clip(tone, .01, 1)[..., None] * np.float32([.56, .96, 1.06]))


def spot(x, y, per, top=MID + TALL / 2):
    return (x + WIDE / 2) * per, (top - y) * per


@functools.lru_cache
def cases():
    """Where each stands: its left and right, its foot and its top."""
    return [(x - size(n, *long)[0] / 2 - .011, x + size(n, *long)[0] / 2 + .011, *next(r for r in ROWS if r[0] < y < r[1])) for n, (x, y), long, _ in PHONES]


def plate(text, w):
    """An engraved brass plate, `w` pixels wide: brushed, its edge cut at an angle, a screw at each end."""
    over, h = 2, round(w * PLATE[1] / PLATE[0])
    im = Image.new("L", (w * over, h * over))
    font = props.face(round(h * .66 * over))
    long = sum(font.getlength(c) for c in text) + (len(text) - 1) * .10 * font.size
    x = (w * over - long) / 2
    for c in text:
        ImageDraw.Draw(im).text((x, h * over * .54), c, font=font, fill=255, anchor="lm")
        x += font.getlength(c) + .10 * font.size
    ink = np.asarray(im.resize((w, h), Image.Resampling.BOX), np.float32) / 255
    yy, xx = np.mgrid[:h, :w]
    k = h / 270                                                                  # its sizes are for one 270 high
    edge = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)) / k
    grain = gaussian_filter(np.random.default_rng(len(text) + 381).normal(0, 1, (h, w)), (.4, 26 * k + 2))
    v = .60 + .05 * grain / grain.std() + .10 * np.sin(xx / w * 5 + 1) - .10 * yy / h
    v = np.where(edge < 13, np.where(yy < xx * 0 + 13 * k, 1.05, np.where(yy > h - 1 - 13 * k, .28, .52)), v)
    for cx in (25 * k + .02 * w, w - 1 - 25 * k - .02 * w):
        far = np.hypot(xx - cx, yy - h / 2) / k
        v = np.where(far < 20, .82 - .5 * (abs(yy - h / 2 - .5 * (xx - cx)) / k < 3.4) - .25 * (yy - h / 2) / k / 20, np.where(far < 24, .22, v))
    low = np.clip(np.roll(ink, max(round(3 * k), 1), 0) - ink, 0, 1)             # the far edge of what is cut into it catches the light
    v = v * (1 - .90 * ink) + .45 * low
    return np.clip(v[..., None] * np.float32([1.0, .735, .36]), 0, 1).astype(np.float32)


def labels(i):
    """What is on the cloth itself: the brass plates with the names they were sold by, and the feet of the cases."""
    low, top = BANDS[i]
    w, h = round(WIDE * PER), round((top - low) * PER)
    rgb, a, dark = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    for (_, (x, y), _, text), case in zip(PHONES, cases()):
        if (y > MID) == (i == 0):
            one = plate(text, round(PLATE[0] * PER))
            cx, cy = spot(x, max(v for v in LABELS if v < y - .04), PER, top)
            q = np.s_[round(cy) - one.shape[0] // 2:round(cy) - one.shape[0] // 2 + one.shape[0], round(cx) - one.shape[1] // 2:round(cx) - one.shape[1] // 2 + one.shape[1]]
            rgb[q], a[q] = one, 1
            edge, inside = outline(case, top, w, h)
            rgb[edge > .02], a[edge > .02] = (.40, .46, .46), .5 * edge[edge > .02]
            dark = np.maximum(dark, np.maximum(.55 * np.clip(gaussian_filter(edge, 7) * 2.4, 0, 1), .12 * inside))
    dark = np.maximum(dark, .75 * np.roll(gaussian_filter((a > .9).astype(np.float32), 5), 7, 0))
    all_ = a + dark * (1 - a)
    return np.dstack([rgb * (a / np.maximum(all_, 1e-3))[..., None], all_]).clip(0, 1).astype(np.float32)


def outline(case, top, w, h, thick=.0015):
    """A case's sides, as a line and as what is in it."""
    im = Image.new("L", (w * 2, h * 2))
    (x0, y1), (x1, y0) = (spot(case[j], case[2 + j], PER * 2, top) for j in (0, 1))
    r = .0022 * PER * 2
    ImageDraw.Draw(im).rounded_rectangle((x0, y0, x1, y1), r, fill=255)
    inside = np.asarray(im.resize((w, h), Image.Resampling.BOX), np.float32) / 255
    ImageDraw.Draw(im).rounded_rectangle((x0 + thick * PER * 2, y0 + thick * PER * 2, x1 - thick * PER * 2, y1 - thick * PER * 2), r * .4, fill=0)
    return np.asarray(im.resize((w, h), Image.Resampling.BOX), np.float32) / 255, inside


def panes(i):
    """The cases' fronts: nothing but their polished edges, and what little a clean glass gives back."""
    low, top = BANDS[i]
    w, h = round(WIDE * PER), round((top - low) * PER)
    a, tone = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    yy, xx = np.mgrid[:h, :w]
    for (_, (x, y), _, _), case in zip(PHONES, cases()):
        if (y > MID) == (i == 0):
            edge, inside = outline(case, top, w, h)
            cx, cy = spot(x, (case[2] + case[3]) / 2, PER, top)
            lean = (xx - cx) * .80 + (yy - cy) * .42
            band = np.exp(-((lean - .012 * PER) / (.0060 * PER)) ** 4) + .6 * np.exp(-((lean - .0245 * PER) / (.0022 * PER)) ** 4)
            glass = inside * (.012 + .060 * band * np.clip(1.1 - (yy - cy + .06 * PER) / (.12 * PER), 0, 1))
            a, tone = np.maximum(a, np.maximum(.78 * edge, glass)), np.maximum(tone, np.where(edge > .02, .42 + .34 * np.clip((cy - yy) / (.05 * PER), -1, 1), .85 * (glass > 0)))
    return np.dstack([tone[..., None] * np.float32([.93, 1.0, .985]), a]).clip(0, 1).astype(np.float32)


def shelf(k):
    """What joins a row's fronts to the wall: the tops of its cases, seen from over them, or their feet. All of it is edge but for a little."""
    w, h = round(WIDE * PER), round(DEEP * PER)
    a, line = np.zeros((h, w), np.float32), .0015 * PER
    for x0, x1, y0, _ in cases():
        if y0 == ROWS[k][0]:
            u0, u1 = (x0 + WIDE / 2) * PER, (x1 + WIDE / 2) * PER
            x, y = np.arange(w)[None], np.arange(h)[:, None]
            inside = np.clip(np.minimum(x - u0, u1 - x) + .5, 0, 1)
            edge = np.clip(line - np.minimum(np.minimum(x - u0, u1 - x), np.minimum(y, h - 1 - y)) + .5, 0, 1) * inside
            a = np.maximum(a, np.maximum(.72 * edge, .050 * inside))
    return np.dstack([np.full((h, w, 3), .66, np.float32) * np.float32([.93, 1.0, .985]), a]).clip(0, 1).astype(np.float32)


def backs():
    """The phones' own shape, all nine: their backs, which are nearly black."""
    per = 2048 / TALL
    w, h = round(WIDE * per), 2048
    a = np.zeros((h, w), np.float32)
    for name, (x, y), long, _ in PHONES:
        ww, hh = (round(v * per * .985) for v in size(name, *long))
        cx, cy = (round(v) for v in spot(x, y, per))
        q = np.s_[cy - hh // 2:cy - hh // 2 + hh, cx - ww // 2:cx - ww // 2 + ww]
        a[q] = np.maximum(a[q], np.asarray(Image.fromarray(pictures.cutout(name)[..., 3]).resize((ww, hh), Image.Resampling.BOX)))
    return np.dstack([np.full((h, w, 3), .030, np.float32), np.clip(a, 0, 1)]).astype(np.float32)


def ghosts():
    """Where they hung, the cloth has kept its colour. Two pins are left of each."""
    per = 2048 / TALL
    w, h = round(WIDE * per), 2048
    kept, brass = np.zeros((h, w), np.float32), np.zeros((h, w, 4), np.float32)
    head = pin()
    for name, (x, y), long, _ in PHONES:
        a = pictures.cutout(name)[..., 3]
        ww, hh = (round(v * per) for v in size(name, *long))
        cx, cy = (round(v) for v in spot(x, y, per))
        part = np.asarray(Image.fromarray(a).resize((ww, hh), Image.Resampling.BOX))
        s = np.s_[cy - hh // 2:cy - hh // 2 + hh, cx - ww // 2:cx - ww // 2 + ww]
        kept[s] = np.maximum(kept[s], part)
        for side in (-1, 1):
            r = 9
            px, py = cx + side * round(ww * .22), cy + round(hh * .34)
            while kept[py + r, px] < .5:                                        # under it, not beside it
                py -= 2
            small = np.dstack([np.asarray(Image.fromarray(head[..., i]).resize((2 * r, 2 * r), Image.Resampling.BOX)) for i in range(4)])
            brass[py - r:py + r, px - r:px + r] = small
    soft, dust = gaussian_filter(kept, 2.2), np.clip(gaussian_filter(kept, 9) - kept, 0, 1)
    dark = np.roll(gaussian_filter(brass[..., 3], 3), 6, 0)
    a = np.maximum(.42 * soft, np.maximum(.5 * dust, .8 * dark))
    rgb = np.float32([.46, .50, .49]) * (soft * (1 - dark))[..., None]
    b = brass[..., 3:]
    return np.dstack([rgb * (1 - b) + brass[..., :3] * b, np.maximum(a, brass[..., 3])]).clip(0, 1).astype(np.float32)


def pin():
    """A brass pin's head, seen from its front."""
    n = 128
    yy, xx = (np.mgrid[:n, :n] - 63.5) / 60
    far = np.hypot(xx, yy)
    bulge = np.sqrt(np.clip(1 - far ** 2, 0, 1))
    light = np.clip(.25 * xx * -1 + .75 * -yy + .6 * bulge, 0, 1.3)
    rgb = np.float32([.86, .62, .28]) * (.14 + .62 * light ** 1.4)[..., None] + .75 * np.exp(-((xx + .25) ** 2 + (yy + .42) ** 2) / .03)[..., None]
    return np.dstack([rgb, np.clip((1 - far) * 30, 0, 1)]).clip(0, 1).astype(np.float32)


# ---- everything that happens on it -----------------------------------------------------------------------------------

SAID = ["ONE PHONE IN THREE", "SEVEN YEARS BEFORE", "“THEY KILLED IT”", "ARI HAKKARAINEN, NOKIA"]


class Hung(Captions, acts.Act):
    KEPT = "wall"
    OF = len(SAID)
    SET = {"said": lambda: props.captions(SAID), "linen": linen, "ghosts": ghosts, "pin": pin, "backs": backs, "plate": lambda: props.opaque(plate("3310", 900)),
           **{f"labels{i}": lambda i=i: labels(i) for i in (0, 1)}, **{f"panes{i}": lambda i=i: panes(i) for i in (0, 1)}, **{f"shelf{k}": lambda k=k: shelf(k) for k in range(4)},
           **{n: getattr(drawn, n) for n in ("away", "filed98", "filed04", "left98", "left04", "shop08", "stamp")}, **drawn.LIFTED, **tag.SET, "rig.shell": rig.shell, "rig.bar": rig.bar,
           **{n: getattr(pieces, n) for n in ("glass", "screen", "back")}, **{n: lambda n=n: cut(n) for n, *_ in PHONES}}
    WHOLE = {"linen", "away", "filed98", "filed04", "left98", "left04", "shop08", "plate"}

    def on(self, i, t):
        """How bright the lamp over place `i` is. 9 is the empty one."""
        return 1.0

    def seen(self, t, rows):
        """Those that can be in the picture."""
        some = []
        cams = [self.camera(t, k) for k in (0, acts.KEYS - 1)]
        for q in rows:
            x, y = q.R[:, 0] * q.half[0], q.R[:, 1] * q.half[1]
            corners = np.array([np.array(q.c, float) + a * x + b * y for a in (-1, 1) for b in (-1, 1)])
            for p, R, fov, _ in cams:
                v = (corners - p) @ R
                up = math.tan(fov / 2) * 1.10
                far = -v[:, 2]
                if (far > .02).any() and (v[:, 0] < far * up * .5625).any() and (v[:, 0] > -far * up * .5625).any() and (v[:, 1] < far * up).any() and (v[:, 1] > -far * up).any():
                    some.append(q)
                    break
        return some

    def cloth(self, rows=(0, 1)):
        return [Q(f"linen{i}{j}", (CLOTH * (i - .5), CLOTH * (j - .5) - .02, 0), np.eye(3), (CLOTH / 2, CLOTH / 2), "linen", shine=.03) for i in (-1, 0, 1, 2) for j in rows]

    def cased(self, t):
        """The plates on the cloth, and the cases: their fronts, and whichever side of their tops and feet is towards us."""
        eye = self.camera(t, 1)[0]
        rows = [Q(f"labels{i}", (0, (a + b) / 2, .0012), np.eye(3), (WIDE / 2, (b - a) / 2), kind=5, shine=.10) for i, (a, b) in enumerate(BANDS)]
        for k, (foot, top) in enumerate(ROWS):
            for name, y in (("foot", foot), ("top", top)):
                s = 1 if eye[1] > y else -1
                if abs(eye[1] - y) < .075 * abs(eye[2]):                        # seen from its edge
                    continue
                rows.append(Q(f"{name}{k}", (0, y, DEEP / 2), np.c_[[1, 0, 0], [0, 0, -s], [0, s, 0]], (WIDE / 2, DEEP / 2), f"shelf{k}", kind=5, shine=.04))
        return rows + [Q(f"panes{i}", (0, (a + b) / 2, DEEP), np.eye(3), (WIDE / 2, (b - a) / 2), kind=5, shine=.04) for i, (a, b) in enumerate(BANDS)]

    def pinned(self, name, at, turn=-.012, off=.0016, pins=((0, .0055),)):
        """A sheet, and its pins: where each goes through it, from the middle of its upper edge."""
        R, (w, h) = rot("z", turn), drawn.PAPER
        c = np.array([*at, off])
        return [Q(name, c, R, (w / 2, h / 2), shine=.02), *(Q(f"{name}.pin{i}", c + R @ np.array([x, h / 2 - down, .0024]), np.eye(3), (.0026, .0026), "pin", shine=.2) for i, (x, down) in enumerate(pins))]

    def phones(self, some=range(9)):
        rows = [Q("backs", (0, MID, OFF - THICK), np.eye(3), (WIDE / 2, TALL / 2))]
        for n, (x, y), long, _ in [PHONES[i] for i in some]:
            w, h = size(n, *long)
            rows.append(Q(n, (x, y, OFF), np.eye(3), (w / 2, h / 2), shine=.05))
        return rows

    def lamps(self, t):
        """One to a place, from a rail above and in front, so every phone's shadow lies under it."""
        rows = []
        for i, (x, y) in enumerate([p[1] for p in PHONES] + [EMPTY]):
            wide = 1.35 if i in (0, 5) else 1
            rows.append(lamp((x * .9, y + .46, .50), (x, y - .006, 0), 4.2 * wide, 9.4 * wide, .012, np.array([1.0, .82, .58]) * .40 * self.on(i, t)))
        return rows

    def look(self, t):
        return {"amb": [.010, .012, .015, .30], "desk": [-9, -99, 99, 3], "edge": .50}

    def lens(self, t):
        return .0060


def one():
    """The plate of the one everybody had, for when it is read."""
    return Q("plate", (PHONES[3][1][0], LABELS[1], .0016), np.eye(3), (PLATE[0] / 2, PLATE[1] / 2), shine=.14)


ALL = box("all", (.0, MID + .012, .010), (.365, .655, .020))


class Wall(Hung):
    """Close on the one everybody had; then back, and lamp after lamp there are more of them, and a place for one."""
    NAME, FROM, TO, KEPT = "wall", word(3, expect="before") - .10, word(4, expect="in") - .08, None
    NEXT = 3, 4, 2, 1, 6, 8, 5, 0, 7, 9     # the order they come on in
    OPENS = word(3, 3, expect="one") - .20                # "one"
    SAYS, FOOT = {0: (word(3, 3, expect="one"), TO + .2)}, .805

    def on(self, i, t):
        k = self.NEXT.index(i)
        at = self.OPENS + .10 * k + (.22 if i == 9 else 0)
        return 1.0 if k == 0 else (1.0 if i != 9 else 1.15) * ramp(t, (at, 0), (at + .07, 1.12), (at + .20, 1))

    def plan(self):
        framings = {"one": {"target": "one", "fill": {"w": .60}, "place": [.50, .48], "from": {"side": -30, "above": 9}, "lens": 55, "bleeds": True},
                    "all": {"target": "all", "fill": {"w": .69}, "place": [.50, .385], "from": {"side": -23, "above": 3}, "lens": 40, "bleeds": True}}
        p = Plan(self.NAME, self.FROM, self.TO, [box("one", (.0, .076, .018), (.062, .140, .036)), ALL], framings, "one", creep=3)
        return p.go("all", self.OPENS - .10, self.OPENS + 1.30, curve="ramp", settle=.2, creep=2, focus=False)

    def quads(self, t):
        near = t < self.OPENS + .25
        return self.seen(t, [*self.cloth(), *self.phones((2, 3, 4) if near else range(9)), *([one()] if near else []), *self.pinned("away", EMPTY), *self.cased(t)])


# ---- the two that never hung there -----------------------------------------------------------------------------------

SECOND = .150, -.378                        # where the other one goes, under it


class Lifted:
    """A drawing that leaves its page: it is cut into the back of a plate of clear acrylic, as the cases are, and filled with black. `named`: its pictures' names; `spot`: where it is on its sheet, and how big.
    The lamp goes through it: its ink, its edges and the light they gather fall on the page."""
    OFF, UP = .0200, .0060                  # how far it comes off, and up
    DOWN = .0150 / .0200                    # and how far down what it throws goes, for each metre of that: the lamp is over it

    def __init__(self, name, named, at, spot, leans=0.0):
        self.name, self.named, self.at, (self.spot, size), self.leans = name, named, np.array([*at, .0021]), spot, leans
        self.half = np.array(size) / 2 + drawn.MARGIN

    def where(self, far, turn):
        """The middle of its back, and how it is turned."""
        return self.at + rot("z", self.leans) @ self.spot + [0, self.UP * far, self.OFF * far + self.half[0] * abs(math.sin(turn * far))], rot("z", self.leans) @ rot("y", turn * far)

    def rows(self, far, turn, light, eye, page, falls=(0, 0, 0)):
        """`far`: how far it is off its page, 0 to 1. `light`: how much there is of the lamp it is seen by. `page`: where its sheet's middle is, and how it is turned."""
        c, R = self.where(far, turn)
        c, (w, h), deep = c + falls, self.half, drawn.DEEP
        new = max(1 - 9 * far, 0)                                               # as long as it is on the page it is the page's ink, and no plate
        edge = dict(kind=5, shine=.16, gone=new, glow=.34 * light)
        rows = []
        if light > .02 and not np.any(falls):
            p, S = page
            high = (c - p) @ S[:, 2]
            rows.append(Q(f"{self.name}.falls", p + S @ (np.array(self.spot) + [.06 * high, self.UP * far - self.DOWN * high, .0005]), S, (w * math.cos(turn * far) + drawn.AIR, h + drawn.AIR), f"{self.named}.falls", kind=5, gone=1 - min(3 * far, 1) * min(light, 1),
                          glow=.05 * light))
        rows += [Q(f"{self.name}.back", c, R, (w, h), f"{self.named}.back", **edge), Q(f"{self.name}.ink", c + .00005 * R[:, 2], R, (w, h), f"{self.named}.ink", kind=5)]
        for n, side, up, long, out_ in (("right", R[:, 0], R[:, 1], h, w), ("left", -R[:, 0], R[:, 1], h, w), ("top", R[:, 1], R[:, 0], w, h), ("foot", -R[:, 1], R[:, 0], w, h)):
            at = c + out_ * side + deep / 2 * R[:, 2]
            if (eye - at) @ side > .04 * np.linalg.norm(eye - at):
                rows.append(Q(f"{self.name}.{n}", at, np.c_[np.cross(up, side), up, side], (deep / 2, long - drawn.ROUND * .8), "polish", **edge))
        return [*rows, Q(f"{self.name}.front", c + deep * R[:, 2], R, (w, h), f"{self.named}.front", **edge)]


class Lost(Hung):
    """The sheet that hung with its face to the wall is turned round: a Nokia patent, and the phone drawn on it comes off the page. Another is pinned up under it; what is on that one comes off too, gets its price,
    goes dark and falls."""
    NAME, FROM, TO = "lost", word(12, expect="nokia") - .10, word(16, expect="but") - .08
    TURNS = word(12, 2, expect="shown") - .14               # "shown"
    LIFTS = word(12, 4, expect="seven") - .02               # "seven"
    LANDS = word(13, 2, expect="built") + .06               # "built"
    LIFTS2 = word(13, 3, expect="another") + .20              # it starts as soon as the sheet is still
    TAG = word(14, expect="expensive") + .10                    # its price is tied to it
    PULLED = word(15, expect="they") + .04                 # "They": the first pin
    KILLED = word(15, 1, expect="killed") + .06              # "killed": its light
    GOES = word(15, 2, expect="it") + .03                # "it": the other pin, and it drops
    CLICK = end(15) + .10                   # and the lamp over nothing is put out
    SAYS = {1: (word(12, 4, expect="seven"), word(13, expect="it") - .30), 2: (word(15, expect="they"), word(15, 3, expect="says") + .10), 3: (word(15, 4, expect="ari") - .04, TO + .2)}
    SIDE = 28
    ONE, TWO = Lifted("a", "98", EMPTY, drawn.spot98(), leans=-.012), Lifted("b", "04", SECOND, drawn.spot04(), leans=.010)

    def on(self, i, t):
        return .16 if i != 9 else (1.0 - .42 * ramp(t, (word(13, expect="it") - .45, 0), (self.LANDS, 1)) * ramp(t, (self.GOES + .20, 1), (self.GOES + 1.1, .25))) * ramp(t, (self.CLICK, 1), (self.CLICK + .05, .06))

    def off_page(self, t):
        """How far the first drawing is out. It goes part of the way back when there is another to look at."""
        return out((t - self.LIFTS) / 1.05) - .55 * ramp(t, (word(13, expect="it") - .45, 0), (self.LANDS, 1))

    def lit(self, t):
        """How much of its lamp is in the first plate: it fills as it comes off the page."""
        return ramp(t, (self.LIFTS - .02, 0), (self.LIFTS + .40, 1)) * self.on(9, t)

    def lit2(self, t):
        """The second's lamp: it is cut off, tries twice, and is gone."""
        u = t - self.KILLED
        return 1.0 if u < 0 else next((v for k, v in ((.03, .10), (.08, .85), (.12, .04), (.17, .45)) if u < k), 0.0)

    def plan(self):
        (x, y), (u, v), (w, h), s = EMPTY, SECOND, drawn.PAPER, self.SIDE
        things = [box("sheet", (x, y, .002), (w, h, .002)), box("stands", (x + .002, y - .002, .014), (.088, h, .012)), box("both", (x, (y + v) / 2, .012), (w, y - v + h, .03)), box("second", (u - .006, v - .010, .014), (w + .010, h, .012))]
        framings = {"near": {"target": "sheet", "fill": {"w": .66}, "place": [.50, .44], "from": {"side": s + 4, "above": 7}, "lens": 60, "bleeds": True},
                    "nearer": {"target": "stands", "fill": {"w": .93}, "place": [.50, .405], "from": {"side": s - 6, "above": 4}, "lens": 60, "bleeds": True},
                    "both": {"target": "both", "fill": {"h": .690}, "place": [.50, .435], "from": {"side": s - 2, "above": 3}, "lens": 50, "bleeds": True},
                    "second": {"target": "second", "fill": {"w": .89}, "place": [.50, .400], "from": {"side": s - 9, "above": 5}, "lens": 55, "bleeds": True},
                    "back": {"target": "both", "fill": {"h": .675}, "place": [.50, .435], "from": {"side": s - 4, "above": 2}, "lens": 50, "bleeds": True}}
        p = Plan(self.NAME, self.FROM, self.TO, things, framings, "near", creep=1.5)
        p.go("nearer", self.TURNS - .05, self.LIFTS + .70, curve="smooth", creep=3)
        p.go("both", word(13, expect="it") - .45, self.LANDS - .05, curve="smooth", focus=False, settle=.05, creep=.5).go("second", self.LANDS + .16, self.LANDS + .80, curve="smooth", creep=2)
        return p.go("back", self.GOES + .12, self.GOES + 1.10, curve="smooth", focus=False, creep=4)

    @functools.cached_property
    def price(self):
        """It hangs from a hole in the plate's corner."""
        c, R = self.TWO.where(1, self.turn2(self.TAG))
        return tag.Tag(self.TAG, c + R @ np.array([*drawn.HOLE[:2], drawn.DEEP + .0008]), (.085, -.060, .10), turn=math.radians(12))

    def turn1(self, t):
        return .20 - .050 * (t - self.LIFTS)

    def turn2(self, t):
        return .20 - .060 * (min(t, self.TAG - .05) - self.LIFTS2)

    def first(self, t):
        """The first sheet, with what is on both its sides. It hangs by one pin: it is lifted off the cloth, spun round, and slaps back."""
        (x, y), (w, h) = EMPTY, drawn.PAPER
        k = min(max((t - self.TURNS) / .34, 0), 1)
        a = math.pi * (k * k * (3 - 2 * k))
        u = max(t - self.TURNS - .34, 0)
        R = rot("z", -.012 + .05 * math.sin(a) + (.018 * math.exp(-9 * u) * math.sin(30 * u) if k == 1 else 0)) @ rot("y", math.pi + a) @ rot("x", .16 * math.sin(a))
        c = np.array([x, y, .0016 + .0475 * math.sin(a) ** .8])
        back = R @ np.diag([-1.0, 1, -1])
        rows = [Q("filed98" if t <= self.LIFTS else "left98", c + .0001 * R[:, 2], R, (w / 2, h / 2), shine=.02)] if a > 1.2 else []
        if a < 2.0:
            rows.append(Q("away", c - .0001 * R[:, 2], back, (w / 2, h / 2), shine=.02))
        rows.append(Q("away.pin", np.array([x, y + h / 2 - .0055, .0040 + .046 * math.sin(a)]), np.eye(3), (.0026, .0026), "pin", shine=.2))
        if t > self.LIFTS:
            rows += self.ONE.rows(self.off_page(t), self.turn1(t), self.lit(t), self.camera(t, 1)[0], (c, R))
        return rows

    def second(self, t):
        """Where the second sheet's middle is, and how it is turned: it is brought to the wall, and hangs by two pins. One goes, and it swings down on the other; that goes, and it drops, straight down the wall."""
        (x, y), (w, h) = SECOND, drawn.PAPER
        if t < self.LANDS:
            k = min((self.LANDS - t) / .34, 1)
            return np.array([x + .030 * k * k, y - .075 * k * k, .0018 + .20 * k ** 1.6]), rot("x", -.5 * k * k) @ rot("z", .010 + .10 * k)
        u, f = max(min(t, self.GOES) - self.PULLED, 0), max(t - self.GOES, 0)
        nail = np.array([w / 2 - .008, h / 2 - .0055, 0])
        swing = lambda u: math.atan2(nail[0], nail[1]) * (1 - math.exp(-4.5 * u) * (math.cos(10.4 * u) + .43 * math.sin(10.4 * u)))
        R = rot("z", .010 + swing(u))
        c = np.array([x, y, .0018]) + rot("z", .010) @ nail - R @ nail
        return c + [0, -4.7 * f * f, .020 * f], rot("z", (swing(u) - swing(max(u - .02, 0))) * 50 * f) @ R @ rot("x", -.10 * f)

    def quads(self, t):
        rows = [*self.cloth((-1, 0, 1)), *self.phones((6, 8)), *self.first(t), *self.cased(t)]
        (x, y), (w, h) = SECOND, drawn.PAPER
        f, far = max(t - self.GOES, 0), out((t - self.LIFTS2) / .80)
        if self.LANDS - .34 < t < self.GOES + .55:
            c, R = self.second(t)
            rows.append(Q("filed04" if t <= self.LIFTS2 else "left04", c, R, (w / 2, h / 2), shine=.02))
        if t > self.LANDS:
            for side, out_at in ((-1, self.PULLED), (1, self.GOES)):
                u = max(t - out_at, 0)
                if u < .5:
                    at = np.array([x, y, .0042]) + rot("z", .010) @ np.array([side * (w / 2 - .008), h / 2 - .0055, 0])
                    rows.append(Q(f"pin.{side}", at + np.array([side * .30 * u, .35 * u - 4.9 * u * u, .25 * u]), np.eye(3), (.0026, .0026), "pin", shine=.2))
        if self.LIFTS2 < t < self.GOES + .55:
            rows += self.TWO.rows(far, self.turn2(t), self.lit2(t), self.camera(t, 1)[0], self.second(t), np.array([0, -4.9 * f * f, .05 * f]))
        if self.TAG - .36 < t < self.GOES + .55:
            rows += self.price.rows(t, self.GOES, lean=-.14)
        return self.seen(t, rows)

    def lamps(self, t):
        x, y = SECOND
        k = ramp(t, (word(13, expect="it") - .10, 0), (word(13, expect="it") + .02, 1.1), (word(13, expect="it") + .15, 1)) * max(self.lit2(t), .055 * ramp(t, (self.CLICK, 1), (self.CLICK + .05, 0)))          # when it is out there is what the other lamps let by
        warm = np.array([1.0, .82, .58]) * k                                      # a lamp with a wide glass, and what the room gives back of it: no shadow here is black
        rows = [*super().lamps(t)[6:], lamp((x * .95, y + .46, .50), (x, y - .006, 0), 4.2, 9.4, .055, warm * .27), lamp((x - .10, y + .16, .64), (x, y - .006, 0), 4.6, 9.8, .11, warm * .165)]
        c, k = self.price.at, ramp(t, (self.TAG - .36, 0), (self.TAG - .10, 1)) * max(self.lit2(t), .08)   # what its price is read by
        return [*rows, lamp(c + [.10, .16, .34], c + [0, -.045, 0], 4.2, 8.0, .03, np.array([1.0, .86, .66]) * .085 * k)]

    def lens(self, t):
        return .0026


# ---- one by one ------------------------------------------------------------------------------------------------------

class Dark(Hung):
    """The iPhone has the tenth place. The lamps over the others go out."""
    NAME, FROM, TO = "dark", word(16, expect="but") - .08, word(17, expect="nokia") - .08
    LAST = 0, 1, 2, 4, 5, 3, 6, 7, 8        # the order they go off in
    OFF = word(16, 5, expect="out") - .10                 # "was out"

    def on(self, i, t):
        return 0.0 if i == 9 else ramp(t, (self.when(i), 1), (self.when(i) + .05, 0))

    @classmethod
    def when(cls, i):
        return cls.OFF + .15 * cls.LAST.index(i)

    def plan(self):
        x, y = EMPTY
        framings = {"it": {"target": "it", "fill": {"w": .52}, "place": [.50, .46], "from": {"side": 31, "above": 8}, "lens": 55, "bleeds": True},
                    "all": {"target": "all", "fill": {"w": .69}, "place": [.50, .385], "from": {"side": 24, "above": 3}, "lens": 40, "bleeds": True}}
        p = Plan(self.NAME, self.FROM, self.TO, [box("it", (x, y, .010), (.061, .115, .014)), ALL], framings, "it", creep=3)
        return p.go("all", self.OFF - .55, self.OFF + .95, curve="ramp", settle=.2, creep=2, focus=False)

    def quads(self, t):
        return self.seen(t, [*self.cloth(), *self.phones((6, 7, 8) if t < self.OFF - .34 else range(9)), *self.it(t)[0], *self.cased(t)])

    def it(self, t):
        x, y = EMPTY
        return slab("phone", (x, y, .0100), np.eye(3), pieces.PHONE, pieces.ROUND, pieces.RIM, "glass", "back", roll=pieces.ROLL, foot=pieces.FOOT, bits=(5,) * 4, flats=(3,) * 4,
                    plates=[("screen", (0, 0), (pieces.SCREEN[0] / 2, pieces.SCREEN[1] / 2), dict(kind=5, glow=.50))])

    def discs(self, t):
        return self.it(t)[1]

    def lamps(self, t):
        x, y = EMPTY
        return [*super().lamps(t), lamp((x - .10, y + .44, .46), (x, y, 0), 4.6, 8.4, .012, np.array([.70, .86, 1.0]) * .62)]


# ---- four times ------------------------------------------------------------------------------------------------------

class Delayed(Dark):
    """Nokia's own answer goes up under it. It is put off, and put off: a press stamps it, four times."""
    NAME, FROM, TO = "delayed", word(17, expect="nokia") - .08, word(18, expect="it") - .08
    LANDS = word(17, 1, expect="built") + .06               # "built"
    STAMPS = [word(17, n, expect="delayed") - .05 for n in (7, 8, 9, 10)]               # a moment before he says it, or his voice covers the stamp
    ALONE = STAMPS[0] - .40                 # the iPhone is out of the picture by then
    LIE = (-.004, .020, .16), (.006, -.004, -.10), (-.005, -.026, .07), (.004, .042, -.22)
    AWAY = np.array([.055, -.012, .120])    # where the press waits
    PACE = min((float(np.diff(STAMPS).min()) - .12) / .59, 1)          # how quick it is: away, over and in again before the next, and for a tenth of a second there is only what it stamped

    def on(self, i, t):
        return 0.0

    def plan(self):
        (x, y), (w, h) = SECOND, drawn.PAPER
        things = [box("sheet", (x, y, .004), (w, h, .008)), box("pair", (x, (y + EMPTY[1]) / 2, .006), (w, EMPTY[1] - y + h, .012))]
        framings = {"pair": {"target": "pair", "fill": {"h": .690}, "place": [.50, .435], "from": {"side": -31, "above": 4}, "lens": 50, "bleeds": True},
                    "near": {"target": "sheet", "fill": {"w": .660}, "place": [.48, .44], "from": {"side": -25, "above": 6}, "lens": 55, "bleeds": True}}
        p = Plan(self.NAME, self.FROM, self.TO, things, framings, "pair", creep=1.5)
        return p.go("near", word(17, 4, expect="phone") - .05, word(17, 6, expect="again") + .10, curve="smooth", creep=3)

    def sheet(self, t):
        """Where it is, how it is turned, and how far it has still to come."""
        x, y = SECOND
        k = min(max(self.LANDS - t, 0) / .34, 1)
        knock = sum(.006 * math.exp(-14 * (t - s)) * math.sin(52 * (t - s)) for s in self.STAMPS if t > s)
        return np.array([x + .030 * k * k, y - .075 * k * k, .0018 + .20 * k ** 1.6]), rot("x", -.5 * k * k) @ rot("z", -.008 + .10 * k + knock), k

    def press(self, t):
        """Where the middle of its rubber is and how it is turned: it waits out of the way, goes over to the next place, and is shot at it by air."""
        p = self.PACE
        gone = .05 + .25 * p
        i = next((i for i, s in enumerate(self.STAMPS) if t < s + gone), 3)
        s, (u, v, a) = self.STAMPS[i], self.LIE[i]
        c, R, _ = self.sheet(max(t, self.LANDS))
        at, high = c + R @ np.array([u, v, 0]), .046
        if t < s:                                                               # over it, and then in
            over = ramp(t, (s - .34 * p, 0), (s - .13 * p, 1))
            k = min(max((t - s + .085) / .085, 0), 1)
            off = self.AWAY * [1 - over, 1 - over, 0] + [0, 0, (high + (self.AWAY[2] - high) * (1 - over)) * (1 - k * k)]
        else:
            u = max(t - s - .050, 0)                                            # it stays down for three frames
            off = np.array([0, 0, high * out(u / (.10 * p), 2)]) + (self.AWAY - [0, 0, high]) * ramp(u, (.06 * p, 0), (.25 * p, 1))
        if i == 3 and t > s + gone:
            off = off + np.array([.10, 0, .25]) * (t - s - gone)
        return at + off, rot("z", a)

    def quads(self, t):
        (w, h), (c, R, k) = drawn.PAPER, self.sheet(t)
        rows = self.cloth((-1, 0, 1)) + (self.it(t)[0] if t < self.ALONE else [])
        if k < 1:
            rows.append(Q("shop08", c, R, (w / 2, h / 2), shine=.08))
        if not k:
            rows += [Q(f"pin.{s}", c + R @ np.array([s * (w / 2 - .008), h / 2 - .0055, .0024]), np.eye(3), (.0026, .0026), "pin", shine=.2) for s in (-1, 1)]
        for i, (s, (u, v, a)) in enumerate(zip(self.STAMPS, self.LIE)):
            if t >= s:
                rows.append(Q(f"stamp{i}", c + R @ np.array([u, v, .0002 + .0001 * i]), R @ rot("z", a), (.034, .034 * .3), "stamp", kind=5, shine=.03))
        if t > self.STAMPS[0] - .5:
            rows += rig.press(*self.press(t), self.camera(t, 1)[0])[0]
        return self.seen(t, rows)

    def discs(self, t):
        return (super().discs(t) if t < self.ALONE else []) + (rig.press(*self.press(t), self.camera(t, 1)[0])[1] if t > self.STAMPS[0] - .5 else [])

    def body(self, t):
        s = max((s for s in self.STAMPS if s <= t), default=None)
        if s is None:
            return np.zeros(3), np.zeros(3)
        e = math.exp(-16 * (t - s))
        return np.array([0, -.0016 * math.sin(60 * (t - s)), 0]) * e, np.array([.0075 * math.sin(55 * (t - s)), 0, .003 * math.sin(43 * (t - s))]) * e

    def lamps(self, t):
        (x, y), (u, v) = SECOND, EMPTY
        there = ramp(t, (self.LANDS - .30, 0), (self.LANDS - .10, 1))
        return [lamp((u - .10, v + .44, .46), (u, v, 0), 4.6, 8.4, .012, np.array([.70, .86, 1.0]) * .62), lamp((x - .22, y + .42, .40), (x, y - .006, 0), 5.0, 9.4, .014, np.array([1.0, .86, .66]) * .46 * there),
                lamp((x + .5, y + .1, .5), (x, y, 0), 10, 24, .05, np.array([.6, .78, 1.0]) * .07), lamp((x - .45, y + .10, .55), (x + .02, y, .03), 10, 24, .06, np.array([1.0, .84, .62]) * .10 * there)]


# ---- none ------------------------------------------------------------------------------------------------------------

class Bare(Hung):
    """The shot it began with, and the same lamps. There is nothing in the cases. Then the lamps go too."""
    NAME, FROM, TO = "bare", word(18, expect="it") - .08, word(18, 8, expect="in") - .10
    LAST = 0, 1, 4, 2, 5, 6, 3, 7, 8
    OFF = word(18, 5, expect="phone")                       # "one phone in three": one after the other, and the last is out with the last word
    EACH = min(.135, (TO - .16 - OFF) / 8)

    def on(self, i, t):
        return 0.0 if i == 9 else ramp(t, (self.when(i), 1), (self.when(i) + .05, 0))

    @classmethod
    def when(cls, i):
        return cls.OFF + cls.EACH * cls.LAST.index(i)

    def plan(self):
        framings = {"one": {"target": "one", "fill": {"w": .56}, "place": [.50, .48], "from": {"side": -30, "above": 9}, "lens": 55, "bleeds": True},
                    "all": {"target": "all", "fill": {"w": .69}, "place": [.50, .385], "from": {"side": -23, "above": 3}, "lens": 40, "bleeds": True}}
        p = Plan(self.NAME, self.FROM, self.TO, [box("one", (.0, .070, .018), (.062, .150, .036)), ALL], framings, "one", creep=3)
        return p.go("all", word(18, 2, expect="to"), word(18, 6, expect="in"), curve="ramp", settle=.2, creep=2, focus=False)

    def quads(self, t):
        near = t < word(18, 4, expect="one")
        return self.seen(t, [*self.cloth(), Q("ghosts", (0, MID, .0006), np.eye(3), (WIDE / 2, TALL / 2), kind=5), *([one()] if near else []), *self.cased(t)])
