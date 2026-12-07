"""What holds a phone at five feet and lets it go: two steel fingers on an air cylinder, hung from a bar. They are shut on its two ends, and spring open. And the column beside it, with the scale it falls down."""
import math

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from stage_core import props
from stage_core.acts import FLAT, D, Q
from stage_core.kit import block
from stage_core.solve import rot

import pieces

THICK, SLICES = .0050, 5                    # how thick a finger's plate is, and of how many pictures that is made
PER = 9000                                  # its picture's pixels to a metre
OPENS = math.radians(34)                    # how far each finger goes
KNOCK = .011                                # s: in that time it is most of the way


def shape(reach, high):
    """A finger's middle line, from the pin it turns on to its tip, in metres from the middle of what is held: the right hand one."""
    p = np.array([.017, high + .012])
    return p, [p, np.array([reach + .0165, high + .004]), np.array([reach + .0190, high * .45]), np.array([reach + .0085, -.002])]


def finger(reach, high):
    """Cut from plate by a laser and brushed: a bent arm, two holes to make it lighter, and bare bright metal at its edge."""
    p, line = shape(reach, high)
    w, h, over = round((reach + .040) * PER), round((high + .045) * PER), 2
    at = lambda q: ((q[0] + .004) * PER * over, (high + .030 - q[1]) * PER * over)
    im = Image.new("L", (w * over, h * over))
    d = ImageDraw.Draw(im)
    disc = lambda q, r, v: d.ellipse([at(q)[0] - r * PER * over, at(q)[1] - r * PER * over, at(q)[0] + r * PER * over, at(q)[1] + r * PER * over], fill=v)
    for a, b, r in zip(line, line[1:], (.0075, .0070, .0055)):
        d.line([at(a), at(b)], fill=255, width=round(2 * r * PER * over))
        disc(a, r, 255), disc(b, r, 255)
    disc(p, .0095, 255)
    for k in (.42, .72):
        disc(line[0] * (1 - k) + line[1] * k, .0034, 0)
    disc(line[1] * .45 + line[2] * .55, .0032, 0)
    a = np.asarray(im.resize((w, h), Image.Resampling.BOX), np.float32) / 255
    grain = gaussian_filter(np.random.default_rng(601).normal(0, 1, (h, w)), (.5, 22))
    edge = np.clip(gaussian_filter(a, 3) * 2 - 1, 0, 1)
    v = (.30 + .05 * grain / grain.std() * .6 + .06 * (props.noise(h, w, 5, 602) - .5)) * (.55 + .45 * edge) + .34 * np.clip(1 - abs(edge - .55) * 5, 0, 1)
    return np.dstack([v * .94, v * .98, v * 1.04, a]).clip(0, 1).astype(np.float32)


def shell():
    """The housing: black anodised, its edges worn to the metal."""
    n = 512
    yy, xx = np.mgrid[:n, :n]
    edge = np.minimum(np.minimum(xx, n - 1 - xx), np.minimum(yy, n - 1 - yy))
    v = .052 + .020 * (props.noise(n, n, 160, 611, 3) - .5) + .30 * np.exp(-edge / 5) * np.clip(props.noise(n, n, 14, 612, 4) * 2 - .5, 0, 1)
    for x in (70, n - 70):
        for y in (70, n - 70):
            far = np.hypot(xx - x, yy - y)
            v = np.where(far < 34, .16 - .10 * (abs(yy - y - .4 * (xx - x)) < 6) * (far < 26), v)
    return props.opaque(np.clip(v, 0, 1)[..., None] * np.float32([.98, 1.0, 1.04]))


def bar():
    """Drawn aluminium, with the slot along it that everything is bolted to."""
    h, w = 1024, 128
    x = np.abs(np.arange(w) - w / 2 + .5) / w
    v = np.where(x < .11, .035, np.where(x < .135, .50, .27))[None] * np.ones((h, 1)) + .03 * gaussian_filter(np.random.default_rng(621).normal(0, 1, (h, w)), (40, .5)) * 5
    return props.opaque(np.clip(v, 0, 1)[..., None] * np.float32([.96, .99, 1.03]))


def light():
    n = 96
    yy, xx = (np.mgrid[:n, :n] - n / 2 + .5) / (n / 2)
    far = np.hypot(xx, yy)
    return np.dstack([np.ones((n, n, 3)) * (1.1 - .5 * far)[..., None], np.clip((1 - far) * 12, 0, 1)]).clip(0, 1).astype(np.float32)


class Claw:
    """`c`, `R`: the middle of what is held, and the claw's own turn: its first column goes from finger to finger, its second away from what it holds. `reach`: half of what is between
    them. `high`: how far up its pins are."""

    def __init__(self, name, c, R, reach, high):
        self.name, self.c, self.R, self.reach, self.high = name, np.array(c, float), R, reach, high
        self.SET = {f"{name}.finger": lambda: finger(reach, high), "rig.shell": shell, "rig.bar": bar, "rig.light": light}

    def at(self, x, y, z=0.0):
        return self.c + self.R @ np.array([x, y, z])

    def opened(self, u):
        """How far each finger has gone, `u` seconds after it is told to: a spring, and the stop it hits."""
        return 0.0 if u <= 0 else OPENS * (1 - math.exp(-u / KNOCK) * (1 + u / KNOCK)) + .05 * math.exp(-u / .05) * math.sin(u / .0075) * min(u / .03, 1)

    def rows(self, u, eye, slices=SLICES):
        """`u`: how long ago it let go."""
        a, n, R = self.opened(u), self.name, self.R
        quads, discs = [], []
        p, _ = shape(self.reach, self.high)
        wide, tall = self.reach + .040, self.high + .045
        mid = np.array([wide / 2 - .004, self.high + .030 - tall / 2])            # the middle of its picture
        for side in (1, -1):
            S = np.diag([side, 1.0, side])                                        # the other one is this one, seen from behind
            T = rot("z", side * a)
            pin = np.array([side * p[0], p[1], 0])
            for i in range(slices):
                z = (i / (slices - 1) - .5) * THICK
                near = 1.0 if i in (0, slices - 1) else .55
                c = pin + T @ (np.array([side * mid[0], mid[1], 0]) - pin) + [0, 0, z]
                quads.append(Q(f"{n}.f{side}{i}", self.at(*c), R @ T @ S, (wide / 2, tall / 2), f"{n}.finger", tint=(near,) * 3, shine=.16, rim=.4))
            tip = pin + T @ (np.array([side * (self.reach + .0020), 0, 0]) - pin)
            discs.append(D(f"{n}.pad{side}", self.at(*tip), R @ T @ [1, 0, 0], R[:, 1], 19, 0, .0062, .0020, paint=1))
            discs.append(D(f"{n}.pin{side}", self.at(*pin) + R[:, 2] * .0062, R[:, 2], R[:, 0], 9, 0, .0052, .0020))
        up = self.high + .012
        quads += block(f"{n}.body", self.at(0, up, 0), R, (.058, .027, .0205), eye, "rig.shell", "rig.shell", shine=.10)
        discs.append(D(f"{n}.air", self.at(0, up + .0355, 0), R[:, 1], R[:, 0], 14, 0, .0115, .0220))
        discs.append(D(f"{n}.neck", self.at(0, up + .0590, 0), R[:, 1], R[:, 0], 9, 0, .0070, .0025))
        joint = self.at(0, up + .0700, 0)
        discs.append(D(f"{n}.wrist", joint, R[:, 2], R[:, 0], 9, 0, .0135, .0090))
        quads += block(f"{n}.bar", joint + [0, .200, -.012], np.eye(3), (.0200, .400, .0200), eye, "rig.bar", "rig.bar", shine=.16)
        go = u > 0
        flash = 1 + 2.2 * math.exp(-u / .030) if go else 1                        # red: it holds. Green, with a flash: it has let go
        quads.append(Q(f"{n}.light", self.at(.0185, up, .01035), R, (.0024, .0024), "rig.light", kind=5, glow=2.2 * flash, tint=(.10, 1.0, .25) if go else (1.0, .10, .05)))
        return quads, discs


def held(name, c, R, across, up, reach, high):
    """A claw for a slab at `c`, turned as `R`. `across`, `up`: which of the slab's own ways goes from finger to finger, and which away from the floor, as (column, 1 or -1)."""
    x, y = across[1] * R[:, across[0]], up[1] * R[:, up[0]]
    return Claw(name, c, np.c_[x, y, np.cross(x, y)], reach, high)


# ---- what they fall down ---------------------------------------------------------------------------------------------

INCH = .0254
COLUMN, SCALE, TALL = (.0400, .0400), .0254, 96 * INCH       # the rig's own column, how wide and deep; the scale on its front; and it goes on up out of every picture
PIECES = (0, 8), (8, 30), (30, 52), (52, 70), (70, 96)       # the column's front, from which inch to which: the two ends are seen close
PLATE = (.0880, .0960, .0080), (.036, -.050)                 # the plate it is bolted to: wide, deep, thick; and where its middle is, right of the column's front and behind it. It keeps clear of what lands
STOP = .0262, .0105, .0036                                   # the stop on the scale's end: it lies on the concrete, and that is where nought is


def scale(low, high):
    """The column's front: dark anodised, brushed along. Screwed down on it is a yellow scale of sheet steel: inches, and a red mark at every foot."""
    h = 2048
    k = h / ((high - low) * INCH)
    w, s = round(COLUMN[0] * k), round(SCALE * k)
    up = lambda inch: h - (inch - low) * INCH * k
    im = Image.new("RGB", (s, h), (214, 168, 44))
    d = ImageDraw.Draw(im)
    black, red = (22, 20, 18), (170, 24, 18)
    for e in range(low * 16, high * 16 + 1):
        y = up(e / 16)
        wide = {0: 1.0, 8: .46, 4: .34, 12: .34}.get(e % 16, .24 if e % 2 == 0 else .15)
        thick = max(1, round((.00045 if e % 16 == 0 else .00032) * k))
        d.rectangle((0, y - thick / 2, wide * s, y + thick / 2), fill=black)
        if wide < 1:
            d.rectangle((s - wide * s * .8, y - thick / 2, s, y + thick / 2), fill=black)
    for i in range(low, high + 2):
        y, foot = up(i), i % 12 == 0 and i > 0
        if i:
            d.text((s * .97 - .0012 * k, y + .0012 * k), str(i), font=props.face(round(.0150 * k)), fill=red if foot else black, anchor="rt")
        if foot:
            d.rectangle((0, y - .0150 * k, .0115 * k, y - .0006 * k), fill=red)
            d.text((.0058 * k, y - .0078 * k), f"{i // 12}F", font=props.face(round(.0095 * k)), fill=(240, 226, 190), anchor="mm")
    v = np.asarray(im, np.float32) / 255
    v = v * (.93 + .12 * props.noise(h, s, 30, 300 + low, 4))[..., None]
    yy, xx = np.mgrid[:h, :s].astype(np.float32)
    for i in range(low - low % 6, high + 1, 6):                                  # the screws that hold it
        x, y, r = .53 * s, up(i + .19), .0023 * k
        far = np.hypot(xx - x, yy - y)
        head = np.clip((r - far) / max(.12 * r, 1), 0, 1)
        tone = .10 + .22 * np.clip((y - yy + .6 * (x - xx)) / r, 0, 1) * (far > .62 * r)
        tone = np.where(np.maximum(abs(xx - x), abs(xx - x) * .5 + abs(yy - y) * .866) < .42 * r, .015, tone)
        v = v * (1 - .55 * np.exp(-(np.maximum(far - r, 0) / (.35 * r)) ** 2))[..., None] * (1 - head[..., None]) + (tone * head)[..., None]
    edge = np.minimum(xx, s - 1 - xx) / k
    v = v * (1 + .55 * np.clip(1 - abs(edge - .0005) / .0004, 0, 1) - .50 * np.clip(1 - edge / .0003, 0, 1))[..., None]          # it is cut from sheet, and its edges are broken
    if low == 0:                                                                # the stop's own leg, riveted on
        leg = yy > h - .0082 * k
        steel = .34 + .05 * gaussian_filter(np.random.default_rng(641).normal(0, 1, (h, s)), (.6, 24)) * 8
        steel = np.where(yy < h - .0076 * k, .62, steel)
        for x in (.24, .76):
            far = np.hypot(xx - x * s, yy - (h - .0044 * k)) / (.0016 * k)
            steel = np.where(far < 1, .30 + .34 * np.clip((h - .0044 * k - yy) / (.0016 * k), -.6, 1), steel * (1 - .5 * np.clip(1.5 - far, 0, .5)))
        v = np.where(leg[..., None], steel[..., None] * np.float32([.98, 1.0, 1.03]), v)
        v = v * (1 - .55 * np.clip(1 - (h - .0082 * k - yy) / (.0008 * k), 0, 1) * ~leg)[..., None]
    grain = gaussian_filter(np.random.default_rng(642 + low).normal(0, 1, (h, w)), (60, .5))
    x = np.arange(w)[None] / k
    side = np.minimum(x, COLUMN[0] - x)
    rail = .050 + .012 * grain / grain.std() + .30 * np.clip(1 - abs(side - .0006) / .0005, 0, 1)                                 # worn bright where it is chamfered
    a = (w - s) // 2
    rail = rail * (1 - .75 * np.exp(-np.maximum(np.maximum(a - np.arange(w), np.arange(w) - a - s), 0) / (.0008 * k)))[None]      # and dark along the scale, which stands off it
    out = np.repeat(rail[..., None], 3, 2) * np.float32([.96, .99, 1.05])
    out[:, a:a + s] = v
    return props.opaque(np.clip(out, 0, 1).astype(np.float32))


def flank():
    """The column's side: a slot all the way up it, as such columns have."""
    h, w = 1024, 160
    x = abs(np.arange(w) - w / 2 + .5) / w
    grain = gaussian_filter(np.random.default_rng(651).normal(0, 1, (h, w)), (50, .5))
    v = np.where(x < .10, .006, np.where(x < .125, .20, np.where(x > .48, .26, .052)))[None] * (1 + .16 * grain / grain.std())
    return props.opaque(np.clip(v, 0, 1)[..., None].astype(np.float32) * np.float32([.96, .99, 1.05]))


def steel():
    """Bare steel, ground."""
    g = gaussian_filter(np.random.default_rng(671).normal(0, 1, (256, 256)), (.5, 20))
    edge = np.minimum(*(np.minimum(v, 255 - v) for v in np.mgrid[:256, :256]))
    return props.opaque(np.clip(.36 + .045 * g / g.std() + .30 * np.exp(-edge / 5), 0, 1)[..., None].astype(np.float32) * np.float32([.98, 1.0, 1.03]))


BOLTS = [(x, y) for x in (-1, 1) for y in (-1, 1)]
IN = .0110                                   # how far from the plate's edges they are


def plate():
    """The plate on the floor: milled steel, its edges broken, dark where the column and the bolts stand on it."""
    k = 9000
    w, h = round(PLATE[0][0] * k), round(PLATE[0][1] * k)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    mill = np.sin((np.hypot(xx - w * .5, yy + h * 1.2)) / 5.2) * .5 + np.sin((np.hypot(xx - w * .5, yy + h * 1.2)) / 31) * .5
    v = .30 + .022 * mill + .05 * (props.noise(h, w, 12, 661, 4) - .5) + .012 * np.random.default_rng(662).normal(0, 1, (h, w))
    edge = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy)) / k
    v = v + .34 * np.clip(1 - abs(edge - .0006) / .0006, 0, 1)
    for sx, sy in BOLTS:
        far = np.hypot(xx - (w / 2 + sx * (w / 2 - IN * k)), yy - (h / 2 + sy * (h / 2 - IN * k))) / k
        v = np.where(far < .0092, .36 + .10 * (far > .0086), v * (1 - .55 * np.exp(-np.maximum(far - .0092, 0) / .0012)))
        v = v * (1 - .6 * np.exp(-np.maximum(far - .0058, 0) / .0008) * (far > .0058))
    x, y = xx / k - PLATE[0][0] / 2 + PLATE[1][0], PLATE[0][1] / 2 - yy / k + PLATE[1][1]                                          # from the column's front, and behind it
    off = np.hypot(np.maximum(abs(x) - COLUMN[0] / 2, 0), np.maximum(abs(y + COLUMN[1] / 2) - COLUMN[1] / 2, 0))
    v = v * (1 - .65 * np.exp(-off / .0035))
    return props.opaque(np.clip(v, .01, 1)[..., None].astype(np.float32) * np.float32([.97, 1.0, 1.04]))


def under():
    """The dark round it on the floor, where no light gets in."""
    n = 256
    yy, xx = np.mgrid[:n, :n] / (n - 1) * 2 - 1
    a, b = (v / 2 / (v / 2 + ROUND_IT) for v in PLATE[0][:2])
    off = np.hypot(np.maximum(abs(xx) - a, 0) / (1 - a), np.maximum(abs(yy) - b, 0) / (1 - b))
    return np.dstack([np.zeros((n, n, 3)), .80 * np.clip(1 - off, 0, 1) ** 2.2]).astype(np.float32)


ROUND_IT = .014


class Rail:
    """The column, with its front's middle over `at` (x, z) and turned by `lean` degrees. It goes from the floor up out of the picture."""
    SET = {**{f"scale.{k}": lambda k=k: scale(*k) for k in PIECES}, "rail.flank": flank, "rail.plate": plate, "rail.under": under, "rig.steel": steel}

    def __init__(self, at, lean):
        self.o, self.R = np.array([at[0], 0, at[1]]), rot("y", math.radians(lean))
        self.foot = self.o + self.R @ [PLATE[1][0], PLATE[0][2] / 2, PLATE[1][1]]

    def seen(self, low, high, cams):
        """Whether any of it, from one height to another, is in the picture."""
        for p, R, fov, _ in cams:
            q = (self.o + np.array([0, 1, 0]) * np.linspace(low, high, 25)[:, None] - p) @ R
            at = q[:, 1] / np.maximum(-q[:, 2], .02) / math.tan(fov / 2)
            if (q[:, 2] < -.02).any() and at[q[:, 2] < -.02].min() < 1.12 and at[q[:, 2] < -.02].max() > -1.12:
                return True
        return False

    def rows(self, cams, spare=False):
        """What of it is in the picture. `spare`: without what is hardly seen, where there is a lot else."""
        eye, R = cams[0][0], self.R
        at = lambda x, y, z: self.o + R @ np.array([x, y, z])
        side = 1 if (eye - self.o) @ R[:, 0] > 0 else -1
        quads = [Q(f"scale.{k}", at(0, (k[0] + k[1]) / 2 * INCH, 0), R, (COLUMN[0] / 2, (k[1] - k[0]) / 2 * INCH), shine=.10) for k in PIECES if self.seen(k[0] * INCH, k[1] * INCH, cams)]
        quads.append(Q("rail.flank", at(side * COLUMN[0] / 2, TALL / 2, -COLUMN[1] / 2), np.c_[-side * R[:, 2], R[:, 1], side * R[:, 0]], (COLUMN[1] / 2, TALL / 2), shine=.14))
        discs = []
        if self.seen(0, .03, cams):
            (w, d, high), (x, z), S = PLATE[0], PLATE[1], R @ FLAT
            quads += block("rail.foot", self.foot, S, PLATE[0], eye, "rail.plate", "rig.steel", shine=.10)
            quads += block("rail.stop", at(0, STOP[2] / 2, STOP[1] / 2 + .0002), S, STOP, eye, "rig.steel", "rig.steel", shine=.16)
            if spare:
                quads = [q for q in quads if q.name not in ("rail.foot.0", "rail.stop.0")]
            else:
                quads.append(Q("rail.under", at(x, .0003, z), S, (w / 2 + ROUND_IT, d / 2 + ROUND_IT), kind=5))
            discs = [D(f"rail.bolt{i}", at(x + sx * (w / 2 - IN), high + .0026, z + sy * (d / 2 - IN)), R[:, 1], R[:, 0], 9, 0, .0056, .0026) for i, (sx, sy) in enumerate(BOLTS)]
        return quads, discs


# ---- what stamps -----------------------------------------------------------------------------------------------------

RUBBER = .072, .0235                        # the press's face


def press(c, R, eye):
    """A rubber stamp on the end of an air cylinder's rod. `c`: the middle of its face. `R`'s third column points back up the rod."""
    at = lambda z: np.array(c, float) + z * R[:, 2]
    quads = [*block("press.rubber", at(.0020), R, (*RUBBER, .0040), eye, "rig.bar", "rig.bar", shine=.02, tint=(.62, .05, .04)),
             *block("press.plate", at(.0082), R, (RUBBER[0] + .005, RUBBER[1] + .005, .0100), eye, "rig.shell", "rig.shell", shine=.12, tint=(1.6, 1.6, 1.65))]
    discs = [D("press.foot", at(.0175), R[:, 2], R[:, 0], 9, 0, .0105, .0045), D("press.rod", at(.0560), R[:, 2], R[:, 0], 14, 0, .0046, .0350), D("press.air", at(.1500), R[:, 2], R[:, 0], 14, 0, .0130, .0600),
             D("press.neck", at(.0910), R[:, 2], R[:, 0], 9, 0, .0145, .0030)]
    return quads, discs
