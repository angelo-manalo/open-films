"""The drop, again: the same claw, the same five feet down the same scale, the same floor, and another phone. It isn't broken. The floor is. Then the camera goes up the scale, back to the claw, and there is the first phone,
held: the film's last frame is followed by its first."""
import functools
import math

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from stage_core import acts, kit, props
from stage_core.acts import FLAT, Plan, Q, box, lamp, ramp, word
from stage_core.kit import Fall
from stage_core.solve import rot

import drop
import pieces
import rig
import wall

W, H, D = .0480, .1130, .0200               # the 3310, and what it weighs
LANDS = rot("y", math.radians(1.9)) @ rot("x", math.radians(-14.8)) @ rot("z", math.radians(19.9))
FALL = Fall((W, H, D), .0150, .133, LANDS, (-.01, -5.42, .39), (-.05, -1.16, -3.74), up=.62, gives=.19, grips=.491)         # of seven thousand ways of landing: with its face to us, and it bounces onto its back
SPIN = np.array([.55, .50, 1.35])           # how it turns on its way down: from upright in the claw to the corner it lands on
MANY = 9, 14                                # slices: while the claw is in the picture, and after
NAVY = np.array([.052, .057, .080])
END = acts.LENGTH / 60
LOOP, RISE = .44, 1.06                      # the last of the film is the first phone's again; and how long the camera takes to get up there


def falls(s):
    """Where it is and how it is turned, straight down."""
    s = max(s, drop.TOP)
    if s >= 0:
        return FALL.at(s)
    c, c0 = FALL.at(s)[0], FALL.at(0)[0]
    return np.array([c0[0], c[1], c0[2]]), kit.turned(LANDS, SPIN, s)


CLAW = rig.held("grip", *falls(drop.TOP), (0, 1), (1, 1), W / 2, H / 2 + .016)


def body():
    """Its outline, all one plastic."""
    a = wall.cut("3310")
    h, w = a.shape[:2]
    y, x = np.mgrid[:h, :w]
    tone = .86 + .20 * (x / w) + .05 * np.sin(y / 9)
    return np.dstack([np.dstack([tone] * 3), a[..., 3]]).clip(0, 1).astype(np.float32)


def sole():
    """The end it stands on, where the slices would show: one plastic, with the line between its front and its back."""
    h, w = 320, 480
    y, x = np.mgrid[:h, :w]
    tone = .80 + .10 * (props.noise(h, w, 80, 655, 2) - .5) - .16 * np.clip(abs(y / h - .5) * 2 - .55, 0, 1) - .10 * (2 * x / w - 1) ** 2
    tone = tone * (1 - .62 * np.exp(-((y - .42 * h) / 2.2) ** 2)) + .16 * np.exp(-((y - .42 * h - 5) / 2.0) ** 2)
    a = np.clip(np.minimum(np.minimum(x, w - 1 - x) / 5, np.minimum(y, h - 1 - y) / 5), 0, 1)
    return np.dstack([np.dstack([tone] * 3), a]).clip(0, 1).astype(np.float32)


# ---- what it does to the floor ---------------------------------------------------------------------------------------

BLOW = FALL.hits[0][2] * [1, 0, 1]
SPLIT = .44                                 # how wide the picture of the dent and its powder is
CRACKED, TALL = (.222, .300), 2048          # and the cracks' own, which is finer: where the camera comes to rest, one of its pixels is one of the film's
SEEN = TALL / CRACKED[1]
OVER = 4                                    # they are drawn this much larger
LIGHT = np.array([-.55, .83])               # where the floor's lamp is, on that picture: left, and towards us


@functools.lru_cache
def split(seed=16):
    """The cracks in the concrete, as lines of (x, y) pixels, each with how wide it is at every point: three pixels where it was hit, and less than half of one where it ends."""
    n, g, lines = np.array(CRACKED) * SEEN, np.random.default_rng(seed), []

    def grow(p, a, far, wide, level=0):
        way, gone, to, step = [p.copy()], 0.0, a, 3.2
        uneven = np.interp(np.arange(0, far + 8, step), np.arange(0, far + 40, 11), g.uniform(.45, 1.45, len(np.arange(0, far + 40, 11))))
        widths = [wide * uneven[0]]
        while gone < far:
            a += g.normal(0, .16)
            if g.random() < .06:
                a += g.choice([-1, 1]) * g.uniform(.35, 1.0)                    # round a stone, not through it
            a += .13 * (to - a)
            p = p + step * np.array([math.cos(a), math.sin(a)])
            gone += step
            way.append(p.copy())
            here = .38 + (wide - .38) * max(1 - gone / far, 0) ** 1.15
            widths.append(max(here * uneven[min(len(way) - 1, len(uneven) - 1)], .30))
            if level < 3 and g.random() < (.040, .030, .020)[level] and far - gone > 26:
                grow(p.copy(), a + g.choice([-1, 1]) * g.uniform(.40, 1.15), min((far - gone) * g.uniform(.25, .70), 260), here * g.uniform(.30, .55), level + 1)
        lines.append((np.array(way), np.array(widths)))
    c = n / 2
    for a, far, wide in ((-2.75, 640, 3.8), (-1.75, 420, 3.2), (-.28, 680, 3.9), (1.02, 320, 2.6), (2.02, 740, 4.0)):          # the ones that run
        grow(c + 5 * g.normal(0, 1, 2), a + g.normal(0, .10), far, wide)
    for a in g.uniform(0, 2 * np.pi, 13):                                       # and what is only split round where it was hit
        grow(c + g.uniform(10, 60) * np.array([math.cos(a), math.sin(a)]), a + g.normal(0, .5), 24 + g.gamma(1.6, 46), g.uniform(.7, 1.5), 1)
    for _ in range(9):                                                          # a piece that has come a little loose: across, from one to the next
        a, r = g.uniform(0, 2 * np.pi), g.uniform(45, 210)
        grow(c + r * np.array([math.cos(a), math.sin(a)]), a + g.choice([-1, 1]) * (np.pi / 2 + g.normal(0, .25)), g.uniform(40, 130), g.uniform(.5, .95), 2)
    return lines


@functools.lru_cache
def cut():
    """Where the concrete is open, four times as large as it is shown."""
    im = Image.new("L", (round(CRACKED[0] * SEEN) * OVER, TALL * OVER))
    d = ImageDraw.Draw(im)
    for way, wide in split():
        way, wide = way * OVER, wide * OVER
        for p, q, v, w in zip(way, way[1:], wide, wide[1:]):
            x = np.array([-(q - p)[1], (q - p)[0]]) / max(np.linalg.norm(q - p), 1e-6)
            d.polygon([tuple(p + x * v / 2), tuple(q + x * w / 2), tuple(q - x * w / 2), tuple(p - x * v / 2)], fill=255)
            d.ellipse([*(q - w / 2), *(q + w / 2)], fill=255)
    return np.asarray(im) > 127


def small(a):
    h, w = a.shape[0] // OVER, a.shape[1] // OVER
    return a[:h * OVER, :w * OVER].reshape(h, OVER, w, OVER).mean((1, 3), dtype=np.float32)


def running(a):
    """With how far from the blow each bit is in its red, so they can run."""
    h, w = a.shape
    red = np.clip(np.hypot(np.arange(w)[None] - w / 2, np.arange(h)[:, None] - h / 2) / (.60 * h), 0, 1).astype(np.float32)
    return np.dstack([red, red, red, a]).astype(np.float32)


def crevice():
    """How dark it is in them: no light gets to the bottom."""
    return running(np.clip(small(cut()) * 1.12, 0, 1))


def lip():
    """The broken edge that looks at the lamp: one bright pixel, where the concrete has not crumbled away. A crack as fine as a hair has hardly any."""
    it = cut()
    far = np.round(-LIGHT / np.linalg.norm(LIGHT) * OVER * 1.05).astype(int)     # it is the far side's
    edge = np.roll(it, (far[1], far[0]), (0, 1)) & ~it
    h, w = it.shape[0] // OVER, it.shape[1] // OVER
    wide = np.clip(gaussian_filter(small(it), 2.2) * 3.4, 0, 1) ** .8
    whole = np.clip(5 * (props.noise(h, w, 190, 661, 2) - .36), 0, 1) * (.65 + .5 * props.noise(h, w, 30, 662, 2))
    return running(np.clip(small(edge) * 1.15 * whole * wide, 0, 1))


def far(n=2048):
    yy, xx = (np.mgrid[:n, :n] - n / 2 + .5) / (n / 2)
    return np.hypot(xx, yy)


def crater():
    """Where the corner went in: a dent with a torn edge, its powder, and the bits that came out of it."""
    n, g, over = 2048, np.random.default_rng(643), 3
    r = far() * SPLIT / 2
    yy, xx = np.mgrid[:n, :n] - n / 2 + .5
    turn, rough = np.arctan2(yy, xx), props.noise(n, n, 200, 644, 4)
    edge = .0066 + .0014 * np.sin(2 * turn + .4) + .0012 * np.sin(5 * turn + 2) + .0090 * (rough - .5)
    dent = np.clip((edge - r) / .0016, 0, 1)
    lip = np.clip(1 - abs(r - edge) / .0006, 0, 1) * np.clip(.4 + .6 * np.sin(turn + 2.4), 0, 1)
    powder = .62 * np.exp(-r / .020) * np.clip(rough * 2.4 - .85, 0, 1)
    inside = .20 + .40 * (rough - .5) + .11 * np.sin(turn - .6) - .10 * np.exp(-r / .004)
    bits = Image.new("L", (n * over, n * over))
    d = ImageDraw.Draw(bits)
    for _ in range(420):
        a, q = g.uniform(0, 6.3), .006 + g.gamma(1.1, .017)
        s, b, flat = min(g.gamma(1.0, 1.9) + .7, 8.5), g.uniform(0, 6.3), g.uniform(.45, 1.0)
        x0, y0 = n / 2 + q * n / SPLIT * math.cos(a), n / 2 + q * n / SPLIT * math.sin(a)
        round_ = np.sort(g.uniform(0, 6.283, g.integers(5, 9)))
        pts = [(s * g.uniform(.7, 1.15) * math.cos(w), s * flat * g.uniform(.7, 1.15) * math.sin(w)) for w in round_]
        tone = int(g.uniform(90, 190))
        for k, up in ((tone, 0), (min(tone + 55, 250), .34)):                    # its side, and its top, which has more of the lamp
            d.polygon([((x0 + up * s * .5 + (1 - .35 * up) * (x * math.cos(b) - y * math.sin(b))) * over, (y0 - up * s * .7 + (1 - .35 * up) * (x * math.sin(b) + y * math.cos(b))) * over) for x, y in pts], fill=k)
    bits = np.asarray(bits, np.float32).reshape(n, over, n, over).mean((1, 3)) / 255
    on = np.clip(bits * 3.2, 0, 1)
    dark = np.clip(gaussian_filter(np.roll(on, (-3, 4), (0, 1)), 1.5) - on, 0, 1)
    a = np.maximum.reduce([dent, .85 * lip, powder, on, .62 * dark])
    tone = np.where(on > .4, .16 + .62 * bits, np.where(dent > .3, inside, np.where(lip > .25, .74, np.where(powder > .62 * dark, .62, .03))))
    return np.dstack([np.clip(tone, .02, 1)[..., None] * np.float32([1.0, .985, .955]), a]).clip(0, 1).astype(np.float32)


def puff():
    """Concrete dust, as it is thrown up."""
    n = 512
    yy, xx = (np.mgrid[:n, :n] - n / 2 + .5) / (n / 2)
    cloud = props.noise(n, n, 4, 651, 6)
    a = np.clip(1.02 - np.hypot(xx, yy) - .9 * (cloud - .42), 0, 1) ** 1.5
    return np.dstack([np.full((n, n, 3), .74, np.float32) * np.float32([1.0, .98, .95]), np.clip(a * 1.1, 0, .85)]).astype(np.float32)


_g = np.random.default_rng(12)
_at, _v = drop._burst(190, BLOW + [0, .003, 0], [0, .75, .25], [.85, .45, .85], .52, .25)
CHIPS = drop.lasts({"born": np.zeros(190), "from": _at, "v": _v, "size": _g.gamma(1.3, .00012, 190) + .00005, "turns": _g.uniform(20, 120, 190), "starts": _g.uniform(0, 6.3, 190)})


# ---- the one that fell -----------------------------------------------------------------------------------------------

class Again(drop.Falls):
    NAME, FROM, TO = "again", word(19, expect="the") - .34, END - LOOP
    SET = {"concrete": pieces.concrete, "3310": lambda: wall.cut("3310"), "body": body, "sole": sole, "crevice": crevice, "lip": lip, "crater": crater, "puff": puff, **CLAW.SET, **{k: v for k, v in drop.Falls.SET.items() if k.startswith(("scale.", "rail.", "rig.steel"))}}
    WHOLE = set()
    HIT = word(19, 9, expect="fell") + .10                 # "fell"
    GO = word(19, 5, expect="but") - .06                  # "But": the claw lets go
    SLIPS = GO - .42                        # he has stopped talking, and it slips in the claw: not far
    GONE = drop.shown(HIT, (0, 0), (GO - .004, 0), (GO, -drop.TOP / (HIT - GO)), after=((.24, .10), (.40, 1.0)))
    GONE = np.maximum(GONE, drop.TOP)
    CLAW, SLICES, CHIPS, DUSTY, SPARE = CLAW, 3, CHIPS, .45, True
    UP = END - RISE                         # the camera goes: it has been still for more than a second

    def it(self, t):
        c, R = falls(self.s(t))
        u = t - self.SLIPS
        if u <= 0 or self.s(t) >= 0:
            return c, R
        k = min(self.s(t) / drop.TOP, 1)                                        # as it falls it goes back to where it would have been
        far = 1 - max(1 - u / .075, 0) ** 2
        return c - [0, .0048 * far * k, 0], rot("z", k * (.030 * far + .016 * math.exp(-u / .07) * math.sin(u / .012))) @ R

    def high(self, t):
        """The camera goes down with it, and falls behind as it gets faster: it sinks through the picture."""
        s = self.s(t)
        late = .040 * (max(s - drop.TOP, 0) / -drop.TOP) ** 2
        return self.up(t) + [0, late, 0] if s < 0 else np.array([0, .040 * math.exp(-11 * (t - self.HIT)), 0])

    def up(self, t):
        return falls(self.s(t))[0] - FALL.at(0)[0] if self.s(t) < 0 else np.zeros(3)

    def plan(self):
        c, (e, E) = FALL.at(0)[0], FALL.at(9)
        turn = math.degrees(math.atan2(E[0, 1], -E[2, 1]))
        things = [box("held", c + [.016, .046, 0], (.165, .20, .04)), box("with", c + [.014, -.012, -.02], (.130, .115, .04)), box("lies", (e + BLOW) / 2 + [.004, 0, .012], (.108, H + .03, D), -turn, -90)]
        framings = {"held": {"target": "held", "fill": {"w": .92}, "place": [.50, .45], "from": {"side": -15, "above": 5}, "lens": 50, "bleeds": True},
                    "lands": {"target": "with", "fill": {"w": .92}, "place": [.50, .47], "from": {"side": -16, "above": 14}, "lens": 45, "bleeds": True},
                    "lies": {"target": "lies", "fill": {"w": .80}, "place": [.50, .47], "from": {"side": 8, "above": -42}, "lens": 45, "bleeds": True}}
        p = Plan(self.NAME, self.FROM, self.TO, things, framings, "held", creep=5, dives=("held", "with"))
        return p.go("lands", self.GO, self.HIT - .04, curve="smooth", lead=0, settle=0).go("lies", self.HIT + .38, self.HIT + 1.00, curve="smooth", settle=.10, creep=2)

    def camera(self, t, k=0):
        was = super().camera(t, k)
        e = t + acts.SHUTTER * k / (acts.KEYS - 1) / 60
        return rise(e, was, first().camera(0, 0)) if e > self.UP else was

    def super_camera(self, t):
        """Where it is before it goes up."""
        return super().camera(t, 0)

    def body(self, t):
        """It is heavier than it looks, and the floor gives: the camera feels it more than the first one."""
        u = t - self.HIT
        shove, turn = super().body(t)
        if u < 0:
            return shove, turn
        e = math.exp(-u * 6.5)
        return 1.5 * shove + [0, -.0075 * math.sin(31 * u) * e, 0], 1.45 * turn + np.array([.011 * math.sin(27 * u) * e, 0, 0])

    def lit(self, t):
        return 1.0

    def left_on(self, t):
        """How much of the floor's light there is: it is down before the camera goes, so it goes from dark to dark."""
        return ramp(t, (self.UP - .66, 1), (self.UP - .04, .012))

    def left(self, t):
        """The floor: where it was hit it is powder, and it has split."""
        s, u = self.s(t), t - self.HIT
        if s <= 0:
            return []
        ran = ramp(u, (0, .04), (.13, 1.0)) ** .8
        at = BLOW + [0, .0005, 0]
        half = (SPLIT / 2,) * 2
        rows = [Q("crater", at, FLAT, half, "crater", kind=5, shine=.02, gone=1 - ramp(u, (0, .3), (.03, 1))), Q("lip", at + [0, .0001, 0], FLAT, (CRACKED[0] / 2, CRACKED[1] / 2), kind=6, shine=ran, tint=(.95, .945, .93), glow=.05 * self.left_on(t)),
                Q("crevice", at + [0, .0002, 0], FLAT, (CRACKED[0] / 2, CRACKED[1] / 2), kind=6, shine=ran, tint=(.002, .002, .0025))]
        eye = super(drop.Falls, self).camera(t, 1)[0]
        for i in range(2):                                                      # what is thrown up
            x = min(u / (.85 + .12 * i), 1)
            if x < 1:
                a = 2.2 + 2.1 * i
                c = BLOW + np.array([.052 * math.cos(a), .016 + .010 * (i % 2), .030 * math.sin(a)]) * (1 - (1 - x) ** 3)
                way = eye - c
                size = .012 + .046 * (1 - (1 - x) ** 2.4)
                rows.append(Q(f"puff{i}", c, rot("y", math.atan2(way[0], way[2])) @ rot("z", a + .4 * x), (size, size * .8), "puff", kind=5, gone=.30 + .70 * x ** .7))
        return rows

    def quads(self, t):
        c, R = self.it(t)
        rows = []
        many = MANY[not self.claws(t)]
        for i in range(many):
            z = -D / 2 + D * i / (many - 1)
            k = 1 - .055 * max(1 - (z + D / 2) / .0060, 0) ** 2 - .020 * max((z - D / 2 + .0030) / .0030, 0) ** 2
            rows.append(Q(f"slice{i}", c + z * R[:, 2], R, (W / 2 * k, H / 2 * (1 - (1 - k) * .6)), "body", tint=tuple(NAVY), shine=.05, rim=.5))
        rows.append(Q("sole", c - .4905 * H * R[:, 1], np.column_stack([R[:, 0], R[:, 2], -R[:, 1]]), (.325 * W, D / 2 * .985), "sole", tint=tuple(NAVY), shine=.05, rim=.5))
        return [*rows, Q("3310", c + (D / 2 + .0004) * R[:, 2], R, (W / 2 * .985, H / 2 * .985), "3310", shine=.05, rim=.9), *self.left(t), *self.rig(t)[0]]

    def whole(self, t):
        return (("slice", "3310", "sole"), *self.it(t))

    def discs(self, t):
        return self.rig(t)[1]

    def lamps(self, t):
        up, (c, R) = self.up(t), self.it(t)
        left = self.left_on(t)
        on = lambda a, b, *rest: lamp(np.array(a) + up, np.array(b) + up, *rest)
        seen = ramp(t, (self.FROM, .42), (word(19, 2, expect="failed"), .62), (self.HIT + .10, .80)) * left
        edge = ramp(t, (self.HIT - .30, 1), (self.HIT + .10, .34), (self.HIT + .60, .30)) * left
        rows = [on((-.34, .42, -.34), (0, .05, 0), 9, 24, .04, np.array([.74, .88, 1.0]) * 1.10 * edge, 1.6), on((.40, .30, -.30), (0, .05, 0), 9, 24, .04, np.array([1.0, .80, .56]) * .62 * edge, 1.4),
                on((-.30, .55, .55), (0, .07, 0), 11, 26, .06, np.array([.88, .94, 1.0]) * .30 * seen), on((.45, .40, .45), (0, .07, 0), 11, 26, .04, np.array([1.0, .86, .68]) * .17 * seen),
                lamp((-.20, .80, .30), (.02, 0, -.04), 14, 32, .07, np.array([.86, .93, 1.0]) * .34 * left),                                  # the floor has its own, and it is on before anything gets there
                lamp(c + .026 * R[:, 2] + .02 * R[:, 1], c + .2 * R[:, 2], 40, 84, .014, np.array([.62, .95, .50]) * .0040 * left), *torch(t, self.camera(t, 1))]
        return [r for r in rows if max(r[2][:3]) > 1e-5]

    def look(self, t):
        k = ramp(t, (self.HIT - .50, .0020), (self.HIT + .10, .0045)) * max(self.left_on(t), .10)
        return {**super().look(t), "amb": [k, 1.1 * k, 1.4 * k, .55]}

    def hangs(self, t):
        return ramp(t, (self.HIT, 1), (self.HIT + .9, .20), (self.UP, .20), (self.UP + .3, 1.0))


# ---- and back up -----------------------------------------------------------------------------------------------------

@functools.lru_cache
def ghost(cls):
    """A stage with nothing painted: to ask where its camera is."""
    it = object.__new__(cls)
    it.shot = it.plan()
    it.poses = it.shot.poses()
    return it


first = lambda: ghost(drop.Drop)
last = lambda: ghost(Again)


def rise(t, low, high):
    """The camera's way up the scale, from `low` to `high`: it looks up first, is thrown, and slows down as it gets there."""
    (p, R, fov, focus), (q, S, gov, hocus) = low, high
    x = min(max((t - Again.UP) / RISE, 0), 1)
    y = x * x * x * (10 - 15 * x + 6 * x * x)
    a = min(x / .62, 1)
    a = a * a * (3 - 2 * a)
    turn = acts.turned(R.T @ S)
    far_ = np.linalg.norm(turn)
    T = kit.turned(np.eye(3), turn / max(far_, 1e-9), far_ * a)
    way = np.array([y if i == 1 else a for i in range(3)])
    return p + (q - p) * way, R @ T, fov + (gov - fov) * a, focus + (hocus - focus) * a


def torch(t, cam):
    """A light that goes up with it, on the scale."""
    k = ramp(t, (Again.UP + .20, 0), (Again.UP + .50, 1), (END - .40, 1), (END - .10, 0))
    p = cam[0]
    return [lamp(p + [-.16, .16, .05], [drop.Falls.AT[0], p[1] - .01, drop.Falls.AT[1]], 20, 46, .05, np.array([.90, .95, 1.0]) * .16 * k)] if k > 0 else []


class Loop(drop.Falls):
    """What is up there is the film's first picture, a moment before it: the same phone, held."""
    NAME, FROM, TO, KEPT = "loop", END - LOOP, END, "drop"
    SET, HIT = drop.Drop.SET, 1e4

    def s(self, t):
        return drop.TOP                                                         # held, until the film has started again

    def plan(self):
        it = object.__new__(drop.Drop).plan()
        return Plan(self.NAME, self.FROM, self.TO, it.scene["targets"], {"goes": it.shot["framings"]["goes"]}, "goes", creep=0)

    def camera(self, t, k=0):
        """It comes up to it, and is there with the last frame, held by the same hand."""
        p, R, fov, focus = super().camera(t, k)
        e = t + acts.SHUTTER * k / (acts.KEYS - 1) / 60
        hand = lambda s: np.array([math.sin(1.9 * s) + .5 * math.sin(4.6 * s + 2), math.sin(1.7 * s + 1) + .5 * math.sin(3.8 * s + 4), 0]) * self.HAND * min(focus, 2)
        return rise(e, last().super_camera(Again.UP), (p + R @ (hand(e - self.TO) - hand(e)), R, fov, focus))

    def lamps(self, t):
        return [*super().lamps(t), *torch(t, self.camera(t, 1))]

    def hangs(self, t):
        return ramp(t, (END - .30, 1.0), (END, 1))
