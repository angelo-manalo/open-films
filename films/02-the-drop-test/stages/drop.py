"""The drop: a phone falls out of the dark onto concrete, lands on one corner, and its glass goes.

How it falls is worked out by the kit's Fall. Here is when, and how slowly it is shown: `at` gives the second of the fall for a second of the film.
"""
import math

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from stage_core import acts, props
from stage_core.acts import FLAT, Plan, Q, box, end, lamp, page, ramp, word
from stage_core.kit import Fall, gleam, seen_in, slab
from stage_core.solve import rot

from captions import Captions
import pieces
import rig

LANDS = rot("y", math.radians(-18.4)) @ rot("x", math.radians(-12.1)) @ rot("z", math.radians(31.6))
SPEED = .39, -5.42, .46                     # 5.42 m/s down: what it has after five feet
FALL = Fall(pieces.PHONE, pieces.ROUND, .135, LANDS, SPEED, (-.44, -2.05, -1.30), up=.62, gives=.15, grips=.214)       # of thirteen thousand ways of landing: on one corner, a hop of 4 cm with its face to us all the way, 18 degrees round, and down on its back
SLAMS, STILL = .21, .27                      # seconds after the corner, its back does; and it lies still
CLOCK = np.arange(0, acts.LENGTH / 60 + .2, 1 / 600)


def shown(hit, *before, after=((.045, .12), (.10, 1.0))):
    """The second of the fall for every second of the film, of which it is so much: slowly before it lands at `hit`, hardly at all as it does, and then as it was."""
    gone = np.cumsum(np.interp(CLOCK, *zip(*before, (hit, before[-1][1]), (hit + .02, .13), *((hit + s, k) for s, k in after), (99, 1.0)))) / 600
    return gone - np.interp(hit, CLOCK, gone)


TOP = -.5525                                # the second of the fall at which it is let go: five feet take that long


def falls(s):
    """The fall, straight down from where it was held: what `FALL` was sideways before it landed is left out."""
    c, R = FALL.at(max(s, TOP))
    return c - np.array([SPEED[0], 0, SPEED[2]]) * min(max(s, TOP), 0), R


def slowly(hit, go):
    """The first fall: let go at `go`, and it lands at `hit`. How fast it is shown in between is what makes it last that long."""
    of = lambda v: shown(hit, (0, 0), (go - .004, 0), (go, v), (hit - .26, v), (hit - .03, .62), after=((.17, .10), (.27, 1.0)))
    a, b = (np.interp(go, CLOCK, of(v)) for v in (.1, .3))
    return of(.1 + .2 * (TOP - a) / (b - a))


CLAW = rig.held("claw", *falls(TOP), (1, -1), (0, 1), pieces.PHONE[1] / 2, .048)

DARK = .62                                  # s after it lands, its screen has gone out
SOFT = np.array([.10, .78, -.62]), rot("y", -.22) @ rot("x", 1.05) @ rot("z", .42), (.80, .070)                                                     # the long light that is seen in its glass

KICKS = (FALL.at(0)[0] * .4 + FALL.at(9)[0] * .6) * [1, 0, 1] + [0, .050, 0]        # the middle of where it goes when it has hit
BROKEN = np.array([-.0265, -.0530, .0040])       # the corner it lands on, on the phone

_g = np.random.default_rng(4)
_c0, _hit = FALL.at(0)[0], FALL.hits[0][2] + [0, .003, 0]


def _burst(many, at, way, wild, fast, slow=0):
    """Glass that leaves a spot: the way it goes, and how fast; most of it slowly, some of it very fast."""
    v = _g.normal(0, 1, (many, 3)) * wild + way
    v[:, 1] = abs(v[:, 1])
    return np.tile(at, (many, 1)), v / np.linalg.norm(v, axis=1)[:, None] * (slow + _g.gamma(1.5, fast, (many, 1)))


_way = np.array([_hit[0] - _c0[0] - .02, 0, _hit[2] - _c0[2] + .02])
_way = _way / np.linalg.norm(_way) * .7 + [0, .62, 0]
_then = FALL.at(SLAMS)[0] + FALL.at(SLAMS)[1] @ BROKEN + [0, .003, 0]

def lasts(chips):
    """Until each is down: what lies there is on the floor's own picture."""
    chips["lasts"] = (chips["v"][:, 1] + np.sqrt(chips["v"][:, 1] ** 2 + 2 * 9.81 * chips["from"][:, 1])) / 9.81 + .02
    return chips


_rows = [_burst(210, _hit, _way, [.75, .40, .75], .78, .30), _burst(20, _then, [0, .5, .3], [1.0, .4, 1.0], .42, .15)]
CHIPS = lasts({"born": np.r_[np.zeros(210), np.full(20, SLAMS)], "from": np.concatenate([r[0] for r in _rows]), "v": np.concatenate([r[1] for r in _rows]), "size": _g.gamma(1.3, .00009, 230) + .00004,
         "turns": _g.uniform(40, 260, 230), "starts": _g.uniform(0, 6.3, 230)})
_a, _v = _burst(9, _hit, _way, [.9, .30, .9], .22, .55)
SHARDS = [{"from": a, "v": v, "axis": x / np.linalg.norm(x), "fast": f, "lies": y, "half": (b, b * k)} for a, v, x, f, y, b, k in
          zip(_a, _v, _g.normal(0, 1, (9, 3)), _g.uniform(16, 60, 9), _g.uniform(0, 6.3, 9), _g.uniform(.0010, .0028, 9), _g.uniform(.45, .95, 9))]



def shard():
    """A splinter of its glass: clear, with light in its edges."""
    n, over = 192, 3
    im, edge = Image.new("L", (n * over, n * over)), Image.new("L", (n * over, n * over))
    pts = [(12, 120), (70, 10), (182, 62), (150, 176)]
    ImageDraw.Draw(im).polygon([(x * over, y * over) for x, y in pts], fill=255)
    ImageDraw.Draw(edge).line([(x * over, y * over) for x, y in pts + pts[:2]], fill=255, width=13 * over, joint="curve")
    a, e = (np.asarray(v.resize((n, n), Image.Resampling.BOX), np.float32) / 255 for v in (im, edge))
    yy, xx = np.mgrid[:n, :n] / n
    body = .10 + .22 * np.clip(1.2 - abs(xx + yy - .95) * 5, 0, 1)
    return np.dstack([(body * (1 - e) + .85 * e)[..., None] * np.float32([.82, .95, 1.0]), a * (.45 + .55 * e)]).clip(0, 1).astype(np.float32)


LITTER = np.array([(_hit[0] + _then[0]) / 2, .0004, (_hit[2] + _then[2]) / 2 + .02]), .20         # the middle of what is left on the floor, and half of how wide that picture is


def litter():
    """What it leaves on the floor: the pale bruise where the corner hit, the track of its skid, powder, and splinters."""
    n, g = 2048, np.random.default_rng(9)
    (cx, _, cz), half = LITTER
    per = n / 2 / half
    px = lambda p: ((p[..., 0] - cx + half) * per, (p[..., 2] - cz + half) * per)
    yy, xx = np.mgrid[:n, :n].astype(np.float32)
    x, y = px(_hit)
    far, turn = np.hypot(xx - x, yy - y), np.arctan2(yy - y, xx - x)
    rough = props.noise(n, n, 300, 331, 3)
    bruise = np.clip(1.15 - far / (22 + 9 * np.sin(3 * turn + 1) + 30 * (props.noise(n, n, 60, 332, 3) - .5)), 0, 1) ** .7 * (.4 + .9 * rough)
    powder = .50 * np.exp(-far / 85) * np.clip(rough * 2.6 - 1.15, 0, 1)
    track = Image.new("L", (n, n))
    d = ImageDraw.Draw(track)
    S = np.linspace(SLAMS - .02, STILL + .05, 60)
    for k, (bx, by) in enumerate([(BROKEN[0] + a, BROKEN[1] + b) for a, b in ((0, 0), (.0016, -.0012), (.0038, -.0020), (-.0010, .0026), (-.0014, .0052))] + [(.026, -.050), (.027, -.047)]):
        way = np.array([c + R @ np.array([bx, by, -.0058]) for c, R in (FALL.at(s) for s in S)])
        us, vs = px(way)
        on = way[:, 1] < .0022
        for i in range(len(S) - 1):
            if on[i] and on[i + 1]:
                d.line((us[i], vs[i], us[i + 1], vs[i + 1]), fill=int(230 - 22 * k), width=5 if k < 2 else 3)
    track = gaussian_filter(np.asarray(track, np.float32) / 255, 1.0) * np.clip(rough * 2.2 - .35, 0, 1)
    glass, light = Image.new("L", (n, n)), np.zeros((n, n), np.float32)
    d = ImageDraw.Draw(glass)
    on_ = math.atan2(_way[2], _way[0])                                          # the way it was thrown: a fan, and thick only where it starts
    for at, many, wide in ((_hit, 210, .034), (_then, 34, .020)):
        u, v = px(at)
        for _ in range(many):
            a = on_ + g.normal(0, .85) if at is _hit and g.random() < .8 else g.uniform(0, 6.3)
            r, long, thin = g.gamma(1.1, wide) * per, g.gamma(.9, 5.5) + 1.0, g.uniform(.15, .8)
            x0, y0, b = u + r * math.cos(a), v + r * math.sin(a), g.uniform(0, 6.3)
            d.polygon([(x0 + long * math.cos(b + w) * m, y0 + long * math.sin(b + w) * m) for w, m in ((0, 1), (1.6, .5 * thin), (3.1, g.uniform(.4, 1.1)), (4.5, .4 * thin))], fill=int(g.choice([48, 80, 130, 255], p=[.45, .32, .17, .06])))
    glass = np.asarray(glass, np.float32) / 255
    dark = np.clip(gaussian_filter(np.roll(glass, (3, 2), (0, 1)), 1.4) - glass, 0, 1)
    white = np.clip(.60 * bruise + powder + .80 * track, 0, .85)
    a = np.maximum(np.maximum(white, glass), .6 * dark)
    tone = np.where(glass > .05, .25 + .75 * glass, np.where(white > .6 * dark, .58, .02))
    return np.dstack([tone[..., None] * np.float32([.94, .98, 1.0]), a]).clip(0, 1).astype(np.float32)


_d = np.random.default_rng(21)
DUST = np.c_[_d.uniform(-.26, .26, 2600), _d.uniform(0, 1.95, 2600), _d.uniform(-.34, .30, 2600)]        # what hangs in the air of a room with a concrete floor, all the way up the column
DUST_SIZE = .000009 + _d.gamma(1.2, .0000104, 2600)
MOTE = np.array([1.0, .77, .48])            # what the lamp makes of it


def dust(t, W, H, cams, wide, spot, much=1.0, most=235):
    """What hangs in the air, as streaks: it stands still, and the camera goes past it. It is only there where the spotlight `spot` goes through it: from where, to where, and half its cone in degrees, all of it and none."""
    if much <= 0:
        return []
    ends = []
    t = t - acts.LENGTH / 60 if t > acts.LENGTH / 120 + 5 else t % 25           # it drifts, and is where it was when the film starts again
    at = DUST + [.004 * math.sin(.5 * t), -.006 * t, .003 * math.sin(.4 * t + 1)]
    lamp_, to, inner, outer = spot
    way, aim = at - lamp_, (to - lamp_) / np.linalg.norm(to - lamp_)
    long = np.linalg.norm(way, axis=1)
    k = np.clip((outer - np.degrees(np.arccos(np.clip(way @ aim / long, -1, 1)))) / (outer - inner), 0, 1)
    lit = k * k * (3 - 2 * k) * np.minimum((np.linalg.norm(to - lamp_) / long) ** 2, 2.5)
    for pos, R, fov, focus in (cams[0], cams[-1]):
        q = (at - pos) @ R
        far = -q[:, 2]
        k = H / 2 / math.tan(fov / 2) / np.maximum(far, .02)
        ends.append(np.c_[W / 2 + q[:, 0] * k, H / 2 - q[:, 1] * k, k, far])
    a, b = ends
    focus = cams[0][3]
    on = (lit > .02) & (a[:, 3] > .05) & (b[:, 3] > .05) & (np.minimum(a[:, 0], b[:, 0]) < W * 1.05) & (np.maximum(a[:, 0], b[:, 0]) > -.05 * W) & (np.minimum(a[:, 1], b[:, 1]) < H * 1.05) & (np.maximum(a[:, 1], b[:, 1]) > -.05 * H)
    a, b, size, lit = a[on], b[on], DUST_SIZE[on], lit[on]
    blur = wide * abs(a[:, 3] / focus - 1) * a[:, 2]
    real = np.maximum(size * a[:, 2], .35 * H / 1920)
    soft = np.minimum(np.hypot(np.hypot(real, blur), 2.5 * H / 1920), .020 * H)     # none of it is quite sharp
    long = np.hypot(*(b - a)[:, :2].T)
    light = np.clip(much * lit * .45 * (real / soft) ** .9 * (2 * soft / (2 * soft + long)), 0, .36)[:, None] * MOTE
    best = np.argsort(-light[:, 0] * (soft + long))[:max(most, 0)]               # there is room for so many: the ones that show
    return [r for i in best if light[i, 0] > .004 for r in ([a[i, 0], a[i, 1], b[i, 0], b[i, 1]], [soft[i], *light[i]])]


class Falls(acts.Act):
    """A phone that lands on one corner at `HIT`."""
    SET = {**{k: getattr(pieces, k) for k in ("concrete", "glass", "screen", "cracks", "facets", "back", "gleam")}, "shard": shard, "litter": litter, **CLAW.SET, **rig.Rail.SET}
    HIT, GONE, NEAR = 0, None, 99           # when it lands; the second of the fall for each of the film's; from when only its lower corners are in the picture
    AT = .100, -.060                        # where the column stands, right of it and behind
    RAIL, SPARE = rig.Rail(AT, -7), False
    CLAW, SLICES, CHIPS = CLAW, 5, CHIPS
    DUSTY, SPOT = 1.0, (np.array([-.35, .75, -.30]), np.array([.01, .05, 0]), 5, 13)         # how much dust there is, and which light it hangs in: it comes down with the phone

    @classmethod
    def s(cls, t):
        return float(np.interp(t, CLOCK, cls.GONE))

    @classmethod
    def when(cls, s):
        """The other way about, for the sounds."""
        return float(np.interp(s, cls.GONE, CLOCK))

    def it(self, t):
        """Where it is and how it is turned."""
        return falls(self.s(t))

    def rig(self, t):
        """The claw that held it, and the column it falls down: what of them can be in the picture."""
        cams = self.camera(t, 0), self.camera(t, acts.KEYS - 1)
        quads, discs = self.RAIL.rows(cams, self.SPARE)
        if self.claws(t):
            more = self.CLAW.rows(self.let_go(t), self.camera(t, 1)[0], self.SLICES)
            quads, discs = more[0] + quads, more[1] + discs
        return quads, discs

    def let_go(self, t):
        """How long ago it was let go, in the fall's own seconds: the claw is as slow as the fall is."""
        return self.s(t) - TOP if self.s(t) > TOP else -1.0

    def high(self, t):
        """How far up it still is. The camera and the lights come down with it, so what is seen is a phone that turns, and a floor that comes up."""
        return self.up(t)

    def up(self, t):
        """The same for what lights it."""
        return self.it(t)[0] - FALL.at(0)[0] if self.s(t) < 0 else np.zeros(3)

    def claws(self, t):
        """Whether the claw can be in the picture."""
        return self.camera(t, 1)[0][1] > 1.15

    def streaks(self, t, W, H, cams):
        flies = self.burst(t, W, H, cams)
        at, to, *cone = self.SPOT
        up = self.up(t)
        return dust(t, W, H, cams, self.lens(t), (at + up, to + up, *cone), self.DUSTY * self.hangs(t), 235 - len(flies) // 2) + flies

    def hangs(self, t):
        """How much of the dust is seen: what is lit as it falls."""
        return ramp(t, (self.HIT + .10, 1), (self.HIT + .9, .12))

    def burst(self, t, W, H, cams):
        """The glass that comes off the corner: each bit its own way, turning as it goes, so it flashes."""
        s, e, chips = self.s(t), self.s(t + acts.SHUTTER / 60), self.CHIPS
        live = (s > chips["born"] - .0005) & (s < chips["born"] + chips["lasts"])
        if not live.any():
            return []
        born, out_, v, size, turns, starts, lasts = (chips[k][live] for k in ("born", "from", "v", "size", "turns", "starts", "lasts"))
        s, e = np.maximum(s - born, 0), e - born

        def fly(s):
            p = out_ + v * s[:, None] - np.array([0, 4.905, 0]) * (s * s)[:, None]
            return np.maximum(p, [-9, .0004, -9])
        on = []
        for x, (pos, R, fov, _) in ((s, cams[0]), (e, cams[-1])):
            q = (fly(x) - pos) @ R
            k = H / 2 / math.tan(fov / 2) / -q[:, 2]
            on.append(np.c_[W / 2 + q[:, 0] * k, H / 2 - q[:, 1] * k, k])
        a, b = on
        bright = (.34 + 1.5 * np.maximum(np.sin(turns * s + starts), 0) ** 8) * np.clip((lasts - s) / .03, 0, 1)
        soft = np.maximum(size * a[:, 2], .55 * H / 1920)
        long = np.hypot(*(b - a)[:, :2].T)
        light = (bright * 2.4 * soft / (soft + long))[:, None] * np.float64([.84, .92, 1.0])
        return [r for i in range(len(a)) for r in ([a[i, 0], a[i, 1], b[i, 0], b[i, 1]], [soft[i], *light[i]])]

    TAPE = 1.0                              # how much of the shutter's time the way down takes: less of it, and the scale's numbers can be read as they go by

    def camera(self, t, k=0):
        p, R, fov, focus = super().camera(t, k)
        return p + self.high(t + self.TAPE * acts.SHUTTER * k / (acts.KEYS - 1) / 60), R, fov, focus

    def body(self, t):
        u = t - self.HIT
        if u < 0:
            return np.zeros(3), np.zeros(3)
        e = math.exp(-u * 10)
        w = u - (self.when(SLAMS) - self.HIT)                                   # and once more as its back comes down
        f = .35 * math.exp(-w * 13) if w > 0 else 0.0
        return (np.array([.0022 * math.sin(67 * u), .0062 * math.sin(53 * u), 0]) * e + np.array([0, .0050 * math.sin(59 * w), 0]) * f,
                np.array([.0120 * math.sin(59 * u), .0048 * math.sin(43 * u + 1), .0085 * math.sin(39 * u)]) * e + np.array([.010 * math.sin(57 * w), 0, .004 * math.sin(41 * w)]) * f)

    def close(self, t):
        """How its corners are made: all alike, until only the lower two are in the picture."""
        return ((1, 1, 8, 7), (0, 0, 6, 5)) if t > self.NEAR else ((4, 4, 4, 4), (3, 3, 3, 3))

    def left(self, t):
        """What has come off it: splinters that fly, fall and lie there; and the marks on the floor."""
        s = self.s(t)
        if s <= 0:
            return []
        rows = [Q("litter", LITTER[0], FLAT, (LITTER[1],) * 2, "litter", kind=5, shine=.25, gone=1 - ramp(s, (0, .35), (.02, .55), (.22, .8), (.45, 1)))]
        for i, x in enumerate(SHARDS):
            vy = x["v"][1]
            down = (vy + math.sqrt(vy * vy + 2 * 9.81 * (x["from"][1] - .0008))) / 9.81
            u = min(s, down)
            p = x["from"] + x["v"] * u - [0, 4.905 * u * u, 0]
            if s > down:                                                        # it slides a little way, and is still
                k = 1 - math.exp(-(s - down) * 14)
                p = p + np.array([x["v"][0], 0, x["v"][2]]) * .028 * k
                p[1] = .0009
                R = rot("y", x["lies"] + 1.2 * k) @ FLAT @ rot("x", .16 * math.sin(i))
            else:
                a, c, d = x["fast"] * s + i, math.cos, math.sin
                k = x["axis"]
                K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                R = np.eye(3) + d(a) * K + (1 - c(a)) * K @ K
            rows.append(Q(f"shard{i}", p, R, x["half"], "shard", shine=.5))
        return rows

    def lit(self, t):
        """How bright its screen is: the blow knocks it about, and then it is dead."""
        u = t - self.HIT
        return 1.0 if u < 0 else 0.0 if u > DARK else next(v for k, v in ((.05, .15), (.10, 1.15), (.15, .35), (.27, .95), (.31, .10), (.41, .70), (.46, .05), (9, .22)) if u < k)

    def quads(self, t):
        c, R = self.it(t)
        half, lit, run = (pieces.FRONT[0] / 2, pieces.FRONT[1] / 2), self.lit(t), ramp(t, (self.HIT - .004, 0), (self.HIT + .030, 1)) ** .5       # all of it at the blow, and none before
        plates = [("screen", (0, 0), (pieces.SCREEN[0] / 2, pieces.SCREEN[1] / 2), dict(kind=5, glow=.45 * lit, tint=(.05 + .95 * lit,) * 3))] if t < self.HIT + DARK else []
        if run > 0:
            plates += [("facets", (0, 0), half, dict(kind=5, shine=.08, glow=.01, gone=1 - run)), ("cracks", (0, 0), half, dict(kind=6, shine=run, tint=(.62, .66, .70), glow=.01))]
        eye = super().camera(t, 1)[0] + self.high(t)
        size = (pieces.FRONT[0] - .0006, pieces.FRONT[1], pieces.PHONE[2])
        seen = seen_in(c, R, size, eye, SOFT[0] + self.up(t), SOFT[1], SOFT[2])
        if seen and lit > .1:                                                   # over a screen that is on it is thin
            plates.append(("gleam", *gleam(seen, size), dict(kind=5, glow=1.3, tint=(.80, .90, 1.0), gone=.93)))
        elif seen:                                                              # on black glass it is all there is, and the cracks are in front of it
            plates.insert(0, ("gleam", *gleam(seen, size), dict(kind=5, glow=.95, tint=(.045, .052, .060))))
        return slab("phone", c, R, pieces.PHONE, pieces.ROUND, pieces.RIM, "glass", "back", roll=pieces.ROLL, foot=pieces.FOOT, plates=plates)[0] + self.left(t) + self.rig(t)[0]

    def whole(self, t):
        return ("phone", *self.it(t))

    def open(self, t):
        return self.TAPE if t < self.HIT else .45                                      # as a fast shutter has it: it turns over in four frames, and is whole in each

    def discs(self, t):
        c, R = self.it(t)
        bits, flats = self.close(t)
        return slab("phone", c, R, pieces.PHONE, pieces.ROUND, pieces.RIM, bits=bits, flats=flats, roll=pieces.ROLL, foot=pieces.FOOT)[1] + self.rig(t)[1]

    def lamps(self, t):
        up, (c, R) = self.up(t), self.it(t)
        on = lambda a, b, *rest: lamp(np.array(a) + up, np.array(b) + up, *rest)
        near = ramp(t, (self.NEAR - 1, 0), (self.NEAR, 1))
        return [on((-.35, .75, -.30), (0, .05, 0), 16, 30, .05, np.array([.80, .90, 1.0]) * .80), on((.5, .35, .45), (0, .07, 0), 12, 30, .04, np.array([1.0, .84, .66]) * .20),
                on((-.3, .5, .6), (0, .07, 0), 12, 30, .06, np.array([.85, .92, 1.0]) * (.14 + .06 * near)),
                lamp(c + (.06, .012 - c[1] + up[1], .34), c, 20, 44, .05, np.array([1.0, .97, .92]) * .034 * ramp(t, (self.HIT + .10, 0), (self.HIT + .22, 1)) * ramp(t, (self.HIT + .52, 1), (self.HIT + .80, 0))),      # what the lit concrete gives back, when it is its back we see
                lamp(c + .030 * R[:, 2], c + .2 * R[:, 2], 40, 84, .022, np.array([.80, .90, 1.0]) * .0065 * self.lit(t))]

    def look(self, t):
        return {"amb": [.006, .0065, .008, .55], "desk": [0, 99, -99, 3], "bench": [99, 99, -.10, 0], "map2": [1e-6, 1e-6, 0, self.at["concrete"][0]], "map3": [1, 1, .42, 1],
                "ball": self.round_(t), "room": [1, 1, 1, 0]}

    def round_(self, t):
        """A ball round the phone, and round the claw or the column's foot while that can be seen."""
        c = self.it(t)[0]
        if not self.claws(t):
            foot = self.RAIL.foot
            return [*c, .12] if c[1] > 1 else [*((c + foot) / 2), np.linalg.norm(c - foot) / 2 + .12]
        top = self.CLAW.c + [0, .06, 0]
        return [*((c + top) / 2), np.linalg.norm(top - c) / 2 + .13]

    def lens(self, t):
        return .003


def lies(*more):
    """Where it comes to rest, as things for a camera."""
    e, E = FALL.at(9)
    turn = math.degrees(math.atan2(E[0, 1], -E[2, 1]))
    return [box("lies", e, (pieces.PHONE[0], pieces.PHONE[1], .0116), -turn, -90), box("corner", e + E @ np.array([-.010, -.030, .006]), (.044, .050, 0), -turn, -90), *more]


# ---- how the film starts ---------------------------------------------------------------------------------------------

class Drop(Captions, Falls):
    """It lands as "concrete" is over. Then, out of the dark, the first sheet of a report slides in beside it."""
    NAME, FROM, TO = "drop", 0.0, word(3, expect="before") - .10
    HIT = end(1) + .04
    GO = .20                                # it hangs there for as long as it takes to see that it is held
    GONE = np.maximum(slowly(HIT, GO), TOP)  # shown five times as slowly as it falls; then the glass goes, slower still
    SET = {**Falls.SET, "said": lambda: props.captions(["IT FAILED"]), "report": pieces.report, "under": pieces.under}
    SAYS = {0: (word(2, expect="it"), word(2, 2, expect="but") + .45)}
    LANDS = word(2, 5, expect="report") + .22                # when the sheet has stopped, and where its middle is then
    LIES, TURN = FALL.at(9)[0] * [1, 0, 1] + [.1190, .0012, .226], math.radians(-7)          # in front of the phone and of the column's foot, and clear of both

    def sheet(self, t):
        """It slides and is slowed evenly, as paper on stone is."""
        left = max(self.LANDS - t, 0)
        return self.LIES + np.array([1.9, 0, .55]) * left * left * .9 + [0, min(.004 * left, .003), 0], self.TURN + .9 * left * left

    def plan(self):
        head = self.LIES + rot("y", self.TURN) @ np.array([0, 0, -.0700])
        c = FALL.at(0)[0]
        things = lies(box("goes", c + [.012, .030, 0], (.170, .20, .05)), box("lands", c, (.085, .125, .03)), box("kicks", _hit + [.004, .040, -.010], (.094, .100, .06)), page("both", FALL.at(9)[0] * [1, 0, 1] + [.0835, .003, .056], .238, .190, 0), page("head", head, .170, .110, math.degrees(self.TURN)))
        framings = {"goes": {"target": "goes", "fill": {"w": .88}, "place": [.50, .46], "from": {"side": -20, "above": 4}, "lens": 45, "bleeds": True},
                    "lands": {"target": "lands", "fill": {"w": .74}, "place": [.50, .50], "from": {"side": -31, "above": 12}, "lens": 50, "bleeds": True},
                    "kicks": {"target": "kicks", "fill": {"w": .94}, "place": [.50, .47], "from": {"side": -17, "above": 15}, "lens": 50, "bleeds": True},
                    "lies": {"target": "lies", "fill": {"w": .62}, "place": [.49, .44], "from": {"side": 0, "above": -40}, "lens": 50},
                    "both": {"target": "both", "fill": {"w": .96}, "place": [.50, .40], "from": {"side": -4, "above": -36}, "lens": 50, "bleeds": True},
                    "head": {"target": "head", "fill": {"w": .90}, "place": [.50, .46], "from": {"side": -3, "above": -32}, "lens": 55, "bleeds": True}}
        p = Plan(self.NAME, self.FROM, self.TO, things, framings, "goes", creep=0, dives=("goes", "lands", "kicks"))
        p.go("lands", self.FROM + .10, self.HIT - .35, curve="smooth", lead=0, settle=0).go("kicks", self.HIT - .02, self.HIT + .20, curve="smooth", lead=0, settle=0).go("lies", self.HIT + .40, self.HIT + 1.00, curve="smooth", creep=1).go("both", self.LANDS - .75, self.LANDS + .15, curve="ramp", creep=1)
        return p.go("head", word(2, 8, expect="of"), word(2, 13, expect="built"), curve="smooth", creep=1)

    def quads(self, t):
        rows = super().quads(t)
        if t > self.LANDS - .9:
            (x, y, z), a = self.sheet(t)
            rows += [Q(f"sheet{i}", (x + dx, y + .0004 * i, z + dz), rot("y", a + da) @ FLAT, (pieces.A4[0] / 2, pieces.A4[1] / 2), n, shine=.02)
                     for i, (n, dx, dz, da) in enumerate((("under", .004, -.003, .022), ("report", 0, 0, 0)))]
        return rows

    def lamps(self, t):
        """What lights the phone goes down as the sheet is read."""
        rows, k = super().lamps(t), ramp(t, (self.LANDS - .50, 1), (self.LANDS + .35, .42), (word(2, 8, expect="of"), .42), (word(2, 12, expect="already"), .10), (end(2) + .30, .04))
        for row in rows[:3]:
            row[2][:3] = np.array(row[2][:3]) * k
        down, left = ramp(t, (word(2, 9, expect="something"), 0), (self.TO, 1)), ramp(t, (word(2, 11, expect="had"), 1), (end(2) + .30, .05))          # it starts down the page, and goes out before it gets anywhere
        at = self.LIES + rot("y", self.TURN) @ np.array([0, 0, -.095 + .075 * down])
        return [*rows, lamp(at + [-.16, .42, -.10], at, 8 - 3 * down, 17 - 6 * down, .020, np.array([1.0, .86, .64]) * .10 * ramp(t, (self.LANDS - .2, 0), (word(2, 9, expect="something"), 1)) * left)]


# ---- the test --------------------------------------------------------------------------------------------------------

class Test(Captions, Falls):
    """Nokia's drop test: five feet, onto concrete. The same fall from its top. The camera goes down the scale with it, in one move, into the corner that lands."""
    NAME, FROM, TO = "test", word(10, expect="nokia's") - .10, word(11, expect="but") - .12
    HIT = min(word(10, 6, expect="concrete") + .72, word(10, 7, expect="the") - .16)     # "concrete" is over
    GO = word(10, 5, expect="onto") - .04                  # "onto": the claw lets go
    GONE = np.maximum(shown(HIT, (0, 0), (GO - .004, 0), (GO, -TOP / (HIT - GO)), after=((.09, .10), (.17, 1.0))), TOP)
    NEAR = HIT + 2.0
    SAYS = {0: (word(10, 3, expect="five"), HIT - .10)}     # and it is out of the way of the corner
    SET = {**Falls.SET, "said": lambda: props.captions(["FIVE FEET"])}
    DUSTY, TAPE = .6, .30

    def high(self, t):
        """It goes with the phone, and falls a little behind as that gets faster: it has caught up by the time there is something to see."""
        s = self.s(t)
        behind = .030 * (max(s - TOP, 0) / -TOP) ** 2
        return self.up(t) + [0, behind, 0] if s < 0 else np.array([0, .030 * math.exp(-13 * (t - self.HIT)), 0])

    def plan(self):
        c = FALL.at(0)[0]
        things = lies(box("hangs", c + [.020, .030, 0], (.175, .20, .05)), box("with", c + [.018, -.004, -.02], (.150, .115, .04)))
        framings = {"hangs": {"target": "hangs", "fill": {"w": .90}, "place": [.50, .44], "from": {"side": -13, "above": 3}, "lens": 45, "bleeds": True},
                    "with": {"target": "with", "fill": {"w": .90}, "place": [.50, .50], "from": {"side": -14, "above": 13}, "lens": 45, "bleeds": True},
                    "lies": {"target": "lies", "fill": {"w": .60}, "place": [.49, .44], "from": {"side": -10, "above": -26}, "lens": 50, "bleeds": True},
                    "corner": {"target": "corner", "fill": {"w": .80}, "place": [.50, .44], "from": {"side": 8, "above": -32}, "lens": 60, "bleeds": True}}
        p = Plan(self.NAME, self.FROM, self.TO, things, framings, "hangs", creep=5, dives=("hangs", "with"))
        p.go("with", self.GO, self.HIT - .03, curve="smooth", lead=0, settle=0)
        return p.go("lies", self.HIT + .26, self.HIT + .80, curve="smooth", settle=.15).go("corner", self.HIT + 1.05, self.HIT + 2.05, curve="smooth", creep=2)
