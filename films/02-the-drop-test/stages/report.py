"""The report: a printed deck in its file, on a desk at night. The lamp says what is read: three words of it, who wrote it, and how large they were then. It comes back for the line it left."""
import math

import numpy as np
from PIL import Image, ImageDraw

from stage_core import acts, props
from stage_core.acts import FLAT, D, Plan, Q, end, lamp, page, ramp, word
from stage_core.solve import rot

from captions import Captions
import bosses
import pieces

TURN = math.radians(-3)                     # how the sheet lies
W, H = pieces.A4
LIE = rot("y", TURN) @ FLAT
PT = pieces.SLIDE[0] / 780                  # a point of its slides, in metres
LEFT = (W - pieces.SLIDE[0]) / 2
CUP = .150, -.052                           # where the cup stands, behind the sheet


def on(x, y, up=.0):
    """A spot on the sheet, from its upper left corner, in metres of the desk."""
    return np.array([0, up, 0]) + LIE @ np.array([x - W / 2, H / 2 - y, 0])


def spot(x, y, which):
    """A spot on one of its slides, from points, in metres of the sheet."""
    return LEFT + x * PT, which - pieces.SLIDE[1] / 2 + y * PT


def cell(name):
    """Where half of the cell that says it is: its middle, and half its sizes."""
    top, low, _ = pieces.SAYS[name]
    (x0, y0), (x1, y1) = spot(pieces.MEANS[0], pieces.MEANS[1] + top, pieces.LOWER), spot(pieces.MEANS[2], pieces.MEANS[1] + low, pieces.LOWER)
    return ((x0 + x1) / 2, (y0 + y1) / 2), ((x1 - x0) / 2, (y1 - y0) / 2)


URGENT, TOUCH, HIM, SHARE = spot(478, 152, pieces.LOWER), spot(564, 250, pieces.LOWER), spot(122, 231, pieces.UPPER), spot(390, 322, pieces.UPPER)


def said():
    """What is written over it. What he said has his name before it, for the man it is written over is another: so it is a little smaller."""
    im = Image.new("L", (1080, 2 * props.ROW))
    for i, (row, size) in enumerate((("TIMO PARTANEN, NOKIA", 128), ("PARTANEN: “WE FELT OKAY”", 106))):
        ImageDraw.Draw(im).text((540, props.ROW * (i + .5)), row, font=props.face(size), fill=255, anchor="mm")
    return np.dstack([np.ones((*im.size[::-1], 3)), np.asarray(im, np.float32) / 255]).astype(np.float32)


class Report(Captions, acts.Act):
    NAME, FROM, TO = "report", word(5, 6, expect="report") - .16, word(8, expect="nokia's") - .10
    TURNS = word(7, 5, expect="write") - .10                # the sheet is turned over, on "write"
    SAYS = {0: (word(7, 1, expect="timo"), word(7, 5, expect="write") + .10), 1: (word(7, 8, expect="we") - .04, TO + .2)}
    OF = 2
    SET = {"said": said, "boss": bosses.boss, "desk": pieces.desk, "report": pieces.report, "later": pieces.later, "folder": pieces.folder, "under": pieces.under,
           "slide.1": pieces.first, "slide.2": pieces.second, "slide.8": pieces.eighth, "stain": pieces.stain, "steam": pieces.steam, "steam2": lambda: pieces.steam(491),
           **{f"says.{k}": lambda k=k: pieces.half(k) for k in pieces.SAYS}}
    WHOLE = {"report", "later", "under", "desk"}
    AIMS = (0, spot(230, 60, pieces.UPPER)), (word(6, expect="urgent") - .60, spot(250, 80, pieces.UPPER)), (word(6, expect="urgent") + .02, (URGENT[0] + .002, URGENT[1] - .0075)), (word(7, expect="but") - .16, (URGENT[0] + .006, URGENT[1] - .0065)), (word(7, 1, expect="timo") + .10, (HIM[0] + .004, HIM[1])), \
        (TURNS + .05, (HIM[0] + .006, HIM[1])), (TURNS + .70, (SHARE[0] + .006, SHARE[1] - .010)), (word(7, 9, expect="felt"), (SHARE[0] + .006, SHARE[1] - .022)), (end(7) + .4, (SHARE[0] + .016, SHARE[1] - .040))          # when, and where on the sheet the lamp looks
    ON_AT = FROM + .16                                                                          # it is switched on as "report" is said
    UP = (ON_AT - .06, 0), (ON_AT, 1), (99, 1)
    POOL = (word(6, expect="urgent") - .60, 6.5), (word(6, expect="urgent") + .02, 2.6), (TURNS, 2.6), (TURNS + .70, 7.6)         # how wide it is, in degrees from its middle: it closes in on what is said
    COFFEE = True
    LOOKS = word(7, 7, expect="says") - .05, word(7, 8, expect="we") + .10          # "says": the camera is down at its table, and there was somebody behind it all the time. It never looks at him

    def plan(self):
        box = lambda name, at, w, h, up=.002: {**page(name, on(*at, up), w, h, math.degrees(TURN)), "kind": "text" if name in self.READ else "object"}    # the rest is in the dark
        cup = on(*CUP, .055)
        things = [box("head", spot(245, 60, pieces.UPPER), .112, .030), box("urgent", URGENT, .040, .0062), box("him", HIM, .052, .0070), box("share", (SHARE[0] + .002, SHARE[1] - .030), .152, .130), box("touch", TOUCH, .074, .0062),
                  {"id": "cup", "kind": "object", "center": [float(v) for v in cup], "half": [.039, .045, .039], "rot": [0, 0, 0, 1]}]
        framings = {"head": {"target": "head", "fill": {"w": .92}, "place": [.50, .36], "from": {"side": -7, "above": -38}, "lens": 45, "bleeds": True},
                    "urgent": {"target": "urgent", "fill": {"w": .62}, "place": [.45, .44], "from": {"side": 6, "above": -32}, "lens": 60},
                    "him": {"target": "him", "fill": {"w": .70}, "place": [.50, .44], "from": {"side": -8, "above": -34}, "lens": 60},
                    "share": {"target": "share", "fill": {"w": .90}, "place": [.50, .615], "from": {"side": -3, "above": -66}, "lens": 30, "bleeds": True},
                    "touch": {"target": "touch", "fill": {"w": .82}, "place": [.50, .44], "from": {"side": -5, "above": -32}, "lens": 60}}
        return self.moves(Plan(self.NAME, self.FROM, self.TO, things, framings, self.ON, creep=self.CREEP, dives=("cup",)))

    ON, READ = "head", ("urgent", "him")
    CREEP = 1.2                             # degrees a second
    LIT, KEEPS = ("urgent",), .86            # what it says of touch is hardly there until the lamp comes for it: the eye gets used to the dark

    def moves(self, p):
        p.go("urgent", word(6, expect="urgent") - .62, word(6, expect="urgent") + .20, curve="ramp", creep=4).go("him", word(7, expect="but") - .25, word(7, 1, expect="timo") + .25, curve="smooth", creep=4)
        return p.go("share", self.TURNS + .02, self.LOOKS[1], curve="smooth", creep=1.5)

    def seen(self, t):
        """How much of him there is: the light behind him comes up as the camera gets down to him."""
        return ramp(t, (self.LOOKS[0], 0), (self.LOOKS[1] + .10, 1)) if self.COFFEE else 0

    def over(self, t):
        """The first sheet, and how far it has been turned: about its left side, as a deck with a staple is."""
        k = min(max((t - self.TURNS) / .52, 0), 1)
        a = math.radians(176) * (k * k * (3 - 2 * k))
        hinge = np.array([-W / 2, 0, .0016 + .0012 * k])
        R = rot("y", -a)
        return (lambda p: LIE @ (hinge + R @ (np.array([*p, 0.0]) - [-W / 2, 0, 0]))), LIE @ R, a

    def quads(self, t):
        rows = [Q("folder", on(W / 2 - .004, H / 2 + .002, .0003), LIE @ rot("z", .012), (W / 2 + .013, H / 2 + .011), shine=.06),
                Q("under", on(W / 2 + .002, H / 2 + .001, .0007), LIE @ rot("z", -.013), (W / 2, H / 2), shine=.02)]
        half = np.array(pieces.SLIDE) / 2
        if self.COFFEE:
            rows += [Q("later", (0, .0011, 0), LIE, (W / 2, H / 2), shine=.02), Q("slide.8", on(W / 2, pieces.UPPER, .00115), LIE, tuple(half), kind=5, shine=.03)]
            rows += [Q("stain", on(.181, .138, .0012), LIE, (.041, .041), kind=5)]
        at, R, a = self.over(t)
        up = lambda x, y, high=0: at((x - W / 2, H / 2 - y)) + high * R[:, 2]
        rows.append(Q("report", at((0, 0)), R, (W / 2, H / 2), shine=.02))
        if a < 1.6:                                                             # from behind there is nothing on it
            rows += [Q("slide.1", up(W / 2, pieces.UPPER, 5e-5), R, tuple(half), kind=5, shine=.05), Q("slide.2", up(W / 2, pieces.LOWER, 5e-5), R, tuple(half), kind=5, shine=.03)]
            for k in pieces.SAYS:
                (x, y), h = cell(k)
                rows.append(Q(f"says.{k}", up(x, y, 1e-4), R, h, kind=5, shine=.03, gone=0 if k in self.LIT else self.KEEPS))
        if self.COFFEE and t > self.TURNS:
            rows.append(Q("boss", bosses.BOSS[0], np.eye(3), bosses.BOSS[1], kind=5, glow=.62 * self.seen(t)))
            eye = self.camera(t, 1)[0]
            for i, n in enumerate(("steam", "steam2")):
                s = (t * .30 + .5 * i) % 1
                c = on(*CUP, .112 + .050 * s)
                way = eye - c
                face = rot("y", math.atan2(way[0], way[2]))
                rows.append(Q(f"puff{i}", c, face, (.034 + .008 * s, .060), n, kind=5, tint=(.95, .88, .78), glow=.05, gone=1 - .62 * math.sin(math.pi * s)))
        return rows

    def discs(self, t):
        up, at = np.array([0, 1.0, 0]), self.over(t)[0]
        rows = [D("staple", at((-W / 2 + .0150, H / 2 - .0130)) + [0, .0006, 0], LIE @ rot("z", math.radians(-42)) @ [1, 0, 0], up, 18, 0, .00033, .0060)] if t < self.TURNS else []
        if self.COFFEE:
            c, to = on(*CUP), rot("y", math.radians(38)) @ np.array([1.0, 0, 0])
            side = np.cross(up, to)
            rows += [D("cup", c + .0430 * up, up, to, 20, .0350, .0385, .0420), D("lip", c + .0858 * up, up, to, 20, .0356, .0379, .0008), D("coffee", c + .0715 * up, up, to, 20, 0, .0350, .0008, paint=1),
                     D("handle", c + .0480 * to + .0450 * up, side, to, 20, .0150, .0212, .0046)]
        return rows

    def aim(self, t):
        return np.array([ramp(t, *[(a, p[k]) for a, p in self.AIMS]) for k in (0, 1)])

    def lamps(self, t):
        lit, seen = ramp(t, *self.UP), self.seen(t)
        to = on(*self.aim(t), .002)
        way = np.array([-.11, .30, -.13])                                       # the head of the lamp goes along with what it looks at, half as far
        at = on(.105, .12) * .5 + to * .5 + way
        wide = ramp(t, (self.TURNS, 0), (self.TURNS + .7, 1)) if self.COFFEE else 0
        pool = ramp(t, *self.POOL)
        return [lamp(at, to, pool, 1.6 * pool + 2.2, .016, np.array([1.0, .80, .54]) * .085 * lit, 0),
                lamp(at, to, 12 + 6 * wide, 34 + 8 * wide, .016, np.array([1.0, .74, .46]) * (.0011 + .010 * wide) * lit),                  # what its shade lets by: enough to see the desk
                lamp((-.75, .9, -.9), on(.03, -.10), 3, 15, .20, np.array([.42, .58, 1.0]) * .060 * (1 - .65 * seen)),                                         # the window: night, on the upper end only
                lamp((.46, .34, -.52), on(*CUP, .06), 5 + 3 * (1 - seen), 11 + 7 * (1 - seen), .06, np.array([.46, .64, 1.0]) * .20 * wide * (1 - .30 * seen))]                                  # and round the cup

    def look(self, t):
        return {"amb": [.0030, .0034, .0050, .35], "desk": [0, 99, -.34 if self.COFFEE else -99, 3], "bench": [99, 99, .04, .55], "map2": [1e-6, 1e-6, 0, self.at["desk"][0]], "map3": [1, 1, .70, 1],
                "haze": [.010, 0, 1.2, 0], "edge": .55}

    def lens(self, t):
        return .0034


class Afraid(Report):
    """The lamp comes back, to the line it left."""
    NAME, FROM, TO, KEPT = "afraid", word(11, expect="but") - .12, word(12, expect="nokia") - .10, "report"
    TURNS, COFFEE, SAYS = 999, False, {}
    AIMS = (word(11, expect="but") - .12, (URGENT[0] + .09, URGENT[1] - .04)), (word(11, expect="but"), (URGENT[0] + .08, URGENT[1] - .03)), (word(11, 4, expect="was") + .05, (TOUCH[0] - .008, TOUCH[1])), (99, (TOUCH[0] + .006, TOUCH[1]))
    CREEP = 5
    UP, ON, READ, KEEPS, POOL = ((0, 1), (99, 1)), "touch", ("touch",), 0, ((0, 5.0), (word(11, 4, expect="was"), 3.4))

    def moves(self, p):
        return p
