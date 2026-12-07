"""The bench: the phone comes apart, layer by layer, upwards. Each layer leaves on its own beat; then everything goes dark but the strip its signal goes through."""
import math

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from stage_core import acts, props
from stage_core.acts import FLAT, Plan, Q, box, lamp, ramp, word
from stage_core.kit import block, slab
from stage_core.solve import rot

from captions import Captions
import pieces
import tag

START = word(8, expect="nokia's") - .10
LEAVES = word(8, 2, expect="took") - .20                        # the first layer goes up
STEP, GAP = .30, .0310                      # s between two of them, and how far apart they come to rest
TAG = word(9, expect="expensive") + .24                         # its price is tied to it: it hangs from the near edge of the glass
LEFT = word(9, 3, expect="stuck") - .12                     # everything goes dark but the aerial
TURN = rot("y", math.radians(24)) @ FLAT
DEEP = pieces.PHONE[2]
#         its name, how high its middle is in the phone
LAYERS = ("glass", .0108), ("panel", .0086), ("board", .0066), ("cell", .0044), ("shell", .0)


EDGE = -.020, -pieces.FRONT[1] / 2           # where its price hangs, on the glass: near the left end of the edge that is towards us
LIFTED = LAYERS[0][1] + GAP * (len(LAYERS) - 1)
PRICE = tag.Tag(TAG, TURN @ np.array([EDGE[0], EDGE[1] - .0016, 0]) + [0, LIFTED, 0], (-.130, .030, .050), turn=math.radians(23))


def high(t, k):
    """How far layer `k` from the top has gone up: plucked, then carried, then it hangs and breathes a little."""
    x = t - LEAVES - STEP * k
    if x <= 0 or k == len(LAYERS) - 1:
        return 0.0
    to = GAP * (len(LAYERS) - 1 - k)
    way = 1 - math.exp(-5.2 * x) * (1 + 5.2 * x)                                # no step in its speed at either end
    return to * way + .0005 * math.sin(1.7 * t + 1.9 * k) * min(x, 1)


# ---- the two networks ------------------------------------------------------------------------------------------------

#        what it says, how far in front of the phone its line is, its colour, how fast what it carries goes (m/s), when it comes on
LANES = ("iPHONE 2G", .0135, np.array([1.0, .60, .20]), .011, LEFT + .30), ("NOKIA 3G", .0262, np.array([.36, .76, 1.0]), .120, LEFT + .50)
TRACK, WORDS = (.0005, .0330), (-.0315, -.0030)            # from where to where each line and its words are, across the phone
_g = np.random.default_rng(31)
LOADS = np.array([[-.0020, .0011, 1.0], [-.0190, .0011, 1.0]]), np.c_[-np.cumsum(_g.uniform(.0030, .0085, 60)), _g.uniform(.0007, .0024, 60), _g.uniform(.5, 1.0, 60)]      # what is on them: where it starts, how long it is, how bright


def lane(i):
    """Its words and its line, as light on the mat."""
    w, h = 1800, 190
    per = w / .070
    im = Image.new("L", (w, h))
    d = ImageDraw.Draw(im)
    d.text(((WORDS[0] + .035) * per, h / 2 + 4), LANES[i][0], font=props.face(182), fill=255, anchor="lm")
    d.line(((TRACK[0] + .035) * per, h / 2, (TRACK[1] + .035) * per, h / 2), fill=95, width=7)
    a = np.asarray(im, np.float32) / 255
    return np.dstack([np.ones((h, w, 3), np.float32), np.clip(a + .30 * gaussian_filter(a, 7), 0, 1)]).astype(np.float32)


class Bench(Captions, acts.Act):
    NAME, FROM, TO = "bench", START, word(10, expect="nokia's") - .10
    SAYS = {0: (LEFT + .12, word(10, expect="nokia's") - .12)}
    SET = {"said": lambda: props.captions(["AN OLD NETWORK"])} | {k: getattr(pieces, k) for k in ("mat", "glass", "side", "panel", "board", "tin", "cell", "shell", "aerial")} | tag.SET | {"masking": tag.masking, "lane0": lambda: lane(0), "lane1": lambda: lane(1)}
    WHOLE = {"side", "panel", "tin", "cell"}

    def plan(self):
        w, h, d = pieces.PHONE
        whole = box("phone", (0, d / 2, 0), (w, h, d), 24, -90)
        foot = TURN @ np.array([0, -h / 2 + .012, 0])
        things = [whole, box("apart", (0, .066, 0), (.104, .132, .09)), box("aerial", foot + [0, .0088, 0], (.052, .020, 0), 24, -90)]
        framings = {"shut": {"target": "phone", "fill": {"w": .62}, "place": [.50, .50], "from": {"side": 0, "above": -44}, "lens": 60},
                    "apart": {"target": "apart", "fill": {"w": .76}, "place": [.465, .43], "from": {"side": -14, "above": 23}, "lens": 60},
                    "round": {"target": "apart", "fill": {"w": .78}, "place": [.465, .43], "from": {"side": 15, "above": 19}, "lens": 60},
                    "aerial": {"target": "aerial", "fill": {"w": .665}, "place": [.50, .335], "from": {"side": 4, "above": -42}, "lens": 70, "bleeds": True}}
        p = Plan(self.NAME, self.FROM, self.TO, things, framings, "shut", creep=1, dives=("apart",))
        return p.go("apart", LEAVES - .25, LEAVES + 1.45, curve="smooth", settle=0, rack=.02).go("round", LEAVES + 1.50, LEFT - .50, curve="smooth", lead=0, settle=0, focus=False).go("aerial", LEFT - .35, LEFT + .75, curve="ramp", creep=1.5)

    def rest(self, t):
        """How much light there still is on everything but the aerial."""
        return ramp(t, (LEFT - .10, 1), (LEFT + .35, .06))

    def pieces_(self, t):
        eye, quads, discs = self.camera(t, 1)[0], [], []
        up = {name: np.array([0, at + high(t, k), 0]) for k, (name, at) in enumerate(LAYERS)}
        w, h, d = pieces.PHONE
        shut = high(t, 0) < .0004
        # the glass alone, with its ground edge. The chrome stays with the back
        a, b = pieces.FRONT
        q, discs = slab("glass", up["glass"], TURN, (a, b, .0015), pieces.ROUND - .9 * pieces.RIM, .00070, "glass", "side", bits=(3, 3, 3, 3), flats=None)
        quads += [q[0], q[1]._replace(half=(a / 2 - .0006, b / 2 - .0006), picture="glass", tint=(.35, .35, .37))]
        if not shut:
            quads += block("panel", up["panel"], TURN, pieces.PANEL, eye, "panel", "side")
            at = up["board"] + TURN @ [.002, .0265, 0]
            quads += block("board", at, TURN, pieces.BOARD, eye, "board", "side", tint=(1, 1, 1), shine=.16)
            for i, (x, y, a, b) in enumerate(((-.0105, .009, .0235, .0245), (-.006, -.0155, .0180, .0095))):
                quads += block(f"tin{i}", at + TURN @ [x, y, .0014], TURN, (a, b, .0018), eye, "tin", "side", shine=.14)
            quads += block("cell", up["cell"] + TURN @ [0, -.010, 0], TURN, pieces.CELL, eye, "cell", "side", shine=.14)
        # its back: one piece, with a pocket for all of that. What is left of it under the rim is 3 mm deep
        q, more = slab("shell", (0, d / 2, 0), TURN, (w, h, d), pieces.ROUND, pieces.RIM, "shell", bits=(3, 3, 5, 5), flats=(1, 1, 2, 2), roll=pieces.ROLL, foot=pieces.FOOT)
        quads.append(q[0]._replace(c=(0, d - .0030, 0), shine=.05))
        discs = discs + more
        quads.append(Q("aerial", TURN @ np.array([0, -h / 2 + .0122, 0]) + [0, d - .0027, 0], TURN, (.0225, .0086), "aerial", kind=5, shine=.06))
        if t > TAG - PRICE.brings:                                              # on a loop that is taped to the glass
            lifts = up["glass"] - [0, LIFTED, 0]
            quads += [q._replace(c=q.c + lifts, tint=(self.rest(t - .10),) * 3) for q in PRICE.rows(t)]
            if t > TAG - .02:
                quads.append(Q("masking", up["glass"] + TURN @ [EDGE[0], EDGE[1] + .0052, .0010], TURN @ rot("z", .05), (.0065, .0048), "masking", kind=5, shine=.03))
        for i, (_, y, colour, _, on) in enumerate(LANES):
            if t > on:
                k = ramp(t, (on, 0), (on + .05, 1.2), (on + .20, 1))
                quads.append(Q(f"lane{i}", TURN @ np.array([0, -h / 2 - y, 0]) + [0, .0006, 0], TURN, (.035, .035 * 190 / 1800), kind=5, glow=.85 * k, tint=tuple(colour), gone=max(1 - k, 0)))
        return quads, discs

    def streaks(self, t, W, H, cams):
        """What each network carries: the same light, and not the same speed."""
        rows = []
        for (_, y, colour, fast, on), loads in zip(LANES, LOADS):
            u = t - on - .08
            if u < 0:
                continue
            ends = []
            loads = loads[(loads[:, 0] + fast * u + .004 + loads[:, 1] > .0008) & (loads[:, 0] + fast * u + .004 - loads[:, 1] < TRACK[1] - TRACK[0] - .0008)]
            for s, (pos, R, fov, _) in ((u, cams[0]), (u + acts.SHUTTER / 60, cams[-1])):
                at = TRACK[0] + loads[:, 0] + fast * s + .004
                p = np.array([TURN @ np.array([x, -pieces.PHONE[1] / 2 - y, 0]) + [0, .0010, 0] for x in np.r_[np.clip(at - loads[:, 1], *TRACK), np.clip(at + loads[:, 1], *TRACK)]]).reshape(-1, 3)
                q = (p - pos) @ R
                k = H / 2 / math.tan(fov / 2) / -q[:, 2]
                ends.append(np.c_[W / 2 + q[:, 0] * k, H / 2 - q[:, 1] * k, k])
            n = len(loads)
            a, b = ends[0][:n], ends[1][n:]                                     # from its tail when the shutter opens to its head when it shuts
            for i in range(n):
                rows += [[a[i, 0], a[i, 1], b[i, 0], b[i, 1]], [.00048 * a[i, 2], *(colour * 1.25 * loads[i, 2])]]
        return rows

    def quads(self, t):
        return self.pieces_(t)[0]

    def discs(self, t):
        return self.pieces_(t)[1]

    def lamps(self, t):
        k = self.rest(t)
        foot = TURN @ np.array([0, -pieces.PHONE[1] / 2 + .012, 0])
        on = ramp(t, (LEFT + .05, 0), (LEFT + .55, 1))
        return [lamp((-.34, .52, .10), (0, .05, 0), 14, 30, .060, np.array([.84, .92, 1.0]) * .46 * k), lamp((.40, .20, .26), (0, .06, 0), 12, 30, .030, np.array([1.0, .76, .50]) * .30 * k),
                lamp((.12, .30, -.46), (0, .06, 0), 12, 32, .040, np.array([.80, .90, 1.0]) * .34 * k), lamp(foot + [.085, .185, .055], foot, 4.4, 8.2, .006, np.array([1.0, .80, .52]) * .085 * on)]

    def look(self, t):
        k = self.rest(t)
        return {"amb": [.010 * k + .001, .011 * k + .001, .013 * k + .0015, .60 * k + .03], "desk": [0, 99, -99, 3], "bench": [99, 99, -.08, 0], "map2": [1e-6, 1e-6, 0, self.at["mat"][0]], "map3": [1, 1, .50, 1],
                "ball": [0, .07, 0, .17], "room": [1, 1, 1, 0], "edge": .50}

    def lens(self, t):
        return .0022
