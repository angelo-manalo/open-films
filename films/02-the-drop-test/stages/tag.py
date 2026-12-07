"""A price tag on a short loop of string. It is hung up, swings as a card on a string does, and comes to rest straight under what it hangs from."""
import math

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

from stage_core import props
from stage_core.acts import Q
from stage_core.solve import rot

import pieces

SIZE = .058, .037                           # metres
EYE = .0052                                 # how far under the middle of its upper edge the hole is
LONG = .027                                 # the loop, from what it hangs on to the hole
G, STEP = 9.81, 1 / 2400


def face():
    """A card tag: two clipped corners, a ring round the hole between them, and what they said of the phone."""
    w, h = 1100, round(1100 * SIZE[1] / SIZE[0])
    n, fine = props.noise(h, w, 4, 401), props.noise(h, w, 260, 402, 2)
    card = np.float32([.56, .455, .30]) * (.92 + .09 * n + .07 * (fine - .5))[..., None]
    im = Image.new("L", (w, h))
    d = ImageDraw.Draw(im)
    for i, row in enumerate(("EXPENSIVE", "TO MAKE")):
        d.text((w * .50, h * (.470 + .300 * i)), row, font=props.mono(166), fill=255, anchor="mm")
    ink = pieces.inked(np.asarray(im, np.float32) / 255, 403)[..., None]
    im = card * (1 - ink) + ink * np.float32([.085, .070, .065])
    yy, xx = np.mgrid[:h, :w]
    far = np.hypot(xx - w / 2, yy - EYE / SIZE[0] * w)
    ring = np.clip((58 - far) / 2, 0, 1)[..., None]
    im = im * (1 - ring) + ring * np.float32([.40, .13, .085]) * (.9 + .2 * n)[..., None]
    shape = Image.new("L", (w * 2, h * 2))
    c = 230
    ImageDraw.Draw(shape).polygon([(c, 2), (2 * w - c, 2), (2 * w - 2, c), (2 * w - 2, 2 * h - 14), (2 * w - 14, 2 * h - 2), (14, 2 * h - 2), (2, 2 * h - 14), (2, c)], fill=255)
    a = np.asarray(shape.resize((w, h), Image.Resampling.BOX), np.float32) / 255 * np.clip((far - 24) / 2, 0, 1)
    edge = np.clip(a - gaussian_filter(a, 5), 0, 1)
    return np.dstack([np.clip(im * (1 - .5 * edge)[..., None], 0, 1), a]).astype(np.float32)


def string():
    """Twisted cotton."""
    y, x = np.mgrid[:1024, :64]
    v = .42 + .16 * np.sin(2 * np.pi * (y / 88 + x / 64))
    return np.dstack([v * 1.0, v * .93, v * .80, np.clip(26 - np.abs(x - 31.5), 0, 1)]).astype(np.float32)


def masking():
    """A bit of paper tape, torn at both ends."""
    w, h = 512, 360
    x = np.arange(w)
    tear = lambda seed: 9 + 7 * np.interp(x, np.linspace(0, w, 40), np.random.default_rng(seed).normal(0, 1, 40))
    y = np.arange(h)[:, None]
    n, fine = props.noise(h, w, 5, 411), props.noise(h, w, 120, 412, 2)
    v = np.float32([.64, .58, .42]) * (.88 + .12 * n + .10 * (fine - .5) + .05 * np.sin(x / 3.1)[None])[..., None]
    return np.dstack([v, np.clip(np.minimum(y - tear(413), h - 1 - tear(414) - y) / 2, 0, 1) * .97]).clip(0, 1).astype(np.float32)


SET = {"tag": face, "string": string}


class Tag:
    """`at`: what it hangs from. It is brought there from `comes` further on in `brings` seconds, and is there at `lands`."""

    def __init__(self, lands, at, comes, brings=.36, turn=0.0):
        self.lands, self.at, self.comes, self.brings, self.turn = lands, np.array(at, float), np.array(comes, float), brings, turn
        self.swings = self.worked_out()

    def hook(self, t):
        k = min(max((self.lands - t) / self.brings, 0), 1)
        return self.at + self.comes * k * k

    def worked_out(self):
        """The string's lean and the card's, for every step from when it is brought: a weight on a string that weighs nothing, hung from something that slows down and stops."""
        (w, h), L = SIZE, LONG
        d = h / 2 - EYE                                                          # from the hole to its middle
        turns = (w * w + h * h) / 12 + d * d
        ax, ay = 2 * self.comes[:2] / self.brings ** 2
        a = b = -math.atan2(ax, G + ay)                                          # as it hangs while it is being slowed
        va = vb = 0.0
        out = []
        for k in range(round((self.brings + 5) / STEP)):
            out.append((a, b))
            x, y = (ax, ay) if k * STEP < self.brings else (0, 0)
            pulls = lambda q: (G + y) * math.sin(q) + x * math.cos(q)
            c, s = L * d * math.cos(a - b), L * d * math.sin(a - b)
            p = -s * vb * vb - L * pulls(a) - .0016 * va
            q = s * va * va - d * pulls(b) - .0034 * vb
            det = L * L * turns - c * c
            va, vb = va + STEP * (p * turns - c * q) / det, vb + STEP * (L * L * q - c * p) / det
            a, b = a + STEP * va, b + STEP * vb
        return np.array(out)

    def rows(self, t, goes=1e9, drop=G, lean=0.0):
        """The string and the card. At `goes` what it hangs from lets go: all of it drops straight down."""
        u = min(t, goes)
        k = min(max(u - self.lands + self.brings, 0) / STEP, len(self.swings) - 1.001)
        a, b = self.swings[int(k)] * (1 - k % 1) + self.swings[int(k) + 1] * (k % 1)
        f = max(t - goes, 0)
        hook = self.hook(u) + [0, -drop * f * f / 2, .05 * f]
        on = max(u - self.lands, 0)
        yaw = rot("y", self.turn + .16 * math.exp(-1.9 * on) * math.cos(5.2 * on + .6))
        A, R = yaw @ rot("z", a), yaw @ rot("z", b + lean * f)
        hole = hook + A @ [0, -LONG, 0]
        rows = [Q("tag", hole + R @ [0, EYE - SIZE[1] / 2, 0], R, (SIZE[0] / 2, SIZE[1] / 2), shine=.03)]
        for i, x in enumerate((-.0017, .0017)):                                  # up one side of what it hangs on, and down the other
            top, low = hook + A @ [x, .0012, .0006], hole + A @ [x * .12, 0, .0006]
            up = (top - low) / np.linalg.norm(top - low)
            side = np.cross(up, A[:, 2])
            rows.append(Q(f"string{i}", (top + low) / 2, np.c_[side, up, np.cross(side, up)], (.00040, np.linalg.norm(top - low) / 2), "string", shine=.02))
        return rows
