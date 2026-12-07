"""Two pictures between the wall and the desk: Steve Jobs at Macworld with the first iPhone in his hands, and the next day, the house where the report was written."""
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, binary_fill_holes, gaussian_filter, label

from stage_core import acts, pictures, props
from stage_core.kit import rounded
from stage_core.acts import Plan, Q, box, end, lamp, out, ramp, word
from stage_core.solve import rot

from captions import Captions
import pieces

PER = 1000.0                                # the photograph's pixels to a metre. Its middle is at (0, 0)
PHOTO = 1336, 990
MORE = 420                                  # rows of nothing under it, so that the beam behind him stops at him and at the lectern
LIP = [(786, 908), (934, 890), (1336, 893)] # the lectern's front edge


def put(x, y, z=0.0):
    """Where a spot of the photograph is."""
    return np.array([(x - PHOTO[0] / 2) / PER, (PHOTO[1] / 2 - y) / PER, z])


# ---- the keynote -----------------------------------------------------------------------------------------------------

CROWN = [(558, 120), (558, 163), (573, 172), (584, 184), (593, 195), (601, 206), (608, 216), (615, 227), (622, 239), (629, 252), (636, 271), (690, 280), (690, 120)]     # what is past the top of his head, on the side he looks to
GLASSES = [(11, (498, 171), (505, 177)), (16, (518, 165), (528, 173)), (19, (491, 189), (500, 198), (507, 203)), (9, (485, 180), (492, 188)), (15, (514, 204), (522, 209), (537, 207)), (17, (562, 181), (570, 192), (577, 199)),
           (12, (576, 170), (588, 178)), (14, (582, 202), (594, 208), (603, 210))]                      # how wide, and where: the light in them, and their rims


def bare(im):
    """The photograph without the glasses he has pushed up on his head: small as it is here, the one that stands out past it looks like a mistake. Where they lay there is his own skin and hair, carried on."""
    from skimage.restoration import inpaint_biharmonic
    x0, y0, x1, y1 = 470, 140, 640, 222
    part = im[y0:y1, x0:x1].copy()
    glint = np.zeros(part.shape[:2], np.uint8)
    for spot in GLASSES:
        ImageDraw.Draw(d := Image.new("L", glint.shape[::-1])).line([(a - x0, b - y0) for a, b in spot[1:]], fill=255, width=spot[0], joint="curve")
        glint |= np.asarray(d)
    glint = binary_dilation(glint > 0, iterations=4)                            # and the glow round them
    part = inpaint_biharmonic(part, glint, channel_axis=-1).astype(np.float32)
    grain = np.random.default_rng(3).normal(0, .012, glint.shape).astype(np.float32)
    part += gaussian_filter(grain, .6)[..., None] * glint[..., None] * 1.6
    out_ = im.copy()
    out_[y0:y1, x0:x1] = part.clip(0, 1)
    ImageDraw.Draw(past := Image.new("L", im.shape[1::-1])).polygon(CROWN, fill=255)
    past = gaussian_filter(np.asarray(past, np.float32) / 255, 1.0)
    return out_ * (1 - past[..., None]), past > .5


def jobs():
    """Steve Jobs on the stage, without the dark behind him, so that there can be light in it. It was taken from far back in a dark hall: its grain is run together where there is nothing to lose."""
    from skimage.restoration import denoise_nl_means
    im, past = bare(np.asarray(pictures.photo("Q3")[0].convert("RGB"), np.float32) / 255)
    h, w = im.shape[:2]
    hue = np.dstack([gaussian_filter(im[..., i], 3.0) for i in range(3)])
    y = im @ np.float32([.3, .59, .11])
    y = denoise_nl_means(y, patch_size=5, patch_distance=7, h=.020, fast_mode=True).astype(np.float32)
    dark = gaussian_filter(y, 2.2) * 255
    it = dark > 18.5
    part, _ = label(it)
    it = part == np.bincount(part[part > 0]).argmax()
    ImageDraw.Draw(low := Image.new("L", (w, h))).polygon([*LIP, (w, h), (560, h)], fill=255)
    it = binary_fill_holes(np.pad(it | (np.asarray(low) > 127), ((0, 1), (0, 0)), constant_values=True))[:h]
    it[:888, 1030:] = 0                                                         # the cup on it
    it &= ~past
    cover = np.clip((gaussian_filter(it.astype(np.float32), 2.2) - .70) * 2.4 + .45, 0, 1)
    soft = gaussian_filter(y, 3.2)
    y = np.clip(y + .55 * (y - soft) + .25 * (y - gaussian_filter(y, 14)), .002, 1)
    grey = np.maximum(hue @ np.float32([.3, .59, .11]), .012)[..., None]
    tone = 1 + .46 * (hue / grey - 1)                                           # less than half of its orange
    rgb = np.clip(y * 1.65 - .050, 0, None)[..., None] * tone * np.float32([.93, .99, 1.10])
    rgb = rgb / (1 + .30 * rgb)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    rgb[860:896, 1040:1110] = rgb[900:901, 1040:1110]
    foot = np.clip((h - 6 - yy) / 250, 0, 1)                                    # the light on him is gone before the photograph is
    body = np.dstack([rgb * (foot ** 1.3)[..., None], cover])
    under = np.zeros((MORE, w, 4), np.float32)
    edge = cover[-12:].mean(0)
    for r in range(MORE):                                                       # he is wider there
        n = round(.9 * r)
        under[r, :, 3] = np.maximum(edge, np.concatenate([edge[n:], np.ones(n, np.float32)]))
    return np.concatenate([body, under]).clip(0, 1).astype(np.float32)


def keynote():
    """The screen over the stage, and on it the film's own phone: far behind him, so it is light and colour more than a picture."""
    w, h = 1600, 1000
    yy, xx = np.mgrid[:h, :w] / [[[h]], [[w]]]
    far = np.hypot((xx - .50) * 1.6, yy - .52)
    ground = np.float32([.10, .30, .62]) * (np.exp(-(far / .50) ** 2) * .95 + .10)[..., None]
    high = round(h * .84)
    wide = round(high * pieces.PHONE[0] / pieces.PHONE[1])
    per = high / pieces.PHONE[1]
    fit = lambda a, m, n: np.dstack([np.asarray(Image.fromarray(a[..., i].astype(np.float32)).resize((m, n), Image.Resampling.LANCZOS)) for i in range(a.shape[2])]).clip(0, 1)
    x0, y0 = (w - wide) // 2, (h - high) // 2 + 10
    rim, body = rounded(w, h, (x0, y0, x0 + wide, y0 + high), pieces.ROUND * per), rounded(w, h, (x0 + pieces.RIM * per, y0 + pieces.RIM * per, x0 + wide - pieces.RIM * per, y0 + high - pieces.RIM * per), (pieces.ROUND - pieces.RIM) * per)
    out_ = ground * (1 - rim[..., None]) + rim[..., None] * np.float32([.62, .66, .70])
    out_ = out_ * (1 - body[..., None]) + body[..., None] * .010
    a, b = (round(v * per) for v in pieces.SCREEN)
    u, v = (w - a) // 2, y0 + (high - b) // 2
    one = fit(pieces.screen()[..., :3], a, b)
    out_[v:v + b, u:u + a] = one
    out_ = np.dstack([gaussian_filter(out_[..., i], 5.0) for i in range(3)])
    edge = np.clip(np.minimum(np.minimum(xx, 1 - xx) * 1.6, np.minimum(yy, 1 - yy)) / .006, 0, 1)
    return np.dstack([out_, edge]).clip(0, 1).astype(np.float32)


class Held(Captions, acts.Act):
    """He is there with the cut: the screen on behind him, and light on him. What he has in his hands is found on "held up"."""
    NAME, FROM, TO = "held", word(4, expect="in") - .08, word(5, expect="the") - .10
    SAYS = {0: (word(4, 1, expect="2007") - .05, word(4, 4, expect="held") - .05)}
    SET = {"said": lambda: props.captions(["JANUARY 2007"]), "jobs": jobs, "keynote": keynote}
    STANDS = np.array([.46, .34, -1.60]), (1.36, .85)          # the screen's middle, and half its sizes
    UP = word(4, 4, expect="held") - .16, word(4, 7, expect="iphone") + .06         # from "held" to "iPhone"
    HANDS = 742, 640

    def plan(self):
        things = [box("him", put(575, 560), (.74, .82, .01)), box("hands", put(640, 540), (.56, .50, .01))]
        framings = {"wide": {"target": "him", "fill": {"w": .88}, "place": [.50, .545], "from": {"side": -5, "above": -3}, "lens": 45, "bleeds": True},
                    "near": {"target": "hands", "fill": {"w": .92}, "place": [.50, .50], "from": {"side": 6, "above": 2}, "lens": 60, "bleeds": True}}
        p = Plan(self.NAME, self.FROM, self.TO, things, framings, "wide", creep=2.5, dives=("him", "hands"))
        return p.go("near", self.UP[0] - .10, self.UP[1] + .10, curve="smooth", creep=2.5)

    def quads(self, t):
        c, half = self.STANDS
        return [Q("keynote", c, np.eye(3), half, kind=5, glow=.62 * self.shows(t)), Q("jobs", (0, -MORE / 2 / PER, 0), np.eye(3), (PHOTO[0] / 2 / PER, (PHOTO[1] + MORE) / 2 / PER), shine=.02, rim=.55)]

    def shows(self, t):
        """Its light: a little more as the cut lands."""
        return ramp(t, (self.FROM, 1.18), (self.FROM + .30, 1))

    def lamps(self, t):
        on = ramp(t, (self.FROM, 1.15), (self.FROM + .30, 1))
        close = ramp(t, (self.UP[0], 0), (self.UP[1], 1))
        ice = np.array([.50, .78, 1.0])
        head, hands = put(520, 330), put(*self.HANDS)
        return [lamp(self.STANDS[0] * [1, 1, .55] + [.10, .10, 0], put(600, 420), 30, 60, .30, ice * 1.15 * self.shows(t), 1.5),          # what the screen puts on his edge, and in the air
                lamp((-.75, .95, 1.15), head * (1 - .5 * close) + hands * .5 * close, 12, 26, .03, np.array([1.0, .95, .88]) * 2.1 * on),
                lamp((.62, .62, .55), head, 9, 20, .06, ice * .42 * on),
                lamp((.45, .30, .75), hands, 6, 15, .02, np.array([1.0, .93, .84]) * .42 * close)]

    def look(self, t):
        return {"amb": [.002, .0025, .0035, .30], "desk": [-9, -99, 99, 3], "haze": [.011, 0, 4.0, 0], "room": [1, 1, 1, .55], "smoke": [0, t, 0, 0], "edge": .50}

    def lens(self, t):
        return .0062


# ---- the next day ----------------------------------------------------------------------------------------------------

LONG = 1820                                 # the picture is 1024 wide and lies across the frame's middle, at its own size. What is above and below it is its own sky and water, carried on


def house():
    """Nokia's head office at dusk."""
    im = np.asarray(pictures.photo("N69")[0], np.float32) / 255
    h, w = im.shape[:2]
    top, shore = 560, 372                                                       # where it starts on the tall one; the photo's row where the water does
    out_ = np.zeros((LONG, w, 3), np.float32)
    sky = np.dstack([np.asarray(Image.fromarray(im[:140, :, i]).resize((w, top), Image.Resampling.BICUBIC)) for i in range(3)])[::-1]       # its own clouds, upside down and drawn out
    cloud = props.noise(LONG, w, 3, 381, 5) - .5
    y = np.arange(top)[::-1, None, None] / top
    sky = np.dstack([gaussian_filter(sky[..., i], (0, 26)) * (1 - z) + sky[..., i] * z for i, z in ((i, np.linspace(0, 1, top)[:, None] ** 3) for i in range(3))])
    out_[:top] = sky * (1 - .62 * y) * (1 + .45 * cloud[:top, :, None] * np.clip(y * 3, 0, 1))
    out_[top:top + h] = im
    low = top + h
    rest = LONG - low
    shown = im[max(shore - rest, 0):shore][::-1].copy()                         # what stands on the shore, upside down in the water
    shown[:, round(w * .93):] = 0                                               # but not the jetty, which is nearer
    n = len(shown)
    rows = np.clip(np.arange(rest) * n // rest, 0, n - 1)
    shift = (gaussian_filter(np.random.default_rng(4).normal(0, 1, rest + 1), 1.4) * 16 * np.linspace(.4, 1.4, rest + 1)).astype(int)
    ripple = np.stack([np.roll(shown[r], shift[i], 0) for i, r in enumerate(rows)])
    ripple = np.dstack([gaussian_filter(ripple[..., i], (7, 5)) for i in range(3)])
    water = np.stack([gaussian_filter(im[-40:, :, i].mean(0), 50) for i in range(3)], 1)[None]
    deep = np.linspace(0, 1, rest)[:, None, None]
    tail = im[-60:][::-1]
    grain = np.resize(np.concatenate([tail, tail[::-1]]), (rest, w, 3)) - water if rest else 0
    out_[low:] = (water * .85 + .55 * np.clip(ripple - .25, 0, 1) * (1 - deep) + .55 * grain) * (1 - .75 * deep)
    for edge in (top, low):                                                     # no seam where it goes on
        part = out_[edge - 26:edge + 26].copy()
        k = np.clip(1 - np.abs(np.arange(-26, 26)) / 26, 0, 1)[:, None, None]
        out_[edge - 26:edge + 26] = part * (1 - k) + k * np.dstack([gaussian_filter(part[..., i], (9, 2)) for i in range(3)])
    grey = out_ @ np.float32([.3, .59, .11])
    out_ = grey[..., None] * .25 + .75 * out_
    return props.opaque(np.clip((out_ - .03) * np.float32([.86, .96, 1.10]), 0, 1))


def windows():
    """Its lit windows alone."""
    a = house()[..., :3]
    lit = np.clip((a[..., 0] - a[..., 2] - .24) * 3.2, 0, 1) * np.clip((a.max(2) - .42) * 4, 0, 1)
    lit = np.clip(gaussian_filter(lit, .8), 0, 1)
    halo = np.clip(gaussian_filter(lit, 14) * .9, 0, .6)
    return np.dstack([np.full(a.shape, np.float32([1.0, .70, .30])) * .4 + .6 * a, np.maximum(lit, halo)]).clip(0, 1).astype(np.float32)


class House(Captions, acts.Act):
    NAME, FROM, TO = "house", word(5, expect="the") - .10, word(5, 6, expect="report") - .16
    SET = {"said": lambda: props.captions(["THE NEXT DAY"]), "house": house, "windows": windows}
    SAYS = {0: (word(5, expect="the") - .02, TO + .2)}
    WHOLE = {"house"}
    SIZE = 1.024, LONG / 1000

    def plan(self):
        w, h = self.SIZE
        things = [box("all", (0, 0, 0), (w, h, .001)), box("right", (.14, .02, 0), (.70, .5, .001))]
        framings = {"all": {"target": "all", "fill": {"w": 1.07}, "place": [.50, .50], "from": {"side": 0, "above": 0}, "lens": 50, "bleeds": True},
                    "right": {"target": "right", "fill": {"w": .86}, "place": [.50, .50], "from": {"side": 0, "above": 0}, "lens": 50, "bleeds": True}}
        p = Plan(self.NAME, self.FROM, self.TO, things, framings, "all", creep=3)
        return p

    def quads(self, t):
        w, h = self.SIZE
        dusk = ramp(t, (self.FROM, 1), (self.TO, .30))
        return [Q("house", (0, 0, 0), np.eye(3), (w / 2, h / 2), glow=.62 * dusk, tint=(dusk,) * 3), Q("windows", (0, 0, .0005), np.eye(3), (w / 2, h / 2), kind=5, glow=.75, gone=.35)]

    def look(self, t):
        return {"amb": [.02, .02, .025, 0], "desk": [-9, -99, 99, 3], "edge": .60}
