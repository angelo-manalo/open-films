"""The two men who ran Nokia: the one who did when the report was written, in the dark behind its desk, and the one who was there at the end, alone on its stage. Each has his name by him, and neither is given anybody's words."""
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_dilation, binary_erosion, binary_fill_holes, binary_opening, distance_transform_edt, gaussian_filter, label
from scipy.signal import fftconvolve

from stage_core import acts, pictures, props
from stage_core.acts import Plan, Q, box, lamp, word

from captions import Captions


def larger(im, k):
    h, w = im.shape[:2]
    return np.dstack([np.asarray(Image.fromarray(im[..., i].astype(np.float32)).resize((round(w * k), round(h * k)), Image.Resampling.LANCZOS)) for i in range(im.shape[2])]).clip(0, 1)


# ---- January 2007 ----------------------------------------------------------------------------------------------------

#      R4 is 1100 x 678: he sits at its right. What is cut out of it, and his outline
SEAT = 790, 250, 1100, 678
HIM = [(886.5, 293.1), (894.3, 283.8), (909.7, 271.1), (926.3, 265), (938.4, 262.8), (955, 266.1), (973.2, 273.8), (985.9, 287.6), (992.5, 306.9), (993, 329), (989.2, 352.2), (984.8, 370.4), (1009.1, 379.8), (1043.3, 392.5),
       (1070.9, 405.2), (1081.9, 422.8), (1087.4, 450.4), (1095.1, 478), (1098.5, 511.1), (1086.3, 538.7), (1080.8, 560.8), (1080.8, 599.4), (1064.2, 678), (840.7, 678), (860, 621.5), (865.6, 585.6), (865.6, 560.8), (835.2, 544.2),
       (813.1, 524.9), (804.9, 502.9), (808.2, 480.8), (825.8, 458.7), (835.2, 428.3), (844.6, 409), (857.3, 395.2), (882.1, 388.6), (903.1, 385.3), (902, 378.7), (894.3, 370.4), (893.2, 359.4), (890.9, 348.3), (894.3, 340), (887.6, 331.8),
       (894.3, 324.6), (890.9, 309.7), (893.2, 298.1)]
TALL = .600
BOSS = np.array([-.048, -.006, -.640]), None
SOFT, ROOM = 25, 80                         # how far he is out of focus, as the radius of a point's disc; and what that needs round him. In pixels of him twice as large


def out_of_focus(a, r):
    """As a lens wide open sees it: every point a disc, not a haze."""
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disc = np.clip(r + .5 - np.hypot(xx, yy), 0, 1)
    return np.dstack([fftconvolve(a[..., i], disc / disc.sum(), mode="same") for i in range(a.shape[2])])


def boss():
    """Olli-Pekka Kallasvuo, out of the room he was photographed in and out of focus: somebody sits there, and nobody's face goes with what is said. A little light from behind goes round him, the window's and the lamp's."""
    k, (x0, y0, x1, y1) = 2, SEAT
    im = larger(np.asarray(pictures.photo("R4")[0].convert("RGB"), np.float32)[y0:y1, x0:x1] / 255, k)
    im = np.pad(im, ((ROOM, 0), (ROOM, ROOM), (0, 0)), mode="edge")
    h, w = im.shape[:2]
    ImageDraw.Draw(it := Image.new("L", (w, h))).polygon([((x - x0) * k + ROOM, (y - y0) * k + ROOM) for x, y in HIM], fill=255)
    cover = gaussian_filter(np.asarray(it, np.float32) / 255, 1.5)
    grey = (im @ np.float32([.3, .59, .11])) ** 1.5
    edge = lambda dx, dy, wide: np.clip(cover - gaussian_filter(np.roll(cover, (dy, dx), (0, 1)), wide), 0, 1)
    rgb = .62 * grey[..., None] * np.float32([1.0, .88, .72]) + .72 * edge(-4, 7, 3)[..., None] * np.float32([.70, .80, 1.0]) + .50 * edge(6, 5, 3)[..., None] * np.float32([1.0, .76, .48])
    rgb *= np.clip((h - np.arange(h)) / (.42 * h), 0, 1)[:, None, None] ** .8
    soft = np.clip(out_of_focus(np.dstack([rgb * cover[..., None], cover]), SOFT), 0, 1)
    return np.dstack([soft[..., :3] / np.maximum(soft[..., 3:], 1e-3), soft[..., 3]]).clip(0, 1).astype(np.float32)


BOSS = BOSS[0], tuple(TALL / 2 * np.array([2 * (SEAT[2] - SEAT[0]) + 2 * ROOM, 2 * (SEAT[3] - SEAT[1]) + ROOM]) / (2 * (SEAT[3] - SEAT[1]) + ROOM))


# ---- February 2014 ---------------------------------------------------------------------------------------------------

#      S4 is 5184 x 3456. What is used of it, how many of its pixels are a metre, and where its letters and the man are, from the corner of that
USED = 1900, 0, 4790, 3456
PER = 2000.0
SIGN = 470, 910, 1790, 1210                                                      # NOKIA is in here
MAN = 2020, 1080, 2490, 1700                                                     # he is in here
FRONT = 1500, 1060, 2880, 2060                                                   # and with those in front of him, in here
CROWD = 1600                                                                     # nobody's head is higher than this, but his
WAY = 1.9                                                                        # how far the camera was, as the layers are laid out for it
DEPTH = {"screen": -9.0, "man": -.62}


def stage_photo():
    return np.asarray(pictures.photo("S4")[0].convert("RGB").crop(USED), np.float32) / 255


def lit_blue(im):
    """What of it is the screen: blue, and bright."""
    soft = np.dstack([gaussian_filter(im[..., i], 3) for i in range(3)])
    return np.clip((soft[..., 2] - .62 * soft[..., 0] - .25 * soft[..., 1] - .14) * 8, 0, 1)


def blank():
    """The screen with nothing on it: where the letters, the man and the crowd are, what is next to them goes on."""
    im = stage_photo()
    it = lit_blue(im) > .6
    it[SIGN[1]:SIGN[3], SIGN[0]:SIGN[2]] = False
    it = binary_opening(it, iterations=4)
    it[CROWD - 40:] = False
    it[:70] = False
    x0, y0, x1, y1 = MAN
    it[y0 - 30:y1, x0 - 30:x1 + 30] = False
    small, near = im[::8, ::8], distance_transform_edt(~it[::8, ::8], return_distances=False, return_indices=True)
    got = small[near[0], near[1]]
    return props.opaque(np.clip(larger(np.dstack([gaussian_filter(got[..., i], 9) for i in range(3)]), 4), 0, 1))


def sign():
    """Its letters."""
    x0, y0, x1, y1 = SIGN
    im = stage_photo()[y0:y1, x0:x1]
    white = np.clip((gaussian_filter(im[..., 0], 1.2) - .30) * 2.6, 0, 1)
    return np.dstack([np.full((*white.shape, 3), np.float32([.93, .96, 1.0])), white]).astype(np.float32)


def man():
    """Stephen Elop on the stage, and the heads of those who sat in front of him: all that is not the screen. That is far bluer than it is red, and nothing else here is."""
    x0, y0, x1, y1 = FRONT
    im = stage_photo()[y0:y1, x0:x1]
    soft = np.dstack([gaussian_filter(im[..., i], 1.0) for i in range(3)])
    blue = soft[..., 2] - soft[..., 0]
    part, n = label(binary_opening(blue < .08, iterations=2))
    it = binary_fill_holes(part == 1 + np.argmax([np.sum(part == i) for i in range(1, n + 1)]))
    cover = np.where(binary_erosion(it, iterations=4), 1, np.clip((.125 - blue) / .095, 0, 1) * binary_dilation(it, iterations=2)).astype(np.float32)
    edge = np.clip(1 - gaussian_filter(cover, 6) * 1.02, 0, 1) * cover                                   # the screen's light goes round him
    spill = np.clip(gaussian_filter(1 - cover, 6) * 6, 0, 1)
    im = np.dstack([im[..., :2], np.minimum(im[..., 2], (1 - spill) * im[..., 2] + spill * (im[..., :2].max(2) * 1.05 + .01))])
    h = len(im)
    foot = np.clip((h - 40 - np.arange(h)) / (.34 * h), 0, 1)[:, None, None] ** .8
    return np.dstack([im * foot + edge[..., None] * foot * np.float32([.09, .22, .56]), cover]).clip(0, 1).astype(np.float32)


class Sold(Captions, acts.Act):
    """The last of Nokia's men on Nokia's stage, close, with its name in light behind him. On "business" somebody throws the breaker, and there is nothing."""
    NAME, FROM, TO = "sold", word(18, 8, expect="in") - .10, word(19, expect="the") - .34
    DARK = min(word(18, 16, expect="business") + .36, TO - .30)                                    # "business": every light there is
    SAYS = {0: (word(18, 9, expect="2013") - .10, TO)}
    SET = {"said": lambda: props.captions(["STEPHEN ELOP, NOKIA"]), "blank": blank, "man": man, "sign": sign}
    WHOLE = {"blank"}

    def put(self, layer, x0, y0, x1, y1):
        """Where a piece of the photograph is, on its layer: its middle, half its sizes. From where it was taken they make the photograph again; nearer, he is larger and the screen is further behind him."""
        z = DEPTH[layer]
        k = (WAY - z) / WAY
        w, h = USED[2] - USED[0], USED[3] - USED[1]
        return np.array([((x0 + x1) / 2 - w / 2) / PER * k, (h / 2 - (y0 + y1) / 2) / PER * k, z]), ((x1 - x0) / 2 / PER * k, (y1 - y0) / 2 / PER * k)

    def plan(self):
        d, half = self.put("man", *MAN)
        he = box("he", d + [0, .20 * half[1], 0], (2 * half[0], 1.6 * half[1], .01))
        framings = {"he": {"target": "he", "fill": {"w": .70}, "place": [.64, .53], "from": {"side": 11, "above": 7}, "lens": 38, "bleeds": True},
                    "nearer": {"target": "he", "fill": {"w": .84}, "place": [.635, .54], "from": {"side": 10, "above": 7}, "lens": 38, "bleeds": True}}
        p = Plan(self.NAME, self.FROM, self.TO, [he], framings, "he", creep=0, dives=("he",))
        return p.go("nearer", self.FROM, self.TO + 1.0, curve="smooth", lead=0, settle=0)               # it is still on its way when the lights go

    def said(self, t):
        return super().said(t) if t < self.DARK else None                       # his name goes with the lights

    def quads(self, t):
        if t >= self.DARK:
            return []
        w, h = USED[2] - USED[0], USED[3] - USED[1]
        c, R, half = self.at_("screen", SIGN)
        return [Q("blank", *self.at_("screen", (-.3 * w, 0, 1.3 * w, h)), glow=.40, tint=(1.2, 1.28, .80)), Q("sign", c + [0, 0, .004], R, half, kind=5, glow=1.25),
                Q("man", *self.at_("man", FRONT), kind=5, glow=.36)]

    def at_(self, layer, part):
        c, half = self.put(layer, *part)
        return c, np.eye(3), half

    def lamps(self, t):
        if t >= self.DARK:
            return []
        c, half = self.put("man", *MAN)
        return [lamp(c + [.34, .40, .80], c + [.02, .16, 0], 9, 20, .05, np.array([1.0, .95, .88]) * .55)]

    def look(self, t):
        return {"amb": [.002 * (t < self.DARK), .0025 * (t < self.DARK), .004 * (t < self.DARK), .2], "desk": [-9, -99, 99, 3], "room": [1, 1, 1, .4], "edge": .85}

    def lens(self, t):
        return .0034
