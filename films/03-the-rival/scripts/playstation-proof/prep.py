"""Act 1's pictures for the PlayStation proof act, cut from the full-size photos: the machine with an empty slot, the cartridge,
the booth, the press in front of it, the man, the pad, and the way their faces look, so the stage light can light them.
Usage: python -I scripts/playstation-proof/prep.py . [machine] [cart] [booth] [press] [man] [pad] [plug] [print]     (from the workspace root; all of them by default)
Writes public/img/psp/<name>.png and <name>_n.png (its faces: x right, y down, z to us, as a colour)."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ni

R = Path(sys.argv[1]).resolve()
ONLY = set(sys.argv[2:])
RAW, OUT = R / "Raw/photos/playstation", R / "public/img/psp"
OUT.mkdir(parents=True, exist_ok=True)
P5W = 1600  # the outlines below are traced on v2_P5 at this width
BOX = (480, 20, 1600, 1149)  # what of it is used
S = 2  # px a traced unit in the files

# ---------------------------------------------------------------------------------------------------------------- outlines
BACK = [(440, 285), (520, 254), (560, 242), (600, 229), (650, 215), (700, 202), (750, 189), (780, 184), (800, 182), (820, 184), (850, 191), (1000, 230), (1150, 269), (1310, 312), (1350, 323), (1400, 338), (1440, 346), (1451, 352), (1455, 362), (1458, 370), (1468, 367), (1500, 376), (1528, 384), (1541, 392), (1547, 403)]
BODY = BACK + [(1545, 420), (1530, 462), (1521, 500), (1508, 550), (1497, 600), (1482, 650), (1469, 681), (1450, 694), (1400, 749), (1350, 803), (1300, 857), (1250, 912), (1200, 968), (1150, 1027), (1100, 1087), (1054, 1140), (1030, 1170), (440, 1170)]
TOP_RIGHT = [(1547, 403), (1450, 489), (1400, 530), (1350, 573), (1300, 617), (1250, 661), (1200, 706), (1150, 751), (1100, 799), (1050, 847), (1000, 893), (965, 930), (935, 958), (905, 972), (870, 975)]
FRONT_TOP = [(870, 975), (775, 947), (600, 852), (440, 766)]  # where the top turns over into the front
SIDE = TOP_RIGHT[:-1] + [(895, 985), (905, 1060), (915, 1170), (1030, 1170), (1054, 1140), (1100, 1087), (1150, 1027), (1200, 968), (1250, 912), (1300, 857), (1350, 803), (1400, 749), (1450, 694), (1469, 681), (1482, 650), (1497, 600), (1508, 550), (1521, 500), (1530, 462), (1545, 420)]
TOP = BACK + TOP_RIGHT[1:] + FRONT_TOP[1:]
CART = [(842, 110), (843, 74), (851, 63), (866, 57), (884, 57), (948, 72), (955, 78), (1100, 108), (1192, 129), (1200, 135), (1216, 138), (1232, 137), (1318, 156), (1331, 162), (1337, 172), (1334, 195), (1328, 222), (1323, 256), (1316, 300), (1306, 350), (1300, 366), (1286, 374), (1268, 373), (1250, 367), (1050, 306), (838, 243)]
CART_TOP = [(843, 74), (851, 63), (866, 57), (884, 57), (948, 72), (955, 78), (1100, 108), (1192, 129), (1200, 135), (1216, 138), (1232, 137), (1318, 156), (1331, 162), (1337, 172), (1290, 176), (1212, 156), (1100, 131), (1000, 110), (900, 88)]
CART_END = [(1290, 176), (1337, 172), (1334, 195), (1328, 222), (1323, 256), (1316, 300), (1306, 350), (1300, 366), (1286, 374), (1292, 300), (1298, 240)]
LABEL = [(872, 102), (1000, 126), (1100, 150), (1236, 178), (1250, 188), (1251, 205), (1232, 330), (1222, 340), (1206, 338), (1050, 300), (880, 238), (866, 225), (866, 112)]
SLOT = [(868, 238), (878, 229), (1274, 347), (1266, 360)]

# the way the faces look: the camera looks 38 degrees down at them
UP = np.array([0.0, -0.79, 0.62])
RIGHT, NEAR = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.62, 0.79])
N_SIDE, N_FRONT, N_LABEL = 0.82 * RIGHT + 0.572 * NEAR, -0.681 * RIGHT + 0.732 * NEAR, -0.431 * RIGHT + 0.902 * NEAR


def cut_corners(p):
    a, b = np.array(p, float), np.roll(np.array(p, float), -1, 0)
    return [tuple(v) for v in np.stack([0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b], 1).reshape(-1, 2)]


def mask(pts, soft=0.0, box=BOX, s=S, ss=3):
    x0, y0, x1, y1 = box
    m = Image.new("L", (int((x1 - x0) * s * ss), int((y1 - y0) * s * ss)), 0)
    ImageDraw.Draw(m).polygon([((x - x0) * s * ss, (y - y0) * s * ss) for x, y in pts], fill=255)
    a = np.asarray(m.resize((int((x1 - x0) * s), int((y1 - y0) * s)), Image.BOX)).astype(np.float32) / 255
    return ni.gaussian_filter(a, soft * s) if soft else a


def polygon(size, pts):
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).polygon(pts, fill=255)
    return m


def softened(pts, sigma):
    """The outline as soft as the photo is there: sigma says how soft, in units, for a height."""
    a = mask(pts)
    h = a.shape[0]
    y = BOX[1] + (np.arange(h) + 0.5) / S
    want = sigma(y)
    steps = np.array([0.6, 1.5, 3, 5, 8])
    stack = [ni.gaussian_filter(a, s * S) for s in steps]
    at = np.interp(want, steps, np.arange(len(steps)))
    out = np.zeros_like(a)
    for i, q in enumerate(stack):
        out += q * np.clip(1 - np.abs(at - i), 0, 1)[:, None]
    return out


def outward(rgb, a, inner, s):
    """The colours well inside an outline carried out past it, so nothing of the old background is left in its soft edge."""
    keep = ni.binary_erosion(a > 0.995, iterations=max(1, int(inner * S))).astype(np.float32)
    out, w = rgb * keep[..., None], keep
    fill = np.zeros_like(rgb)
    left = np.ones_like(keep)
    for k in (s, 2 * s, 4 * s, 10 * s):
        kw = ni.gaussian_filter(w, k * S)
        kc = np.stack([ni.gaussian_filter(out[..., i], k * S) for i in range(3)], -1)
        use = np.clip((kw - 0.02) / 0.1, 0, 1) * left
        fill += (kc / np.maximum(kw, 1e-4)[..., None]) * use[..., None]
        left *= 1 - np.clip((kw - 0.02) / 0.1, 0, 1)
    m = ni.gaussian_filter(keep, 1.5 * S)
    m = np.clip(2 * m - 1, 0, 1)[..., None]
    return rgb * m + fill * (1 - m)


def normals(size, faces, soft):
    """faces: (mask, normal), later over earlier; rounded where they meet by `soft` units."""
    n = np.zeros((*size, 3), np.float32) + np.array([0, 0, 1], np.float32)
    for m, v in faces:
        n = n * (1 - m[..., None]) + np.asarray(v, np.float32) * m[..., None]
    n = np.stack([ni.gaussian_filter(n[..., i], soft * S) for i in range(3)], -1)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-4)


def save(name, rgb, a=None):
    rgb = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    im = Image.fromarray(rgb if a is None else np.dstack([rgb, (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)]))
    im.save(OUT / f"{name}.png", optimize=True)
    print(name, im.size)


# The printed name, traced in its own measure (1000 wide, 176 high): each letter's outline, and 1 for ink or 0 for a hole in it.
_t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
_round = lambda x, y, rx, ry, n: [(x + rx * np.sign(c) * abs(c) ** (2 / n), y + ry * np.sign(s) * abs(s) ** (2 / n)) for c, s in zip(np.cos(_t), np.sin(_t))]
NAME = [
    ([(180, 20), (184, 8), (199, 8), (199, 62), (181, 62), (172, 44), (150, 30), (110, 25), (80, 29), (67, 40), (74, 52), (104, 61), (152, 70), (197, 85), (219, 108), (217, 138), (197, 161), (160, 173), (110, 176), (72, 171), (42, 157), (36, 168), (20, 168), (20, 108), (38, 108), (47, 130), (72, 146), (110, 152), (144, 148), (157, 136), (150, 123), (120, 114), (70, 104), (24, 90), (4, 66), (6, 38), (28, 14), (64, 3), (110, 0), (150, 6)], 1),
    (_round(370, 88, 128, 90, 2.3), 1),
    (_round(370, 88, 64, 64, 2.2), 0),
    ([(512, 6), (600, 6), (702, 102), (702, 28), (668, 28), (668, 6), (756, 6), (756, 28), (722, 28), (722, 170), (688, 170), (562, 52), (562, 148), (596, 148), (596, 170), (508, 170), (508, 148), (542, 148), (542, 28), (512, 28)], 1),
    ([(756, 6), (880, 6), (880, 28), (852, 28), (893, 82), (934, 28), (906, 28), (906, 6), (1000, 6), (1000, 28), (966, 28), (912, 98), (912, 148), (946, 148), (946, 170), (814, 170), (814, 148), (848, 148), (848, 98), (790, 28), (756, 28)], 1),
]
# Where it lies on the deck, units: its corner, its 1000 along, its 176 down. Fitted to the photo: blurred as the lens blurs it there,
# this is the print the photo shows.
NAME_AT = np.array([(799.97, 357.74), (138.23, 46.69), (-13.19, 8.34)])


def name(shape, k, x0, y0):
    """The printed name as it lies in the photo (its px, k to a unit, from x0, y0): 1 is solid ink."""
    q = 4
    m = Image.new("L", (shape[1] * q, shape[0] * q), 0)
    d = ImageDraw.Draw(m)
    for pts, ink in NAME:
        at = [(NAME_AT[0] + x / 1000 * NAME_AT[1] + y / 176 * NAME_AT[2]) * k - (x0, y0) for x, y in pts]
        d.polygon([tuple(v * q) for v in at], fill=255 * ink)
    return ni.gaussian_filter(np.asarray(m.resize(shape[::-1], Image.BOX)).astype(np.float32) / 255, 0.9)


def crop5():
    im = Image.open(RAW / "v2_P5.jpg").convert("RGB")
    k = im.width / P5W
    a = np.asarray(im).astype(np.float32) / 255
    # the printed name is out of focus and pale: taken off the deck, and printed again in the same place, sharp
    x0, y0, x1, y1 = [int(v * k) for v in (745, 318, 985, 450)]
    r = a[y0:y1, x0:x1].copy()
    paper = np.stack([ni.gaussian_filter(ni.grey_closing(ni.gaussian_filter(r[..., i], 3), size=(61, 61)), 22) for i in range(3)], -1)
    paper += ni.gaussian_filter(np.random.default_rng(3).normal(0, 0.035, paper.shape[:2]), 1.2)[..., None]  # the photo's grain
    print1 = name(r.shape[:2], k, x0, y0)
    pts = [(770, 345), (800, 340), (960, 385), (950, 430), (900, 425), (775, 385)]
    m = Image.new("L", r.shape[1::-1], 0)
    ImageDraw.Draw(m).polygon([(x * k - x0, y * k - y0) for x, y in pts], fill=255)
    inside = ni.gaussian_filter(np.asarray(m).astype(np.float32) / 255, 8)
    dark = np.array([0.20, 0.17, 0.16], np.float32)
    new = paper * (1 - 0.94 * print1[..., None]) + dark * paper * 0.94 * print1[..., None]
    a[y0:y1, x0:x1] = r * (1 - inside[..., None]) + new * inside[..., None]
    bx = [int(round(v * k)) for v in BOX]
    im = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)).crop(bx)
    return np.asarray(im.resize(((BOX[2] - BOX[0]) * S, (BOX[3] - BOX[1]) * S), Image.LANCZOS)).astype(np.float32) / 255


def machine(rgb):
    a = softened(BODY, lambda y: np.clip(1.0 + (640 - y) / 450 * 6.5, 1.0, 7.5))
    # behind the cartridge: the deck's own colours, and the slot it goes into
    hole = np.clip(1.6 * ni.gaussian_filter(ni.binary_dilation(mask(CART) > 0.5, iterations=12 * S).astype(np.float32), 3 * S), 0, 1)
    deck = np.clip(mask(TOP) - (hole > 0.02), 0, 1)
    w = ni.gaussian_filter(deck, 45 * S)
    fill = np.stack([ni.gaussian_filter(rgb[..., i] * deck, 45 * S) for i in range(3)], -1) / np.maximum(w, 1e-3)[..., None]
    rgb = rgb * (1 - hole[..., None]) + fill * hole[..., None]
    slot = mask(SLOT, 1.2)
    rgb = rgb * (1 - 0.95 * slot[..., None])
    rgb = outward(rgb, np.maximum(mask(BODY), 0), 7, 5)
    h, w_ = a.shape
    front = [(440, 766), *reversed(FRONT_TOP[:-1]), (895, 985), (905, 1060), (915, 1170), (440, 1170)]
    n = normals((h, w_), [(np.ones((h, w_), np.float32), UP), (mask(SIDE), N_SIDE), (mask(front), N_FRONT)], 4.5)
    save("machine", rgb, a)
    save("machine_n", n * 0.5 + 0.5)
    # the deck in front of the slot by itself: the cartridge goes down behind it
    y, x = np.mgrid[0:h, 0:w_]
    x, y = x / S + BOX[0], y / S + BOX[1]
    under = np.clip((y - foot(x)) / 1.6 + 0.5, 0, 1) * np.clip((x - 806) / 14, 0, 1) * np.clip((1372 - x) / 14, 0, 1) * np.clip((foot(x) + 120 - y) / 30, 0, 1)
    b = (slice(int((200 - BOX[1]) * S), int((520 - BOX[1]) * S)), slice(int((800 - BOX[0]) * S), int((1380 - BOX[0]) * S)))
    save("lip", rgb[b], (a * under)[b])
    save("lip_n", (n * 0.5 + 0.5)[b])


def foot(x):
    """how far down the cartridge goes, at each place along the slot: units"""
    return np.interp(x, [800, 838, 1050, 1250, 1286, 1300, 1318, 1380], [232, 243, 306, 367, 374, 366, 352, 340])


# The cartridge's sharp face, from v2_P6 (px of it at 1600 wide), fitted on to v2_P5: the corners of its label in both, the second found by
# laying the one over the other until they agreed. Its ribbed end is the other end in v2_P6, turned round: the first and the last rib.
FACE6 = [(737.4, 610.4), (906.4, 603.4), (906.4, 672.0), (737.4, 680.0)]
FACE5 = [(866.86, 99.06), (1256.86, 186.44), (1225.9, 357.3), (859.9, 237.88)]
RIBS6 = [(722.0, 615.6), (705.6, 615.0), (705.6, 645.6), (722.0, 646.0)]
RIBS5 = [(1288.0, 198.0), (1324.0, 200.0), (1313.0, 277.6), (1275.4, 274.0)]
DEEP = 62.0  # units of it that go into the slot


def homography(a, b):
    """the one that takes the four points a to b"""
    rows, rhs = [], []
    for (x, y), (u, v) in zip(a, b):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        rhs += [u, v]
    return np.append(np.linalg.solve(np.array(rows, float), np.array(rhs, float)), 1).reshape(3, 3)


def cart(rgb):
    h, w = rgb.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    x, y = x / S + BOX[0], y / S + BOX[1]
    im = np.asarray(Image.open(RAW / "v2_P6.jpg").convert("RGB")).astype(np.float32) / 255
    k6 = im.shape[1] / P5W
    im = im * np.array([0.80, 0.83, 0.90], np.float32)  # a warmer room than v2_P5's, and a lighter one

    def to6(a5, a6, x, y):
        q = homography(a5, a6) @ np.stack([x.ravel(), y.ravel(), np.ones(x.size)])
        return (q[0] / q[2]).reshape(x.shape), (q[1] / q[2]).reshape(x.shape)

    at6 = lambda u, v: np.stack([ni.map_coordinates(im[..., i], [v * k6, u * k6], order=1, mode="nearest") for i in range(3)], -1)
    u, v = to6(FACE5, FACE6, x, y)
    face = at6(u, v)
    plain = lambda q: np.stack([ni.gaussian_filter(q[..., i], 14 * S) for i in range(3)], -1)
    rng = np.random.default_rng(6)
    grain = ni.gaussian_filter(rng.normal(0, 1, (h, w)), 0.8)
    grain *= 0.016 / grain.std()
    # its plastic, under the label where the photo shows a strip of it, and from there on down: the strip's own colours and its two seams
    foot6 = np.interp(u, [705, 737, 906, 918], [686.2, 685.2, 677.0, 676.4])  # where the deck starts in v2_P6
    strip = np.mean([at6(u, foot6 - d) for d in np.linspace(1.6, 3.6, 6)], 0) + grain[..., None]
    below = np.clip((v - (foot6 - 2.6)) / 0.8, 0, 1)
    face = face * (1 - below[..., None]) + strip * below[..., None]
    # its ribbed end
    ru, rv = to6(RIBS5, RIBS6, x, y)
    end = at6(np.clip(ru, 706.4, 734), np.clip(rv, 603, 684.5))
    line = lambda y: np.interp(y, [150, 190, 270, 374, 440], [1277, 1274, 1262, 1249, 1240])  # where the face turns into it
    turn = np.clip((x - line(y) + 5) / 10, 0, 1)
    mid = (np.abs(x - line(y)) < 4) & (y > 190) & (y < 340)
    end = end * (face[mid].mean(0) / end[mid].mean(0))
    out = face * (1 - turn[..., None]) + end * turn[..., None]
    # its top: in v2_P5 somebody has signed it, so only its light and shade come from there, and the plastic from the face
    top = mask(CART_TOP, 0.8)
    lum = rgb.mean(-1)
    clean = ni.gaussian_filter(ni.grey_closing(ni.gaussian_filter(lum, 2), size=(5, 70)), (3, 24))
    own = mask(CART_TOP) > 0.9
    shell = np.median(strip[(u > 745) & (u < 900) & (below > 0.9)], 0)
    shade = np.clip(clean / np.median(clean[own]), 0.6, 1.35)
    lid = shell * 1.04 * shade[..., None] + grain[..., None]
    for a, b in (((897, 89), (911, 60)), ((1217, 157), (1228, 136))):  # the seams come up over it from the face
        d = np.abs((x - a[0]) * (b[1] - a[1]) - (y - a[1]) * (b[0] - a[0])) / np.hypot(b[0] - a[0], b[1] - a[1])
        lid = lid * (1 - 0.6 * np.exp(-((d / 0.9) ** 2)))[..., None]
    edge = np.interp(x, [843, 900, 1000, 1100, 1212, 1290, 1337], [80, 88, 110, 131, 156, 176, 178])  # where it turns over into the face: the plastic is worn there
    out = out * (1 - top[..., None]) + lid * top[..., None]
    out = out * (1 + 0.16 * np.exp(-(((y - edge - 1.5) / 2.2) ** 2)))[..., None]
    # the part of it that goes into the slot
    f = foot(x)
    down = y - f
    a = mask(CART, 0.9)
    low = np.clip((DEEP - down) / 2 + 0.5, 0, 1) * (down > -8) * np.clip((x - (838.2 - 0.05 * down)) / 1.6 + 0.5, 0, 1) * np.clip((1302 - 0.18 * down - x) / 1.6 + 0.5, 0, 1)
    a = np.maximum(a, low)
    out = out * np.interp(down, [-40, DEEP - 7, DEEP - 3, DEEP], [1, 0.94, 0.7, 0.4])[..., None]
    out = np.stack([ni.gaussian_filter(out[..., i], 0.45 * S) for i in range(3)], -1)  # as soft as the machine is where the cartridge stands, with its name printed again
    n = normals((h, w), [(np.ones((h, w), np.float32), N_LABEL), (np.clip(turn, 0, 1) * (1 - top), N_SIDE), (mask(CART_TOP), UP)], 1.6)
    b = (slice(int((30 - BOX[1]) * S), int((440 - BOX[1]) * S)), slice(int((800 - BOX[0]) * S), int((1380 - BOX[0]) * S)))
    save("cart", out[b], a[b])
    save("cart_n", (n * 0.5 + 0.5)[b])


# ---------------------------------------------------------------------------------------------------------------- the booth
# v2_P6 at 1600 wide: its own table, monitor, machine and pads. The room is out of it, and so is what was on the table's right end (a machine from 1994)
BOOTH = (40, -4, 1440, 1180)
MONITOR = [(259, 90), (313, -4), (923, -4), (930.5, 478), (272, 483)]
MONITOR_SIDE = [(258, 90), (312, -4), (358, -4), (388, 482), (272, 484)]
SCREEN = [(430, 18), (560, 14), (700, 28), (800, 52), (862, 78), (870, 230), (867, 388), (700, 387), (560, 384), (434, 378)]
BOX6 = [(143, 484), (1013, 486), (1013, 508), (992, 512), (984, 690), (602, 700), (601, 792), (341, 819), (339, 833), (286, 840), (215, 845), (192, 832), (180, 770), (140, 745), (126, 563), (143, 512)]
UNIT = [(602, 690), (640, 682), (703, 676), (703, 602), (712, 598), (912, 593), (917, 600), (918, 668), (1000, 676), (1130, 706), (1256, 741), (1258, 800), (1250, 862), (1234, 888), (1130, 908), (1020, 920), (850, 948), (828, 948), (604, 832)]
UNIT_TOP = [(602, 690), (640, 682), (703, 676), (918, 668), (1000, 676), (1130, 706), (1258, 738), (860, 772), (832, 771)]
UNIT_SIDE = [(600, 689), (832, 771), (828, 950), (602, 834)]
PAD6 = cut_corners(cut_corners([(376, 968), (386, 944), (410, 930), (470, 915), (560, 897), (640, 893), (700, 893), (745, 906), (760, 930), (760, 962), (742, 985), (700, 1003), (600, 1035), (500, 1054), (430, 1056), (392, 1044), (378, 1020)]))
CART6 = [(176, 898), (200, 880), (440, 850), (470, 852), (528, 892), (530, 925), (498, 935), (215, 977), (205, 972), (180, 925)]


def back_edge(x):
    return 765 - 0.089 * x


def front_edge(x):
    return 1060 - 0.194 * (x - 560)


def under_edge(x):
    return 1003 - 0.217 * (x - 1135)


TABLE = [(0, back_edge(0)), (1600, back_edge(1600)), (1600, front_edge(1600)), (0, front_edge(0))]
SLAB = [(0, back_edge(0)), (1600, back_edge(1600)), (1600, under_edge(1600)), (0, under_edge(0))]
FRONT = [(0, front_edge(0)), (1600, front_edge(1600)), (1600, under_edge(1600)), (0, under_edge(0))]
GONE = ([(985, 600), (1600, 560), (1600, 884), (1262, 910), (1236, 892), (1200, 880), (985, 676)], [(50, 750), (178, 750), (186, 862), (50, 866)])  # the other machine and its pad; an adapter


def booth():
    k, s = 3.6, 1.6
    im = Image.open(RAW / "v2_P6.jpg").convert("RGB")
    x0, y0, x1, y1 = BOOTH
    size = (int((x1 - x0) * s), int((y1 - y0) * s))
    r = np.asarray(im.transform(size, Image.AFFINE, (k / s, 0, x0 * k, 0, k / s, y0 * k), Image.BICUBIC)).astype(np.float32) / 255
    h, w = r.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    x, y = x / s + x0, y / s + y0
    r = np.where((y > 1064)[..., None], r[int((1064 - y0) * s)][None], r)  # the photo ends there: the table and the cords go on down
    m = lambda p, soft=0.7: np.clip(mask(p, 0, BOOTH, s), 0, 1) if not soft else ni.gaussian_filter(mask(p, 0, BOOTH, s), soft * s)
    over = lambda a, c, t: a * (1 - t[..., None]) + c * t[..., None]
    unit = m(UNIT, 0.8)

    # the table, with what's gone painted over as bare table: its own colour, with the light of the room on it as the photo has it
    own = (m(TABLE, 0) > 0.5) & (m(UNIT, 14) < 0.02) & (m(BOX6, 10) < 0.02) & (m(PAD6, 14) < 0.02) & (m(CART6, 10) < 0.02) & (y > 4 + back_edge(x)) & (y < front_edge(x) - 10)
    for p in GONE:
        own &= m(p, 3) < 0.01
    own &= r.min(-1) > 0.6
    wide = lambda v: ni.gaussian_filter(v, 60 * s)
    weight = wide(own.astype(np.float32))
    bare = np.stack([wide(r[..., i] * own) for i in range(3)], -1) / np.maximum(weight, 1e-4)[..., None]
    bare = np.where((weight > 1e-3)[..., None], bare, np.median(r[own], 0)) + np.random.default_rng(5).normal(0, 0.006, (h, w, 1))
    table = r.copy()
    for p in GONE:
        table = over(table, bare, m(p, 1.2) * m(TABLE, 0.8) * (1 - unit))
    front = np.median(r[own], 0) * np.array([0.8, 0.76, 0.7])
    table = over(table, front, m([(1380, 820), (1460, 820), (1460, 1180), (1380, 1180)], 2) * m(FRONT, 1))  # a third cord
    table = over(table, front * (table.mean(-1, keepdims=True) > 0.4) + table * (table.mean(-1, keepdims=True) <= 0.4), m(FRONT, 1.2) * np.clip((760 - x) / 120, 0, 1) * np.clip((y - 1030) / 20, 0, 1))
    a = np.maximum(m(SLAB, 1), np.maximum(unit, m(PAD6, 1.4)))
    a = np.maximum(a * (1 - m(BOX6, 0.8) * (1 - unit)), unit)
    save("booth", table, a)

    # what stands behind the machine: the monitor, and the clear box under it, which is in the dark
    back = r * 0.8 + 0.2 * r.mean(-1, keepdims=True)
    box = 0.42 * np.clip(r.mean(-1, keepdims=True) - 0.22, 0, 1) ** 1.35 * np.array([1.0, 0.95, 0.88])
    back = over(back, box, np.clip(m(BOX6, 1) + unit, 0, 1) * (1 - m(MONITOR, 0.7)))
    glass = m(SCREEN, 1.6)
    back = over(back, np.zeros(3), glass)
    ab = np.clip(np.maximum(m(MONITOR, 0.8), m(BOX6, 1.2)), 0, 1) * np.clip((y - y0) / 8, 0, 1)
    save("booth_back", back, ab)

    def faces(name, things):
        n = np.zeros((h, w, 3), np.float32) + np.array([0.0, 0.1, 0.99], np.float32)
        for p, front, sides, turn in things:
            f = np.zeros_like(n) + np.asarray(front, np.float32)
            for q, v in sides:
                f[m(q, 0) > 0.5] = v
            away, (iy, ix) = ni.distance_transform_edt(m(p, 0) <= 0.5, return_indices=True)
            f = f[iy, ix]  # a little past its outline every pixel looks as the nearest one on it does
            if turn:
                f = np.stack([ni.gaussian_filter(f[..., i], turn * s) for i in range(3)], -1)
            n[away < 1.3 * s] = f[away < 1.3 * s]
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        save(name, n * 0.5 + 0.5)

    flat = (0, -0.93, 0.37)
    faces("booth_n", ((SLAB, (0.15, 0.1, 0.98), ((TABLE, flat),), 1.2), (CART6, (0, -0.6, 0.8), (), 3), (UNIT, (0.35, 0.1, 0.93), ((UNIT_SIDE, (-0.8, 0.1, 0.6)), (UNIT_TOP, flat)), 1.5), (PAD6, (0, -0.75, 0.66), (), 3)))
    faces("booth_back_n", ((MONITOR, (0.1, 0.05, 0.99), ((MONITOR_SIDE, (-0.85, 0, 0.52)),), 1.5),))
    # the picture on its screen, out of focus; alpha is the glass
    ys, xs = np.nonzero(glass > 0.002)
    b = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    save("booth_screen", np.stack([ni.gaussian_filter(r[..., i], 5 * s) for i in range(3)], -1)[b], glass[b])
    print("screen box", b[1].start / s + x0, b[0].start / s + y0, (b[1].stop - b[1].start) / s, (b[0].stop - b[0].start) / s)


# ---------------------------------------------------------------------------------------------------------------- the press
# Two photographers in the pit of a congress hall, each cut out of v2_E1 by himself, as he was photographed. Their light isn't: the faces of every part of them
# (by its outline, rounded) go along, so what the lit table throws back falls on them in the scene. Outlines in px of his box at 1400 wide.
# box: where he is in v2_E1. off: what belongs to somebody else. dark: the same, but he'd have a hole in him. parts: what's round by itself, and how round (px).
PRESS = {
    "hero": dict(
        box=(1900, 1240, 3800, 2848), wide=1400, soft=4 * 1400 / 1250, turned=False,
        off=[[(938, 424), (951, 462), (957, 520), (966, 600), (1006, 668), (1052, 706), (1110, 760), (1165, 820), (1205, 880), (1245, 943), (1290, 1008), (1330, 1066), (1372, 1126), (1378, 1190), (1400, 1190), (1400, 420), (1010, 420), (960, 410)]],
        dark=[[(842, 652), (880, 640), (930, 704), (968, 776), (990, 850), (990, 900), (1020, 1010), (850, 985), (846, 900), (780, 818), (826, 760)]],
        parts=[
            ([(150, 180), (300, 170), (440, 200), (482, 212), (518, 240), (545, 280), (560, 316), (584, 338), (606, 372), (606, 600), (560, 720), (510, 752), (250, 720), (160, 420)], 190),  # head
            ([(590, 350), (640, 335), (760, 370), (850, 380), (850, 660), (590, 675)], 60),  # camera
            ([(430, 10), (700, 10), (700, 140), (640, 150), (650, 330), (606, 372), (584, 338), (560, 316), (545, 280), (518, 240), (482, 212), (440, 190)], 46),  # flashgun
            ([(672, 344), (770, 260), (800, 190), (930, 80), (1140, 80), (1140, 300), (960, 410), (915, 420), (890, 365), (840, 336), (760, 372)], 130),  # lens
            ([(662, 440), (700, 444), (760, 492), (800, 486), (850, 440), (840, 390), (770, 366), (800, 330), (890, 330), (960, 430), (976, 600), (1400, 1040), (1400, 1190), (1135, 1190), (1128, 1060), (1070, 1030), (1000, 870), (870, 636), (780, 560), (740, 520)], 62),  # hand and arm
        ],
    ),
    "second": dict(
        box=(360, 1000, 2330, 2848), wide=900, soft=9 * 900 / 640, turned=True,
        off=[[(480, 60), (528, 112), (575, 160), (600, 215), (614, 264), (640, 234), (690, 221), (735, 228), (775, 254), (880, 203), (960, 163), (1012, 140), (1034, 116), (1066, 100), (1068, 70), (1096, 66), (1120, 88), (1180, 62), (1240, 46), (1300, 10), (1400, -5), (480, -5)]],
        dark=[[(700, 790), (830, 640), (960, 520), (1030, 560), (1090, 700), (1050, 750), (960, 800), (820, 820), (800, 910)]],
        parts=[
            ([(110, 60), (500, 60), (600, 215), (640, 380), (560, 560), (440, 620), (160, 560)], 190),
            ([(600, 220), (780, 230), (880, 330), (880, 440), (760, 560), (600, 500)], 60),
            ([(775, 254), (1040, 110), (1240, 40), (1380, 100), (1360, 260), (1100, 345), (950, 385), (900, 330), (840, 290)], 110),
            ([(690, 340), (780, 400), (860, 290), (980, 410), (1000, 820), (820, 830), (800, 560)], 70),
        ],
    ),
}
MATTES = R / "playstation-proof/data/press"  # cut once, by the same model as every other cutout


def press():
    photo = Image.open(RAW / "v2_E1.jpg").convert("RGB")
    session = None
    for name, who in PRESS.items():
        im = photo.crop(who["box"])
        cut = MATTES / f"{name}.png"
        if not cut.exists():
            from rembg import new_session, remove

            session = session or new_session("birefnet-general")
            MATTES.mkdir(parents=True, exist_ok=True)
            remove(im, session=session, only_mask=True).save(cut)
        w = who["wide"]
        h, k = round(im.height * w / im.width), w / 1400
        draw = lambda pts: np.asarray(polygon((2 * w, 2 * h), [(2 * k * x, 2 * k * y) for x, y in pts]).resize((w, h), Image.BOX)).astype(np.float32) / 255
        c = (np.asarray(im.resize((w, h), Image.LANCZOS)).astype(np.float32) / 255) ** 2.2
        a = np.asarray(Image.open(cut).convert("L").resize((w, h), Image.LANCZOS)).astype(np.float32) / 255
        for pts in who["off"]:
            a = a * (1 - draw(pts))
        # his own colours, a little less of them, and nothing on him is white: lenses and cloth go to a dark grey
        lum = c @ np.array([0.3, 0.59, 0.11], np.float32)
        white = np.clip((lum - 0.2) / 0.25, 0, 1) * np.clip(1 - (c.max(-1) - c.min(-1)) / 0.26, 0, 1)
        white = ni.gaussian_filter(white, 2.5 * k)[..., None]
        c = (0.7 * c + 0.3 * lum[..., None]) * (1 - white * (1 - 0.11 / np.maximum(lum, 0.11)[..., None]))
        for pts in who["dark"]:
            c = c * (1 - 0.9 * ni.gaussian_filter(draw(pts), 3 * k))[..., None]
        # a thin line along the edges that look to the table, where the light comes round them
        gy, gx = np.gradient(ni.gaussian_filter(np.pad(a, ((60, 0), (60, 60))), 5 * k)[60:, 60:-60])
        to = np.clip((-0.55 * gx + 0.83 * gy) / (np.hypot(gx, gy) + 1e-4), 0, 1)
        c = c + (0.3 * to**1.5 * np.exp(-((ni.distance_transform_edt(a > 0.5) / (6 * k)) ** 2)))[..., None]
        # which way each part of him looks: round by its outline
        faces = np.zeros((h, w, 3), np.float32)
        left = a > 0.5
        for pts, r in who["parts"][::-1] + [([(0, 0), (1400, 0), (1400, 1400), (0, 1400)], 150)]:
            m = (draw(pts) > 0.5) & left
            left = left & ~m
            d = np.minimum(ni.distance_transform_edt(np.pad(m, ((1, 0), (1, 1))))[1:, 1:-1] / (r * k), 1)
            z = ni.gaussian_filter(np.sqrt(1 - (1 - d) ** 2) * r * k, 2.5 * k)
            gy, gx = np.gradient(z)
            n = np.stack([-0.5 * gx, -0.5 * gy, np.ones_like(z)], -1)  # less round than they are: no shadow falls across him
            faces[m] = (n / np.linalg.norm(n, axis=-1, keepdims=True))[m]
        far = ni.distance_transform_edt(left | (a <= 0.5), return_indices=True)[1]
        faces = faces[far[0], far[1]]  # past his outline as at it
        # out of focus, as far as he is from the machine: it runs past his edge, not past the photo's
        pad, soft = 40, who["soft"]
        pre = np.pad(np.concatenate([c * a[..., None], a[..., None]], -1), ((pad, 0), (pad, pad), (0, 0)))
        pre = np.stack([ni.gaussian_filter(pre[..., i], soft, mode="nearest") for i in range(4)], -1)
        faces = np.pad(faces, ((pad, 0), (pad, pad), (0, 0)), mode="edge")
        faces = np.stack([ni.gaussian_filter(faces[..., i], 13 * k) for i in range(3)], -1)
        if who["turned"]:
            pre, faces = pre[:, ::-1], faces[:, ::-1] * np.array([-1, 1, 1])
        save(f"press_{name}", np.clip(pre[..., :3] / np.maximum(pre[..., 3:], 1e-3), 0, 1) ** (1 / 2.2), pre[..., 3])
        save(f"press_{name}_n", faces / np.maximum(np.linalg.norm(faces, axis=-1, keepdims=True), 1e-3) * 0.5 + 0.5)
    # the hall behind: the far end of the same photo, so far out of focus that only its lights are left
    im = Image.open(RAW / "v2_E1.jpg").convert("RGB")
    k = im.width / 1600
    far = im.crop([int(v * k) for v in (280, 0, 1600, 430)]).resize((660, 215), Image.LANCZOS)
    far = np.asarray(far).astype(np.float32) / 255
    far = np.stack([ni.gaussian_filter(far[..., i] ** 2.2, 9) for i in range(3)], -1) ** (1 / 2.2)
    e = lambda v, lo, hi: np.clip((v - lo) / (hi - lo), 0, 1)
    yy, xx = np.mgrid[0:215, 0:660]
    save("press_hall", far, e(xx, 0, 110) * e(660 - xx, 0, 110) * e(yy, 0, 60) * e(215 - yy, 0, 70))


def man():
    """He was photographed against the light, in black and white: his back brought up a little, and what stood in the way taken out."""
    im = Image.open(R / "public/img/ps/C3_subj.png")
    q = np.asarray(im).astype(np.float32) / 255
    g, a = q[..., :3].mean(-1), q[..., 3]
    soft = ni.gaussian_filter(g, 1.1)
    g = np.where(g < 0.12, soft, g)  # the film's grain in his shirt, half of it
    g = 1 - np.exp(-2.4 * np.clip(g - 0.018, 0, 1) ** 1.0)  # his edge and his back brought up; what was black is black
    h, w = g.shape
    shape = lambda pts, soft: ni.gaussian_filter(np.asarray(polygon((w, h), pts)).astype(np.float32) / 255, soft)
    # a music stand behind his arm
    a = a * (1 - shape([(1286, 1400), (1286, 1413), (1297, 1435), (1310, 1460), (1324, 1485), (1338, 1509), (1349, 1523), (1357, 1531), (1376, 1552), (1450, 1552), (1450, 1400)], 0.9))
    # a drum stood in front of him from the waist down: his trousers go on, black, and the hem of his shirt turns into them
    legs = shape([(628, 2262), (700, 2235), (860, 2170), (1010, 2092), (1120, 2060), (1204, 2040), (1208, 2120), (1196, 2260), (1178, 2600), (1160, 3010), (588, 3010), (594, 2760), (612, 2420)], 3)
    g = g * (1 - ni.gaussian_filter(legs, 16)) * (1 - legs)
    a = np.maximum(a, legs)
    # two glints behind his ears look like eyes from here
    glints = shape([(728, 1044), (800, 1044), (800, 1068), (728, 1068)], 5) + shape([(896, 1030), (990, 1030), (990, 1070), (896, 1070)], 5)
    g = np.minimum(g, g * (1 - glints) + glints * np.minimum(ni.gaussian_filter(ni.grey_opening(soft, size=(31, 31)), 5), 0.05))
    # what he held up in his other hand is gone with the floor it stood on: from the elbow on, that arm is out of the light
    y, x = np.mgrid[0:h, 0:w]
    out = np.clip((x + 0.25 * (y - 1650) - 1180) / 180, 0, 1) * (x > 1200)
    out = out * out * (3 - 2 * out)
    g = g * (1 - out) ** 1.5
    a = a * (1 - out)
    save("man", np.repeat(g[..., None], 3, -1), a)
    # only the light along the top of him, for while the hall is dark: what's bright in the photo and close to his outline
    ease = lambda v, lo, hi: (lambda k: k * k * (3 - 2 * k))(np.clip((v - lo) / (hi - lo), 0, 1))
    rim = ease(ni.gaussian_filter(g, 1.5), 0.3, 0.75) * np.exp(-((ni.distance_transform_edt(a > 0.5) / 24) ** 2)) * (1 - ease(y, 1250, 1750))
    save("man_rim", np.ones((h, w, 3)), a * rim)


def pad():
    """Nintendo's pad: rounded at its rim, as its faces go."""
    im = Image.open(R / "public/img/ps/v2_S3.png")
    q = np.asarray(im).astype(np.float32) / 255
    a = q[..., 3].copy()
    h, w = a.shape
    body = ni.binary_opening(a > 0.5, iterations=34)  # without its cord
    d = np.minimum(ni.distance_transform_edt(ni.binary_fill_holes(body)), 46) / 46
    up = ni.gaussian_filter(np.sqrt(np.clip(1 - (1 - d) ** 2, 0, 1)) * 46, 5)
    lum = ni.gaussian_filter(q[..., :3].mean(-1) * a, 2.5)
    z = up + 5 * lum  # its buttons and its cross stand out of it, or are let in
    gy, gx = np.gradient(z)
    n = np.stack([-gx, -gy, np.ones_like(gx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    # its cord is a cord of ours
    y, x = np.mgrid[0:h, 0:w]
    a *= 1 - np.clip((x - 930) / 20, 0, 1) * np.clip((1130 - x) / 20, 0, 1) * (y < 0.232 * x - 28)
    rgb = q[..., :3].copy()
    e = ni.binary_erosion(a > 0.98, iterations=3).astype(np.float32)
    k = ni.gaussian_filter(e, 4)
    near = np.stack([ni.gaussian_filter(rgb[..., i] * e, 4) for i in range(3)], -1) / np.maximum(k, 1e-3)[..., None]
    rgb = np.where(((e < 0.5) & (k > 0.02))[..., None], near, rgb)
    save("pad", rgb, a)
    save("pad_n", n * 0.5 + 0.5)


# the plug in the prototype's left socket, traced on v2_P5 at full size: its shell, and the collar its cord comes out of (the cord is a cord of ours)
PLUG = [(543, 2750), (600, 2716), (700, 2665), (800, 2602), (873, 2561), (890, 2556), (905, 2560), (920, 2570), (1000, 2624), (1100, 2689), (1200, 2749), (1300, 2813), (1331, 2834), (1358, 2865), (1371, 2900), (1380, 2960), (1383, 2986), (1379, 3004), (1363, 3021), (1300, 3064), (1200, 3138), (1100, 3205), (1052, 3239), (1032, 3250), (1014, 3251), (995, 3245), (978, 3236), (900, 3184), (814, 3104), (787, 3116), (747, 3142), (707, 3166), (681, 3184), (665, 3188), (641, 3179), (620, 3162), (594, 3124), (568, 3080), (553, 3033), (560, 3007), (580, 2990), (603, 2977), (608, 2970), (580, 2950), (558, 2920), (541, 2887), (526, 2847), (518, 2807), (520, 2780), (530, 2761)]
PLUG_BOX = (500, 2540, 1400, 3270)


def plug():
    """The pad's plug, from the same photograph as the machine: black against a pale table, so it's lifted until its ridges show. A little warm:
    the desk's grade puts blue in its darks."""
    k = 0.6
    x0, y0, x1, y1 = PLUG_BOX
    size = (round((x1 - x0) * k), round((y1 - y0) * k))
    q = np.asarray(Image.open(RAW / "v2_P5.jpg").convert("RGB").crop(PLUG_BOX).resize(size, Image.LANCZOS)).astype(np.float32) / 255
    a = np.asarray(polygon((size[0] * 4, size[1] * 4), [((x - x0) * k * 4, (y - y0) * k * 4) for x, y in PLUG]).resize(size, Image.BOX)).astype(np.float32) / 255
    a = np.clip((ni.gaussian_filter(a, 1.1) - 0.2) / 0.7, 0, 1)  # a little inside its outline: the table's light comes round it
    lum = q.mean(-1, keepdims=True)
    e = ni.binary_erosion(a > 0.98, iterations=4).astype(np.float32)[..., None]
    soft = lambda v: np.stack([ni.gaussian_filter(v[..., i], 4) for i in range(v.shape[-1])], -1)
    lum = np.where(e > 0.5, lum, soft(lum * e) / np.maximum(soft(e), 1e-3))  # and its colour is from well inside it
    grain = lum - soft(lum)
    lum = np.maximum(lum - 0.6 * grain * (lum < 0.08), 0)
    out = 0.07 + 1.5 * np.clip(lum - 0.006, 0, 1) ** 0.68
    save("plug", out * np.array([1.22, 1.02, 0.74]), a)


def print_():
    """The photo that tears: data/print_raw.png is a still of PRINT_SHOT (machine.tsx) by itself, and goes on down into the dark, so the print is
    as tall as the frame."""
    a = np.asarray(Image.open(R / "playstation-proof/data/print_raw.png").convert("RGB")).astype(float)
    h = 1920
    out = np.zeros((h, a.shape[1], 3))
    src = a[204:1858]
    out[: len(src)] = src
    out[len(src) :] = src[-1][None]
    k = np.clip((1640 - np.arange(h)) / 320, 0, 1)
    k = (k * k * (3 - 2 * k))[:, None, None]
    out = out * k + np.array([5, 4, 3.0]) * (1 - k)
    Image.fromarray((out + 0.5).astype("uint8")).save(OUT / "print.png", optimize=True)


if __name__ == "__main__":
    want = lambda n: not ONLY or n in ONLY
    if want("machine") or want("cart"):
        p = crop5()
        if want("machine"):
            machine(p.copy())
        if want("cart"):
            cart(p.copy())
    if want("booth"):
        booth()
    if want("press"):
        press()
    if want("man"):
        man()
    if want("pad"):
        pad()
    if want("plug"):
        plug()
    if want("print"):
        print_()
