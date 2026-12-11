"""Where v2_P6's camera stood, from the machine's corners in it: the machine becomes a box with its own photograph on it. And the key's outline.
Usage: python -I scripts/playstation-toys/solve.py .   Writes scenes/playstation-toys/{toy,key}.json. The box is 1 wide: x along its front, y to its back, z up."""
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Ro

R = Path(sys.argv[1]).resolve()
OUT = R / "scenes/playstation-toys"
C = np.array([800, 533.5])
OBS = {(0, 0, 1): (831, 771.5), (0, 0, 0): (829, 943.5), (0, 1, 1): (601, 691), (0, 1, 0): (601, 833), (1, 0, 1): (1261.5, 725.5), (1, 0, 0): (1256, 874), (1, 1, 1): (945, 663)}
K, O = np.array(list(OBS), float), np.array(list(OBS.values()), float)
cam = lambda p: (p[0], Ro.from_rotvec(p[1:4]).as_matrix(), p[4:7])


def proj(p, X):
    f, Rm, t = cam(p)
    Y = X @ Rm.T + t
    return C + f * Y[:, :2] / Y[:, 2:]


def res(p):
    w = np.where(K.sum(1) == 3, 0.3, 1.0)
    return ((proj(p, K * np.array([1, p[7], p[8]])) - O) * w[:, None]).ravel()


base = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
best = None
for f in (1200, 2000, 3000):
    for yaw in (-0.3, -0.6, -0.9):
        m = Ro.from_euler("x", -12, degrees=True).as_matrix() @ base @ Ro.from_euler("z", yaw).as_matrix()
        s = least_squares(res, np.r_[f, Ro.from_matrix(m).as_rotvec(), [0, 0.3, 2.5 * f / 1200], 1.0, 0.35], max_nfev=4000)
        if best is None or s.cost < best.cost:
            best = s
p = best.x
f, Rm, t = cam(p)
eye = -Rm.T @ t
d, h = p[7], p[8]
print("f %.0f  depth %.3f  height %.3f  eye %s  off by %s px" % (f, d, h, np.round(eye, 3), np.round(np.abs(res(p)).max(), 1)))
ray = lambda u: Rm.T @ np.array([(u[0] - C[0]) / f, (u[1] - C[1]) / f, 1.0])


def near(u, X):  # on the ray through a pixel, nearest to where the box has it
    r = ray(u)
    r = r / np.linalg.norm(r)
    return eye + r * np.dot(X - eye, r)


def hit(u, axis, at):
    r = ray(u)
    return eye + r * (at - eye[axis]) / r[axis]


V = {k: near(u, np.array(k, float) * [1, d, h]) for k, u in OBS.items()}
top = [V[0, 0, 1], V[0, 1, 1]] + [hit(u, 2, h) for u in ((640, 681), (705, 670), (917, 664), (952, 664.5), (1010, 675), (1152, 703), (1250, 721))] + [V[1, 0, 1]]
b = [hit(u, 2, h + 0.012) for u in ((705, 688), (918, 675.6))]
n = np.cross(b[1] - b[0], [0, 0, 1.0])
on = lambda u: (lambda r: eye + r * np.dot(b[0] - eye, n) / np.dot(r, n))(ray(u))
cart = [on(u) for u in ((703, 690), (920, 678), (920, 591), (703, 596))]
L = lambda a: [[round(float(v), 5) for v in x] for x in a]
data = dict(
    f=float(f), c=C.tolist(), R=np.round(Rm, 6).tolist(), t=np.round(t, 6).tolist(), box=[590, 580, 1270, 956], size=[1, round(float(d), 4), round(float(h), 4)], eye=np.round(eye, 4).tolist(),
    top=L(top), left=L([V[0, 1, 1], V[0, 0, 1], V[0, 0, 0], V[0, 1, 0]]), front=L([V[0, 0, 1], V[1, 0, 1], V[1, 0, 0], V[0, 0, 0]]), cart=L(cart),
)
(OUT / "toy.json").write_text(json.dumps(data))
print("cart", np.round(cart, 3).tolist())
# the key: its outline as prep.py cuts it, turned level, 1 unit = the picture's height; x from the shaft's end, y up
src = (R / "scripts/playstation-toys/prep.py").read_text(encoding="utf-8")
KEY = eval(re.search(r"^KEY = (\[.*?\])\n", src, re.S | re.M).group(1))
pts = KEY
for _ in range(2):
    pts = [(u[0] * k + v[0] * (1 - k), u[1] * k + v[1] * (1 - k)) for u, v in zip(pts, pts[1:] + pts[:1]) for k in (0.75, 0.25)]
holes = [[(cx + r * np.cos(a), cy + r * np.sin(a)) for a in np.arange(6) * np.pi / 3 + 0.2] for cx, cy, r in ((1142, 277, 77), (1275, 1117, 82))]
a = -np.arctan2(710 - 765, 1110 - 60)
turn = lambda q: [[round(float((1110 + np.cos(a) * (x - 1110) - np.sin(a) * (y - 710) - 40) / 1440), 5), round(float((710 - (710 + np.sin(a) * (x - 1110) + np.cos(a) * (y - 710))) / 1440), 5)] for x, y in q]
(OUT / "key.json").write_text(json.dumps(dict(line=turn(pts), holes=[turn(q) for q in holes], wide=round(1600 / 1440, 5))))
print("key", len(pts), np.min(turn(pts), 0), np.max(turn(pts), 0))
