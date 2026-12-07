#!/usr/bin/env python3
"""Hear film 02's phone drop and glass shatter, made by the film's own sound code, on the film's own picture.

    python tools/synth_preview.py films/02-the-drop-test --demo-shatter [--material film] [--height-ft 5]
        [--thickness-mm 1.1] [--youngs E] [--density RHO] [--poisson NU] [--seed 0] [--out DIR]
        [--no-video] [--animatic] [--open]

It reads the film's sound/world.py with `ast`, takes out the definitions a drop needs (blow, glass, bits,
air, lets_go, CLACK, and anything they call) and runs them with the few helpers written below (n, noise,
band, ring, plate). So what plays is the film's own code. The glass's notes, GLASS, are worked out again
from your thickness and material, on the size of the glass read from stages/pieces.py.

With ffmpeg on the PATH, and the film's media/drop-shot-video.mp4 (its first 5 s, without sound) and
media/drop-shot.json (the second the claw lets go and the second the phone lands, read off its frames),
the sounds are laid on that picture: lets_go when the claw lets go, then blow, glass and bits when the
phone lands. It writes remix-<label>.wav (48 kHz, 16 bit, mono, as long as the stem) and remix-<label>.mp4
(the stem's video, copied, with the WAV as AAC). The picture is the film's own 5 ft drop whatever you pass:
the height changes only how hard the blow is. <label> names what you changed, joined by "-": the material
if not film, the height if not 5 ft, the thickness if given, the seed if not 0 (remix-10ft, remix-glass,
remix-glass-10ft); remix-film if nothing is changed.

--animatic also writes the physical timeline (let go at 0.3 s, then the fall's own time): drop-shatter.wav,
storyboard.png (six wireframe panels) and drop-shatter.mp4 (30 fps, the WAV muxed in). Without ffmpeg or
without the stem it writes drop-shatter.wav and storyboard.png, and says why. --no-video writes the WAV
only: on the stem's timeline if media/drop-shot.json is there, else on the physical one.

The same seed and parameters give the same WAV bytes. Needs numpy and Pillow. No network.
"""
import time

START = time.perf_counter()

import argparse
import ast
import builtins
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageFont, ImageDraw

RATE = 48000            # samples a second
G = 9.81                # m/s^2
FOOT = 0.3048           # m
LET_GO = 0.3            # s: when the claw lets go, on the physical timeline
NEEDED = ("blow", "glass", "bits", "air", "lets_go", "CLACK")
VAULT = pathlib.Path(__file__).resolve().parent.parent
STEM, STEM_JSON = "media/drop-shot-video.mp4", "media/drop-shot.json"
MATERIALS = {           # E Pa, rho kg/m^3, nu
    "film": (2.0e11, 7850.0, .30),          # the film's engine: glass and steel bend alike, both as stiff for their weight
    "glass": (7.0e10, 2500.0, .22),
    "steel": (2.0e11, 7850.0, .30),
    "concrete": (3.0e10, 2400.0, .20),
    "aluminium": (6.9e10, 2700.0, .33),
}


# ---- the helpers the film's sound code calls, written again here --------------------------------------------------

def n(seconds):
    """So many samples."""
    return round(seconds * RATE)


def noise(count, seed):
    return np.random.default_rng(seed).standard_normal(count)


def butter(order, lo, hi):
    """A digital Butterworth filter's zeros, poles and gain, designed as scipy.signal.butter designs it: the analog
    prototype, moved to its band with the edges prewarped, then the bilinear transform. Edges in Hz, None for none."""
    fs = 2.0                                                                      # scipy's working rate: edges as fractions of Nyquist
    warp = lambda f: 2 * fs * math.tan(math.pi * (f / (RATE / 2)) / fs)
    p = -np.exp(1j * math.pi * np.arange(-order + 1, order, 2) / (2 * order))    # the prototype's poles
    if lo and hi:
        w1, w2 = warp(lo), warp(hi)
        bw, wo = w2 - w1, math.sqrt(w1 * w2)
        p = p * bw / 2
        p = np.concatenate([p + np.sqrt(p * p - wo * wo), p - np.sqrt(p * p - wo * wo)])
        z, k = np.zeros(order), bw ** order
    elif lo:
        wo = warp(lo)
        z, k = np.zeros(order), float(np.real(1 / np.prod(-p)))
        p = wo / p
    else:
        wo = warp(hi)
        z, k = np.zeros(0), wo ** order
        p = p * wo
    zz = np.concatenate([(2 * fs + z) / (2 * fs - z), -np.ones(len(p) - len(z))])
    k = k * float(np.real(np.prod(2 * fs - z) / np.prod(2 * fs - p)))
    return zz, (2 * fs + p) / (2 * fs - p), k


IMPULSES = {}


def impulse(order, lo, hi):
    """The filter's impulse response, until it has fallen below 1e-20 of where it started."""
    key = (order, lo, hi)
    if key not in IMPULSES:
        z, p, k = butter(order, lo, hi)
        m = int(math.ceil(46 / -math.log(float(np.abs(p).max())))) + 32
        h = np.zeros(m, complex)
        h[0] = 1.0
        for q in z:
            h[1:] = h[1:] - q * h[:-1].copy()
        for q in p:
            for i in range(1, m):
                h[i] += q * h[i - 1]
        IMPULSES[key] = k * h.real
    return IMPULSES[key]


def band(x, lo, hi, order=2):
    """Butterworth: band-pass with both edges, high-pass with only `lo`, low-pass with only `hi`. Run as its impulse
    response, by FFT; it gives what scipy's butter and sosfilt give to within 1e-13 of the loudest sample."""
    h = impulse(order, lo, hi)[:len(x)]
    size = 1 << (len(x) + len(h) - 2).bit_length()
    return np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(h, size), size)[:len(x)]


def ring(freqs, lasts, gains, seconds, seed):
    """Struck modes: each a sine from a random phase that falls 60 dB in its own time `d`, cut off at 1.4 d."""
    t = np.arange(int(seconds * RATE)) / RATE
    rng = np.random.default_rng(seed)
    out = np.zeros(len(t))
    for f, d, g in zip(freqs, lasts, gains):
        k = min(len(t), int(1.4 * d * RATE) + 1)
        out[:k] += g * np.exp(-6.9 * t[:k] / d) * np.sin(2 * math.pi * f * t[:k] + rng.uniform(0, 2 * math.pi))
    return out * np.minimum(t / .0006, 1)


def plate(a, b, h, lo, hi, youngs=2.0e11, density=7850.0, poisson=0.3):
    """Kirchhoff thin plate, simply supported, a x b metres and h thick: its mode frequencies in Hz between lo and hi.
    f_mn = (pi / 2) h sqrt(E / (12 rho (1 - nu^2))) (m^2 / a^2 + n^2 / b^2), for m and n from 1 to 39."""
    c = math.pi / 2 * h * math.sqrt(youngs / (12 * density * (1 - poisson ** 2)))
    return sorted(f for m in range(1, 40) for k in range(1, 40) if lo < (f := c * (m * m / a / a + k * k / b / b)) < hi)


def struck(x, to_db):
    """Its loudest 50 ms brought to so many dB, as the film levels a blow."""
    k = RATE // 20
    return x * 10 ** (to_db / 20) / math.sqrt(np.convolve(x * x, np.ones(k) / k, "valid").max())


HELPERS = {"np": np, "n": n, "noise": noise, "band": band, "ring": ring, "plate": plate, "RATE": RATE}


# ---- reading the film ------------------------------------------------------------------------------------------------

def stop(message):
    print(f"synth_preview: {message}", file=sys.stderr)
    sys.exit(2)


def top_level(tree):
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            out[node.name] = node
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            out[node.targets[0].id] = node
    return out


def free_names(node):
    """Names a definition reads that it doesn't set itself."""
    loads, own = set(), set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            (loads if isinstance(sub.ctx, ast.Load) else own).add(sub.id)
        elif isinstance(sub, ast.arg):
            own.add(sub.arg)
    return loads - own


def film_code(world):
    """The film's own definitions for a drop, compiled from sound/world.py, and the GLASS line's arguments."""
    tree = ast.parse(world.read_text(encoding="utf-8"), filename=str(world))
    top = top_level(tree)
    if "GLASS" not in top:
        stop(f"{world} has no GLASS = plate(...) line: this tool knows film 02's sound/world.py")
    have = set(HELPERS) | {"GLASS"} | set(dir(builtins))
    want, todo = set(), list(NEEDED)
    while todo:
        name = todo.pop()
        if name in want:
            continue
        if name not in top:
            stop(f"{world} has no top-level {name}")
        want.add(name)
        for used in free_names(top[name]):
            if used in have:
                continue
            if used not in top:
                stop(f"{name} in {world.name} uses {used}, which this tool doesn't provide")
            todo.append(used)
    nodes = [node for node in tree.body if any(node is top.get(w) for w in want)]
    code = compile(ast.Module(body=nodes, type_ignores=[]), str(world), "exec")
    call = top["GLASS"].value
    if not (isinstance(call, ast.Call) and getattr(call.func, "id", None) == "plate" and len(call.args) == 4 and isinstance(call.args[0], ast.Starred)):
        stop(f"GLASS in {world.name} is not plate(*size, h, lo, hi)")
    h, lo, hi = (ast.literal_eval(a) for a in call.args[1:])
    lines = {w: top[w].lineno for w in sorted(want)}
    return code, (h, lo, hi), lines


def arith(node, env):
    """Numbers, tuples, names already read, indexing and + - * /: enough for the constants in pieces.py and drop.py."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, (ast.Tuple, ast.List)):
        return tuple(arith(e, env) for e in node.elts)
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.Subscript):
        return arith(node.value, env)[arith(node.slice, env)]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -arith(node.operand, env)
    if isinstance(node, ast.BinOp):
        a, b = arith(node.left, env), arith(node.right, env)
        return {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b, ast.Div: lambda: a / b}[type(node.op)]()
    if isinstance(node, ast.Call) and ast.unparse(node.func) in ("np.array", "numpy.array") and len(node.args) == 1:
        return arith(node.args[0], env)
    raise ValueError(ast.unparse(node))


def constants(path, names):
    """Top-level constants of a stage file, worked out without running it."""
    env = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
            continue
        t = node.targets[0]
        got = [t.id] if isinstance(t, ast.Name) else [e.id for e in t.elts] if isinstance(t, ast.Tuple) and all(isinstance(e, ast.Name) for e in t.elts) else []
        if not set(got) & set(names):
            continue
        try:
            v = arith(node.value, env)
        except (ValueError, KeyError, TypeError, IndexError):
            continue
        env.update({got[0]: v} if len(got) == 1 else dict(zip(got, v)))
    return env


def mp4_seconds(path):
    """How long an mp4 is, from its moov/mvhd box (standard library only); None if it can't be read."""
    try:
        with open(path, "rb") as f:
            end, at = os.fstat(f.fileno()).st_size, 0
            while at + 8 <= end:
                f.seek(at)
                size, kind = struct.unpack(">I4s", f.read(8))
                head = 8
                if size == 1:
                    size, head = struct.unpack(">Q", f.read(8))[0], 16
                elif size == 0:
                    size = end - at
                if size < head:
                    return None
                if kind == b"moov":
                    box, i = f.read(size - head), 0
                    while i + 12 <= len(box):
                        s, k = struct.unpack_from(">I4s", box, i)
                        if k == b"mvhd":
                            v1 = box[i + 8] == 1
                            scale, dur = struct.unpack_from(">IQ" if v1 else ">II", box, i + (28 if v1 else 20))
                            return dur / scale if scale else None
                        if s < 8:
                            return None
                        i += s
                    return None
                at += size
    except (OSError, struct.error):
        return None
    return None


def stem_clock(film):
    """The stem's own timeline, from media/drop-shot.json: when the claw lets go, when the phone lands, and its length
    (from the stem's mp4, or the json's "from" span if the mp4 isn't there)."""
    path = film / STEM_JSON
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
        let_go, hit = float(info["let_go"]), float(info["hit"])
    except (ValueError, KeyError, TypeError) as e:
        stop(f"{path} has no numeric let_go and hit ({e})")
    seconds = mp4_seconds(film / STEM) if (film / STEM).is_file() else None
    if seconds is None:
        m = re.search(r"(\d+):(\d+(?:\.\d+)?)\s+to\s+(\d+):(\d+(?:\.\d+)?)", str(info.get("from", "")))
        seconds = 60 * int(m[3]) + float(m[4]) - 60 * int(m[1]) - float(m[2]) if m else None
    if seconds is None or not 0 <= let_go < hit < seconds:
        stop(f"{path}: let go {let_go} s and hit {hit} s don't fall in order inside the stem ({seconds} s)")
    return let_go, hit, seconds


# ---- the storyboard --------------------------------------------------------------------------------------------------

def rot(axis, a):
    c, s = math.cos(a), math.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


class Scene:
    """A fixed camera on the drop: the floor grid, the column with its scale, the claw, and the phone."""

    SLAMS, STILL, HOP = .21, .27, .04       # from stages/drop.py: its back comes down, it lies still; a hop of 4 cm

    def __init__(self, h, t_fall, phone, front, broken, hard, seed):
        self.h, self.t_fall, self.t_hit = h, t_fall, LET_GO + t_fall
        self.half = np.array(phone) / 2
        self.front, self.hard = front, hard
        self.top = h + phone[1] + .20
        self.cracks = self.crack_lines(broken, hard, seed)
        g = np.random.default_rng(2000 + seed)
        r = np.abs(g.normal(0, .05 + .05 * hard, 60))
        a = g.uniform(0, 2 * math.pi, 60)
        self.chips = np.c_[r * np.cos(a), np.zeros(60), r * np.sin(a)], g.uniform(.05, .6, 60)
        target = np.array([.03, .45 * self.top, 0.0])
        way = np.array([.40, .26, -1.0])
        self.eye = target + (1.8 * self.top + .5) * way / np.linalg.norm(way)
        f = target - self.eye
        f /= np.linalg.norm(f)
        r_ = np.cross([0, 1, 0], f)
        r_ /= np.linalg.norm(r_)
        self.axes = np.array([r_, np.cross(f, r_), f])
        self.step = next(s for s in (.1, .25, .5, 1, 2, 5) if self.top / s <= 9)
        span = math.ceil(.55 * self.top / self.step) * self.step
        self.grid = (-span, span, -span, span * 1.5)                              # wider than the picture: its edges cut it
        x0, x1, z0, z1 = self.grid
        pts = np.array([(x, 0, z) for x in (-.25 * self.top, .25 * self.top) for z in (-.3 * self.top, .3 * self.top)] + [(.11, self.top, .07), (0, self.top, 0)])
        uv = self.view(pts)
        self.box = uv[:, 0].min(), uv[:, 0].max(), uv[:, 1].min(), uv[:, 1].max()

    def view(self, p):
        d = (np.atleast_2d(p) - self.eye) @ self.axes.T
        return np.c_[d[:, 0] / d[:, 2], d[:, 1] / d[:, 2]]

    def crack_lines(self, at, hard, seed):
        """A drawn crack pattern from the corner it lands on (not a fracture simulation): rays, their branches, and a web."""
        g = np.random.default_rng(1000 + seed)
        a2, b2 = self.front[0] / 2, self.front[1] / 2
        inside = lambda p: abs(p[0]) <= a2 and abs(p[1]) <= b2
        lines, rays = [], []
        many = int(np.clip(round(5 + 5 * hard), 4, 16))
        reach = min(.03 + .07 * hard, .16)
        for i in range(many):
            way = math.radians(-8 + 106 * (i + g.uniform(.2, .8)) / many)
            p, run = np.array(at[:2], float), [np.array(at[:2], float)]
            long = reach * g.uniform(.45, 1.15)
            while long > 0:
                way += g.normal(0, .22)
                q = p + g.uniform(.003, .008) * np.array([math.cos(way), math.sin(way)])
                if not inside(q):
                    break
                run.append(q)
                if g.random() < .18:
                    turn, br = way + g.choice((-1, 1)) * g.uniform(.4, .9), [q]
                    for _ in range(g.integers(2, 6)):
                        turn += g.normal(0, .25)
                        nxt = br[-1] + g.uniform(.002, .006) * np.array([math.cos(turn), math.sin(turn)])
                        if not inside(nxt):
                            break
                        br.append(nxt)
                    if len(br) > 1:
                        lines.append(np.array(br))
                long -= np.linalg.norm(q - p)
                p = q
            if len(run) > 1:
                lines.append(np.array(run))
                rays.append(np.array(run))
        for radius in (.004, .009, .015):
            ring_pts = []
            for ray in rays:
                d = np.linalg.norm(ray - ray[0], axis=1)
                if d[-1] > radius * 1.1:
                    k = int(np.argmax(d >= radius))
                    ring_pts.append(ray[k])
            if len(ring_pts) > 2:
                lines.append(np.array(ring_pts))
        return lines

    def pose(self, t):
        """Where the phone's middle is and how it is turned, at second t of the preview."""
        if t >= self.t_hit:
            u = t - self.t_hit
            s = smooth(u / self.SLAMS)
            ax, ay, az = (-.24 + (math.pi / 2 + .24) * s), .20 + .15 * s, .52 * (1 - s)
            low = self.HOP * math.sin(math.pi * min(u / self.SLAMS, 1)) if u < self.SLAMS else 0.0
            shift = np.array([.03 * smooth(u / self.STILL), 0, .02 * smooth(u / self.STILL)])
        else:
            u = max(t - LET_GO, 0.0)
            k = (u / self.t_fall) ** 2
            ax, ay, az = -.24 * k, .20 * k, .52 * k
            low = self.h - .5 * G * u * u
            shift = np.zeros(3)
        R = rot("y", ay) @ rot("z", az) @ rot("x", ax)
        corners = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * self.half
        lowest = (corners @ R.T)[:, 1].min()
        return np.array([0, low - lowest, 0]) + shift, R

    def speed(self, t):
        return G * (t - LET_GO) if LET_GO <= t <= self.t_hit else 0.0

    def draw(self, t, w, hgt, font, small, title=None, ghosts=True):
        im = Image.new("RGB", (w, hgt), (13, 14, 16))
        d = ImageDraw.Draw(im)
        x0, x1, y0, y1 = self.box
        scale = min((w - 40) / (x1 - x0), (hgt - 150) / (y1 - y0))
        ox, oy = (w - scale * (x1 + x0)) / 2, 82 + (hgt - 150 - scale * (y1 - y0)) / 2 + scale * y1

        def px(p):
            uv = self.view(p)
            return [(ox + scale * u, oy - scale * v) for u, v in uv]

        gx0, gx1, gz0, gz1 = self.grid
        for x in np.arange(gx0, gx1 + 1e-9, self.step):
            d.line(px([(x, 0, gz0), (x, 0, gz1)]), fill=(48, 51, 57), width=1)
        for z in np.arange(gz0, gz1 + 1e-9, self.step):
            d.line(px([(gx0, 0, z), (gx1, 0, z)]), fill=(48, 51, 57), width=1)
        cx, cz, cw = .11, .07, .015                                               # the column with the scale
        for sx in (-cw, cw):
            d.line(px([(cx + sx, 0, cz - cw), (cx + sx, self.top, cz - cw)]), fill=(120, 124, 130), width=1)
        every = next(e for e in (1, 2, 5, 10, 20, 50) if self.top / FOOT / e <= 8)
        for k in range(0, int((self.top) / FOOT / every) + 1):
            y = k * every * FOOT
            if y > self.top:
                break
            a, b = px([(cx - cw, y, cz - cw), (cx + cw, y, cz - cw)])
            d.line([a, b], fill=(170, 174, 180), width=1)
            d.text((b[0] + 4, b[1] - 6), f"{k * every} ft", fill=(150, 154, 160), font=small)
        grip = self.h + 2 * self.half[1]                                          # the claw: a bar, its cylinder, two fingers, its lamp
        d.line(px([(cx, grip + .05, cz), (0, grip + .05, 0)]), fill=(150, 154, 160), width=2)
        d.line(px([(0, grip + .05, 0), (0, grip + .015, 0)]), fill=(150, 154, 160), width=4)
        open_ = t >= LET_GO + .034
        spread = .045 if open_ else self.half[0] + .002
        for s in (-1, 1):
            d.line(px([(s * .012, grip + .015, 0), (s * spread, grip - .004, 0), (s * spread, grip - .045, 0)]), fill=(185, 188, 194), width=2)
        lamp = px([(0, grip + .065, 0)])[0]
        d.ellipse((lamp[0] - 4, lamp[1] - 4, lamp[0] + 4, lamp[1] + 4), fill=(60, 210, 90) if t >= LET_GO else (230, 50, 40))
        if t >= self.t_hit:                                                       # what flew off
            pos, when = self.chips
            for p, at in zip(pos, when):
                if t >= self.t_hit + at * .5:
                    q = px([p + [0, .0005, 0]])[0]
                    d.point(q, fill=(200, 215, 230))
        if ghosts and LET_GO < t < self.t_hit + .3:
            for tg in np.arange(LET_GO, min(t, self.t_hit) - 1e-6, max(self.t_fall / 6, 1 / 30)):
                self.slab(d, px, tg, ghost=True)
        self.slab(d, px, t)
        self.inset(d, t, hgt, small)
        d.text((14, 12), title or "", fill=(235, 236, 238), font=font)
        d.rectangle((0, hgt - 66, w, hgt), fill=(13, 14, 16))
        d.text((14, hgt - 58), f"t = {t:6.3f} s", fill=(235, 236, 238), font=font)
        d.text((14, hgt - 32), f"v = {self.speed(t):5.2f} m/s", fill=(235, 236, 238), font=font)
        d.text((w - 170, hgt - 32), f"fall {self.h / FOOT:g} ft", fill=(150, 154, 160), font=small)
        return im

    def slab(self, d, px, t, ghost=False):
        c, R = self.pose(t)
        hx, hy, hz = self.half
        faces = {"front": ((0, 0, -1), [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1)]), "back": ((0, 0, 1), [(-1, -1, 1), (-1, 1, 1), (1, 1, 1), (1, -1, 1)]),
                 "left": ((-1, 0, 0), [(-1, -1, -1), (-1, 1, -1), (-1, 1, 1), (-1, -1, 1)]), "right": ((1, 0, 0), [(1, -1, -1), (1, -1, 1), (1, 1, 1), (1, 1, -1)]),
                 "top": ((0, 1, 0), [(-1, 1, -1), (1, 1, -1), (1, 1, 1), (-1, 1, 1)]), "bottom": ((0, -1, 0), [(-1, -1, -1), (-1, -1, 1), (1, -1, 1), (1, -1, -1)])}
        seen = []
        for name, (normal, quad) in faces.items():
            nrm = R @ np.array(normal, float)
            pts = np.array(quad, float) * self.half @ R.T + c
            if nrm @ (self.eye - pts.mean(0)) > 0:
                seen.append((np.linalg.norm(pts.mean(0) - self.eye), name, pts))
        for _, name, pts in sorted(seen, reverse=True):
            if ghost:
                d.polygon(px(pts), outline=(70, 74, 80))
                continue
            fill = {"front": (22, 27, 36), "back": (150, 152, 156)}.get(name, (105, 108, 113))
            d.polygon(px(pts), fill=fill, outline=(225, 228, 232))
            if name == "front" and t >= self.t_hit:
                for line in self.cracks:
                    p3 = np.c_[line[:, 0], line[:, 1], np.full(len(line), -hz - 1e-5)] @ R.T + c
                    d.line(px(p3), fill=(235, 242, 250), width=1)

    def inset(self, d, t, hgt, small):
        """The glass face on, top right: whole until it lands, then cracked from the corner it lands on."""
        a, b = self.front
        ih = round(.26 * hgt)
        iw = ih * a / b
        x0, y0 = 22, 52
        k = ih / b
        d.rounded_rectangle((x0 - 7, y0 - 7, x0 + iw + 7, y0 + ih + 7), radius=8, fill=(150, 152, 156))
        d.rectangle((x0, y0, x0 + iw, y0 + ih), fill=(22, 27, 36))
        to = lambda p: [(x0 + (u + a / 2) * k, y0 + (b / 2 - v) * k) for u, v in p]
        if t >= self.t_hit:
            for line in self.cracks:
                d.line(to(line), fill=(235, 242, 250), width=1)
        else:
            d.line(to([(-a / 2 + .006, b / 2 - .02), (-a / 2 + .02, b / 2 - .006)]), fill=(90, 100, 115), width=2)
        d.text((x0 - 6, y0 + ih + 12), "glass, face on", fill=(150, 154, 160), font=small)


def sci(x):
    return f"{x:.2g}" if 1e-3 < abs(x) < 1e4 else f"{x:.1e}".replace("e+0", "e").replace("e+", "e")


def fonts():
    try:
        return ImageFont.load_default(size=20), ImageFont.load_default(size=14), ImageFont.load_default(size=24)
    except TypeError:                                                             # Pillow before 10.1
        f = ImageFont.load_default()
        return f, f, f


# ---- the run ---------------------------------------------------------------------------------------------------------

def shown(p):
    """A path as it is printed: from the vault's root when it is inside it, so no machine's own folders are shown."""
    try:
        return pathlib.Path(p).resolve().relative_to(VAULT).as_posix()
    except ValueError:
        return pathlib.Path(p).as_posix()


def lay_out(parts, let_go, hit, seconds):
    """The sounds on one timeline, as the film lays its first drop: lets_go when the claw lets go, then the blow, its glass
    12 ms later and what flies 60 ms later. Peak at -3 dBFS; 16-bit samples."""
    mix = np.zeros(n(seconds))
    for x, at in zip(parts, (let_go, hit, hit + .012, hit + .06)):
        i = n(at)
        mix[i:i + len(x)] += x[:len(mix) - i]
    mix *= 10 ** (-3 / 20) / np.abs(mix).max()
    return np.round(mix * 32767).astype("<i2")


def write_wav(path, pcm):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(pcm.tobytes())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mux(ffmpeg, stem, wav, mp4):
    """The stem's picture, copied, with the WAV as AAC 192k; no metadata, no encoder tags."""
    cmd = [ffmpeg, "-y", "-v", "error", "-i", str(stem), "-i", str(wav), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
           "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-map_metadata", "-1", "-map_chapters", "-1",
           "-fflags", "+bitexact", "-flags:v", "+bitexact", "-flags:a", "+bitexact", str(mp4)]
    return subprocess.run(cmd).returncode == 0


def probe(ffprobe, mp4, seconds):
    """What ffprobe finds in the remix, and what is wrong with it: one h264 video stream and one aac audio stream, each
    within 0.05 s of the stem."""
    got = subprocess.run([ffprobe, "-v", "error", "-show_entries", "stream=codec_type,codec_name,duration", "-of", "json", str(mp4)],
                         capture_output=True, text=True).stdout
    streams = [(s.get("codec_type"), s.get("codec_name"), float(s.get("duration", "nan"))) for s in json.loads(got or "{}").get("streams", [])]
    bad = [] if sorted((t, c) for t, c, _ in streams) == [("audio", "aac"), ("video", "h264")] else [f"streams {[(t, c) for t, c, _ in streams]}, not one h264 video and one aac audio"]
    bad += [f"its {t} is {d:.3f} s, the stem {seconds:.3f} s" for t, c, d in streams if not abs(d - seconds) <= .05]
    return ", ".join(f"{c} {d:.3f} s" for t, c, d in sorted(streams, key=lambda s: s[0] != "video")), bad


def storyboard(out, scene, heading, shots):
    font, small, big = fonts()
    pw, ph = 420, 720
    sheet = Image.new("RGB", (3 * pw + 4 * 8, 2 * ph + 3 * 8 + 70), (30, 31, 34))
    head = ImageDraw.Draw(sheet)
    head.text((12, 10), "Film 02, the drop test: shatter preview", fill=(240, 240, 240), font=big)
    head.text((12, 42), heading, fill=(170, 172, 176), font=small)
    for i, (t, title) in enumerate(shots):
        x, y = 8 + (i % 3) * (pw + 8), 70 + 8 + (i // 3) * (ph + 8)
        sheet.paste(scene.draw(t, pw, ph, font, small, f"{i + 1}. {title}"), (x, y))
    png = out / "storyboard.png"
    sheet.save(png, optimize=False)
    return png


def animatic(ffmpeg, out, scene, wav, samples, t_hit):
    """The storyboard's camera at 30 fps on the physical timeline, with its WAV: drop-shatter.mp4, or None if ffmpeg failed."""
    font, small, _ = fonts()
    listed = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    codec = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"] if "libx264" in listed else ["-c:v", "mpeg4", "-q:v", "3"]
    mp4 = out / "drop-shatter.mp4"
    vw, vh = 720, 1280
    cmd = [ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{vw}x{vh}", "-r", "30", "-i", "-", "-i", str(wav),
           "-map", "0:v", "-map", "1:a", *codec, "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest",
           "-map_metadata", "-1", "-map_chapters", "-1", "-fflags", "+bitexact", "-flags", "+bitexact", str(mp4)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for k in range(math.ceil(samples / RATE * 30) + 1):
        t = k / 30
        title = "it hits: the glass goes" if t >= t_hit else "falling" if t >= LET_GO else "held"
        proc.stdin.write(scene.draw(t, vw, vh, font, small, title).tobytes())
    proc.stdin.close()
    return None if proc.wait() else mp4


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description="Hear film 02's drop and glass shatter, made by the film's own sound code, on the film's own picture.")
    ap.add_argument("film", help="the film folder, e.g. films/02-the-drop-test")
    ap.add_argument("--demo-shatter", action="store_true", help="make the drop: let go, fall, blow, glass, bits")
    ap.add_argument("--material", choices=list(MATERIALS), default="film",
                    help="the glass's E, rho and nu: film (the film's own, 2.0e11 Pa, 7850, 0.30), glass (7.0e10, 2500, 0.22), steel (2.0e11, 7850, 0.30), "
                         "concrete (3.0e10, 2400, 0.20), aluminium (6.9e10, 2700, 0.33); default film")
    ap.add_argument("--height-ft", type=float, default=5.0, help="how far it falls, in feet (default 5, the film's drop test): sets how hard the blow is")
    ap.add_argument("--thickness-mm", type=float, default=None, help="the glass's thickness in mm (default: the film's, 1.1)")
    ap.add_argument("--youngs", type=float, default=None, help="Young's modulus E in Pa (default: the material's)")
    ap.add_argument("--density", type=float, default=None, help="density rho in kg/m^3 (default: the material's)")
    ap.add_argument("--poisson", type=float, default=None, help="Poisson's ratio nu (default: the material's)")
    ap.add_argument("--seed", type=int, default=0, help="0 is the film's first drop; 1 its drop test")
    ap.add_argument("--out", metavar="DIR", help="where to write (default: out/<film folder> in the vault)")
    ap.add_argument("--no-video", action="store_true", help="the WAV only: on the stem's timeline if media/drop-shot.json is there, else the physical one")
    ap.add_argument("--animatic", action="store_true", help="also the physical timeline: drop-shatter.wav, the wireframe storyboard.png and drop-shatter.mp4")
    ap.add_argument("--open", action="store_true", help="play the result with the system's default app: the remix mp4, else the animatic, else the WAV")
    a = ap.parse_args()
    if not a.demo_shatter:
        ap.error("nothing to do: pass --demo-shatter")
    film = pathlib.Path(a.film)
    world, pieces, drop = film / "sound" / "world.py", film / "stages" / "pieces.py", film / "stages" / "drop.py"
    for p in (world, pieces):
        if not p.is_file():
            stop(f"{p} is missing")
    preset = MATERIALS[a.material]
    youngs, density, poisson = (preset[i] if v is None else v for i, v in enumerate((a.youngs, a.density, a.poisson)))
    by_hand = [f"--{k}" for k, v in (("youngs", a.youngs), ("density", a.density), ("poisson", a.poisson)) if v is not None]
    if not 0 < a.height_ft <= 100:
        stop("--height-ft must be above 0 and at most 100")
    if youngs <= 0 or density <= 0 or not 0 <= poisson < .5 or (a.thickness_mm is not None and a.thickness_mm <= 0):
        stop("--youngs, --density and --thickness-mm must be above 0, and --poisson from 0 to under 0.5")

    code, (film_h, lo, hi), lines = film_code(world)
    size = constants(pieces, ("PHONE", "ROUND", "RIM", "FRONT"))
    if "FRONT" not in size or "PHONE" not in size:
        stop(f"{pieces} has no PHONE and FRONT")
    front, phone = size["FRONT"][:2], size["PHONE"]
    broken = constants(drop, ("BROKEN",)).get("BROKEN", (-front[0] / 2, -front[1] / 2)) if drop.is_file() else (-front[0] / 2, -front[1] / 2)
    h_glass = film_h if a.thickness_mm is None else a.thickness_mm / 1000
    glass_modes = plate(front[0], front[1], h_glass, lo, hi, youngs, density, poisson)
    low = plate(front[0], front[1], h_glass, 0, float("inf"), youngs, density, poisson)[:6]
    if len(glass_modes) < 7:
        stop(f"only {len(glass_modes)} plate modes fall between {lo} and {hi} Hz, and the film's glass() strikes 7 at a time: try a thinner sheet or a lower --youngs")
    ns = dict(HELPERS, GLASS=glass_modes, __builtins__=builtins)
    exec(code, ns)

    h = a.height_ft * FOOT
    t_fall = math.sqrt(2 * h / G)
    speed = G * t_fall
    five = math.sqrt(2 * G * 5 * FOOT)                                            # what it has after the film's five feet
    hard_raw = speed / five
    hard = float(np.clip(hard_raw, .25, 2.5))
    t_hit = LET_GO + t_fall
    seed = a.seed

    # made as the film makes its first drop (sound/world.py, laid() and hits()): levels in dB
    parts = (struck(ns["lets_go"](20 + seed), -15),
             struck(ns["blow"](hard, 1 + seed), -13 + 20 * math.log10(hard)),     # the preview's one addition: a harder blow is louder
             struck(ns["glass"](40 + seed), -16),
             struck(ns["bits"](60 + seed), -27))

    # what to make: the remix on the film's own picture when it can be, else what --no-video made before
    ffmpeg = shutil.which("ffmpeg")
    has_json, has_stem = (film / STEM_JSON).is_file(), (film / STEM).is_file()
    why = None if ffmpeg and has_json and has_stem else "ffmpeg is not on the PATH" if not ffmpeg else f"{(film / (STEM if not has_stem else STEM_JSON)).as_posix()} is missing"
    on_stem = has_json and (a.no_video or why is None)
    remix = why is None and not a.no_video
    physical = a.animatic or not on_stem
    sheet = a.animatic or (why is not None and not a.no_video)
    movie = a.animatic and not a.no_video and ffmpeg is not None
    label = "-".join(part for part, on in ((a.material, a.material != "film"), (f"{a.height_ft:g}ft", a.height_ft != 5),
                                          (f"{a.thickness_mm or 0:g}mm", a.thickness_mm is not None), (f"seed{seed}", seed != 0)) if on) or "film"

    out = pathlib.Path(a.out) if a.out else VAULT / "out" / film.resolve().name
    out.mkdir(parents=True, exist_ok=True)
    thick = h_glass * 1000
    said = [f"film code: {world.as_posix()}: " + ", ".join(f"{k} (line {v})" for k, v in lines.items()),
            f"glass: {front[0] * 1000:.1f} x {front[1] * 1000:.1f} mm (stages/pieces.py FRONT), {thick:g} mm thick; material {a.material}"
            + (f", {' '.join(by_hand)} given" if by_hand else "") + f": E {sci(youngs)} Pa, rho {density:g} kg/m3, nu {poisson:g}",
            "plate modes, lowest: " + ", ".join(f"{f:.0f}" for f in low) + " Hz",
            f"plate modes the film keeps ({lo}-{hi} Hz): {len(glass_modes)}, first: " + ", ".join(f"{f:.0f}" for f in glass_modes[:8]) + " Hz",
            f"fall: {a.height_ft:g} ft = {h:.3f} m in {t_fall:.3f} s; impact {speed:.2f} m/s; hard = {hard_raw:.3f}" + ("" if hard == hard_raw else f" (clipped to {hard:g})")]
    if why and not a.no_video:
        said.append(f"remix: not made, as {why}; made instead what --no-video made before: the WAV on the physical timeline and the storyboard")
    made, bad, play = [], [], None

    if on_stem:
        let_go, hit, seconds = stem_clock(film)
        pcm = lay_out(parts, let_go, hit, seconds)
        wav = out / f"remix-{label}.wav"
        digest = write_wav(wav, pcm)
        said.append((f"picture: the film's own 5 ft drop ({STEM}), not re-rendered" if remix else f"picture: none (--no-video); the WAV is timed to the film's own 5 ft drop ({STEM})")
                    + f"; the height changes only how hard the blow is: impact {speed:.2f} m/s, against {five:.2f} m/s after 5 ft")
        said.append(f"timeline (the stem's, {STEM_JSON}): let go {let_go:.3f} s, hit {hit:.3f} s, glass {hit + .012:.3f} s, bits {hit + .06:.3f} s, length {len(pcm) / RATE:.3f} s")
        made.append(f"wav: {shown(wav)}  (sha256 {digest[:16]})")
        play = wav
        if remix:
            mp4 = out / f"remix-{label}.mp4"
            if not mux(ffmpeg, film / STEM, wav, mp4):
                made.append("mp4: ffmpeg failed (the WAV is made)")
                bad.append("ffmpeg failed")
            else:
                ffprobe = shutil.which("ffprobe")
                if ffprobe:
                    streams, wrong = probe(ffprobe, mp4, seconds)
                    bad += wrong
                    made.append(f"mp4: {shown(mp4)}  (ffprobe: {streams}; the stem {seconds:.3f} s)" + (f"  NOT RIGHT: {'; '.join(wrong)}" if wrong else ""))
                else:
                    made.append(f"mp4: {shown(mp4)}  (not checked: ffprobe is not on the PATH)")
                play = mp4

    if physical:
        pcm = lay_out(parts, LET_GO, t_hit, t_hit + 1.75)
        wav = out / "drop-shatter.wav"
        digest = write_wav(wav, pcm)
        name = "animatic timeline (physical)" if on_stem else f"timeline (physical, as {(film / STEM_JSON).as_posix()} is missing)" if a.no_video else "timeline (physical)"
        said.append(f"{name}: let go {LET_GO:.3f} s, hit {t_hit:.3f} s, glass {t_hit + .012:.3f} s, bits {t_hit + .06:.3f} s, length {len(pcm) / RATE:.3f} s")
        made.append(f"wav: {shown(wav)}  (sha256 {digest[:16]})")
        play = play or wav
        if sheet:
            scene = Scene(h, t_fall, phone, front, broken, hard, seed)
            shots = [(0.0, "held"), (LET_GO, "let go"), (LET_GO + t_fall / 2, "falling"), (max(t_hit - 1 / 30, LET_GO), "a frame before"),
                     (t_hit, "it hits: the glass goes"), (t_hit + .6, "after")]
            heading = (f"fall {a.height_ft:g} ft ({h:.3f} m), glass {thick:g} mm, {a.material}: E {sci(youngs)} Pa, rho {density:g} kg/m3, "
                       f"nu {poisson:g}, seed {seed}")
            made.append(f"png: {shown(storyboard(out, scene, heading, shots))}")
            if movie:
                mp4 = animatic(ffmpeg, out, scene, wav, len(pcm), t_hit)
                made.append(f"animatic mp4: {shown(mp4)}" if mp4 else "animatic mp4: ffmpeg failed (the WAV and PNG are made)")
                play = play if remix else mp4 or play

    for line in said + made + [f"run time: {time.perf_counter() - START:.2f} s"]:
        print(line)
    if bad:
        print(f"synth_preview: the remix is not right: {'; '.join(bad)}", file=sys.stderr)
        return 1
    if a.open and play:
        target = str(play)                             # the mp4 carries the sound; without it, the WAV, so it is heard
        try:
            if sys.platform.startswith("win"):
                os.startfile(target)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", target])
            else:
                subprocess.Popen(["xdg-open", target])
        except OSError as e:
            print(f"synth_preview: could not open {shown(play)} ({e}); the file is made, open it yourself", file=sys.stderr)
            return 0
        print(f"opened: {shown(play)} with the system's default player")
    return 0


if __name__ == "__main__":
    sys.exit(main())
