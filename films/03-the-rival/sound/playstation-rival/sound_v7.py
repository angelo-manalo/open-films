"""The sound's seventh pass: one continuous place.

  One room bed runs unbroken from the first frame to the last, never cut and never ducked.
  Where the music stops for a pause, only the dry music stops: it fades over 0.2 s and its 1.5 s hall rings on into the quiet.
  Every effect, synthesized or generated, goes through one 0.7 s small room, 22 dB down, and ends in a 15 ms fade.
  The voice dips the music and effects by 2.5 dB and lets go in 80 ms. It listens above 150 Hz.
  The music sits 5 dB under the sixth pass's the whole way, so it doesn't have to be pushed down under each word.
  Each effect's spikes are rounded off by itself (a soft clip), so nothing makes the last limiter pull the whole mix down.

The sounds themselves are the sixth pass's (physics at the scene's times, textures from eleven_v6.py), raised far enough to be heard on a phone.

Usage (from the workspace root):  python -I sound/playstation-rival/sound_v7.py . <picture.mp4>
Writes data/mix_v7.wav and public/psr/mix.wav. The timeline isn't touched.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyloudnorm
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt, sosfiltfilt

ROOT, PICTURE = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
VID = ROOT / "playstation-rival"
sys.path.insert(0, str(ROOT / "engine" / "scripts"))
import heard  # noqa: E402
import voice_chain  # noqa: E402

# the fifth pass's tools (load, take, hall, with_body), without its plan
src5 = (ROOT / "sound" / "playstation-rival" / "sound_v5.py").read_text("utf-8")
v5, argv = {"__name__": "v5"}, sys.argv
sys.argv = [argv[0], str(ROOT)]
exec(src5[: src5.index("# ------------------------------------------------------------------------------------------------ single moments")], v5)
sys.argv = argv
load, take = v5["load"], v5["take"]

SR = 48000
DUR = 72.1
n = int(round(DUR * SR))
MOVES = json.loads((VID / "data" / "moves.json").read_text("utf-8"))
AT = MOVES["at"]
CFG = json.loads((ROOT / "video.json").read_text("utf-8"))
TL = json.loads((ROOT / "scenes" / "playstation-rival" / "timeline.json").read_text("utf-8"))
rng = np.random.default_rng(606)
meter = pyloudnorm.Meter(SR)
g = lambda db: 10 ** (db / 20)

PAUSES = [(7.40, 7.80), (27.95, 28.35), (41.10, 41.50), (57.86, 58.26)]  # the dry music is out; its hall and the room bed carry on
SUB_AT = [AT["tear"], AT["name"], AT["sign100"]]
SUB_PEAK_DB = -12
SCORE = [(0.0, 7.40, -20), (11.6, 27.95, -20), (28.35, 41.10, -20), (41.55, 44.0, -15), (44.0, 57.86, -20), (60.46, 66.1, -15),
         (66.1, 72.1, -20)]  # from, to, LUFS: beds -20, swells -15
VOICE_LUFS, BED_LUFS, ROOM_DB, CEILING_DB = -14, -28, -22, -2.1
ROOM_S, HALL_S, HALL_DB = 0.7, 1.5, -12  # the effects' room; the music's hall and how much of it there is
DUCK_DB, DUCK_UP, DUCK_DOWN = -2.5, 0.010, 0.080
MUSIC_DB, CAP_DB = -5, -4  # the music's steady step back; where each effect's spikes are rounded off, dBFS
LIFT_START, LIFT_MOST = 7, 24  # dB over the sixth pass's targets, as far as it takes to be heard on a phone
RUNS = {"cartridge stacks": 13, "toy's step": 13, "toy's gears": 13,  # a quick run is one gesture: not every one of them has to come through
        "discs fan out": 9, "footstep on stage": 10}  # and these two sit on words
lift = {}

# ------------------------------------------------------------------------------------------------ parts
def jit(x, by=0.012):
    return x * rng.uniform(1 - by, 1 + by)


def vel(v=1.0):
    return v * rng.uniform(0.92, 1.08)


def secs(s):
    return np.arange(int(s * SR)) / SR


def bp(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, hi], btype="band", fs=SR, output="sos"), x, axis=0)


def hp(x, f, order=4):
    return sosfilt(butter(order, f, btype="high", fs=SR, output="sos"), x, axis=0)


def lp(x, f, order=2):
    return sosfilt(butter(order, f, btype="low", fs=SR, output="sos"), x, axis=0)


def one(x):
    return x / (np.abs(x).max() + 1e-12)


def burst(seconds, lo, hi, die):
    t = secs(seconds)
    return one(bp(rng.standard_normal(len(t)), lo, hi) * np.exp(-t / die))


def mode(f, die, length=None):
    """One resonance: a note at f that dies away in `die` seconds (time constant)."""
    t = secs(length or die * 7)
    return np.exp(-t / die) * np.sin(2 * np.pi * f * t)


def add(*parts):
    """(seconds in, sound, how much), mono or stereo alike, laid on top of each other."""
    y = np.zeros((max(int(at * SR) + len(x) for at, x, _ in parts), *parts[0][1].shape[1:]))
    for at, x, k in parts:
        y[int(at * SR) : int(at * SR) + len(x)] += x * k
    return y


def panned(x, p):
    return np.stack([x * min(1, 1 - p), x * min(1, 1 + p)], 1)


def pink(m):
    X = np.fft.rfft(rng.standard_normal(m))
    return one(np.fft.irfft(X / np.sqrt(np.maximum(np.fft.rfftfreq(m, 1 / SR), 20)), m))


# ------------------------------------------------------------------------------------------------ physics, as the directive has it
def lamp_relay(v):
    """2 ms of noise into a spring that rings at 1.8 kHz (Q 18), and the coil's 120 Hz buzz dying in 60 ms."""
    f = jit(1800, 0.025)
    spring = one(fftconvolve(burst(0.002, 700, 7000, 0.001), mode(f, jit(18, 0.1) / (np.pi * f), 0.05)))
    t = secs(0.25)
    buzz = one(sum(np.sin(2 * np.pi * jit(120, 0.006) * k * t + rng.uniform(0, 6)) / k for k in (1, 2, 3, 5)) * np.exp(-t / jit(0.06, 0.1)))
    return one(add((0, spring, v), (0.001, buzz, 0.55), (jit(0.011, 0.2), spring, 0.3)))


def plastic(v, cavity=240, shell=1150, die=0.045):
    """A hollow ABS body struck: the air inside it and its shell, both set off by a 3 ms contact, shorter and harder the faster it lands."""
    ms = 0.003 * v**-0.2
    hit = np.sin(np.pi * secs(ms) / ms) * v**1.2
    inside = one(fftconvolve(hit, mode(jit(cavity), jit(die, 0.12), 0.3)))
    skin = one(fftconvolve(hit, mode(jit(shell), jit(die * 0.6, 0.12), 0.2)))
    return one(add((0, inside, 1.0), (0, skin, jit(0.75, 0.1)), (0, burst(0.008, 2200, 8000, 0.0015), 0.25 * v)))


def wood(v, notes=(185, 410, 770), die=0.04):
    ms = 0.0025 * v**-0.2
    hit = np.sin(np.pi * secs(ms) / ms)
    return one(add(*[(0, one(fftconvolve(hit, mode(jit(f), jit(die * (notes[0] / f) ** 0.5, 0.12), 0.2))), 1 / (i + 1)) for i, f in enumerate(notes)],
                   (0, burst(0.006, 900, 5000, 0.0012), 0.3 * v)))


def shutter(v):
    """Two spring-steel clicks 18 ms apart at 3.2 kHz, then the flash tube's arc: scattered sparks over 6 kHz that die in 150 ms."""
    click = lambda: one(fftconvolve(burst(0.002, 2700, 3800, 0.001), mode(jit(3200, 0.02), jit(0.004, 0.15), 0.03)))
    t = secs(0.35)
    sparks = np.where(rng.random(len(t)) < 420 / SR * np.exp(-t / 0.15), rng.uniform(-1, 1, len(t)), 0)
    gap = jit(0.018, 0.08)
    return one(add((0, click(), 1.0), (gap, click(), 0.8 * v), (gap + 0.003, one(hp(sparks, 6000)) * np.exp(-t / 0.15), 0.4)))


def sub_drop(v):
    """A sine and triangle falling from 110 to 38 Hz in 180 ms, pushed into tanh for overtones, with a 1.2 s tail."""
    t = secs(1.38)
    f = np.where(t < 0.18, 110 * (38 / 110) ** (t / 0.18), 38) * jit(1.0)
    ph = 2 * np.pi * np.cumsum(f) / SR
    wave = 0.75 * np.sin(ph) + 0.25 * (2 / np.pi) * np.arcsin(np.sin(ph))
    env = np.minimum(1, t / 0.003) * np.where(t < 0.18, 1, np.exp(-(t - 0.18) / jit(0.34, 0.06))) * np.minimum(1, (t[-1] - t) / 0.12)
    return one(np.tanh(jit(3.4, 0.06) * v * wave * env))


def rub(seconds, lo, hi, curve):
    """Pink noise in a band, as loud as the two surfaces move fast."""
    m = int(seconds * SR)
    return one(bp(pink(m), lo, hi) * np.interp(np.linspace(0, 1, m), np.linspace(0, 1, len(curve)), curve))


def disc_edge(v):
    f = jit(4100, 0.03)
    return one(lp(fftconvolve(burst(0.0008, 2500, 8000, 0.0004), mode(f, jit(16, 0.12) / (np.pi * f), 0.012)), 7000)) * v


def discs_fan():
    """Six discs spreading: the rub of polycarbonate, 2.5 to 5 kHz, with an edge clacking each time one clears the next."""
    curve = np.sin(np.pi * np.linspace(0, 1, 60)) ** 1.5 * rng.uniform(0.75, 1.0, 60)
    when = [jit(0.075 * i + 0.03, 0.15) for i in range(6)]
    return one(add((0, rub(0.55, 2500, 5000, curve), 0.45), *[(t, disc_edge(vel()), 1.0) for t in when]))


def latch(f=1400):
    click = lambda: one(fftconvolve(burst(0.002, 600, 6000, 0.001), mode(jit(f, 0.02), jit(14, 0.12) / (np.pi * f), 0.05)))
    return one(add((0, click(), 1.0), (jit(0.031, 0.15), click(), 0.4)))


def spindle():
    """A little motor running up, 60 to 420 Hz in 0.8 s, and holding there a moment."""
    t = secs(1.4)
    f = np.interp(t, [0, 0.8, 1.4], [60, jit(420), 428])
    saw = 2 * (np.cumsum(f) / SR % 1) - 1
    whir = one(lp(saw, 2200)) + 0.25 * one(bp(rng.standard_normal(len(t)), 1800, 5200)) * f / 420
    return one(whir * np.interp(t, [0, 0.05, 0.8, 1.4], [0, 0.55, 1.0, 0]))


def slap(v):
    """A card flat on the table: the air under it thumps, 140 down to 65 Hz in 25 ms, and the stiff paper snaps at 3.8 kHz."""
    t = secs(0.16)
    f = np.where(t < 0.025, jit(140, 0.03) * (65 / 140) ** (t / 0.025), 65)
    thump = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / jit(0.032, 0.12))
    return one(add((0, one(thump), 0.8 * v), (0, burst(0.08, 2600, 4200, jit(0.015, 0.12)), 0.75 * v)))


def window_relays(windows, step, rising=True):
    """One tiny solenoid for each window that changes, on a grid of `step` seconds, its note climbing 800, 1600, 2400, 3200 Hz."""
    windows = sorted(windows, key=lambda w: w["t"])
    t0, slots = windows[0]["t"], {}
    for w in windows:
        k = round((w["t"] - t0) / step)
        while k in slots:
            k += 1
        slots[k] = w
    parts = []
    for i, (k, w) in enumerate(sorted(slots.items())):
        p = i / len(slots)
        f = jit(800 * (1 + min(3, int(4 * (p if rising else 1 - p)))), 0.02)
        click = one(add((0, one(fftconvolve(burst(0.001, 500, 9000, 0.0005), mode(f, jit(0.006, 0.15), 0.03))), 1.0), (0, burst(0.004, 250, 900, 0.0015), 0.3)))
        parts.append((k * step, panned(click, (w["bay"] - 2) * 0.35), vel(0.75 + 0.25 * p)))
    return one(add(*parts))


def pawl_click(f=2600):
    """A steel pawl dropping a tooth: a ring at 2.6 kHz under a saw-tooth shape, up at once and gone in 18 ms."""
    t = secs(0.02)
    f = jit(f, 0.02)
    ring = np.sin(2 * np.pi * f * t) + 0.5 * np.sin(2 * np.pi * f * 1.73 * t + 1) + 0.25 * np.sin(2 * np.pi * f * 2.61 * t + 2)
    shape = np.minimum(1, t / 0.0004) * np.clip(1 - t / jit(0.018, 0.1), 0, 1) ** 1.6
    return one(add((0, one(ring * shape), 1.0), (0, burst(0.004, 1200, 9000, 0.0008), 0.5), (0, one(mode(jit(640), 0.006, 0.02)), 0.3)))


def gear_train(seconds, r0, r1):
    """Teeth going by, r0 a second at the start and r1 at the end."""
    t, parts, i = 0.0, [], 0
    while t < seconds:
        parts.append((t, pawl_click(2600 * (0.82 + 0.04 * (i % 2))), vel(1 - 0.35 * t / seconds)))
        t, i = t + jit(1 / (r0 * (r1 / r0) ** (t / seconds)), 0.05), i + 1
    return one(add(*parts))


# ------------------------------------------------------------------------------------------------ textures, as generated
def rec(file, semi=0, length=None, hit=True):
    return take(file, semi + rng.uniform(-0.35, 0.35), length, hit)


def made(key, number=1, folder="sfx"):
    return load(ROOT / "Raw" / folder / f"{key}__eleven-psr6-{number:02d}.mp3")


def envelope(x, s=0.01):
    return np.sqrt(np.maximum(uniform_filter1d(x.mean(1) ** 2, int(s * SR)), 0))


def cut(x, a, b, semi=0.0, fade=0.12):
    """Seconds a to b of x, a little retuned each time, so nothing plays twice the same."""
    y = x[max(0, int(a * SR)) : int(b * SR)]
    at = np.arange(0, len(y) - 1, 2 ** ((semi + rng.uniform(-0.3, 0.3)) / 12))
    y = np.stack([np.interp(at, np.arange(len(y)), y[:, c]) for c in (0, 1)], 1)
    i, o = int(0.003 * SR), min(int(fade * SR), len(y) // 2)
    y[:i] *= np.linspace(0, 1, i)[:, None]
    y[-o:] *= np.linspace(1, 0, o)[:, None]
    return one(y)


def starts(x):
    """The second x begins to sound."""
    e = envelope(x)
    return int(np.argmax(e > 0.08 * e.max())) / SR


def sharpest(takes):
    """The takes, the one with the hardest edges first."""
    return sorted(takes, key=lambda x: -np.abs(np.diff(x.mean(1))).max() / (envelope(x).mean() + 1e-9))


def most_tuned(takes):
    """The takes, the one that's most a chord and least a hiss first."""
    def flatness(x):
        s = np.abs(np.fft.rfft(x.mean(1)[int(0.2 * SR) : int(2.2 * SR)])) ** 2 + 1e-12
        return np.exp(np.log(s).mean()) / s.mean()

    return sorted(takes, key=flatness)


def mic_ring():
    t = secs(1.1)
    x = (np.sin(2 * np.pi * 2140 * t) + 0.3 * np.sin(2 * np.pi * 2153 * t)) * np.sin(np.pi * np.minimum(1, t / 1.1)) ** 3
    return panned(one(x), 0.2)


# ------------------------------------------------------------------------------------------------ what happens, and when
physics, textures = [], []


def tail_off(x, s=0.015):
    y = x.copy()
    k = min(int(s * SR), len(y) // 2)
    y[len(y) - k :] *= np.linspace(1, 0, k)[:, None]
    return y


def ev(t, name, x, lufs, pan=0.0):
    physics.append((t, name, panned(x, pan) if x.ndim == 1 else x, lufs))


def tx(t, name, x, lufs):
    textures.append((t, name, x, lufs))


for t, db in ((0.0, -27), (4.50, -28), (AT["lamp_cut"], -27), (AT["man_lit"], -29), (54.90, -27), (AT["today"], -29), (AT["last"], -28)):
    ev(t, "lamp relay", lamp_relay(vel()), db)
ev(AT["cartridge_in"], "cartridge in", plastic(vel()), -27)
ev(AT["cartridge_in"] + 0.075, "cartridge settles", plastic(vel(0.55)), -31)
for i, t in enumerate(AT["flashes"]):
    ev(t, "camera shutter", shutter(vel()), -29 - (i % 2), 0.45 * (-1) ** i)
ev(AT["philips"] - 0.03, "cord plugs in", one(add((0, latch(1250), 1.0), (0.02, wood(vel()), 0.7))), -28)
ev(AT["discs"], "discs slide", rub(1.3, 2500, 5000, np.sin(np.pi * np.linspace(0, 1, 50)) ** 1.5), -31)
ev(AT["discs"], "disc set down", one(add((0, wood(vel()), 0.6), (0.006, disc_edge(1), 1.0), (0.032, disc_edge(0.5), 1.0))), -29)
ev(AT["discs_done"], "discs fan out", discs_fan(), -28)
ev(AT["drag"], "controller dragged", one(add((0, rub(0.4, 500, 3000, np.sin(np.pi * np.linspace(0, 1, 30)) ** 0.8), 0.8), (0.01, wood(vel(), (140, 320, 610)), 1.0))), -29)
for f, db in ((1413, -28), (1516, -29), (2228, -28)):  # the picture punches here: something lands on the desk
    ev(f / 60, "lands on the desk", wood(vel()), db)
    tx(f / 60, "paper lands", rec(v5["PAPER2"], -3, 0.4), db - 1)
ev(25.95, "toy winds down", gear_train(1.95, 22, 6), -30)
ev(AT["slats"] - 0.1, "blinds", one(add(*[(0.028 * i, wood(vel(1 - 0.15 * i), (420, 980, 1900), 0.02), 1 - 0.2 * i) for i in range(3)])), -29)
ev(AT["lid"], "disc tray", latch(), -28)
ev(AT["lid"] + 0.4, "disc spins up", spindle(), -30)
ev(AT["disc_land"], "disc lands", one(add((0, disc_edge(1), 1.0), (0.04, disc_edge(0.6), 1.0), (0, wood(vel()), 0.3))), -29)
for i, t in enumerate(AT["falls"]):  # a note higher for each one on the pile: less of it left free to ring
    ev(t, "cartridge stacks", plastic(vel(), 290 * 1.04**i, 1300 * 1.04**i), -29 + 0.2 * i, 0.3 * (-1) ** i)
ev(AT["shell"], "shell comes off", one(add((0, plastic(vel(), 255, 1180), 1.0), (0.07, plastic(vel(0.7), 330, 1500), 0.7), (0.02, rub(0.12, 900, 4000, [0, 1, 0]), 0.4))), -28)
ev(AT["snatch"], "disc snatched", one(add((0, disc_edge(1), 0.8), (0.09, disc_edge(0.9), 1.0), (0.1, wood(vel()), 0.9))), -27)
for t, p in zip(AT["cards_up"], (-0.35, 0.35, 0.0, 0.0)):
    ev(t, "card stands", slap(vel(0.65)), -31, p)
for t, p in zip(AT["cards_down"], (-0.7, -0.5, -0.6, -0.2)):
    ev(t, "card slaps down", slap(vel()), -28, p)
on33 = [w for w in MOVES["on33"] if 54.9 <= w["t"] <= 57.6]
on100 = [w for w in MOVES["on100"] if 59.1 <= w["t"] <= 60.30]
ev(min(w["t"] for w in on33), "windows light, 33", window_relays(on33, 0.035), -29)
ev(AT["sign33"], "33 sign", lamp_relay(vel()), -27)
ev(min(w["t"] for w in on100), "windows light, 100", window_relays(on100, 0.012), -27)
for key, step in (("off33", 0.035), ("off100", 0.012)):
    ev(min(w["t"] for w in MOVES[key]), "windows go dark", window_relays(MOVES[key], step, rising=False), -30)
for i in range(4):
    ev(65.86 + 0.12 * i, "key winds", pawl_click(2500 + 60 * i), -29)
for i, t in enumerate((0.0, 0.17, 0.33, 0.49)):
    ev(AT["key_tooth"] + t, "key winds", pawl_click(2500 + 60 * i), -28)
ev(AT["walk_from"], "toy's gears", gear_train(AT["walk_to"] - AT["walk_from"], 45, 12), -30)
for i, t in enumerate(AT["footfalls"]):
    ev(t, "toy's step", wood(vel(), (520, 1180, 2100), 0.015), -31, 0.3 * (-1) ** i)

# each take of the footsteps is one step and its echoes: the step with its own decay, retuned where a take is used twice
for t, k, semi in zip((7.95, 8.9, *AT["steps"]), (3, 2, 1, 2, 1), (0, 0, 0, -1.5, 1.2)):
    x = made("psr_steps", k)
    step = cut(x, starts(x) - 0.01, starts(x) + 0.8, semi, fade=0.3)
    step = step * np.exp(-np.maximum(np.arange(len(step)) / SR - 0.2, 0) / 0.18)[:, None]
    lead = int(envelope(step).argmax()) / SR
    tx(t - lead, "footstep on stage", step, -30)
tx(8.62, "microphone ring", mic_ring(), -31)
tears = sharpest([made("psr_tear", k) for k in (1, 2, 3)])
tx(AT["tear"] - 0.02, "contract tears", cut(tears[0], starts(tears[0]), 9, fade=0.3), -27)
tx(AT["partner"] - 0.35, "page slides in", rec(v5["PAPER2"], -2, 0.45), -29)
for t, x, semi, level_to in zip(AT["tears"], (tears[1], tears[2], tears[0]), (3, 0, -5), (-30, -29, -28)):
    tx(t, "paper tears", cut(x, starts(x), starts(x) + 0.65, semi, fade=0.25), level_to)
# of the three paper takes, one is as good as silent: the drag comes from the third, the snap flat from the second
drag, flat = made("psr_slide", 3), made("psr_slide", 2)
snap = int(envelope(flat).argmax()) / SR
for t, a, semi in zip((14.55, 16.95, 31.98, 35.30), (0.95, 2.15, 0.95, 2.15), (0, 0, -3, 2)):
    tx(t, "clipping slides", one(add((0, cut(drag, a, a + 0.6, semi), 0.5), (0.16, cut(flat, snap - 0.04, snap + 0.35, -semi), 1.0))), -30)
chord = most_tuned([made("psr_bloom", k) for k in (1, 2, 3)])[0]
tx(AT["name"], "glass chord", cut(chord, starts(chord), 9, fade=1.0), -27)


# ------------------------------------------------------------------------------------------------ the camera, off the picture
def camera():
    """How fast the picture moves, and whether it's going in or out, 30 times a second: the shift of 12 tiles between near frames."""
    W, H, th, tw = 135, 240, 60, 45
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(PICTURE), "-vf", f"scale={W}:{H},format=gray", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    f = np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(float)
    cuts = [s["from"] / 60 for s in TL["scenes"][1:]]
    win = np.outer(np.hanning(th), np.hanning(tw))
    speed, inward = np.full(len(f), np.nan), np.full(len(f), np.nan)
    for i in range(len(f)):
        a, b = max(0, i - 1), min(len(f) - 1, i + 2)
        if any(a / 30 - 0.04 < c <= b / 30 + 0.04 for c in cuts):
            continue
        moves, out = [], []
        for y in range(0, H, th):
            for x in range(0, W, tw):
                p, q = f[a, y : y + th, x : x + tw], f[b, y : y + th, x : x + tw]
                if p.std() < 6:
                    continue
                R = np.fft.fft2((p - p.mean()) * win) * np.conj(np.fft.fft2((q - q.mean()) * win))
                r = np.fft.ifft2(R / (np.abs(R) + 1e-6)).real
                if r.max() < 0.08:
                    continue
                dy, dx = np.unravel_index(r.argmax(), r.shape)
                d = -np.array([dy - th if dy > th // 2 else dy, dx - tw if dx > tw // 2 else dx]) / (b - a)
                away = np.array([y + th / 2 - H / 2, x + tw / 2 - W / 2])
                moves.append(np.hypot(*d))
                out.append(float(d @ away / (np.linalg.norm(away) + 1e-9)))
        if len(moves) >= 3:
            speed[i], inward[i] = np.median(moves), np.median(out)
    for v in (speed, inward):
        bad = np.isnan(v)
        v[bad] = np.interp(np.nonzero(bad)[0], np.nonzero(~bad)[0], v[~bad])
    speed, inward = gaussian_filter1d(speed, 6), gaussian_filter1d(inward, 6)
    speed = np.clip(speed / np.percentile(speed, 96), 0, 1)
    inward = np.clip(inward / np.percentile(np.abs(inward), 96), -1, 1)
    (VID / "data" / "camera.json").write_text(json.dumps({"fps": 30, "speed": speed.round(3).tolist(), "in": inward.round(3).tolist()}), "utf-8")
    return speed, inward


def drone(speed, inward):
    """The room bed: the generated CRT hum, which opens up and bends in pitch with the camera, over a steady tape air that never moves."""
    t = np.arange(n) / SR
    at30 = lambda v: np.interp(t, np.arange(len(v)) / 30, v)
    sp, io = at30(speed), at30(inward)
    m = int(n * 1.15) + SR
    loop, f = made("psr_drone")[int(14.0 * SR) : int(21.8 * SR)], int(0.5 * SR)  # its first half is as good as silent
    level1 = envelope(loop, 1.0)
    loop = loop * (np.median(level1) / (level1 + 1e-9))[:, None]
    ramp = np.sin(np.linspace(0, np.pi / 2, f))[:, None]
    base = np.zeros((m + len(loop), 2))
    for i, a in enumerate(range(0, m, len(loop) - f)):  # round and round, each join crossfaded
        piece = loop.copy()
        if i:
            piece[:f] *= ramp
        piece[-f:] *= ramp[::-1]
        base[a : a + len(piece)] += piece
    base = base[:m]
    pos = np.cumsum(1 + 0.09 * io + 0.025 * sp)  # where in the drone we are: Doppler is just reading it faster or slower
    y = np.stack([np.interp(pos, np.arange(m), base[:, c]) for c in (0, 1)], 1)
    cuts = [380, 750, 1500, 3000, 6000, 12000]
    banks = [lp(y, c, 2) for c in cuts]
    where = np.clip(0.4 + sp * 4.6, 0, len(cuts) - 1)
    y = sum(b * np.clip(1 - np.abs(where - i), 0, 1)[:, None] for i, b in enumerate(banks))
    y = y * g(4 * sp)[:, None]
    y = sosfilt(voice_chain._biquad("peak", 45, 2.0, 1.0), y, axis=0)
    y = sosfilt(voice_chain._biquad("peak", 250, -4.0, 1.0), y, axis=0)
    y *= g(-31 - meter.integrated_loudness(y))
    air = np.stack([bp(pink(n), 180, 6500, 1) for _ in range(2)], 1)
    y = y + air * g(-31 - meter.integrated_loudness(air))
    y *= g(BED_LUFS - meter.integrated_loudness(y))
    y[: int(0.005 * SR)] *= np.linspace(0, 1, int(0.005 * SR))[:, None]
    return tail_off(y, 0.05)


# ------------------------------------------------------------------------------------------------ buses
def level(x, lufs):
    """x at that loudness (a short sound is measured over 400 ms, as the ear adds it up)."""
    pad = np.pad(x, ((0, max(0, int(0.41 * SR) - len(x))), (0, 0)))
    return x * min(g(lufs - meter.integrated_loudness(pad)), g(10) / np.abs(x).max())


def bus(events):
    y, laid = np.zeros((n, 2)), []
    for t, name, x, lufs in sorted(events, key=lambda e: e[0]):
        a = int(t * SR)
        x = np.pad(tail_off(level(x, lufs + lift.get((name, a), LIFT_START))), ((0, int(0.03 * SR)), (0, 0)))
        x = tail_off(hp(g(CAP_DB) * np.tanh(x / g(CAP_DB)), 120)[: n - a])  # nothing under 120 Hz: that's the sweeps' room
        x = x * duck[a : a + len(x), None]
        y[a : a + len(x)] += x
        laid.append({"key": name, "f": round(t * 60), "t": t, "laid": [(a, x, g(ROOM_DB))]})
    return y, laid


def limit(y, ceiling_db, look=0.005, release=0.08):
    """mix.py's limiter: true peak, instant attack, smooth release. Returns the sound and the gain it was held to."""
    c = g(ceiling_db)
    between_ = np.abs(resample_poly(y, 4, 1, axis=0)).max(axis=1)[: len(y) * 4].reshape(-1, 4).max(axis=1)
    peak = maximum_filter1d(np.maximum(between_, np.abs(y).max(axis=1)), int(look * SR) * 2 + 1)
    gain = np.minimum(1.0, c / np.maximum(peak, 1e-9))
    a, sm = np.exp(-1 / (release * SR)), gain.copy()
    for i in range(1, len(sm)):
        sm[i] = min(gain[i], a * sm[i - 1] + (1 - a) * gain[i])
    return y * sm[:, None], sm


voice = load(ROOT / CFG["voice"])[:n]
voice = hp(voice_chain.chain(voice), 80, 2)
voice = np.pad(voice, ((0, n - len(voice)), (0, 0)))
voice *= g(VOICE_LUFS - meter.integrated_loudness(voice))

# the trigger: the voice above 150 Hz, followed up in 10 ms and let go in 80
heard_voice = hp(voice, 150).mean(1)
v_e = np.sqrt(np.maximum(uniform_filter1d(heard_voice**2, int(0.01 * SR)), 0))
want = (v_e > g(-36) * np.abs(heard_voice).max()).astype(float)[:: SR // 1000]
up_k, down_k, now, got = np.exp(-0.001 / DUCK_UP), np.exp(-0.001 / DUCK_DOWN), 0.0, []
for w in want:
    k_ = up_k if w > now else down_k
    now = k_ * now + (1 - k_) * w
    got.append(now)
talk = np.interp(np.arange(n), np.arange(len(got)) * (SR // 1000), got)
duck = 1 - (1 - g(DUCK_DB)) * talk
voice = limit(voice, -4)[0]


def stem(key):
    x = made(key, folder="music")
    return x[max(0, int((starts(x) - 0.005) * SR)) :]


act1, act2, act3 = stem("psr_act1"), stem("psr_act2"), stem("psr_act3")
score = np.zeros((n, 2))


def lay(x, at, to, skip=0.0):
    y = x[int(skip * SR) :][: int((to - at) * SR)].copy()
    i, o = int(0.005 * SR), int(0.25 * SR)
    y[:i] *= np.linspace(0, 1, i)[:, None]
    y[-o:] *= np.linspace(1, 0, o)[:, None]
    a = int(at * SR)
    score[a : a + len(y)] += y[: n - a]


# the second half of act 3 starts on the biggest entry in its own second half that still leaves enough to reach the end
level10 = 20 * np.log10(envelope(act3, 0.1)[:: SR // 20] + 1e-6)
rise = np.array([level10[i : i + 10].mean() - level10[max(0, i - 10) : i].mean() if i else 0 for i in range(len(level10))])
first, last = int(12 * 20), int((len(act3) / SR - 1.0 - (DUR - AT["sign100"])) * 20)  # its last second fades out
drop = (first + int(rise[first : max(first + 1, last)].argmax())) / 20
beat, k = 60 / 85, int(0.25 * SR)  # the first stem dies at 6 s: its second bar goes round once more, on the beat
head_, bar = act1[: int(8 * beat * SR) + k].copy(), act1[int(4 * beat * SR) : int(8 * beat * SR)]
ramp_ = np.linspace(0, np.pi / 2, k)[:, None]
head_[-k:] = head_[-k:] * np.cos(ramp_) + bar[:k] * np.sin(ramp_)
lay(np.concatenate([head_, bar[k:]]), 0.0, PAUSES[0][0])
lay(act2, AT["tear"], PAUSES[2][0])
lay(act3, AT["name"], PAUSES[3][0])
lay(act3, AT["sign100"], DUR, drop)
print(f"score stems: {len(act1) / SR:.1f}, {len(act2) / SR:.1f}, {len(act3) / SR:.1f} s; the 100 million entry is {drop:.1f} s into the third")
points = []
for a, b, lufs in SCORE:
    gain = lufs - meter.integrated_loudness(score[int(a * SR) : int(b * SR)])
    points += [(a, gain), (max(a, b - 1.5), gain)]
score = score * g(np.interp(np.arange(n) / SR, *zip(*points)))[:, None]
score = sosfilt(voice_chain._biquad("peak", 1800, -4.0, 0.7), score, axis=0)  # a place for the voice that's always there, so nothing pumps
mute = np.ones(n)
for a, b in PAUSES:
    i, j, k_ = int((a - 0.2) * SR), int(a * SR), int(b * SR)
    mute[i:j] = np.cos(np.linspace(0, np.pi / 2, j - i)) ** 2
    mute[j:k_] = 0
    mute[k_ : k_ + int(0.03 * SR)] = np.linspace(0, 1, int(0.03 * SR))
score *= mute[:, None]


def room_ir(seconds, seed, lo, hi, predelay):
    k_ = int(seconds * SR)
    y = bp(np.random.default_rng(seed).standard_normal((k_, 2)) * np.exp(-6.9 * np.arange(k_) / k_)[:, None], lo, hi)
    y[: int(predelay * SR)] = 0
    return y


hall = room_ir(HALL_S, 15, 220, 7000, 0.015)
hall /= np.sqrt((hall**2).sum(0))
music = score + fftconvolve(score, hall, axes=0)[:n] * g(HALL_DB)
music = tail_off(limit(music * duck[:, None], -7)[0], 0.1) * g(MUSIC_DB)

speed, inward = camera()
room_tone = drone(speed, inward)

subs, sub_laid = np.zeros((n, 2)), []
for t in SUB_AT:
    a = int(t * SR)
    x = tail_off(v5["with_body"](panned(sub_drop(vel()), 0.0)))
    x = x[: n - a] * g(SUB_PEAK_DB) / np.abs(x).max()
    subs[a : a + len(x)] += x
    sub_laid.append({"key": "deep sweep", "f": round(t * 60), "t": t, "laid": [(a, x, g(ROOM_DB))]})

# one small room for every effect
ir = room_ir(ROOM_S, 8, 200, 6000, 0.006)
for ms, k, c in ((7, 0.5, 0), (11, 0.4, 1), (17, 0.3, 0), (23, 0.25, 1)):
    ir[int(ms / 1000 * SR), c] += k * np.abs(ir).max() * 4
ir /= np.sqrt((ir**2).sum(0))
v_rms = np.sqrt(np.mean(voice.mean(1)[talk > 0.5] ** 2))
for again in range(5):
    phys, phys_laid = bus(physics)
    tex, tex_laid = bus(textures)
    foley = phys + tex + fftconvolve(phys + tex + subs, ir, axes=0)[:n] * g(ROOM_DB)
    rest = room_tone + music + foley + subs
    before = voice + rest
    found = heard.sounds(before, phys_laid + tex_laid, [], voice, v_rms, ir)
    short = [r for r in found if r[2] < r[3] and not r[4]]
    if not short or again == 4:
        break
    for t, name, spare, need, _ in short:
        for c in phys_laid + tex_laid:
            if 0 <= c["t"] - t <= 0.07 and c["key"] in name.split("+"):
                k = (c["key"], c["laid"][0][0])
                lift[k] = min(RUNS.get(c["key"], LIFT_MOST), lift.get(k, LIFT_START) + min(8, need - spare + 0.5))

out, held = before.copy(), np.ones(n)
for _ in range(4):
    out, sm = limit(out * g(-14 - meter.integrated_loudness(out)), CEILING_DB, release=0.04)
    held *= sm
dst = VID / "data" / "mix_v7.wav"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(SR), "-ac", "2", "-i", "-", str(dst)], input=(np.clip(out, -1, 1) * 32767).astype("<i2").tobytes(), check=True)
shutil.copy2(dst, ROOT / "public" / CFG["audio"])

# ------------------------------------------------------------------------------------------------ what it came out as
db = lambda x: 20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-12)
span = lambda x, a, b: x[int(a * SR) : int(b * SR)]
print(f"wrote {dst.name}: {n / SR:.2f}s, {meter.integrated_loudness(out):.1f} LUFS, peak {20 * np.log10(np.abs(out).max()):.1f} dBFS")
print(f"room bed {meter.integrated_loudness(room_tone):.1f} LUFS; quietest tenth of a second anywhere without the voice: "
      f"{min(db(rest[i : i + SR // 10]) for i in range(SR // 10, n - SR // 5, SR // 20)):.0f} dBFS")
print("in the pauses, without the voice:", ", ".join(f"{a:.1f}s {db(span(rest, a, b)):.0f} dBFS (music's hall {db(span(music, a, a + 0.2)):.0f} then {db(span(music, b - 0.1, b)):.0f})" for a, b in PAUSES))
print("limiter after each deep hit, at most:", ", ".join(f"{t:.1f}s {-20 * np.log10(span(held, t, t + 0.6).min()):.1f} dB" for t in SUB_AT),
      f"; over 3 dB for {100 * (held < g(-3)).mean():.1f}% of the film")
heard.words(ROOT, "playstation-rival", rest, voice)
gone = sum(spare < 0 for _, _, spare, _, _ in short)
print(f"{len(found) - len(short)} of {len(found)} sounds are heard well on a phone, {len(short) - gone} faintly, {gone} not at all")
heard.weight(sub_laid)
