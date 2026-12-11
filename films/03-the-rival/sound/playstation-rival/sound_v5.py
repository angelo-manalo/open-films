"""The sound's fifth pass: the fourth's five rules, and
  - every moment is read from the scene code (data/moves.json, written by moves.mjs), not typed in here;
  - the story's objects (cartridges, discs, relays, the ratchet and the toy's key) and a brass section are worked out from what they're
    made of: their own notes, how fast each dies, and the few ms of two things touching;
  - a hit that's nearly all bass gets a knock between 250 and 1200 Hz, so it's there on a phone too;
  - a sound that lands on a word moves into the gap beside it. Where the picture won't let it, it steps out of the voice's band while the
    word lasts ("clear", done by mix.py);
  - up the tower, the score above 260 Hz gives way while the narrator talks, and its weight stays ("musicGivesWay", mix.py).
Hits and things are never under 0 dB (0 is as loud as the voice); the room's air is the one thing that sits under it.

Usage (from the workspace root):  node sound/playstation-rival/moves.mjs && python -I sound/playstation-rival/sound_v5.py .
Then:                             python -I engine/scripts/mix.py . playstation-rival

The cues that punch the camera (Video.tsx KICK) stay on their frames under their own names, as in sound_v2/v1."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, fftconvolve, sosfilt

ROOT = Path(sys.argv[1]).resolve()
VID = ROOT / "playstation-rival"
V1 = VID / "sound_v2" / "v1"
TL = ROOT / "scenes" / "playstation-rival" / "timeline.json"
SFX = ROOT / "Raw" / "sfx"
SR = 48000
N = lambda s: int(round(s * SR))
F = lambda s: round(s * 60)
g = lambda db: 10 ** (db / 20)
rms = lambda x: float(np.sqrt(np.mean(x**2)) + 1e-12)
rng = np.random.default_rng(1294)
MOVES = json.loads((VID / "data" / "moves.json").read_text("utf-8"))
AT = MOVES["at"]

# the recordings
TRAILER, LOW, LOW2 = "boom__mixkit-2908.wav", "boom__elevenlabs-01.mp3", "boom__eleven-bb-01.mp3"  # the first two ring at 47-48 Hz
PUNCH, THUD, THUD2, DRUM = "punch__eleven-bb-01.mp3", "thud__mixkit-772.wav", "thud__eleven-bb-02.mp3", "thud__eleven-bb-01.mp3"
WOOD, WOOD2, WOOD3 = "wood__mixkit-2182.wav", "wood__eleven-bb-01.mp3", "wood__elevenlabs-01.mp3"
CLACK, CASE, CLICK = "tape_clack__eleven-bb-01.mp3", "case_click__eleven-bb-01.mp3", "click__eleven-bb-01.mp3"
STAMP, STAMP2, STAMP3 = "stamp__pixabay-81635.mp3", "stamp__elevenlabs-01.mp3", "stamp__eleven-bb-02.mp3"
PAPER, PAPER2, CARD, RIFFLE = "paper__mixkit-1530.wav", "paper__eleven-bb-01.mp3", "card__pixabay-91468.mp3", "riffle__pixabay-104313.mp3"
RISER, HALL = "riser__mixkit-790.wav", "hall__mixkit-364.wav"
SHUTTER, SHUTTER2 = "shutter__mixkit-1438.wav", "shutter__elevenlabs-01.mp3"
TICK3 = "tick__eleven-bb-01.mp3"


def load(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).astype(np.float64)


def write(path, x):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-", "-c:a", "pcm_f32le", str(path)], input=x.astype(np.float32).tobytes(), check=True)


def low(x, f, n=2):
    return sosfilt(butter(n, f, btype="low", fs=SR, output="sos"), x, axis=0)


def high(x, f, n=4):
    return sosfilt(butter(n, f, btype="high", fs=SR, output="sos"), x, axis=0)


def band(x, lo, hi, n=2):
    return sosfilt(butter(n, [lo, hi], btype="band", fs=SR, output="sos"), x, axis=0)


def faded(x, i=0.002, o=0.06):
    x = x.copy()
    i, o = min(N(i), len(x) // 2), min(N(o), len(x) // 2)
    x[:i] *= np.linspace(0, 1, i)[:, None]
    x[len(x) - o :] *= np.linspace(1, 0, o)[:, None]
    return x


def full(x):
    return x / np.abs(x).max()


def shaped(x, semi, length):
    if semi:
        at = np.arange(0, len(x) - 1, 2 ** (semi / 12))
        x = np.stack([np.interp(at, np.arange(len(x)), x[:, c]) for c in (0, 1)], 1)
    return full(faded(x[: N(length)] if length else x, o=min(0.06, (length or 9) / 4)))


def envelope(x):
    return np.sqrt(np.maximum(uniform_filter1d(x.mean(1) ** 2, N(0.005)), 0))


def take(file, semi=0, length=None, hit=True):
    """A recording from just before its blow (hit), or from where it starts."""
    x = load(SFX / file)
    e = envelope(x)
    a = max(0, int(e.argmax()) - N(0.012)) if hit else max(0, int(np.argmax(e > 0.05 * e.max())) - N(0.003))
    return shaped(x[a:], semi, length)


def into(file, seconds=0.98, semi=0):
    """The last stretch of a rise, up to its loudest."""
    x = load(SFX / file)
    if semi:
        x = shaped(x, semi, None)
    top = int(envelope(x).argmax())
    return full(faded(x[max(0, top - N(seconds)) : top + N(0.015)], 0.12, 0.004))


def together(*parts):
    """(seconds in, sound, how much, left-right) laid on top of each other."""
    y = np.zeros((max(N(at) + len(x) for at, x, *_ in parts), 2))
    for at, x, *more in parts:
        gain, pan = (list(more) + [1.0, 0.0])[:2] if more else (1.0, 0.0)
        y[N(at) : N(at) + len(x)] += x * gain * np.array([min(1, 1 - pan), min(1, 1 + pan)])
    return y


def hall(x, amount, seconds):
    ir = rng.standard_normal((N(seconds), 2)) * np.exp(-6.9 * np.arange(N(seconds)) / N(seconds))[:, None]
    ir /= np.sqrt((ir**2).sum(0))
    return x + amount * fftconvolve(x, ir, axes=0)[: len(x)]


# ------------------------------------------------------------------------------------------------ objects, from what they're made of
MATERIAL = {"abs": (2.3e9, 1050, 0.35), "styrene": (3.2e9, 1050, 0.34), "brass": (100e9, 8500, 0.34)}  # stiffness Pa, density, Poisson


def plate(a, b, h, material):
    """The lowest notes of a flat piece a by b metres and h thick: (pi/2) h sqrt(E / 12 rho (1 - nu^2)) (m^2/a^2 + n^2/b^2)."""
    E, rho, nu = MATERIAL[material]
    k = np.pi / 2 * h * np.sqrt(E / (12 * rho * (1 - nu**2)))
    return sorted(k * (m**2 / a**2 + n**2 / b**2) for m in (1, 2, 3) for n in (1, 2, 3))[:6]


def struck(notes, ring, hard=(1500, 7000), touch=0.5, tilt=0.7, length=None):
    """Something struck: its own notes, each dying at its own pace (ring: seconds for the lowest, less the higher), and the touch itself,
    a few ms of noise in the band `hard`."""
    length = length or ring * 1.2
    t = np.arange(N(length)) / SR
    y = np.zeros((len(t), 2))
    for f in notes:
        if f < 16000:
            die, amp = ring * (notes[0] / f) ** 0.5, (notes[0] / f) ** tilt * rng.uniform(0.6, 1.0)
            for c in (0, 1):
                y[:, c] += amp * np.sin(2 * np.pi * f * (1 + rng.uniform(-0.004, 0.004)) * t + rng.uniform(0, 0.5)) * np.exp(-6.9 * t / die)
    y = full(y)
    n = min(N(0.014), len(y))
    noise = band(rng.standard_normal((n, 2)), *hard) * np.exp(-np.arange(n) / SR / 0.0025)[:, None]
    y[:n] += full(noise) * touch
    return full(faded(y, 0.0003, min(0.015, length / 4)))


def cartridge(size=1.0):
    """A game cartridge: two ABS shells, 110 x 75 mm and 2 mm thick, air between them, and a board that rattles a moment later."""
    shell = [f / size for f in plate(0.11, 0.075, 0.002, "abs")]
    return full(together((0, struck([190 / size] + shell, 0.14, (900, 5000), 0.6, 0.45)), (0.024, struck([f * 2.9 for f in shell[:3]], 0.03, (2500, 9000), 0.8), 0.35)))


def disc_case(size=1.0):
    """A disc in its case set down on wood: the polystyrene lid snaps, the disc's own low notes and the table under it."""
    lid = struck([f / size for f in plate(0.04, 0.025, 0.0012, "styrene")], 0.04, (3500, 12000), 1.0, 0.4)
    disc = struck([f / size for f in (121, 203, 280, 462, 491)], 0.05, (600, 2500), 0.2, 0.2)
    wood = struck([185 / size, 410 / size, 770 / size], 0.07, (300, 1800), 0.5)
    return full(together((0, wood, 0.45), (0, disc, 0.35), (0.007, lid, 0.9), (0.031, lid, 0.3)))


def slide(seconds, lo=2200, hi=9000):
    """Plastic over plastic: grain, quickest in the middle of the move."""
    n = N(seconds)
    grain = np.repeat(rng.uniform(0.3, 1.0, n // 90 + 1), 90)[:n]
    return full(band(rng.standard_normal((n, 2)), lo, hi) * (np.sin(np.pi * np.arange(n) / n) ** 1.5 * grain)[:, None])


def relay(pitch=1.0):
    """A relay pulling in: the coil's thump, and 6 ms later the contacts closing."""
    coil = struck([190 * pitch**0.5, 520 * pitch**0.5], 0.04, (400, 1500), 0.25)
    contacts = struck([f * pitch for f in (1150, 2300, 3850, 5600)], 0.03, (2000, 9000), 1.0, 0.3)
    return full(together((0, coil, 0.7), (0.006, contacts), (0.019, contacts, 0.25)))


def pawl(pitch=1.0):
    """A steel pawl dropping over one tooth of a spring's wheel."""
    steel = struck([f * pitch for f in (2350, 3920, 5870, 8100)], 0.026, (3000, 11000), 1.0, 0.25)
    case = struck([640 * pitch**0.5, 1180 * pitch**0.5], 0.018, (700, 2500), 0.3)
    return full(together((0, steel), (0, case, 0.45)))


def key_gives():
    """The key goes over one tooth: its brass wing (40 x 30 mm, 1.2 mm) rings on after the pawl."""
    return full(together((0, pawl(0.7)), (0.004, struck(plate(0.04, 0.03, 0.0012, "brass"), 0.22, (2500, 8000), 0.4, 0.4), 0.55), (0, struck([310, 560], 0.07), 0.5)))


def horns(notes, seconds, attack=0.09, release=0.5):
    """A brass section: five players to a note, none quite in tune or on time, each scooping up into it, and brighter the harder it blows."""
    n = N(seconds)
    t = np.arange(n) / SR
    y = np.zeros((n, 2))
    for note in notes:
        for p in range(5):
            u = np.maximum(t - rng.uniform(0, 0.03), 0)
            env = np.clip(u / attack, 0, 1) * (0.78 + 0.22 * np.exp(-u / 0.35)) * np.clip((seconds - t) / release, 0, 1)
            waver = 1 + 0.004 * np.sin(2 * np.pi * rng.uniform(4.6, 5.6) * t + rng.uniform(0, 6)) * np.clip((u - 0.3) / 0.4, 0, 1)
            phase = 2 * np.pi * np.cumsum(note * 2 ** (rng.uniform(-9, 9) / 1200) * (1 - 0.03 * np.exp(-u / 0.04)) * waver) / SR
            tone = sum(env ** (1 + 0.22 * (k - 1)) / k**0.8 * np.sin(k * phase) for k in range(1, int(min(24, 6000 / note)) + 1))
            pan = (p - 2) / 2.6
            y[:, 0] += tone * (1 - max(0, pan))
            y[:, 1] += tone * (1 + min(0, pan))
    return hall(low(y, 4200), 0.45, 2.0)


# ------------------------------------------------------------------------------------------------ weight a phone can play
def with_body(x):
    """Gives a hit that's nearly all bass a knock of wood and iron between 250 and 1200 Hz, and its own overtones there, until a phone
    loses no more than about 6 dB of it."""
    head = x[: N(0.5)]
    have, all_of_it = rms(high(head, 250)) ** 2, rms(head) ** 2
    short = 0.25 * (all_of_it - have) - have
    if short <= 0:
        return x
    knock = struck([262, 347, 512, 745, 1090], 0.15, (500, 2600), 0.8, 0.3, 0.5)
    over = faded(band(np.tanh(7 * full(x[: N(0.5)])), 280, 1300, 4), 0.001, 0.2)
    over = np.pad(over, ((0, max(0, len(knock) - len(over))), (0, 0)))[: len(knock)] * np.exp(-np.arange(len(knock)) / SR / 0.09)[:, None]
    body = knock / rms(knock) + 0.7 * over / rms(over)
    body *= np.sqrt(short / (rms(high(body, 250)[: N(0.5)]) ** 2 * len(body[: N(0.5)]) / len(head)))
    y = np.pad(x, ((0, max(0, len(body) - len(x))), (0, 0)))
    y[: len(body)] += body
    return y


def stack(name, *parts, body=False):
    y = together(*parts)
    y = np.pad(with_body(y) if body else y, ((0, N(0.05)), (0, 0)))
    f = f"{name}__rival-v5.wav"
    write(SFX / f, y * 0.95 / np.abs(y).max())
    return f, len(y) / SR


def moment(at, key, db, name, *parts, body=False, **more):
    return {"key": key, "f": F(at), "db": db, "file": stack(name, *parts, body=body)[0], **more}


def bed(at, db, name, *parts, **more):
    file, s = stack(name, *parts)
    return {"file": file, "at": 0, "from": F(at), "to": min(F(72.08), F(at) + int(s * 60) - 1), "db": db, "in": 0.002, "out": 0.03, **more}


# ------------------------------------------------------------------------------------------------ rule 4: the score, as an arc
def score():
    ps = load(ROOT / "Raw" / "music" / "bed__eleven-ps-01.mp3")  # this film's: drone and clock, then a tense pulse
    lb = load(ROOT / "Raw" / "music" / "bed__eleven-lb-01.mp3")  # paid for the Lamborghini film: its strings and timpani, in C
    y = np.zeros((N(73.2), 2))

    def lay(at, to, src, db, fi=0.03, fo=0.05, ramp=0.0):
        x = src[: N(to - at)]
        x = x * (g(db) / rms(x)) * g(np.linspace(0, ramp, len(x)))[:, None]
        y[N(at) : N(at) + len(x)] += faded(x, fi, fo)

    def strings(seconds):
        """Three seconds of the full strings (a bar at 80), round and round."""
        bar, xf = lb[N(36.0) : N(39.15)], N(0.15)
        out = np.zeros((N(seconds) + len(bar), 2))
        for k in range(int(seconds / 3.0) + 1):
            piece = bar.copy()
            piece[:xf] *= np.linspace(0, 1, xf)[:, None]
            piece[-xf:] *= np.linspace(1, 0, xf)[:, None]
            out[N(3.0 * k) : N(3.0 * k) + len(piece)] += piece
        return out[: N(seconds)]

    drum, boom = full(with_body(take(DRUM, 0, 0.6))), full(with_body(take(TRAILER, -1, 1.4)))

    def drums(at, to, every, db0, db1):
        k, t = 0, at
        while t < to - 0.05:
            x = drum * g(db0 + (db1 - db0) * (t - at) / (to - at)) * (1.0 if k % 2 == 0 else 0.6)
            y[N(t) : N(t) + len(x)] += x[: len(y) - N(t)]
            k, t = k + 1, t + every

    def brass(at, seconds, notes, db, attack=0.09):
        x = horns(notes, seconds, attack)
        x *= g(db) / rms(x)
        y[N(at) : N(at) + len(x)] += x[: len(y) - N(at)]

    # act 1: a question. Drone, cello, a clock, and little of any of it
    lay(0.0, 7.02, ps[N(1.0) :], -29, fi=0.02, fo=0.02)
    # act 2: somebody is digging, and it tightens
    lay(12.75, 23.57, ps[N(14.8) :], -22.5, ramp=1)
    lay(23.57, 27.9, ps[N(34.73) :], -17, fi=0.01)  # over the desk: the toms come in
    lay(28.43, 40.92, ps[N(38.0) :], -20, ramp=3)
    # act 3: it opens up, and the horns swell in under the name
    lay(41.55, 54.9, strings(14), -16.5, fi=0.01, fo=0.4, ramp=2)
    brass(41.55, 3.0, (65.41, 130.81, 196.0), -23, attack=0.7)  # C
    drums(43.05, 49.0, 1.5, -13, -11)
    drums(49.05, 54.8, 0.75, -12, -8)
    # night, 33: held back, so there's somewhere to go
    lay(55.65, 58.34, lb[N(42.0) :], -23, fi=0.5, fo=0.06)  # the switch takes the music with it, for a breath
    # a hundred million: everything
    lay(60.47, 66.1, strings(6), -11.5, fi=0.004, fo=0.5, ramp=1.5)
    lay(60.47, 63.5, lb[N(54.0) :], -14, fi=0.004, fo=0.6)
    brass(60.47, 3.1, (65.41, 130.81, 196.0, 261.63, 311.13), -14)  # C minor
    brass(63.47, 1.75, (51.91, 103.83, 155.56, 207.65, 261.63), -13.5)  # A flat
    brass(65.13, 1.2, (65.41, 130.81, 196.0, 261.63, 392.0), -13)  # home, on "rival"
    drums(60.47, 65.9, 0.75, -6, -3)
    for at, db in ((60.455, -6), (63.47, -7), (65.12, -6)):
        y[N(at) : N(at) + len(boom)] += boom[: len(y) - N(at)] * g(db)
    # let go, and the clock the film began with
    lay(65.9, 69.2, lb[N(42.0) :], -23, fi=0.4, fo=0.4)
    lay(69.0, 73.1, ps[N(1.0) :], -25, fi=0.4, fo=0.05)

    # wider through act 3, and wider and heavier again as the camera goes up the tower
    t = np.arange(len(y)) / SR
    wide = np.interp(t, [41.5, 41.55, 54.9, 55.0, 60.4, 60.47, 63.6, 65.2, 66.1, 66.5], [1.0, 1.35, 1.35, 1.0, 1.0, 1.4, 1.5, 2.1, 2.1, 1.0])
    mid, side = y.mean(1), (y[:, 0] - y[:, 1]) / 2 * wide
    y = np.stack([mid + side, mid - side], 1)
    y += low(y, 110) * np.interp(t, [0, 60.4, 60.47, 63.6, 65.2, 66.1, 66.4], [0, 0, 0.3, 0.4, 0.9, 0.9, 0])[:, None]
    for a, b in ((15, 40), (41.6, 54.8), (60.5, 66)):
        s = y[N(a) : N(b)]
        m, d = s.mean(1), (s[:, 0] - s[:, 1]) / 2
        print(f"score {a:5.1f}-{b:5.1f}s: level {20 * np.log10(rms(s)):6.1f} dB, below 110 Hz {20 * np.log10(rms(low(m, 110, 4))):6.1f} dB, side against middle {20 * np.log10(rms(d) / rms(m)):5.1f} dB")
    write(VID / "data" / "bed_v5.wav", y)


# ------------------------------------------------------------------------------------------------ single moments
def paper_rip(*semis):
    return [(0.012 * i, take(PAPER, s, 0.9, False), 1.0 - 0.12 * i, 0.25 * (-1) ** i) for i, s in enumerate(semis)]


tear1, tear2, tear3 = AT["tears"]
cues = [
    moment(0.00, "drop", 3, "open", (0, take(TRAILER, length=1.6)), (0, take(CLACK, -5, 0.2), 0.7), body=True, clear=16, clearAfter=0.05),
    # the cartridge goes into its slot, and settles
    moment(AT["cartridge_in"], "drop", 3, "cartridge", (0, cartridge(1.0)), (0, take(THUD, length=0.3), 0.45), (0.07, cartridge(0.8), 0.4), clear=12),
    moment(4.50, "drop", 4, "spotlight", (0, take(CLACK, -7, 0.3)), (0, take(LOW2, length=1.2), 0.8), (0.04, take(CLICK, -4, 0.15), 0.6)),
    # rule 1: 45 Hz under a thick, violent rip
    moment(AT["tear"] - 0.07, "drop", 8, "betrayal", (0, take(TRAILER, -1, 1.6)), (0, take(LOW, -1.1, 1.5), 0.8), (0, take(PUNCH), 0.5), *paper_rip(-2, -7, -11), (0.03, take(PAPER2, -6, 0.5), 0.7), (0.07, take(CARD, -9, 0.5), 0.7),
           body=True, clear=20, clearAfter=0.08),
    # the new partner's page slides in, in the breath before "Its"
    moment(AT["partner"] - 0.35, "plug", 0, "page_in", (0, take(PAPER2, -2, 0.3))),
    moment(AT["philips"] - 0.03, "plug", 2, "cord_in", (0, take(CASE, -2, 0.25)), (0.02, take(CLACK, 0, 0.2), 0.8), (0.07, take(WOOD, -4, 0.3), 0.7), clear=9, clearAfter=0.02),
    # discs: click, shhh, click
    moment(AT["discs"], "discs", 2, "jewel_case", (0, disc_case(1.0)), (0.09, disc_case(0.85), 0.7), (0.16, slide(0.46), 0.55), (0.66, disc_case(0.72), 0.65)),
    moment(AT["drag"], "drop", 0, "dragged", (0, take(RIFFLE, -9, 0.35, False)), (0, take(WOOD3, -7, 0.2), 0.7), clear=10),
    moment(AT["slats"] - 0.1, "plug", 3, "slats", (0, take(WOOD2, 0, 0.06))),
    # three tears, no two alike: thin, middling, thick
    moment(tear1, "tear", 0, "tear_thin", (0, take(PAPER, 5, 0.25, False))),
    moment(tear2, "tear", 0, "tear_mid", (0, take(PAPER2, -2, 0.3)), (0.02, take(PAPER, -2, 0.25, False), 0.6), clear=11),
    moment(tear3, "tear", 2, "tear_thick", (0, take(PAPER, -9, 0.4, False)), (0.02, take(CARD, -7, 0.25), 0.8), (0, take(THUD2, -2, 0.2), 0.5), clear=7, clearAfter=0.05),
    moment(AT["name"], "drop", 0, "name", (0, take(TRAILER, -1, 1.6)), (0, take(PUNCH, -2), 0.5), body=True, clear=10, clearAfter=0.06),
    moment(AT["lid"], "plug", 0, "lid", (0, take(CASE, 1, 0.3)), (0.1, take(CLACK, 3, 0.2), 0.7), (0.34, take(WOOD, -2, 0.15), 0.8)),
    # the shell comes off a cartridge
    moment(AT["shell"], "plug", 1, "shell_open", (0, cartridge(1.15)), (0.07, cartridge(0.9), 0.6), (0.02, slide(0.12, 900, 4000), 0.4), clear=10, clearAfter=0.02),
    moment(AT["snatch"] + 0.01, "drop", 2, "snatch", (0, disc_case(1.1), 0.8), (0.09, disc_case(0.9)), (0.1, take(THUD2, length=0.35), 0.8), body=True, clear=8, clearAfter=0.05),
    moment(54.90, "drop", 5, "lights_out", (0, take(CLACK, -6, 0.3)), (0, take(LOW2, -2, 1.4), 0.9)),
    moment(AT["sign33"] - 0.05, "drop", 0, "sign_33", (0, relay(0.55)), (0, take(STAMP2, -5, 0.2), 0.9), (0, take(LOW, length=0.9), 0.8), body=True, clear=15, clearAfter=0.045),
    moment(60.42, "swell", 3, "rise_hundred", (0, into(RISER, 0.98, 2)), clear=10),
    moment(60.42, "drop", 6, "hundred", (0, take(TRAILER, -3, 1.6)), (0, take(LOW, -1.1, 1.5), 0.9), (0, take(PUNCH, -3), 0.7), (0, take(STAMP, -6, 0.5), 0.6), body=True, clear=20, clearAfter=0.05),
    moment(65.12, "drop", 4, "rival", (0, take(TRAILER, -5, 1.6)), (0, take(THUD, -4, 0.9), 0.9), (0.05, take(PAPER, -9, 0.9, False), 0.5), (0, take(STAMP, -3, 0.2), 0.9), body=True, clear=20, clearAfter=0.025),
    moment(AT["key_tooth"], "plug", 3, "tooth", (0, key_gives()), clear=16),
    moment(AT["last"], "drop", 5, "last_lamp", (0, take(CLACK, -7, 0.25)), (0.012, take(LOW2, -4, 0.28), 0.9)),
]

# the cues the picture punches on: same frame, same name. (frame, name) -> (file, dB, anything else)
KICKS = {
    (0, "stamp"): (STAMP, 3, {"clear": 14, "clearAfter": 0.05}), (0, "sub"): (LOW, 3, {"clear": 14, "clearAfter": 0.05}),
    (233, "case_click"): (CASE, 0, {"clear": 12}), (233, "wood"): (WOOD, 0, {"clear": 12}),
    (440, "stamp"): (STAMP2, 0, {}), (440, "sub"): (LOW2, 0, {}),
    (560, "stamp"): (STAMP3, 0, {}),
    (1413, "paper"): (PAPER2, 2, {"clear": 10}), (1413, "sub"): (LOW, 0, {"clear": 8}),
    (1516, "paper"): (PAPER, 0, {"clear": 10, "clearAfter": 0.03}),
    (2228, "paper"): (STAMP, 0, {}),
    (4142, "stamp"): (STAMP2, 0, {}),
}
v1 = json.loads((V1 / "timeline.json").read_text("utf-8"))
kick_names = {k for _, k in KICKS}
old_kicks = sorted((c["f"], c["key"]) for c in v1["sfx"] if c["key"] in kick_names)
assert old_kicks == sorted(KICKS), f"the camera's cues have moved: {old_kicks}"
for (f, k), (file, db, more) in KICKS.items():
    if k == "sub":  # the same hit, with the knock a phone can play
        file = stack(f"kick_{f}", (0, take(file, hit=False)), body=True)[0]
    cues.append({"key": k, "f": f, "db": db, "file": file, **more})

# ------------------------------------------------------------------------------------------------ things that go on
# the press: a shutter on every flash that's in the picture
flashes = AT["flashes"]
cameras = bed(flashes[0] - 0.3, 3, "cameras", (0, take(SHUTTER, 0, 0.14), 1, -0.4), (0.13, take(SHUTTER2, 0, 0.14), 0.9, 0.4),
              *[(t - flashes[0] + 0.3, take((SHUTTER, SHUTTER2)[i % 2], (0, 3, -2)[i % 3], 0.1), 0.8, 0.45 * (-1) ** i) for i, t in enumerate(flashes)], clear=9)

# rule 1: the dark hall
hall_take = load(SFX / HALL)


def air(seconds, opens=False):
    """The room's own sound, dull; where the camera travels (opens), it brightens and swells and closes again."""
    x = hall_take[N(11.0) : N(11.0) + N(seconds)]
    y = low(x, 420, 3)
    if opens:
        k = np.sin(np.pi * np.arange(len(x)) / len(x)) ** 2
        y = y * (1 - k)[:, None] * 0.5 + low(x, 3200, 2) * k[:, None] * 1.4 + low(x, 110, 4) * k[:, None] * 2.0
    return full(faded(y, 0.12, 0.08))


tone = bed(7.02, -15, "hall_air", (0, air(4.56)), kind="place")
STEPS = [AT["morning"] - 0.45, AT["morning"] + 0.5, *AT["steps"]]  # two in the dark, then the ones we see him take
steps = bed(STEPS[0], 0, "footsteps", *[p for i, at in enumerate(STEPS) for p in (
    (at - STEPS[0], take((WOOD, WOOD2)[i % 2], -6 - (i % 2), 0.18), 0.75 + 0.05 * i, 0.3 * (-1) ** i),
    (at - STEPS[0], take(THUD2, 2 * (i % 2), 0.16), 0.55, 0.3 * (-1) ** i))])
mic = bed(7.62, 9, "mic_tap", (0, take(THUD2, 5, 0.12)), (0, take(CLICK, -2, 0.05), 1.0), (0.004, struck([1870, 3050, 4700], 0.3, (2000, 6000), 0.1), 0.15), (0.17, take(THUD2, 5, 0.1), 0.12))

# rule 2: the camera moves over the desk, up to the town, up the tower
moves = []
for i, (at, sweep, long) in enumerate(((22.95, 22.6, 1.4), (54.35, 54.35, 1.7), (63.75, 63.25, 1.1))):  # each peaks in a pause
    moves.append(bed(sweep, -7, f"lens_air_{i}", (0, air(long, opens=True)), kind="place", clear=5))
    moves.append(bed(at + (0.3, 0.3, -0.17)[i], 0, f"lens_rustle_{i}", (0, take(PAPER, -7 + 2 * i, 0.4, False), 0.8, -0.3), (0.17, take(WOOD3, -11, 0.14), 0.5, 0.3), (0.26, take(PAPER2, -5, 0.12), 0.5, 0.2), clear=8))

# the toy runs down
at, gap, parts, i = 0.0, 0.2, [], 0
while at < 2.5:
    parts.append((at, pawl(0.85 - i * 0.012 + 0.04 * (i % 2)), 1 - 0.012 * i, 0.15 * (-1) ** i))
    at, gap, i = at + gap, gap * 1.16, i + 1
clockwork = bed(25.95, 1, "clockwork", *parts, clear=7)
paper = bed(31.98, 3, "newspaper", (0, take(RIFFLE, -7, 0.4, False), 0.8), (0.04, take(PAPER, -5, 0.4, False)), (3.32, take(PAPER2, -3, 0.35), 0.8), (3.4, take(CARD, -4, 0.3), 0.8))
# the discs fan out across the wood, each one sliding off the last and ticking down, in the breath after "discs"
fan = bed(AT["discs_done"] - 0.01, 0, "discs_fan", *[p for i in range(6) for p in (
    (0.075 * i, slide(0.07, 3000, 10000), 0.35, -0.5 + 0.2 * i),
    (0.075 * i + 0.045, disc_case(0.95 - 0.07 * i), 0.9, -0.5 + 0.2 * i))])


# a glass pad as the name's uncovered, in the strings' own key. Our notes, nothing of Sony's
def bloom():
    s = 1.8
    t = np.arange(N(s)) / SR
    y = np.zeros((len(t), 2))
    for i, f in enumerate((130.81, 196.0, 293.66, 311.13, 392.0)):
        for c, detune in ((0, 0.998), (1, 1.002)):
            y[:, c] += np.sin(2 * np.pi * f * detune * t + i) * np.interp(t, [0, 0.12 + 0.05 * i, 0.8, s], [0, 1, 0.7, 0]) * 0.5
    for i, f in enumerate((783.99, 1174.66, 1567.98, 2093.0)):
        at = N(0.09 * i)
        u = t[: len(t) - at]
        ring = (np.sin(2 * np.pi * f * u) * np.exp(-u / 0.55) + 0.3 * np.sin(2 * np.pi * f * 2.76 * u) * np.exp(-u / 0.18)) * np.minimum(1, u / 0.015)
        y[at:, i % 2] += ring * 0.45
        y[at:, 1 - i % 2] += ring * 0.2
    return full(faded(hall(y, 0.35, 1.6), 0.02, 0.5))


glass = bed(AT["name"] + 0.95, 0, "glass_bloom", (0, bloom()), clear=10)  # as the word ends
at, gap, parts = 0.0, 0.17, []
while at < 0.82:
    parts.append((at, take(TICK3, 2 + at * 10, 0.03), 0.8))
    at, gap = at + gap, max(0.035, gap * 0.87)
spin = bed(AT["disc_out"] - 0.48, 0, "spin_up", *parts)
FALL = AT["falls"]
carts = bed(FALL[0], 3, "cartridges", *[(at - FALL[0], cartridge(1.25 - 0.045 * i), 0.75 + 0.025 * i, 0.3 * (-1) ** i) for i, at in enumerate(FALL)], clear=7)
UP = list(zip(AT["cards_up"], (-0.35, 0.35, 0.0, 0.0)))
DOWN = list(zip(AT["cards_down"], (-0.7, -0.5, -0.6, -0.2)))
cards = bed(UP[0][0], 0, "cards", *[(at - UP[0][0], take(CARD, 2 + i, 0.12), 0.75, pan) for i, (at, pan) in enumerate(UP)],
            *[p for i, (at, pan) in enumerate(DOWN) for p in ((at - UP[0][0], take(PAPER2, -3 - i, 0.14), 0.9, pan), (at - UP[0][0], take((WOOD, WOOD2, WOOD3, THUD2)[i], -3, 0.12), 0.8 if at < 53 else 0.5, pan))])


# relays: one big one for each row as it lights, climbing, and a small one for each window
def relays(name, at, db, which, a, b, **more):
    on = [w for w in MOVES[which] if a <= w["t"] <= b]
    top = max(w["floor"] for w in on)
    rows = {}
    for w in on:
        rows.setdefault(w["floor"], w["t"])
    parts = [(t - at, relay(0.7 + 0.8 * floor / max(1, top)), 1.0, 0.0) for floor, t in rows.items()]
    parts += [(w["t"] - at, relay(1.3 + 0.9 * w["floor"] / max(1, top)), 0.28, (w["bay"] - 2) * 0.35) for w in on]
    return bed(at, db, name, *parts, **more)


relay33 = relays("relays_33", MOVES["on33"][0]["t"] - 0.02, 1, "on33", 54.9, 57.6, clear=8)
relay100 = relays("relays_100", MOVES["on100"][0]["t"] - 0.02, 3, "on100", 59.1, 60.30, clear=11)


def wound(start, base):
    """A turn of the key: eight teeth, closer together and higher as the spring gets tight."""
    at, out = start, []
    for i in range(8):
        out.append((at, pawl(base + i * 0.025), 0.7 + 0.04 * i, -0.2))
        at += 0.048 - 0.002 * i
    return out


# wound twice, in the two gaps the narrator leaves: after "rival", and after "want?"
w1, w2 = bed(65.86, 0, "ratchet_1", *wound(0.0, 0.9), *wound(0.2, 1.0), clear=8), bed(AT["key_tooth"] + 0.2, 0, "ratchet_2", *wound(0.0, 1.05), clear=8)
FEET = AT["footfalls"]
BEGIN, DONE = AT["walk_from"], AT["walk_to"]
unwinding = [(k * (DONE - BEGIN) / 18, pawl(1.25 - 0.012 * k), 0.4, 0.1) for k in range(18)]  # the key turns back as it walks: a tooth every 30 degrees
walk = bed(BEGIN, 0, "toy_walk", *unwinding, *[(at - BEGIN, take((WOOD, WOOD3)[q % 2], 4.2 - 0.8 * q, 0.08), 0.45 + 0.055 * q, 0.3 * (-1) ** q) for q, at in enumerate(FEET)], clear=10)
off = sorted(MOVES["off33"][::4] + MOVES["off100"][::9], key=lambda w: w["t"])
off = [w for w in off if AT["town_off"] <= w["t"] <= 71.74]
dark = bed(AT["town_off"], 0, "town_off", (0, relay(0.5)), *[(w["t"] - AT["town_off"], relay(0.8 + 0.07 * w["floor"]), 0.55, (w["bay"] - 2) * 0.3) for w in off], clear=10)

beds = [cameras, tone, mic, steps, *moves, fan, clockwork, paper, glass, spin, carts, cards, relay33, relay100, w1, w2, walk, dark]

# ------------------------------------------------------------------------------------------------ write it down
quiet = [x for x in cues + beds if x["db"] < 0 and x.get("kind") != "place"]
assert not quiet, f"a hit or a thing is under 0: {quiet}"
score()
plan = {**v1, "sfx": sorted(cues, key=lambda c: c["f"]), "beds": beds}
plan["musicDips"] = [{"from": F(7.00), "to": d["to"]} if d["from"] == F(11.60) else d for d in v1["musicDips"]]  # rule 1
TL.write_text(json.dumps(plan, indent=1), "utf-8")
# act 3 turns on the name now, not on the bench
(VID / "data" / "score_cues.json").write_text(json.dumps({"acts": [0, 11.6, 23.57, 41.55, 54.9], "end": 72.09}), "utf-8")
cfg = json.loads((V1 / "video.json").read_text("utf-8"))
for k in ("passed", "texture", "textureDb"):
    cfg.pop(k, None)
cfg["musicBedPath"] = "playstation-rival/data/bed_v5.wav"
cfg["musicUnderVoice"], cfg["musicLiftGaps"] = 11, 10
cfg["voicePocketDb"], cfg["voicePocketFast"] = 3, True  # rule 5, opening and shutting with each syllable
cfg["musicGivesWay"] = [{"from": 41.55, "to": 42.5, "db": 6}, {"from": 60.35, "to": 66.0, "db": 13}]
cfg["ceilingDb"] = -2.1  # the hits are hard enough to come out of the encoder 0.6 dB over
(ROOT / "video.json").write_text(json.dumps(cfg, indent=1) + "\n", "utf-8")
print(f"{len(cues)} cues and {len(beds)} running sounds")

sys.path.insert(0, str(ROOT / "engine" / "scripts"))
import foley  # noqa: E402

foley.gate(plan["sfx"], plan["fps"], silences=[], twist=(F(58.98), F(59.89)), reveals=[], dips=plan["musicDips"], rings=plan["rings"], length=plan["durationInFrames"])
