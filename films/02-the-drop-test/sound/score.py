"""The film's score, one arc, laid on its words and on its stages: a pause that moves takes the score with it.

    the private engine runs this file, and it writes score/film.wav

0:00   a cold pulse in the bass, with bows thrown at it, under held strings. It opens for thirty seconds, and is let go when the iPhone is: then there is the air, and the floor
0:36   glass: one note comes out of the dark on "afraid", and is a chord when the sheet is turned round. It is cut off with the light it stands for
0:50   a clock, and the pulse again. Its beat is the press's: whatever the four stamps do, the four blows and every tick between them are on their frames.
       Every bow there is trembles under it, a step up for every stamp
1:00   the basses go down, a step at a time, and what is over them goes up. It may only grow: the last step down is the floor's own note, as the stage goes dark, and then it is cut off dead,
       before "The iPhone failed the drop". There is no music until the other one lands
1:08   the floor's own note, which grows into the first frame

What keeps time is made here, because a recording keeps its own. The great chord can be bought: score/swell-2, one in A minor, held. It goes over the bows made here from "2013" on, OVER says how loud, and nothing waits for it: without it the basses go on down.
"""
import functools
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, fftconvolve, filtfilt, iirnotch, resample_poly, sosfilt, sosfiltfilt

import again
import bosses
import drop
import wall
from stage_core import acts, film, heard, mix, sound
from stage_core.acts import end, word
from stage_core.score import broken, phone, piece, reverse_riser
from stage_core.sound import RATE, band, db, loudness, n, noise, write
from stage_core.tools import Missing

LONG = acts.LENGTH * RATE // 60
END = LONG / RATE
LET_GO, SLAP, TURNED, KILLED, STAMPS, LAST = drop.Test.GO, drop.Test.HIT, wall.Lost.TURNS + .20, wall.Lost.KILLED, wall.Delayed.STAMPS, again.Again.HIT
SOLD = word(18, 9, expect="2013")                           # "2013"
DARK = bosses.Sold.DARK                      # the stage behind Elop
DRY = word(19, expect="the") - .10                         # nothing from here until it lands
BEAT = SLAP / round(SLAP / .526)             # as many whole beats as there are to the slap, at 114 a minute or near it
hz = lambda note: 440 * 2 ** ((note - 69) / 12)


class Paper:
    """Two ears as long as the film, and round: what is still sounding when the film ends goes on at its start."""

    def __init__(self):
        self.x = np.zeros((2, LONG))

    def put(self, t, x, side=0.0):
        x = sound.panned(x, side) if x.ndim == 1 else x
        i = n(t)
        assert i >= 0 and x.shape[1] < LONG, (t, x.shape)
        a = min(x.shape[1], LONG - i)
        self.x[:, i:i + a] += x[:, :a]
        self.x[:, :x.shape[1] - a] += x[:, a:]

    def in_hall(self, much):
        wet = np.array([fftconvolve(np.r_[a[-n(4):], a], b)[n(4):n(4) + LONG] for a, b in zip(self.x, HALL)])
        return self.x + much * wet


def along(t0, t1, *keys):
    """Straight runs between (second of the film, value) keys, for every sample from t0 to t1."""
    return np.interp(np.arange(n(t1 - t0)) / RATE + t0, *zip(*keys))


# ---- what keeps time -------------------------------------------------------------------------------------------------

@functools.lru_cache(4096)
def plucked(note, bright, seconds):
    """One note of the pulse: two strings of a synthesizer a little apart. Its top goes first. `bright`: 0 to 10."""
    t, f = np.arange(n(seconds)) / RATE, hz(note)
    top, out = 130 * 2 ** (bright * .42), 0
    for cents, side in ((-5, 1.0), (6, .8)):
        for h in range(1, min(int(5000 / f), 40) + 1):
            g = f * h * 2 ** (cents / 1200)
            fall = 1 / (1 + (g / top) ** 2) ** 1.1
            out = out + side * fall / h ** .85 * np.sin(2 * np.pi * g * t + h * h * .7) * np.exp(-t * (3.0 + 8.5 * (g / top) ** .5))
    low = np.sign(np.sin(np.pi * f * t)) * np.exp(-t * 7)                        # and an octave under them, as square as a relay
    out = np.tanh(2.6 * out + .55 * band(low, 0, 420) + .30) - math.tanh(.30)    # driven until it growls
    return out * np.minimum(t / .003, 1) * np.clip((seconds - t) / .025, 0, 1)


def pulse(p, t0, t1, beat, notes, loud, bright, keep=lambda t: True):
    """Two notes to a beat from t0 until t1. `notes(k)`: which, for the k-th. `loud`, `bright`: keys in seconds of the film."""
    k = 0
    while (t := t0 + k * beat / 2) < t1 - .02:
        if keep(t):
            g, b = np.interp(t, *zip(*loud)), np.interp(t, *zip(*bright))
            accent = (1.0, .55, .74, .60)[k % 4]
            x = plucked(notes(k), round(b + (.6 if k % 4 == 0 else 0), 1), min(beat * .62, .36))
            p.put(t, g * accent * x, .12 * (-1) ** k)
        k += 1


def dug(note, hard, seed):
    """One short note under many bows at once: thrown at the string, and stopped there."""
    t = np.arange(n(.40)) / RATE
    env = hard * np.minimum(t / .005, 1) * (.35 * np.exp(-(t / .05) ** 2) + .75 * np.exp(-(t / .17) ** 2)) * np.clip((.40 - t) / .05, 0, 1)
    return bowed(note, .40, seed, env, 6, 1.5, .25 if note < 40 else -.1, late=.014, each=9, wide=.35)


def tick(hard, seed, high):
    """A clock's: steel on steel, and the case it is in."""
    t = np.arange(n(.12)) / RATE
    x = sum(g * np.sin(2 * np.pi * f * (1.16 if high else 1.0) * t + i) * np.exp(-t / d) for i, (f, d, g) in enumerate(((690, .012, .7), (1730, .008, .9), (2610, .006, 1.0), (4350, .004, .6))))
    snap = band(noise(len(t), seed), 1800, 9000) * np.exp(-t / .0012)
    return hard * (x / abs(x).max() + .6 * snap / abs(snap).max())


def blow(hard, note, seed):
    """A drum as wide as a room, with the bass's lowest string in it."""
    t = np.arange(n(1.9)) / RATE
    f = hz(note)
    skin = np.sin(2 * np.pi * np.cumsum(f + 70 * np.exp(-t / .022)) / RATE) * np.exp(-t / (.22 + .16 * hard))
    wood = band(noise(len(t), seed), 120, 1500) * np.exp(-t / .020)
    wire = sum(np.sin(2 * np.pi * f * h * t + h) / h * np.exp(-t * (1.8 + .55 * h)) for h in range(2, 22))
    return np.tanh((1.2 + hard) * (skin + .35 * wood / abs(wood).max() + (.25 + .35 * hard) * wire / abs(wire).max()))


# ---- what doesn't ----------------------------------------------------------------------------------------------------

def glass(note, seconds, seed, up, down):
    """A wet finger round the rim of a glass: nearly one pure note, that shakes a little and takes its time."""
    t, g = np.arange(n(seconds)) / RATE, np.random.default_rng(seed)
    shake = 1 + .0009 * np.sin(2 * np.pi * (4.1 + g.uniform(-.5, .5)) * t + g.uniform(0, 6)) + .0006 * sound.drift(.8, seed, len(t))
    turn = 2 * np.pi * np.cumsum(hz(note) * shake) / RATE
    swell = 1 + .22 * np.sin(2 * np.pi * g.uniform(.28, .45) * t + g.uniform(0, 6))
    x = np.sin(turn) + .16 * np.sin(2.0 * turn + 1) + .10 * np.sin(2.76 * turn + 2) * np.exp(-t / 2) + .04 * np.sin(4.1 * turn)
    air = band(noise(len(t), seed + 1), hz(note) * .9, min(hz(note) * 2.4, 14000))
    return (x * swell + .05 * air / air.std()) * np.clip(t / up, 0, 1) ** 1.6 * np.clip((seconds - t) / down, 0, 1) ** 1.4


def hall(seed=910, size=(23, 38, 15), at=(11.5, 24, 1.4), from_=(12.5, 8, 1.1)):
    """What a concert hall adds, in two ears: the walls' first answers, each when a room of that size in metres gives it, and then all the rest. Its lows last longest."""
    g, long = np.random.default_rng(seed), n(3.4)
    t, out = np.arange(long) / RATE, []
    grid = np.array([(i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-1, 2) if (i, j, k) != (0, 0, 0)])
    there = np.where(grid % 2 == 0, grid * size + np.array(from_), (grid + 1) * size - np.array(from_))
    for ear in (-1, 1):
        far = np.linalg.norm(there - np.array(at) - (.35 * ear, 0, 0), axis=1)
        late = (far - np.linalg.norm(np.array(from_) - at)) / 343
        x = sum(band(noise(long, seed + 50 * ear + i), lo, hi) * math.sqrt(hi - lo) ** .25 * np.exp(-6.9 * t / lasts) for i, (lo, hi, lasts) in
                enumerate(((30, 90, 3.0), (90, 250, 2.8), (250, 700, 2.4), (700, 1800, 2.0), (1800, 4500, 1.4), (4500, 11000, .8))))
        x *= np.clip((t - .018) / .09, 0, 1) / np.sqrt((x ** 2).sum())
        first = np.zeros(long)
        for k, s in zip(np.abs(grid).sum(1), late):
            if .004 < s < .16:
                first[n(s)] += .80 ** k * np.linalg.norm(np.array(from_) - at) / (np.linalg.norm(np.array(from_) - at) + 343 * s) * g.choice((-1, 1), p=(.25, .75))
        first = band(first, 60, 5200, 1)
        x += .75 * first / np.sqrt((first ** 2).sum())
        out.append(x / np.sqrt((x ** 2).sum()))
    return np.array(out)


HALL = hall()


@functools.lru_cache(64)
def box(seed, air):
    """A wooden box, as what it answers to one knock: a few strong notes down low, then more and weaker ones. `air`: its own lowest, a double bass's 62 and a cello's 102."""
    g, t = np.random.default_rng(seed), np.arange(n(.20)) / RATE
    notes = np.r_[air * np.array([1, 1.62, 1.90, 2.45, 3.1, 3.7]) * g.uniform(.95, 1.05, 6), air * 4.2 * np.cumprod(g.uniform(1.02, 1.10, 48))]
    much = np.r_[(1.0, .9, 1.1, .6, .6, .7), g.uniform(.2, 1, 48) * (.9 / (1 + (notes[6:] / 1500) ** 2) + .25 * np.exp(-(np.log2(notes[6:] / 1900) / .5) ** 2))]
    x = sum(a * np.sin(2 * np.pi * f * t + g.uniform(0, 6.3)) * np.exp(-np.pi * f * t / q) * f for f, a, q in zip(notes, much, g.uniform(11, 26, 54)) if f < 7000)
    x = x / np.abs(np.fft.rfft(x, RATE))[int(air):900].mean()
    x[0] += .30
    return x


def bows(g, seconds, each):
    """One player's right arm: how much of the string it has, with the moments it turns round, its own and nobody else's."""
    few = np.arange(int(seconds * 500) + 2) / 500
    x, at = np.ones(len(few)), g.uniform(.4, 1.0) * each
    while at < seconds:
        x *= 1 - g.uniform(.45, .80) * np.exp(-(abs(few - at) / g.uniform(.018, .034)) ** 1.6)
        at += each * g.uniform(.65, 1.35)
    return few, x


def bowed(note, seconds, seed, env, many=7, bright=1.0, side=0.0, shiver=None, late=.07, each=1.5, wide=.22):
    """A desk after desk of players on one note, each with an arm, an ear, a box and a chair of their own. A string sticks to the bow and slips once a turn, and is roughest when it slips; the harder it is
    bowed the more there is of its top, and the less clean it is. `env`: how hard, for every sample. `shiver`: how far they tremble, the same way. `side`: where they sit.
    Not a recording, and not to be taken for one: what is bought goes over it."""
    g, m = np.random.default_rng(seed), n(seconds)
    t, out, f0 = np.arange(m) / RATE, np.zeros((2, m)), hz(note)
    heavy = f0 < 72
    hard = np.clip(env * (.45 + .45 * bright), 0, 1.3)
    for k in range(many):
        own = lambda: int(g.integers(1 << 30))
        waits, f = g.uniform(0, late), f0 * 2 ** (g.normal(0, 7) / 1200)
        shakes = g.uniform(.55, 1.1) * (.0038 if heavy else .0088) * np.sin(2 * np.pi * np.cumsum(g.uniform(4.4, 6.0) * (1 + .09 * sound.drift(.8, own(), m))) / RATE + g.uniform(0, 6.3)) * np.clip((t - waits - .12) / .45, 0, 1)
        sour = -.010 * g.random() * np.exp(-np.clip(t - waits, 0, None) / .05)                         # nobody is in tune at once
        turn = np.cumsum(f * (1 + shakes + sour + .0016 * sound.drift(2.5, own(), m) + .0012 * sound.drift(60, own(), m))) / RATE + g.random()
        p, d = turn % 1, f / RATE
        saw = 2 * p - 1
        a, b = p < d, p > 1 - d
        saw[a] -= 2 * p[a] / d - (p[a] / d) ** 2 - 1
        saw[b] -= ((p[b] - 1) / d) ** 2 + 2 * (p[b] - 1) / d + 1
        few, arm = bows(g, seconds, each)
        arm = np.interp(t, few, arm) * np.clip((t - waits) / g.uniform(.02, .06), 0, 1)
        if shiver is not None:
            beat = np.cumsum(g.uniform(10.5, 13.5) * (1 + .12 * sound.drift(2, own(), m))) / RATE + g.random()
            arm = arm * (1 - shiver * (.25 + .60 * abs(np.cos(np.pi * beat)) ** 2.2))
        rough = band(noise(m, own()), 350, 7500) * (.12 + np.exp(-p / .10) + .9 * np.exp(-np.clip(t - waits, 0, None) / .035) + .7 * (1 - arm) * (arm > .05))
        torn = 1 + .30 * np.clip(hard - .65, 0, 1) * np.where((turn // 1) % 2 < 1, 1, -1) * np.clip(sound.drift(3, own(), m), 0, 1.5)         # bowed too hard, it speaks on every other turn
        x = saw * torn * (1 + .16 * sound.drift(7, own(), m)) + (.10 + .24 * hard) * rough / rough.std()
        cuts = [sosfilt(butter(2, c * (.7 if heavy else 1), "lowpass", fs=RATE, output="sos"), x) for c in (420, 1300, 4200)]
        u = np.clip(hard, 0, 1) * 2
        x = .035 * hard * rough / rough.std() + cuts[0] * np.clip(1 - u, 0, 1) + cuts[1] * (1 - abs(u - 1)) + cuts[2] * np.clip(u - 1, 0, 1)
        x = fftconvolve(x, box(int(g.integers(6)), 62 if heavy else 102))[:m] * arm
        sits, i = side + wide * g.uniform(-1, 1), n(g.uniform(0, .009))                                 # and the ones at the back are later
        out[:, i:] += sound.panned(x * env, np.clip(sits, -1, 1))[:, :m - i]
    return out / math.sqrt(many)


def strings(p, t0, t1, notes, env, seed, bright=1.0, gain=1.0, shiver=None, **how):
    """A chord from t0 to t1, its lows on the right as an orchestra has them. `env` and `shiver`: keys in seconds of the film."""
    place = lambda k, note: (note, t1 - t0, seed + 100 * k, along(t0, t1, *env))
    side = lambda k, note: np.clip(.55 - .045 * (note - 28), -.6, .55) if note < 48 else (-.5, .35, -.2, .5, 0, .25, -.35, .15)[k % 8]
    with ThreadPoolExecutor() as at_once:
        for x in at_once.map(lambda it: bowed(*place(*it), bright=bright, side=side(*it), shiver=None if shiver is None else along(t0, t1, *shiver), **how), enumerate(notes)):
            p.put(t0, gain * x)


def part(keys, a, b, up, down):
    """Of a run of keys what is between a and b, come up to and let go of."""
    at = lambda t: float(np.interp(t, *zip(*keys)))
    return (a - .05, 0), (a - .05 + up, at(a)), *((t, v) for t, v in keys if a + up < t < b), (b, at(b)), (b + down, 0)


def felt(t0, t1, line, env):
    """What is under the basses: felt more than heard, and bent enough that a small speaker has something of it. `line`: the notes it slides down, and when."""
    t = np.arange(n(t1 - t0)) / RATE + t0
    keys = [(line[0][0], line[0][1]), *(k for (_, was), (at, to) in zip(line, line[1:]) for k in ((at - .04, was), (at + .10, to))), (t1, line[-1][1])]
    turn = 2 * np.pi * np.cumsum(hz(np.interp(t, *zip(*keys)))) / RATE
    x = np.sin(turn) + .35 * np.sin(turn * 1.0065 + 1) + .70 * np.sin(2 * turn + .5) + .28 * np.sin(3 * turn + 1)
    g = np.interp(t, *zip(*env)) * np.clip((t - t0) / .4, 0, 1)
    return np.tanh((1.0 + .8 * g) * x) * g


def bent(x, hot):
    """What a tape does to an orchestra that is too loud for it: the peaks lean on each other, and the lows grow a voice."""
    k = hot / (3 * np.sqrt((x[:, n(DARK):n(DRY)] ** 2).mean()))
    return np.tanh(k * x + .10) / k - math.tanh(.10) / k


@functools.lru_cache(1)
def spoken():
    """0 to 1 for every sample: is he speaking? It knows a little early, and lets go slowly."""
    return mix.speaking(told().mean(0), .07, .30, .06)


def loud_as(x, to):
    """With its last and greatest half second brought to so much, root mean square."""
    return x * to / np.sqrt((x[:, n(DRY - .5):n(DRY)] ** 2).mean())


def ridden(x, *keys):
    """Held to a curve, in dB: two low notes beside each other come and go by themselves, and this may only grow."""
    want = np.interp(np.arange(LONG) / RATE, *zip(*[(t, db(v)) for t, v in keys]), left=0, right=0)
    slow = lambda y: np.sqrt(uniform_filter1d(y, n(.30), mode="constant") + 1e-9)
    return x * np.clip(slow(want ** 2) / slow((x ** 2).mean(0)), 0, 3)


def breath(x, when, by=9, over=160, back=(.055, .19)):
    """Every bow is taken off at once: until `back` there is only what made them do it, and their lows."""
    high, t = sosfiltfilt(butter(2, over, "highpass", fs=RATE, output="sos"), x), np.arange(LONG) / RATE
    off = np.max([np.interp(t - s, (-.025, -.005, *back), (0, 1, 1, 0)) for s in when], axis=0)
    return x - (1 - db(-by * off)) * high


def nearer(x, much):
    """More of what a small speaker plays of it."""
    return x + much * band(x, 260, 2400, 1)


def makes_room(x, by, over=260):
    """What of it is over so many Hz gives him `by` dB while he speaks, and has them back when he stops. Its weight is under his voice, and gives nothing."""
    high = sosfiltfilt(butter(2, over, "highpass", fs=RATE, output="sos"), x)
    return x - (1 - db(-by * spoken())) * high


def low(seconds, note, seed):
    """The floor's note: what is left in the ground."""
    t, f = np.arange(n(seconds)) / RATE, hz(note)
    x = sum(g * np.sin(2 * np.pi * f * h * t * (1 + .0007 * (h % 3)) + h) for h, g in ((1, 1.0), (2, .8), (3, .55), (4, .30), (5, .22), (7, .10)))
    return np.tanh(1.2 * x * (1 + .18 * sound.drift(1.4, seed, len(t))))


# ---- the arc ---------------------------------------------------------------------------------------------------------

LOUD = {"pulse": -21.2, "strings": -21.8, "glass": -26.0, "clock": -23.0, "climb": -26.2, "blows": -24.5, "swell": -10.5, "floor": -22.0}          # LUFS, each where it is loudest for three seconds
OVER = 0.0                                   # dB: swell-2, when it is there, against the bows it is laid over. The two together are as loud as "swell" says


@functools.lru_cache(1)
def told():
    """The voice, as long as the film."""
    voice = mix.voiced(heard.of_the_film())
    return np.pad(voice, ((0, 0), (0, max(LONG - voice.shape[1], 0))))[:, :LONG]


def brought(x, to):
    """A layer, with the loudest three seconds of it at so many LUFS."""
    step = n(.5)
    at = max(range(0, LONG - n(3), step), key=lambda i: (x[:, i:i + n(3)] ** 2).sum())
    return x * db(to - loudness(x[:, at:at + n(3)]))


def layers():
    Dr, W, gap = drop.Drop, [word(k, expect=w) for k, w in enumerate(("nokia", "it", "before", "in", "the", "urgent", "but", "nokia's", "expensive", "nokia's", "but", "nokia", "it", "expensive", "they", "but", "nokia", "it", "the"), 1)], np.diff(STAMPS)
    L = lambda k: W[k - 1]

    # the pulse: E, and what it leans on, a bar at a time. It is let go when the phone is
    p = Paper()
    roots = [(0, 28), (L(3), 24), (L(4), 28), (L(5), 33), (L(7), 28), (L(8), 28), (L(9), 24), (L(10), 23)]
    root = lambda k: [r for t, r in roots if t <= k * BEAT / 2 + .05][-1]
    note = lambda k: root(k) + 12 + ((0, 12, 0, 7, 0, 12, 3, 7) if k * BEAT / 2 < L(5) else (0, 12, 1, 7, 0, 12, 3, 1))[k % 8]
    there = lambda t: not Dr.HIT - .12 < t < Dr.HIT + .18
    pulse(p, 0, LET_GO - .02, BEAT, note, ((0, .84), (Dr.HIT, .84), (L(3), .70), (L(4), .80), (L(5), .78), (L(7), .80), (L(8), .82), (L(10), .76), (LET_GO, .86)),
          ((0, 6.4), (Dr.HIT, 6.8), (Dr.HIT + .3, 5.4), (L(3), 5.6), (L(4), 6.4), (L(5), 5.8), (L(7), 6.2), (L(8), 6.6), (L(10), 7.4), (LET_GO, 9.0)), there)
    digs = (0, (0, 3, 6), .80), (L(3), (0, 6), .62), (L(5), (0, 3, 6), .76), (L(8), (0, 3, 6), .88), (L(9), (0, 3, 5, 6), .86), (L(10), (0, 2, 3, 5, 6), .88)
    for k in range(math.ceil((LET_GO - .02) / (BEAT / 2))):
        t = k * BEAT / 2
        _, where, hard = [d for d in digs if d[0] <= t + .05][-1]
        if k % 8 in where and there(t):
            lean = k % 8 == 6 and t > L(5)                                       # a half tone up, and back
            p.put(t, 1.5 * dug(root(k) + 12 + lean, hard, 900 + 2 * k)), p.put(t, 1.7 * dug(root(k) + (12 if root(k) < 26 else 0), hard * (1.0 if k % 8 == 0 else .8), 901 + 2 * k))
    yield "pulse", nearer(p.in_hall(.16), .9)

    # the strings under it
    q = Paper()
    swells = lambda a, b, top, f=.7: ((a, 0), (a + (b - a) * f, top), (b, 0))
    strings(q, 0, L(3) + .6, (28 + 12, 47, 52), ((0, .55), (Dr.HIT, .30), (L(2), .30), (L(3), .75), (L(3) + .6, 0)), 1)
    strings(q, L(3) - .3, L(4) + .5, (36, 48, 55, 64), swells(L(3) - .3, L(4) + .5, .9), 2)
    strings(q, L(4) - .2, L(5) + .4, (40, 52, 59, 66), swells(L(4) - .2, L(5) + .4, 1.0, .5), 3)
    strings(q, L(5) - .2, L(7) + .4, (33, 45, 52, 60), swells(L(5) - .2, L(7) + .4, .75, .6), 4)
    strings(q, L(7) - .2, L(8) + .4, (40, 47, 55, 58), swells(L(7) - .2, L(8) + .4, .65), 5)
    strings(q, L(8) - .2, L(9) + .4, (40, 52, 55), swells(L(8) - .2, L(9) + .4, .7), 6)
    strings(q, L(9) - .2, L(10) + .4, (36, 48, 55, 59), swells(L(9) - .2, L(10) + .4, .85), 7)
    strings(q, L(10) - .2, SLAP + .02, (35, 47, 54, 57, 64, 69), ((L(10) - .2, 0), (L(10) + 1.2, .6), (LET_GO - .16, 1.0), (LET_GO, .42), (SLAP, .90), (SLAP + .02, 0)), 8, 1.5)
    strings(q, SLAP - .01, L(11) + 1.6, (28, 40, 47), ((SLAP - .01, 0), (SLAP + .25, .80), (L(11), .62), (L(11) + 1.6, 0)), 9, .8)
    strings(q, L(11) + .2, TURNED + 1.2, (40, 46, 52), ((L(11) + .2, 0), (L(11) + 1.4, .58), (TURNED - .1, .95), (TURNED + 1.2, 0)), 10, 1.0)
    strings(q, TURNED - .1, L(13) + .4, (28, 40, 47), swells(TURNED - .1, L(13) + .4, .55, .3), 11, .6)
    strings(q, L(13) - .4, KILLED + .05, (24, 36, 43), ((L(13) - .4, 0), (L(13) + .6, .60), (L(14), .55), (KILLED, .75), (KILLED + .05, 0)), 12, .6)
    strings(q, KILLED, L(16) + 2.4, (27, 39, 40), ((KILLED, 0), (KILLED + .35, 1.3), (end(15), .95), (L(16) + 1.2, .45), (L(16) + 2.4, 0)), 13, 1.0)                # two notes that can't stand each other
    yield "strings", makes_room(q.in_hall(.28), 4)

    # glass
    g = Paper()
    for k, (note_, a, b, up, loud) in enumerate(((83, L(11) - .1, KILLED, 2.0, .62), (76, TURNED - .25, KILLED, .5, 1.0), (90, TURNED - .02, KILLED, .7, .42), (79, L(12) + 1.3, KILLED, 1.1, .6),
                                                 (72, L(13) - .2, KILLED, .9, .7), (86, L(13) + .5, KILLED, 1.0, .40))):
        x = loud * glass(note_, b - a, 40 + k, up, .05)
        g.put(a, x, (-.5, .1, .6, -.2, .3, -.6)[k])
    u = np.arange(n(.75)) / RATE                                                   # its light is killed: what is left of it goes flat
    for k, note_ in enumerate((76, 83, 72)):
        turn = 2 * np.pi * np.cumsum(hz(note_) * 2 ** (-2.2 * (u / .75) ** 1.4 / 12)) / RATE
        g.put(KILLED, .55 * np.sin(turn) * np.exp(-u / .22) * np.clip((.75 - u) / .1, 0, 1) * np.minimum(u / .004, 1), (-.4, .3, .1)[k])
    yield "glass", g.in_hall(.45)

    # the clock and the pulse again, on the press's time: so many ticks to a stamp, and the closer those come the closer these do
    c, many = Paper(), max(round(gap[0] / .26), 2)
    first = gap[0] / many
    back = int((STAMPS[0] - L(16)) / first)
    times = [STAMPS[0] - k * first for k in range(back, 0, -1)] + [s + d * k / many for s, d in zip(STAMPS, gap) for k in range(many)] + [STAMPS[-1]]
    for k, t in enumerate(times):
        left = len(times) - 1 - k
        on = np.interp(t, (times[0], STAMPS[0], STAMPS[-1]), (.60, .74, .76))
        struck = any(abs(t - s) < .01 for s in STAMPS)                           # there it is the press that keeps the time
        c.put(t, tick(on * (.25 if struck else 1.0 if left % many == 0 else .62), 500 + k, left % 2 == 0), .35 if left % 2 else -.25)
        if t < STAMPS[-1] - .01:
            b = np.interp(t, (times[0], STAMPS[0], STAMPS[-1]), (6.4, 8.0, 9.8))
            root = 40 if t < STAMPS[0] - .01 else (40, 41, 43)[sum(t >= s - .01 for s in STAMPS) - 1]             # it goes up a step for every one
            c.put(t, on * 1.1 * (.30 if struck else 1.0 if left % many == 0 else .72) * plucked(root + (0, 12, 1, 7)[-left % 4], round(b, 1), .30), .10)
            if not struck and (left % many == 0 or left % (2 * many) == many + 1):
                c.put(t, 1.3 * dug(root, .45 + .6 * on, 1500 + k))
    says = dict(by=12, back=(.15, .28))                                          # long enough for the "de" of "delayed"
    yield "clock", breath(nearer(c.in_hall(.12), .6), STAMPS, **says)

    # and all the bows there are, trembling, a step up for every stamp, until the last one
    s_, up = Paper(), ((L(16) + .1, 0), (L(16) + 1.6, .34), (L(17), .52), (STAMPS[0], .80), (STAMPS[-1], 1.12), (STAMPS[-1] + .03, 0))
    strings(s_, L(16) + .1, STAMPS[-1] + .03, (28, 40, 47), up, 14, 1.2, 1.25, ((0, .95),))
    for k, (a, b, notes) in enumerate(zip((L(17) - .3, *STAMPS), (*STAMPS, STAMPS[-1] + .03), ((52, 55), (53, 59), (55, 60), (57, 63)))):
        strings(s_, a, b, notes, part(up, a + .05, b - .03, .06, .03), 1400 + 300 * k, 1.35, .8, ((0, .95),), late=.02)
    yield "climb", makes_room(breath(nearer(s_.in_hall(.22), .4), STAMPS, **says), 3)
    great = recorded("swell-2", None)
    roots = (33, 31, 29, 28) if great is None else (33, 31, 33, 33)              # with it the basses stay on its root, and without it they go down to the floor's own note
    b_ = Paper()
    for k, t in enumerate(STAMPS):
        b_.put(t, (.62 + .13 * k) * blow(k / 3, (28, 29, 31, 28)[k], 600 + k))
    b_.put(Dr.HIT, .34 * blow(.4, 28, 610)), b_.put(0, .30 * blow(.2, 28, 611)), b_.put(SOLD, .50 * blow(1, roots[2], 612))
    yield "blows", b_.in_hall(.35)

    # sold: the basses go down a step at a time, what is over them goes up, and the last step down is the floor's own note, as the stage goes dark. Nothing lets it rest
    w, one, sell, start = Paper(), word(18, 4, expect="one"), word(18, 13, expect="sell"), STAMPS[-1] + .05
    grow = (start, .12), (start + .5, .28), (one, .34), (SOLD - .05, .46), (SOLD + .20, .74), (sell, .92), (DARK - .03, 1.10), (DARK + .16, 1.40), (DRY, 1.75)
    tears = (start, 0), (one, .15), (SOLD, .35), (DARK, .75), (DRY, 1)
    r = np.array(roots)
    parts = [(start, one, r[0] + (0, 12), 10), (one, SOLD, r[1] + (0, 12), 10), (SOLD, DARK, r[2] + (0, 12, 12), 10), (DARK, DRY, r[3] + (0, 0, 12, 12), 11),
             (start, DRY, (45, 52, 57), 8), (SOLD - .4, DRY, (60,), 8), (one, SOLD, (59,), 7), (SOLD, sell, (64,), 7), (sell, DARK, (62, 65) if great is None else (64, 69), 7), (DARK, DRY, (64, 69, 72), 8)]
    for k, (a, b, notes, many) in enumerate(parts):
        strings(w, a - .05, b + .16, notes, part(grow, a, b, .10, .14), 800 + 1000 * k, 1.15, 1.35 if notes[0] < 50 else .60, tears, many=many)
    w = bent(w.in_hall(.38), 1.1)
    if great is not None:
        w = w + over(great, w, grow)
    high = sosfiltfilt(butter(2, 230, "highpass", fs=RATE, output="sos"), w)
    lows = Paper()
    lows.put(start, felt(start, DRY + .02, tuple(zip((start, one, SOLD, DARK), roots)), grow))
    lows = loud_as(w - high, 1) * .75 + loud_as(lows.x, 1) * .85
    lows = ridden(lows, (start, -15), (start + .5, -10.5), (one, -9), (SOLD - .05, -6.8), (SOLD + .25, -4.8), (sell, -4.0), (DARK - .02, -3.2), (DARK + .10, 0), (DRY, 1.0))
    yield "swell", bent(breath(makes_room(loud_as(high, db(-3.0)), 6), [DARK]) + lows, 2.0)                # and no peak of it is so tall that it pushes everything down

    # the ground, and round again
    f = Paper()
    f.put(LAST + .02, low(END - LAST + 1.4, 28, 700) * along(LAST + .02, LAST + .02 + (END - LAST + 1.4), (LAST + .02, 0), (LAST + .5, .50), (END - .9, .62), (END, 1.0), (END + .1, .75), (END + 1.35, 0)))
    f.put(LAST + .6, sum(bowed(k, END - LAST + .2, 720 + k, along(LAST + .6, LAST + .6 + (END - LAST + .2), (LAST + .6, 0), (END - .05, .9), (END + .3, .4), (END + .75, 0))) for k in (40, 47)))
    yield "floor", f.in_hall(.25)


def recorded(name, else_):
    """What was bought, or what stands in for it."""
    try:
        return piece(name)
    except Missing:
        return else_


def over(x, bows, grow):
    """One long chord that was bought, from where it speaks to where it is cut. Whatever its own level does, it grows as the bows under it do.

    It came as D major, and lets go after 3.3 s. Played a fourth slower it is on this film's A and lasts 4.4, and it is heavier. Its major third is taken out: the bows have the minor one."""
    x = resample_poly(x, 4, 3, axis=1)
    for f in hz(np.array((37, 49, 61, 73))):
        x = filtfilt(*iirnotch(f, 14, RATE), x)
    e = np.sqrt(uniform_filter1d((x ** 2).mean(0), n(.02)))
    x = x[:, np.argmax(e > .25 * e.max()):][:, :n(DRY - SOLD + .02)]
    p = Paper()
    p.put(SOLD, x / np.sqrt((x ** 2).mean()) * np.minimum(np.arange(x.shape[1]) / n(.006), 1))
    half = np.sqrt((x[:, :x.shape[1] // n(.5) * n(.5)] ** 2).mean(0).reshape(-1, n(.5)).mean(1))
    print(f"  swell-2: {x.shape[1] / RATE:.2f} of the {DRY - SOLD:.2f} s it has to last, and its quietest half second is {20 * np.log10(half.max() / half.min()):.0f} dB under its loudest")
    x = ridden(p.x, *((t, 20 * math.log10(v)) for t, v in ((SOLD, along(SOLD, SOLD + .01, *grow)[0]), *(k for k in grow if k[0] > SOLD))))
    both = [np.sqrt((y[:, n(SOLD):n(DRY)] ** 2).mean()) for y in (bows, x)]
    return x * db(OVER) * both[0] / both[1]


def main(_=()):
    voice = told()
    out, said = np.zeros((2, LONG)), mix.speaking(voice.mean(0), .03, .12) > .9
    for name, x in layers():
        x = brought(x, LOUD[name])
        out += x
        on = np.sqrt((x ** 2).mean(0).reshape(-1, RATE // 60).mean(1)) > 10 ** (-52 / 20)
        i = np.flatnonzero(on) / 60
        print(f"  {name:<8} {i[0]:6.2f} to {i[-1]:6.2f}")
    start = out[:, :n(.5)]
    rise = reverse_riser(start, .9, -4)
    out[:, -rise.shape[1]:] += rise
    t = np.arange(LONG) / RATE
    out *= np.interp(t, (0, DRY - .004, DRY + .010, LAST - .002, LAST, END), (1, 1, 0, 0, 1, 1))               # dead, and dry
    for a, b, what in ((0, word(3, expect="before"), "the hook"), (word(3, expect="before"), word(5, expect="the"), "the wall, and Jobs"), (word(5, expect="the"), word(8, expect="nokia's"), "the report"), (word(8, expect="nokia's"), SLAP, "the bench and the test"), (SLAP, TURNED, "afraid"), (TURNED, KILLED, "glass"),
                       (KILLED, word(16, expect="but"), "killed"), (word(16, expect="but"), STAMPS[0], "the clock"), (STAMPS[0], word(18, expect="it"), "four times"), (word(18, expect="it"), DRY, "sold"), (LAST, END, "the ground")):
        on = np.zeros(LONG, bool)
        on[n(a):n(b)] = True
        on &= said
        if on.sum() > RATE // 2:
            v, m = voice[:, on], out[:, on]
            print(f"  {a:6.2f} to {b:6.2f}  {what:<24} {loudness(v) - loudness(m):5.1f} LU under the voice, {phone(v) - phone(m):5.1f} on a phone")
    out = mix.held(out, -1.0)                                                    # a file holds no more
    wrong, least, most = broken(out)
    print("  nothing is broken" if not wrong else "  " + "; ".join(wrong), f"(quietest 50 ms {least:.0f} dB, steepest fall {most:.0f} dB)")
    write(film.here("score", "film.wav"), out)
    print(f"score/film.wav: {END:.1f} s, peak {20 * np.log10(abs(out).max()):.1f} dB, a beat is {BEAT:.4f} s, the stamps are {', '.join(f'{g:.2f}' for g in np.diff(STAMPS))} s apart")
