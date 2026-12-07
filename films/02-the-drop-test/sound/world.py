"""What the film's own world sounds like: two phones, what lets go of them and a floor, the rooms they are in, lamps, paper, pins, a press, a lit sign. When, how hard and where each blow falls comes from the fall itself,
and the rest from its stage, so no sound can drift off the picture."""
import numpy as np

import again
import bench
import bosses
import drop
import held
import pieces
import report
import wall
from stage_core import acts, foley, sound, world
from stage_core.sound import BUILDING, band, n, noise, plate, ring, struck, wet

SMALL = sound.room(.35, .6, 5)            # an office at night, and a bench
GALLERY = sound.room(.80, .5, 9)           # a room with a cloth wall and a hard floor
GLASS = plate(*pieces.FRONT[:2], .0011, 1500, 15000)                            # its notes as a loose sheet. Glass and steel bend alike: both are as stiff for their weight


def blow(hard, seed):
    """135 grams of aluminium and glass on a floor that doesn't give. `hard` is 1 for the first."""
    g, t = np.random.default_rng(seed), np.arange(n(.6))
    dull = .35 + .65 * hard                                                     # a soft blow has no top
    slap = band(noise(n(.6), seed), 260, 2200 + 5200 * dull) * np.exp(-t / n(.0045 + .004 * hard))
    case = np.array([312, 468, 655, 890, 1240, 1710, 2360]) * g.uniform(.97, 1.03)
    body = ring(case, (.10, .09, .075, .06, .045, .03, .02), (.8, 1, 1, .9, .7, .45, .3 * dull), .6, seed + 1)
    weight = np.sin(2 * np.pi * np.cumsum(62 + 60 * np.exp(-t / n(.018))) / n(1)) * np.exp(-t / n(.070))
    x = 1.0 * slap / abs(slap).max() + .75 * body / abs(body).max() + .55 * hard * weight
    return np.tanh(1.4 * x)


def glass(seed=40):
    """The glass goes: one bright tick, then what is left giving way bit by bit, slower and slower."""
    g, out = np.random.default_rng(seed), np.zeros(n(1.1))
    at, gap = 0.0, .0035
    while at < .85:
        k = g.choice(len(GLASS), 7, replace=False)
        hit = ring(np.array(GLASS)[k] * g.uniform(.9, 1.2), g.uniform(.010, .045, 7), g.uniform(.2, 1, 7), .06, int(g.integers(1 << 30)))
        tick = band(noise(n(.06), int(g.integers(1 << 30))), 3000, 12000) * np.exp(-np.arange(n(.06)) / n(.0011))
        hit = (.6 * hit / abs(hit).max() + tick / abs(tick).max()) * (1.0 if at == 0 else g.uniform(.10, .55) * np.exp(-at / .30))
        i = n(at)
        out[i:i + len(hit)] += hit[:len(out) - i]
        at, gap = at + gap * g.exponential(1.0) + .0006, gap * 1.085
    return out


def bits(seed=60):
    """And what flew off comes down round it."""
    g, out = np.random.default_rng(seed), np.zeros(n(1.6))
    for _ in range(70):
        f = g.uniform(4600, 11500)
        hit = ring((f, f * 1.61, f * 2.2), (.035, .02, .012), (1, .5, .2), .05, int(g.integers(1 << 30)))
        i = n(.10 + g.gamma(2.2, .16))
        if i + len(hit) < len(out):
            out[i:i + len(hit)] += hit * g.uniform(.1, 1) ** 2
    return out


def switch(seed=80, on=True):
    """A desk lamp's: the spring goes over, the contact lands, and the tin shade answers."""
    out = np.zeros(n(.5))
    for at, f, loud in ((0, 1.0, .45), (.011, 1.35 if on else .9, 1.0)):
        tick = ring(np.array([1480, 2210, 3390, 5150]) * f, (.006, .005, .004, .003), (.7, 1, .8, .5), .04, seed)
        out[n(at):n(at) + len(tick)] += loud * tick / abs(tick).max()
    shade = ring((610, 1043, 1618, 2290), (.11, .09, .06, .04), (1, .7, .5, .3), .5, seed + 1)
    return out + .16 * shade / abs(shade).max()


def leaves(k, seed=90):
    """Layer `k` from the top comes away: its clips let go one after another, and it sounds as what it is made of."""
    notes, lasts, dull = ((np.array(GLASS[:6]), .050, .25), (np.array(GLASS[:6]) * .8, .035, .35), (np.array([420, 690, 1130, 1880]), .018, .7), (np.array([180, 310, 520]), .016, 1.0))[k]
    g, out = np.random.default_rng(seed + k), np.zeros(n(.4))
    for i in range(3):
        t = n(.06)
        clip = band(noise(t, seed + 10 * k + i), 900, 6500) * np.exp(-np.arange(t) / n(.0016))
        at = n(.013 * i + g.uniform(0, .004))
        out[at:at + t] += g.uniform(.4, 1) * clip / abs(clip).max()
    body = ring(notes, (lasts,) * len(notes), 1 / np.arange(1, len(notes) + 1), .4, seed + k)
    low = np.sin(2 * np.pi * 120 * np.arange(len(out)) / n(1)) * np.exp(-np.arange(len(out)) / n(.018))
    return out + .5 * body / abs(body).max() + .4 * dull * low


def plastic(hard, seed):
    """The other one: 133 grams of thick plastic, its back and its battery loose enough to clap. No glass goes, and it rings no longer than a box would."""
    g, t = np.random.default_rng(seed), np.arange(n(.5))
    slap = band(noise(n(.5), seed), 350, 2600 + 3000 * hard) * np.exp(-t / n(.0035 + .003 * hard))
    shell = ring(np.array([540, 810, 1190, 1660, 2350, 3100]) * g.uniform(.97, 1.03), (.050, .045, .036, .028, .02, .014), (1, .9, .8, .6, .4, .25), .5, seed + 1)
    weight = np.sin(2 * np.pi * np.cumsum(70 + 50 * np.exp(-t / n(.016))) / n(1)) * np.exp(-t / n(.050))
    x = slap / abs(slap).max() + .8 * shell / abs(shell).max() + .45 * hard * weight
    at, loose = n(.007 + .004 * g.random()), band(noise(n(.03), seed + 2), 900, 5200) * np.exp(-np.arange(n(.03)) / n(.0018))
    x[at:at + len(loose)] += .55 * loose / abs(loose).max()                     # its back cover
    return np.tanh(1.4 * x)


def spot(seed, on=True, large=False):
    """A lamp on a rail: its relay, its tin, and for a large one the wire that takes the current."""
    out = np.zeros(n(.6))
    tick = ring(np.array([1150, 1830, 2760, 4300]) * (1 if on else .84) * np.random.default_rng(seed).uniform(.95, 1.05), (.010, .008, .006, .004), (1, .9, .7, .4), .05, seed)
    out[:len(tick)] += tick / abs(tick).max()
    tin = ring((420, 733, 1207, 1760), (.10, .08, .05, .03), (1, .7, .5, .3), .5, seed + 1)
    out[:len(tin)] += (.5 if large else .16) * tin / abs(tin).max()
    if large:
        t = np.arange(n(.6)) / n(1)
        out += .9 * np.sin(2 * np.pi * 58 * t) * np.exp(-t / .09)
    return out


def slides(seconds, seed):
    """A sheet of paper over something rough, slower and slower."""
    t = np.linspace(0, 1, n(seconds))
    x = band(noise(len(t), seed), 700, 6500) * (1 - t) ** 1.3 * np.minimum(t / .06, 1)
    return x * (.75 + .35 * sound.drift(14, seed + 1, len(t)))


def air(seconds, seed, lo=1400, hi=9000):
    """Compressed air let out of a valve: all at once, and then there is less of it."""
    t = np.arange(n(seconds))
    x = band(noise(len(t), seed), lo, hi) * np.minimum(t / n(.003), 1) * np.exp(-t / n(seconds / 4))
    return x / abs(x).max()


def lets_go(seed):
    """The claw: its valve, both its fingers against their stops, and the air that held them."""
    out = np.zeros(n(.7))
    for at, notes, lasts, loud in ((0, (1860, 2940, 4470), .006, .35), (CLACK, (286, 455, 742, 1180, 1905, 3020), .060, 1.0), (CLACK + .006, (301, 482, 771, 1260, 2010, 3190), .050, .8)):
        m = n(.22)
        body = ring(np.array(notes) * np.random.default_rng(seed + n(at)).uniform(.97, 1.03), np.linspace(lasts, lasts / 4, len(notes)), np.linspace(1, .5, len(notes)), .22, seed + n(at))
        edge = band(noise(m, seed + 3 + n(at)), 500, 7500) * np.exp(-np.arange(m) / n(.0016))
        out[n(at):n(at) + m] += loud * (body / abs(body).max() + .8 * edge / abs(edge).max())
    hiss = air(.42, seed + 9)
    out[n(.004):n(.004) + len(hiss)] += .34 * hiss
    return out


CLACK = .034                                # when its fingers are all the way out


def slips(seed, seconds=.075):
    """A phone's shell through the claw's rubber, not far: it sticks and jumps, slower and slower, and is caught."""
    out, m = np.zeros(n(.30)), n(seconds)
    fast = 1 - np.arange(m) / m
    turn = np.cumsum((260 + 620 * fast) * (1 + .05 * sound.drift(90, seed, m))) / n(1)
    squeak = band(np.exp(-(turn % 1) / .12) * (1 + .5 * noise(m, seed + 1)), 450, 6000)
    out[:m] += fast ** .5 * np.minimum(np.arange(m) / n(.003), 1) * squeak / abs(squeak).max()
    caught = ring((410, 735, 1290, 2180, 3350), (.030, .024, .016, .010, .006), (1, .9, .7, .5, .3), .20, seed + 2)
    out[m:m + len(caught)] += .65 * caught / abs(caught).max()
    return out


def quake(seed):
    """What the floor says when it is the floor that gives: lower than the thing that hit it could sound, and bent enough that small speakers have something of it."""
    t = np.arange(n(1.1)) / n(1)
    low = np.sin(2 * np.pi * np.cumsum(38 + 78 * np.exp(-t / .030)) / n(1)) * np.exp(-t / .21)
    slabs = np.sin(2 * np.pi * 57 * t + 1) * np.exp(-t / .13) + .6 * np.sin(2 * np.pi * 91 * t) * np.exp(-t / .07)
    push = band(noise(len(t), seed), 70, 420) * np.exp(-t / .028)
    return np.tanh(2.3 * (low + .5 * slabs + .5 * push / abs(push).max())) * np.minimum(t / .0015, 1)


def splits(seed, ran=.13):
    """Concrete: a few cracks one after another as it runs, and the grit that jumps out of them."""
    g, out = np.random.default_rng(seed), np.zeros(n(1.0))
    for k, at in enumerate((0, .019, .041, .058, .087, ran)):
        m = n(.14)
        stone = ring(np.array([395, 640, 1015, 1670, 2540]) * g.uniform(.8, 1.25), (.030, .024, .017, .011, .007), (1, .9, .8, .6, .4), .14, seed + k)
        snap = band(noise(m, seed + 20 + k), 700, 6000) * np.exp(-np.arange(m) / n(.0028))
        out[n(at):n(at) + m] += (1, .45, .7, .35, .5, .3)[k] * (.6 * stone / abs(stone).max() + snap / abs(snap).max())
    for _ in range(90):
        f = g.uniform(1700, 5200)
        hit = ring((f, f * 1.47), (.010, .006), (1, .6), .03, int(g.integers(1 << 30)))
        i = n(.05 + g.gamma(2.0, .10))
        if i + len(hit) < len(out):
            out[i:i + len(hit)] += .30 * hit * g.uniform(.1, 1) ** 2
    return out


def tube(light, a, b, seed, hum=100):
    """What is lit by a gas, for as long as it is: `light(t)` is how bright, so it stutters when that does. Every time it is struck or cut off there is a tick."""
    t = np.arange(n(b - a)) / n(1)
    few = np.arange(0, b - a + .02, .01)
    k = np.interp(t, few, [light(a + u) for u in few])
    buzz = sum(g * np.sin(2 * np.pi * hum * h * t + p) for h, g, p in ((1, .7, 0), (2, 1, 1), (3, .6, 2), (5, .45, .4), (8, .30, 2), (13, .16, 1), (21, .08, 0)))
    gas = band(noise(len(t), seed), 2400, 7000) * np.clip(np.sin(2 * np.pi * hum * t), 0, 1) ** 3
    x = (buzz / buzz.std() + .55 * gas / gas.std()) * k * (.16 + .84 * np.exp(-t / .30) + .5 * (k < .9) * (k > .05))
    jump = np.abs(np.diff(k[::n(.01)], prepend=k[0]))
    for i in np.flatnonzero(jump > .25):
        tick = ring((2350, 3720, 5480), (.010, .007, .005), (1, .8, .5), .04, seed + int(i))
        at = int(i) * n(.01)
        m = min(len(tick), len(x) - at)
        x[at:at + m] += 5 * jump[i] * tick[:m] / abs(tick).max()
    return x * np.minimum((t[-1] - t) / .02, 1)


def stamps(hard, seed):
    """The press: air drives it, steel and rubber land with the wall behind them, and the air is let out again."""
    out = np.zeros(n(1.2))
    t = np.arange(n(.085)) / n(.085)
    drive = band(noise(len(t), seed), 500, 4200) * t ** 1.6
    out[:len(t)] += .30 * drive / abs(drive).max()
    at, u = n(.085), np.arange(n(.7)) / n(1)
    wall_ = np.sin(2 * np.pi * np.cumsum(49 + 62 * np.exp(-u / .020)) / n(1)) * np.exp(-u / (.075 + .035 * hard))
    board = ring((118, 187, 291, 433, 610, 905), (.16, .13, .10, .07, .05, .03), (1, .95, .9, .7, .5, .3), .7, seed + 1)
    steel = ring((1240, 1985, 3110, 4720), (.085, .06, .04, .025), (1, .8, .6, .4), .7, seed + 2)
    slap = band(noise(len(u), seed + 3), 300, 5200) * np.exp(-u / .006)
    x = (.8 + .4 * hard) * wall_ + .85 * board / abs(board).max() + .28 * steel / abs(steel).max() + .9 * slap / abs(slap).max()
    out[at:at + len(u)] += np.tanh((1.5 + .5 * hard) * x)
    off = air(.26, seed + 4)
    out[at + n(.31):at + n(.31) + len(off)] += .16 * off                        # when he is past the "De"
    return out


DRIVEN = .085                               # how long the press is on its way


TRIPS = .024                                # how long its latch is ahead of its weight


def breaker(seed):
    """A stage's whole supply is thrown at once: the latch lets go, then forty kilos of steel come down on their own frame. It is three poles on one bar, and they never meet at quite the same moment.
    It comes back up once, its door claps, and what was humming runs down."""
    g, out = np.random.default_rng(seed), np.zeros(n(1.6))
    notes = np.array([94, 149, 223, 337, 489, 708, 1030, 1490, 2180, 3150, 4600])
    lasts, much = np.array([.36, .32, .28, .23, .18, .14, .10, .075, .05, .035, .02]), np.array([.8, .9, 1, 1, 1, 1, 1, .9, .75, .5, .3])
    latch = ring((1750, 2890, 4370), (.012, .009, .006), (1, .8, .5), .05, seed)
    out[:len(latch)] += .22 * latch / abs(latch).max()
    m = n(.5)
    t = np.arange(m) / n(1)
    for at, loud in ((0, 1.0), (.0045, .8), (.0105, .7), (.067, .34), (.104, .13)):                  # three poles; and up, and down again
        steel = ring(notes * g.uniform(.975, 1.025, 11), lasts, much * g.uniform(.7, 1.2, 11), .5, seed + n(at))
        edge = band(noise(m, seed + 1 + n(at)), 350, 7500) * np.exp(-t / .0034)
        out[n(TRIPS + at):n(TRIPS + at) + m] += loud * (steel / abs(steel).max() + 1.1 * edge / abs(edge).max())
    t = np.arange(len(out) - n(TRIPS)) / n(1)
    mass = np.sin(2 * np.pi * np.cumsum(52 + 88 * np.exp(-t / .022)) / n(1)) * np.exp(-t / .10) + .5 * np.sin(2 * np.pi * 141 * t) * np.exp(-t / .07)
    spark = band(noise(len(t), seed + 5), 2200, 9000) * np.exp(-t / .014) * np.clip(np.sin(2 * np.pi * 100 * t + 1), 0, 1)
    out[n(TRIPS):] += .80 * mass + .35 * spark / abs(spark).max()
    for _ in range(9):
        i, f = n(TRIPS + .05 + g.gamma(2, .045)), g.uniform(520, 1500)
        door = ring((f, f * 1.7, f * 2.6), (.04, .025, .015), (1, .7, .4), .07, int(g.integers(1 << 30)))
        out[i:i + len(door)] += .16 * g.uniform(.3, 1) * door / abs(door).max()
    out = np.tanh(1.25 * out)
    turn = 2 * np.pi * np.cumsum(100 * (.30 + .70 * np.exp(-np.clip(t - .03, 0, None) / .42))) / n(1)      # what it fed was humming, and goes on a moment by itself
    hum = sum(a * np.sin(k * turn + k) for k, a in ((1, .8), (2, 1.0), (3, .7), (4, .5), (5, .35), (7, .22), (9, .12))) * np.exp(-t / .30) * np.minimum(t / .004, 1)
    out[n(TRIPS):] += .16 * hum
    return out


def answered(x, late=((.118, .26), (.197, .17), (.262, .10))):
    """What a hall says to a thing as loud as that: its far wall, the one behind it, and the rest."""
    out = x.copy()
    for at, loud in late:
        out[n(at):] += loud * band(x, 70, 2600, 1)[:-n(at)]
    return out


def put_out(seed):
    """A lamp's current is cut: its switch, the tin round it, the wire's hum gone in a few turns, and the tin as it starts to cool."""
    g, out = np.random.default_rng(seed), np.zeros(n(.9))
    for at, f, loud in ((0, 1.0, .5), (.009, .82, 1.0)):
        tick = ring(np.array([980, 1620, 2540, 3980]) * f, (.016, .012, .008, .005), (1, 1, .8, .5), .05, seed)
        snap = band(noise(n(.05), seed + 1), 1200, 8000) * np.exp(-np.arange(n(.05)) / n(.0014))
        out[n(at):n(at) + n(.05)] += loud * (tick / abs(tick).max() + .9 * snap / abs(snap).max())
    tin = ring((236, 415, 742, 1190, 1810), (.15, .12, .08, .05, .03), (1, .9, .7, .5, .3), .6, seed + 2)
    out[n(.009):n(.009) + len(tin)] += .50 * tin / abs(tin).max()
    t = np.arange(len(out)) / n(1)
    out += .30 * sum(a * np.sin(2 * np.pi * 100 * k * t + k) for k, a in ((1, 1), (2, .8), (3, .4), (5, .2))) * np.exp(-t / .045)
    for at, loud in ((.21, .050), (.37, .035), (.66, .025)):
        f = g.uniform(2100, 3300)
        cool = ring((f, f * 1.53), (.020, .012), (1, .6), .05, int(g.integers(1 << 30)))
        out[n(at):n(at) + len(cool)] += loud * cool
    return np.tanh(4 * out / abs(out).max())                                     # no tall peak: he is in the middle of "killed"


CLEAR = .325 * np.array(plate(.075, .115, .002, 800, 14000))                     # an acrylic plate's: it bends as steel would at a third of the pitch


def lifts(seed):
    """A thin clear plate comes up off a sheet of paper: the paper holds on to it, and lets go from one edge to the other; then the plate is loose, and gives a little."""
    g, long = np.random.default_rng(seed), n(.5)
    t = np.arange(long) / n(1)
    clings = foley.rustle(np.clip(t / .10, 0, 1) ** 2 * (t < .13), seed)
    air_ = band(noise(long, seed + 4), 260, 1900) * np.interp(t, (0, .09, .14, .34), (0, .6, 1, 0)) ** 2
    out = .55 * clings + .30 * air_ / abs(air_).max()
    flex = ring(CLEAR[:9] * g.uniform(.98, 1.02, 9), .055 * (CLEAR[:9] / CLEAR[0]) ** -.5, g.uniform(.4, 1, 9) / np.arange(1, 10) ** .6, .25, seed + 5)
    edge = band(noise(n(.03), seed + 6), 900, 5200) * np.exp(-np.arange(n(.03)) / n(.0018))
    out[n(.13):n(.13) + len(flex)] += .85 * flex / abs(flex).max()
    out[n(.13):n(.13) + len(edge)] += .50 * edge / abs(edge).max()
    return out


def turned(seconds, seed):
    """A sheet is swung round on its pin, and slaps back against the cloth."""
    out = np.zeros(n(seconds + .3))
    t = np.linspace(0, 1, n(seconds))
    out[:len(t)] += .55 * foley.rustle(np.sin(np.pi * t) ** 1.2, seed) + .5 * band(noise(len(t), seed + 5), 300, 2200) * np.sin(np.pi * t) ** 2
    slap = band(noise(n(.12), seed + 6), 250, 3400) * np.exp(-np.arange(n(.12)) / n(.009))
    out[n(seconds):n(seconds) + len(slap)] += .9 * slap / abs(slap).max()
    return out


def skid(seconds, seed):
    """Its back over the grit: thousands of grains that catch, fewer as it slows, and the metal that sings with them."""
    g, m = np.random.default_rng(seed), n(seconds)
    t = np.linspace(0, 1, m)
    fast = (1 - t) ** .8
    grains = (g.random(m) < .05 * fast) * g.exponential(1, m) * g.choice((-1, 1), m)
    x = band(grains, 900, 7000)
    x = x / abs(x).max() + .25 * band(noise(m, seed + 1), 1200, 5200) * fast
    sing = sum(np.sin(2 * np.pi * np.cumsum(f * (.94 + .08 * fast) * (1 + .004 * sound.drift(30, seed + k, m))) / n(1)) * a for k, (f, a) in enumerate(((1710, .12), (2360, .09), (3480, .05))))
    return (x + sing * fast) * fast ** .6 * np.minimum(t / .02, 1)


def rush(seconds, peak, lo, hi, seed):
    """Air, as something passes or the camera is thrown: louder and brighter until `peak`, and gone."""
    m = n(seconds)
    t = np.arange(m) / m
    up = np.where(t < peak, (t / peak) ** 2.6, np.clip((1 - t) / (1 - peak), 0, 1) ** 1.5)
    dark, bright = band(noise(m, seed), lo, lo * 3), band(noise(m, seed + 1), lo * 3, hi)
    return (dark / dark.std() + .8 * up * bright / bright.std()) * up


def plunge(stage, seed):
    """The air beside a phone all the way down, for two ears: as fast as it is falling, so higher and louder until the floor is there, and then there is none. It turns over as it goes, and the air hears that."""
    few = np.arange(stage.GO, stage.HIT + 1 / 1200, 1 / 600)
    fast = np.maximum(-np.gradient([drop.falls(stage.s(u))[0][1] for u in few], few), 0)
    m = n(stage.HIT - stage.GO)
    k = np.interp(np.arange(m) / n(1) + stage.GO, few[:-2], np.maximum.accumulate(fast)[:-2])
    k = np.maximum(k / k.max(), .02)
    at, over = np.log2(240 * (2900 / 240) ** k), np.cumsum(2.5 + 11 * k) / n(1)                         # where it is loudest, and how far it has turned over
    ears = []
    for ear in (0, 1):
        x = 0
        for j, f in enumerate(np.geomspace(110, 9000, 14)):
            same, own = (band(noise(m, seed + 40 * e + j), f / 1.26, f * 1.26) for e in (2, ear))
            x = x + (same + .8 * own) / (same + .8 * own).std() * np.exp(-.5 * ((np.log2(f) - at) / np.where(np.log2(f) < at, 1.25, .60)) ** 2)
        sings = sum(a * np.sin(2 * np.pi * np.cumsum(2 ** at * q * (1 + .02 * sound.drift(40, seed + 90 + i, m))) / n(1) + i) for i, (q, a) in enumerate(((.62, 1.0), (.93, .7))))       # an edge in a wind has a note
        ears.append((x + .9 * sings) * (1 + .30 * np.sin(2 * np.pi * over + .9 * ear)))
    return np.array(ears) * k ** 1.9 * np.minimum((m - np.arange(m)) / n(.003), 1)


BED = -35.0                                 # dB, root mean square, in the finished mix: never nothing, and never noticed


def rooms():
    """The rooms the film is in, under all of it: their air, and the tubes over a Finnish desk, which hum at twice fifty hertz. It goes round with the film, at BED: World.bed keeps it there."""
    long, more = n(acts.LENGTH / 60), n(1)
    air = foley.room_tone(acts.LENGTH / 60 + 1.2, -30, 3)[:, :long + more]
    k = np.sqrt(np.linspace(0, 1, more))
    air[:, :more] = air[:, :more] * k + air[:, long:long + more] * k[::-1]
    air = air[:, :long]
    t = np.arange(long) / n(1)
    beat = round(100 * long / n(1)) * n(1) / long                                # whole turns in the film
    wave = sum(a * np.sin(2 * np.pi * beat * h * t + p) for h, a, p in ((1, 1.0, 0), (2, .55, 1), (3, .42, 2), (4, .20, .5), (5, .22, 3), (6, .12, 1), (7, .14, 2), (9, .08, 0), (11, .06, 1), (13, .04, 2)))
    buzz = band(noise(long, 77), 1800, 5200) * np.clip(np.sin(2 * np.pi * beat * t), 0, 1) ** 4
    hum = wave / wave.std() + .22 * buzz / buzz.std()
    at = lambda *rows: np.interp(t, *zip(*rows))
    W, E = wall.Wall, report.Report
    tubes = at((0, .30), (W.FROM - .1, .30), (W.FROM + .1, .50), (held.Held.FROM, .50), (held.Held.FROM + .1, .22), (held.House.FROM, .22), (E.FROM - .05, .16), (E.FROM + .1, 1), (bench.Bench.TO - .1, 1),
               (bench.Bench.TO + .1, .30), (report.Afraid.FROM - .1, .30), (report.Afraid.FROM + .1, 1), (wall.Lost.FROM - .1, 1), (wall.Lost.FROM + .1, .50), (bosses.Sold.DARK, .50), (bosses.Sold.DARK + .1, .24), (again.Again.FROM - .1, .24), (again.Again.FROM + .1, .30), (99, .30))
    x = air / air.std() + .75 * tubes * hum
    few = n(.2)
    now = np.sqrt(np.convolve((x ** 2).mean(0), np.ones(few) / few, "same"))      # as loud in every room
    return x / np.maximum(now, .2) * sound.db(BED)


def pushed(seed, pins=2):
    """A sheet against a wall, and a pin through it for each corner."""
    out = np.zeros(n(.6))
    t = np.arange(n(.12))
    flat = band(noise(n(.12), seed), 250, 2400) * np.exp(-t / n(.012))
    out[:len(flat)] += .8 * flat / abs(flat).max()
    for i in range(pins):
        thud = ring((210, 345, 520, 880), (.05, .04, .03, .02), (1, .8, .6, .4), .12, seed + i)
        brass = ring((2900, 4700), (.012, .008), (.5, .3), .12, seed + 9 + i)
        at = n(.035 + .085 * i)
        out[at:at + len(thud)] += thud / abs(thud).max() + .25 * brass
    return out


def pulled(seed):
    """A pin comes out: the cloth lets it go."""
    out = np.zeros(n(.3))
    pop = ring((640, 1010, 1730), (.018, .014, .010), (1, .8, .5), .06, seed)
    snap = band(noise(n(.03), seed), 1200, 7000) * np.exp(-np.arange(n(.03)) / n(.002))
    out[:len(pop)] += pop / abs(pop).max()
    out[:len(snap)] += .8 * snap / abs(snap).max()
    return out


def falls(seconds, seed):
    """A sheet through the air."""
    t = np.linspace(0, 1, n(seconds))
    return foley.rustle(np.sin(np.pi * np.clip(t * 1.1, 0, 1)) ** 1.5, seed) * .7 + .5 * band(noise(len(t), seed + 5), 250, 1400) * np.sin(np.pi * t) ** 2


def cord(seed):
    """The tag runs out of string."""
    out = np.zeros(n(.4))
    card = ring((380, 610, 940), (.035, .028, .02), (1, .7, .4), .1, seed)
    tight = band(noise(n(.05), seed), 600, 4200) * np.exp(-np.arange(n(.05)) / n(.006))
    out[:len(card)] += card / abs(card).max()
    out[:len(tight)] += .7 * tight / abs(tight).max()
    return out


def lands(w, stage, fall, of, loud, after, what, then):
    """Every blow of a fall, as hard as it was. Blows closer than 28 thousandths are one."""
    first = fall.hits[0][1]
    side = .5 * w.side(stage, stage.HIT, fall.at(0)[0])
    w.lay(wet(sound.panned(struck(of(1, 1), loud), side), BUILDING, .30), stage.HIT, (stage.HIT, what))
    last = stage.HIT
    for k, (s, hard, _) in enumerate(fall.hits[1:], 2):
        t, part = stage.when(s), hard / first
        if part > .02 and t - last > .028:
            w.lay(wet(struck(of(part ** .5, 10 * k), loud + after + 10 * np.log10(part / .08)), BUILDING, .25), t, *([(t, then)] if last == stage.HIT else []))
            last = t


def both(x, to):
    """As `struck`, for two ears of it."""
    return x * 10 ** (to / 20) / np.sqrt(max(np.convolve((x ** 2).mean(0), np.ones(n(.05)) / n(.05), "valid")))


def hits(w, stage, seed):
    """The first phone on the floor: the blow, its glass, what flies, and its skid."""
    lands(w, stage, drop.FALL, blow, -13, -3, "the phone, on its corner" if stage is drop.Drop else "five feet, onto concrete", "it comes down")
    w.lay(wet(struck(glass(40 + seed), -16), BUILDING, .22), stage.HIT + .012)
    w.lay(wet(struck(bits(60 + seed), -27), BUILDING, .25), stage.when(.06))
    down, still = stage.when(drop.SLAMS), stage.when(drop.STILL)
    w.lay(wet(struck(skid(still - down, 65 + seed), -24), BUILDING, .20), down)


def laid():
    w = world.World()
    say = lambda x, t, loud, where=SMALL, much=.18, name=None, side=0.0, at=0.0: w.lay(wet(sound.panned(struck(x, loud), side), where, much), t - at, *([(t, name)] if name else []))
    w.bed(rooms())

    # the drop, and the sheet that slides in beside it
    say(lets_go(20), drop.Drop.GO, -15, BUILDING, .32, "it is let go")
    w.lay(wet(struck(rush(.34, .90, 260, 5200, 7), -27), BUILDING, .15), drop.Drop.HIT - .306)
    hits(w, drop.Drop, 0)
    say(slides(.80, 70), drop.Drop.LANDS, -30, BUILDING, .20, at=.78)

    # the wall: lamp after lamp
    for k, i in enumerate(wall.Wall.NEXT[1:], 1):
        at = wall.Wall.OPENS + .10 * k + (.22 if i == 9 else 0)
        x = (wall.PHONES[i][1] if i < 9 else wall.EMPTY)[0]
        say(spot(200 + k), at, -30 if i < 9 else -25, GALLERY, .30, "the lamps come on" if k == 1 else "and one over nothing" if i == 9 else None, 3 * x)

    # Jobs, and what he holds
    say(spot(230, large=True), held.Held.FROM, -20, BUILDING, .40, "the screen, and the light on him")
    say(tube(held.Held().shows, held.Held.FROM, held.Held.TO, 229), held.Held.FROM, -38, BUILDING, .30)

    # the report
    lit = report.Report.ON_AT
    say(switch(), lit, -24, name="the lamp", at=.012)
    say(turned(.62, 236), report.Report.TURNS, -25, name="the page is turned")

    # the bench
    for k in range(4):
        say(leaves(k), bench.LEAVES + bench.STEP * k, -25 - k, name="it comes apart" if k == 0 else None)
    say(cord(240), bench.TAG, -20, name="the price tag")
    say(switch(84, False), bench.LEFT, -28, at=.01)

    # the test
    say(lets_go(21), drop.Test.GO, -17, BUILDING, .30, "let go")
    w.lay(both(plunge(drop.Test, 100), -17.5), drop.Test.GO)
    hits(w, drop.Test, 1)

    # the two that never hung there
    L = wall.Lost
    say(turned(.34, 252), L.TURNS, -22, GALLERY, .25, "the sheet is turned round")
    say(lifts(250), L.LIFTS, -23, GALLERY, .25, "its drawing comes off the paper", .1)
    say(pushed(255), L.LANDS, -21, GALLERY, .25, "another is pinned up")
    say(lifts(251), L.LIFTS2, -24, GALLERY, .25, None, .1)
    say(cord(241), L.TAG, -27, GALLERY, .25)
    say(pulled(260), L.PULLED, -28, GALLERY, .25, None, -.2)
    say(put_out(266), L.KILLED, -14, GALLERY, .30, "its light is killed", at=.009)
    say(pulled(263), L.GOES, -28, GALLERY, .25, None, .2)
    say(falls(.55, 262), L.GOES, -34, GALLERY, .25)                              # under the words: he says it there
    say(spot(265, False), L.CLICK, -26, GALLERY, .30)

    # one by one
    K = wall.Dark
    for k, i in enumerate(K.LAST):
        say(spot(270 + k, False), K.when(i), -27, GALLERY, .30, "the lamps go out" if k == 0 else None, 3 * wall.PHONES[i][1][0])

    # four times
    Y = wall.Delayed
    say(pushed(256), Y.LANDS, -23, GALLERY, .25)
    for k, t in enumerate(Y.STAMPS):
        say(stamps(k / 3, 300), t, -11.5 + .8 * k, GALLERY, .30 + .06 * k, f"delayed, {k + 1}", at=DRIVEN)

    # none, and no lamps either
    B = wall.Bare
    for k, i in enumerate(B.LAST):
        say(spot(290 + k, False), B.when(i), -29, GALLERY, .35, "the last lamps go" if k == 0 else None, 3 * wall.PHONES[i][1][0])

    # sold: all the stage's lights at once. What it leaves in the hall stops where the music does
    S = bosses.Sold
    x = wet(sound.panned(struck(answered(breaker(330)), -6.5)), BUILDING, .55)
    over = np.arange(x.shape[1]) / n(1) + S.DARK - TRIPS - S.TO
    w.lay(x * np.interp(over, (-.004, .010), (1, 0)), S.DARK - TRIPS, (S.DARK, "the breaker"))

    # and again
    say(slips(299), again.Again.SLIPS, -28, BUILDING, .30)
    say(lets_go(22), again.Again.GO, -16, BUILDING, .34, "let go, the third time")
    w.lay(wet(struck(rush(.34, .90, 260, 4200, 295), -29), BUILDING, .15), again.Again.HIT - .306)
    lands(w, again.Again, again.FALL, plastic, -11, -3, "the one that fell", "and it lies there")
    say(quake(297), again.Again.HIT, -9, BUILDING, .22)
    say(splits(298), again.Again.HIT + .016, -16, BUILDING, .30)
    w.lay(struck(rush(again.Again.TO - again.Again.UP + again.LOOP - .04, .56, 170, 4800, 296), -24), again.Again.UP)         # thrown up into the dark
    return w
