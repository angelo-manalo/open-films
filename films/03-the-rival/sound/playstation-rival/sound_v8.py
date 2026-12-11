"""The sound's eighth pass: a score that can be heard under the voice, on V3's picture.

The seventh pass's score is nearly all under 400 Hz, which a phone doesn't play. So:
  Strings are laid under it, on its own chords, and step up and open wide on "PlayStation" and into "Over 100 million".
  The score plays at its files' own volume: not re-levelled, not equalised, never turned down, only silent in the pauses.
  The drone comes up and is never ducked.
  The strings alone step aside, only in their middle, for the voice and for each effect.
  The narrator comes forward: sharper where speech is understood, a little louder, and up again on any word that's still covered.
  The effects keep their loudness. Only their spikes are shaved, on their own bus, so they don't make the last limiter duck the rest.
  Where something would still be louder than a word, its middle dips for that word alone.

The effects, voice and timing are the seventh pass's, and the loop point is V3's. The picture is copied from V3 as it is.

Usage (from the workspace root):  python -I sound/playstation-rival/sound_v8.py . [--measure]
Writes Rendered/playstation-rival_v6_<time>.mp4 and, in playstation-rival/v6/, the mix and a clip of the loop.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyloudnorm
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, fftconvolve, sosfilt, sosfiltfilt

ROOT = Path(sys.argv[1]).resolve()
MEASURE = "--measure" in sys.argv
VID = ROOT / "playstation-rival"
OUT = VID / "v6"
MASTER = ROOT / "Rendered" / "playstation-rival_continuous_20261211-1046.mp4"
PICTURE = ROOT / "Rendered" / "playstation-rival_v3_20261211-1306.mp4"
SR = 48000

PAD_LUFS = -21                    # the strings, in act 3 between its swells
STRINGS_DB = -3                   # the strings, so the voice keeps its room
STRINGS_DIPS = [(150, 400, -3.0), (350, 1500, -10.0), (1500, 3500, -7.0)]  # Hz, Hz, dB while the voice talks
SWELL_UNDER_WORDS = -5            # a swell is for the gaps
HIT_DIP = (300, 6000, -9.0)       # the strings' middle while an effect plays
DRONE_LUFS = -22
FX_DIP = (1500, 3500, -2.5)       # the effects while the voice talks
FX_UP, FX_PEAK_DB = 8.0, -2.0     # the effects up, to keep up with the score; where their spikes are shaved
CLEAR_MOST = 9                    # dB, at most, that a word gets cleared by
EXTRA_MOST = 8                    # dB, at most, that a covered effect comes up
SWELLS = [(41.55, 44.0), (60.46, 66.1)]
SHARPEN = (2300, 6.0, 0.7)        # the narrator: Hz, dB, Q
VOICE_UP = 1.5                    # dB
RIDE_MOST = 12                    # dB, at most, that the narrator comes up on a covered word

g = lambda db: 10 ** (db / 20)
S = lambda t: int(round(t * SR))
meter = pyloudnorm.Meter(SR)

# ------------------------------------------------------------------------------------------------ the seventh pass, in four pieces
V7 = ROOT / "sound" / "playstation-rival" / "sound_v7.py"
src = V7.read_text("utf-8")
v = {"__file__": str(V7), "__name__": "sound_v7"}
argv, sys.argv = sys.argv, [str(V7), str(ROOT), str(MASTER)]


def run(a, b, swaps=()):
    code = src[src.index(a) if a else 0 : src.index(b)]
    for old, new in swaps:
        assert old in code, old
        code = code.replace(old, new)
    exec(compile(code, str(V7), "exec"), v)


run(None, "def stem(key):")  # the effects as planned, the voice, and when it talks
n, talk = v["n"], v["talk"]
run("def stem(key):", "out, held = before.copy()")  # the seventh pass as it was: this settles how loud each effect is
was = {"heard": (len(v["found"]) - len(v["short"]), len(v["found"]), sum(r[2] < 0 for r in v["short"])), "voice": v["voice"],
       "bed": v["music"] + v["room_tone"], "fx": v["foley"] + v["subs"], "before": v["before"],
       "clear": {(round(r[0], 2), r[1]) for r in v["found"] if r[2] >= r[3] or r[4]}}
v["duck"] = np.ones(n)  # nothing is turned down as a whole any more
run("def stem(key):", "speed, inward = camera()", [  # the score, as loud as its files
    ("score = score * g(np.interp(np.arange(n) / SR, *zip(*points)))[:, None]\n", "\n"),
    ('score = sosfilt(voice_chain._biquad("peak", 1800, -4.0, 0.7), score, axis=0)', ""),
    ("music = tail_off(limit(music * duck[:, None], -7)[0], 0.1) * g(MUSIC_DB)", "music = tail_off(music, 0.1)"),
])


def between(x, lo, hi, order=2):
    return sosfiltfilt(butter(order, [lo, hi], btype="band", fs=SR, output="sos"), x, axis=0)


def dip(x, lo, hi, db, when=None):
    """Only that band, only while `when` is up (the voice talking, unless said otherwise)."""
    return x - between(x, lo, hi) * ((1 - g(db)) * (talk if when is None else when))[:, None]


# ------------------------------------------------------------------------------------------------ the strings
DM, CM, AB = (50, 57, 62, 65, 69), (48, 55, 60, 63, 67), (48, 56, 60, 63, 68)
RISE = (45, 52, 57, 62, 64, 69)  # an A that leans into the D landing on "100"
THIRD = [(0.0, (50, 57, 62, 66, 69)), (5.6, (45, 52, 57, 62, 67)), (8.5, (47, 54, 59, 62, 66)), (11.3, (45, 50, 57, 62, 66)),
         (16.9, (50, 57, 62, 66, 69)), (19.7, (43, 50, 55, 57, 62)), (22.6, (47, 54, 59, 62, 66)), (28.2, (45, 52, 57, 61, 64)), (99.0, None)]


def third(at, to, skip):
    """The third stem's chords, where the film lays it: from `at` to `to`, starting `skip` seconds into the stem."""
    out = []
    for (a, notes), (b, _) in zip(THIRD, THIRD[1:]):
        s, e = at + max(a - skip, 0), min(at + b - skip, to)
        if e - s > 0.3:
            out.append((s, e, notes))
    return out


def turns(at, to):
    """C minor and its neighbour, two bars each."""
    step = 8 * 60 / 85
    return [(at + i * step, min(to, at + (i + 1) * step), AB if i % 2 else CM) for i in range(int(np.ceil((to - at) / step)))]


chords = [(0.0, 7.40, DM), *turns(11.6, 27.95), *turns(28.35, 41.10), *third(41.55, 57.86, 0.0), (58.6, 60.46, RISE), *third(60.46, 72.1, v["drop"])]
rng = np.random.default_rng(808)
SIZE = 4096


def wave(f):
    """One cycle of a bowed string: every overtone up to 11 kHz, each a little weaker than the last."""
    ph = np.arange(SIZE + 1) / SIZE
    return sum(np.sin(2 * np.pi * k * ph + k * k * 0.7) / k**1.1 for k in range(1, int(11000 / f) + 1))


strings = np.zeros((n, 2))
for start, end, notes in chords:
    a, up, down = S(start), 1.2 if start in (0.0, 11.6, 28.35, 58.6) else 0.5, 0.7
    if start in (41.55, 60.46):
        up = 0.12  # these two arrive
    m = min(n - a, S(end - start + down / 2))
    t = np.arange(m) / SR
    shape = np.sin(np.clip(t / up, 0, 1) * np.pi / 2) * np.cos(np.clip((t - (end - start - down / 2)) / down, 0, 1) * np.pi / 2)
    wide = 0.95 if start >= 41.5 else 0.6
    layers = [(note, 1.0 if note >= 50 else 0.7) for note in notes] + [(note + 12, 0.4) for note in notes[-3:]]
    for i, (note, loud) in enumerate(layers):
        f = 440 * 2 ** ((note - 69) / 12)
        table = wave(f)
        for j, cents in enumerate((-11, -4, 5, 10)):  # four players, none quite in tune
            sway = 1 + 0.0025 * np.sin(2 * np.pi * rng.uniform(4.3, 5.6) * t + rng.uniform(0, 6))
            phase = (np.cumsum(f * 2 ** (cents / 1200) * sway) / SR + rng.uniform()) % 1
            x = np.interp(phase * SIZE, np.arange(SIZE + 1), table) * shape * loud
            pan = wide * (j - 1.5) / 1.5 * (-1) ** i
            strings[a : a + m] += np.stack([x * min(1, 1 - pan), x * min(1, 1 + pan)], 1)
peak = v["voice_chain"]._biquad
strings = sosfilt(butter(2, 190, btype="high", fs=SR, output="sos"), strings, axis=0)
strings = sosfilt(butter(1, 8500, btype="low", fs=SR, output="sos"), strings, axis=0)
strings = sosfilt(peak("peak", 300, -4.0, 0.9), strings, axis=0)
strings = sosfilt(peak("peak", 1900, -5.0, 0.7), strings, axis=0)  # the voice's place
strings *= g(1.2 * np.sin(2 * np.pi * 0.17 * np.arange(n) / SR))[:, None]  # bows swelling

now = np.arange(n) / SR
slow_talk = uniform_filter1d(talk, S(0.3))
swell = sum(np.interp(now, [a - 0.12, a + 0.1, b - 0.3, b + 0.9], [0, 1, 1, 0]) for a, b in SWELLS)
by_act = np.interp(now, [0, 7.4, 11.6, 41.1, 41.5, 57.9, 58.6, 60.3, 60.46, n / SR], [-3, -3, -4, -4, 0, 0, -16, -2, 0, 0])
strings *= g(PAD_LUFS - meter.integrated_loudness(strings[S(45) : S(57)]))
strings *= g(by_act + swell * (5 - 3 * slow_talk))[:, None]  # 5 dB up in the gaps, 2 under the words
mid, side = strings.sum(1) / 2, (strings[:, 0] - strings[:, 1]) / 2 * (1 + 0.6 * swell)
strings = np.stack([mid + side, mid - side], 1) * v["mute"][:, None]
strings = strings + fftconvolve(strings, v["hall"], axes=0)[:n] * g(-9)
strings[-S(0.1) :] *= np.linspace(1, 0, S(0.1))[:, None]
for band in STRINGS_DIPS:
    strings = dip(strings, *band)
strings = strings * g(STRINGS_DB + SWELL_UNDER_WORDS * swell * slow_talk)[:, None]
own = v["music"]  # the score itself: nothing below here changes it

# ------------------------------------------------------------------------------------------------ the drone, and the deep hits
run("speed, inward = camera()", "# one small room for every effect")
low = sosfiltfilt(butter(2, 220, btype="low", fs=SR, output="sos"), v["room_tone"], axis=0)
drone = v["room_tone"] + low * (g(3) - 1)  # mostly its low end comes up, so the air doesn't turn into hiss
v["room_tone"] = drone * g(DRONE_LUFS - meter.integrated_loudness(drone))
v["subs"] = v["subs"] * g(FX_UP)


# ------------------------------------------------------------------------------------------------ the effects
def shape_fx(x):
    return v["limit"](dip(x, *FX_DIP) * g(FX_UP), FX_PEAK_DB, look=0.002, release=0.03)[0]


v["shape_fx"] = shape_fx
line = "foley = phys + tex + fftconvolve(phys + tex + subs, ir, axes=0)[:n] * g(ROOM_DB)"
code = src[src.index("# one small room for every effect") : src.index("out, held = before.copy()")]
assert line in code and "for again in range(5):" in code
code = code.replace(line, "foley = shape_fx(phys + tex + fftconvolve(phys + tex + subs, ir, axes=0)[:n] * g(ROOM_DB))")
code = compile(code.replace("for again in range(5):", "for again in range(1):"), str(V7), "exec")  # laid once, at the levels given

# ------------------------------------------------------------------------------------------------ the narrator, forward
sharp = v["limit"](sosfilt(peak("peak", *SHARPEN), v["voice"], axis=0) * g(VOICE_UP), -4)[0]
v["voice"] = sharp

# ------------------------------------------------------------------------------------------------ room for each effect, and for each word
WORDS = json.loads((VID / "data" / "words.json").read_text("utf-8"))["words"]
said = between(v["voice"].mean(1), 300, 4000, 4)
subs = v["subs"]
lifts, extra = dict(v["lift"]), {}  # each effect at the seventh pass's level
for turn in range(3):
    v["lift"].clear()
    v["lift"].update({key: lifts.get(key, v["LIFT_START"]) + extra.get(key, 0) for key in {*lifts, *extra}})
    v["music"], v["subs"], v["voice"] = own + strings, subs, sharp
    exec(code, v)
    e = between((v["foley"] + v["subs"]).mean(1), 300, 6000)
    e = 10 * np.log10(uniform_filter1d(e**2, S(0.02)) + 1e-12)
    hit = uniform_filter1d(maximum_filter1d(np.clip((e + 48) / 12, 0, 1), S(0.12)), S(0.08))  # 1 while an effect plays
    v["strings"] = dip(strings, *HIT_DIP, when=hit)
    over_it = between((v["strings"] + v["foley"] + v["subs"]).mean(1), 300, 4000, 4)  # what can still give way
    need = np.zeros(n)
    for w in WORDS:
        a, b = S(w["s"]), min(n, S(w["e"]))
        if b - a >= SR // 20:
            louder = 10 * np.log10(((over_it[a:b] ** 2).sum() + 1e-12) / ((said[a:b] ** 2).sum() + 1e-12))
            if louder > -1:
                need[a:b] = min(CLEAR_MOST, louder + 2)
    need = uniform_filter1d(maximum_filter1d(need, S(0.05)), S(0.04))
    for part in ("strings", "foley", "subs"):
        v[part] = v[part] - between(v[part], 300, 4000) * (1 - g(-need))[:, None]
    v["music"] = own + v["strings"]
    over_it = between((v["music"] + v["room_tone"] + v["foley"] + v["subs"]).mean(1), 300, 4000, 4)
    ride = np.zeros(n)
    for w in WORDS:
        a, b = S(w["s"]), min(n, S(w["e"]))
        if b - a >= SR // 20:
            louder = 10 * np.log10(((over_it[a:b] ** 2).sum() + 1e-12) / ((said[a:b] ** 2).sum() + 1e-12))
            ride[a:b] = np.clip(louder + 3, 0, RIDE_MOST)
    ride = uniform_filter1d(maximum_filter1d(ride, S(0.05)), S(0.04))
    v["voice"] = v["limit"](sharp * g(ride)[:, None], -2.5)[0]
    v["before"] = v["voice"] + v["room_tone"] + v["music"] + v["foley"] + v["subs"]
    laid = [dict(c, laid=[(a, x * g(FX_UP), send) for a, x, send in c["laid"]]) for c in v["phys_laid"] + v["tex_laid"]]
    found = v["heard"].sounds(v["before"], laid, [], v["voice"], v["v_rms"], v["ir"])
    # a sound that was clear in V3 and isn't now comes up by what it's short, and no more than EXTRA_MOST
    lost = [r for r in found if r[2] < r[3] and not r[4] and (round(r[0], 2), r[1]) in was["clear"]]
    print(f"turn {turn + 1}: {len(lost)} sounds that were clear in V3 aren't yet")
    if not lost or turn == 2:
        break
    for t, name, spare, wants, _ in lost:
        for c in v["phys_laid"] + v["tex_laid"]:
            if 0 <= c["t"] - t <= 0.07 and c["key"] in name.split("+"):
                key = (c["key"], c["laid"][0][0])
                extra[key] = min(EXTRA_MOST, extra.get(key, 0) + wants - spare + 1)
sys.argv = argv

# ------------------------------------------------------------------------------------------------ V3's loop point, with these parts
v3 = (ROOT / "scripts" / "playstation-rival" / "v3.py").read_text("utf-8")
film = {"np": np, "pyloudnorm": pyloudnorm, "butter": butter, "sosfilt": sosfilt, "fftconvolve": fftconvolve, "SR": SR, "SPF": SR // 30,
        "HEAD": 36, "CUT": 2141, "TAIL": 7, "PHRASE": 1.45, "EARLIER": 7, "TEAR_AT": 11.567, "v": v, "mix": np.zeros((n, 2)), "level": 1.0}
exec(compile(v3[v3.index("n = len(mix)") : v3.index('wav = OUT / "v3.wav"')], "v3.py", "exec"), film)
sound = film["sound"]

# ------------------------------------------------------------------------------------------------ what it came out as, beside V3
a, b, head = S(2), S(70), film["n_head"]
k = float((sound[head + a : head + b] * v["before"][a:b]).sum() / (v["before"][a:b] ** 2).sum())  # how loud the parts are in the finished mix
mix3 = v["load"](VID / "data" / "mix_v7.wav")
k3 = float((mix3 * was["before"][: len(mix3)]).sum() / (was["before"][: len(mix3)] ** 2).sum())
now_parts = {"voice": v["voice"] * k, "score": own * k, "strings": v["strings"] * k, "drone": v["room_tone"] * k, "effects": (v["foley"] + v["subs"]) * k}
for name, x in now_parts.items():
    print(f"{name:8s}{meter.integrated_loudness(x):6.1f} LUFS, peak {20 * np.log10(np.abs(x).max()):.1f} dBFS")
print(f"V3's effects {meter.integrated_loudness(was['fx'] * k3):.1f} LUFS, voice {meter.integrated_loudness(was['voice'] * k3):.1f}")
db = lambda x: 20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-9)
gaps = talk < 0.2
beds = {}
for name, x in (("v3", was["bed"] * k3), ("v6", (v["music"] + v["room_tone"]) * k)):
    heard_ = between(x.mean(1), 300, 8000, 4)
    beds[name] = [round(float(db(heard_[i : i + SR])), 1) for i in range(0, n - SR + 1, SR)]
    print(f"{name}: score and drone a phone can play, in the gaps between words: {db(heard_[gaps]):.1f} dB")
out, held = v["before"].copy(), np.ones(n)
for _ in range(4):
    out, sm = v["limit"](out * g(-14 - meter.integrated_loudness(out)), v["CEILING_DB"], release=0.04)
    held *= sm
print(f"last limiter: over 1 dB for {100 * (held < g(-1)).mean():.1f}% of the film, over 3 dB for {100 * (held < g(-3)).mean():.1f}%, most {-20 * np.log10(held.min()):.1f} dB")
short = [r for r in found if r[2] < r[3] and not r[4]]
print(f"sounds heard well on a phone: V3 {was['heard'][0]} of {was['heard'][1]} ({was['heard'][2]} not at all), "
      f"now {len(found) - len(short)} of {len(found)} ({sum(r[2] < 0 for r in short)} not at all)")
print("words, V3:")
v["heard"].words(ROOT, "playstation-rival", was["before"] - was["voice"], was["voice"])
print("words, now:")
v["heard"].words(ROOT, "playstation-rival", v["before"] - v["voice"], v["voice"])
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "bed.json").write_text(json.dumps(beds), "utf-8")
if MEASURE:
    sys.exit()

wav = OUT / "v6.wav"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-", str(wav)], input=sound.astype(np.float32).tobytes(), check=True)
dst = ROOT / "Rendered" / f"playstation-rival_v6_{time.strftime('%Y%m%d-%H%M')}.mp4"
subprocess.run(["ffmpeg", "-v", "error", "-n", "-i", str(PICTURE), "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k",
                "-movflags", "+faststart", str(dst)], check=True)
loop = OUT / "loop_check.mp4"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-sseof", "-2.0", "-i", str(dst), "-t", "2.5", "-i", str(dst), "-filter_complex",
                "[0:v]setpts=PTS-STARTPTS[a];[1:v]setpts=PTS-STARTPTS[c];[0:a]asetpts=PTS-STARTPTS[b];[1:a]asetpts=PTS-STARTPTS[d];[a][b][c][d]concat=n=2:v=1:a=1[v][s]",
                "-map", "[v]", "-map", "[s]", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", str(loop)], check=True)
print(f"wrote {dst.name}: {len(sound) / SR:.2f} s, {dst.stat().st_size / 1e6:.1f} MB; sound {meter.integrated_loudness(sound):.1f} LUFS")
