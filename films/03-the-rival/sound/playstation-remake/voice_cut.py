"""The locked voice of the whole film: take 1 up to "biggest business.", without its closing question. The first 23.5 s are the passed opening's, sample for sample.
Usage: python -I sound/playstation-remake/voice_cut.py .     (from the workspace root)
Reads Raw/voice/playstation-proof/v4-take1.mp3 and its .align.json. Writes playstation-remake/data/voice_tight.wav and data/words.json.
A cut comes out of the middle of a silence. Two silences are opened, at the two reveals (short, then long), with their own air:
the read never pauses that long. Nothing else is added anywhere."""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]).resolve()
TAKE = ROOT / "Raw" / "voice" / "playstation-proof" / "v4-take1"
OUT = ROOT / "playstation-remake" / "data"
SR = 48000
LAST = "biggest business."  # the film's end
CAPS = {"DUMPED Sony": 0.42, "new partner": 0.20}  # the silence after these words, s
OPEN = {"the name": 0.60, "million PlayStation": 0.90}  # the breath before "PlayStation." and the hold before "Over a HUNDRED million.", s
SOFTEN = [(4.44, 4.705, -14, 0.02), (7.925, 7.974, -11, 0.006)]  # take seconds: the inhale before "Sony showed", the click before "The next"

x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", f"{TAKE}.mp3", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32).astype(np.float64)
a = json.loads(Path(f"{TAKE}.align.json").read_text("utf-8"))["alignment"]
words, cur, tag = [], None, False
for c, s, e in zip(a["characters"], a["character_start_times_seconds"], a["character_end_times_seconds"]):
    tag = tag or c == "["
    if not tag and not c.isspace() and c not in "—":
        if c == "." and cur is None:  # a pause written as dots on its own
            continue
        cur = [cur[0] + c, cur[1], e if c.isalnum() else cur[2]] if cur else [c, s, e]
    elif cur:
        words.append(cur)
        cur = None
    if c == "]":
        tag = False
i = next(k for k in range(1, len(words)) if f"{words[k - 1][0]} {words[k][0]}" == LAST)
words = words[: i + 2]  # one more, to know where the silence after the last one ends

h = SR // 200
level = 20 * np.log10(np.sqrt((x[: len(x) // h * h].reshape(-1, h) ** 2).mean(1)) + 1e-9)
still = level < np.percentile(level, 90) - 32


def gap(k):
    """The silence between word k and the next, as (from, to) in take seconds."""
    best = (0, 0)
    j, stop = int(words[k][1] * 200), int((words[k + 1][1] + 0.05) * 200)
    while j < stop:
        e = j
        while e < len(still) and still[e]:
            e += 1
        if e - j > best[1] - best[0]:
            best = (j, e)
        j = max(e, j + 1)
    return best[0] / 200, best[1] / 200


for k in range(len(words) - 1):  # a word after a silence starts where it's heard, not at its breath
    g = gap(k)
    if g[1] - g[0] > 0.12:
        j = int(g[1] * 200)
        while j < int(words[k + 1][1] * 200) and (level[j : j + 4] < np.percentile(level, 90) - 20).any():
            j += 1  # past the breath
        words[k + 1][1] = min(words[k + 1][1], j / 200)
        words[k][2] = min(words[k][2], g[0]) if words[k][2] > g[0] else words[k][2]
for s, e, db, f in SOFTEN:
    n, r = int((e - s) * SR), int(f * SR)
    g = np.ones(n) * 10 ** (db / 20)
    ramp = (1 - np.cos(np.linspace(0, np.pi, r))) / 2
    g[:r] = 1 + (g[0] - 1) * ramp
    g[-r:] = g[-r:][0] + (1 - g[-r:][0]) * ramp
    x[int(s * SR) : int(s * SR) + n] *= g
him = next(w for k, w in enumerate(words) if w[0] == "him." and words[k - 1][0] == "of")
him[1:] = [35.42, 35.60]  # the take's own time for it is in the silence after it
cuts = []
for name, to in CAPS.items():
    k = next(k for k in range(1, len(words)) if re.sub(r"[^\w ]", "", f"{words[k - 1][0]} {words[k][0]}") == name)
    s, e = gap(k)
    if e - s > to:
        cuts.append(((s + e) / 2 - (e - s - to) / 2, (s + e) / 2 + (e - s - to) / 2))
        print(f'after "{name}": {e - s:.2f} s -> {to:.2f} s')
opened = []
for name, to in OPEN.items():
    k = next(k for k in range(1, len(words)) if re.sub(r"[^\w ]", "", f"{words[k - 1][0]} {words[k][0]}") == name)
    s, e = gap(k)
    opened.append((e - 0.06, to - (e - s)))  # where the silence is stillest: just before the next word's breath
    print(f'after "{name}": {e - s:.2f} s -> {to:.2f} s, opened')
end = gap(len(words) - 2)[1] - 0.05
y, at, f = [], 0, int(0.004 * SR)
for s, e in sorted(cuts) + [(end, None)]:
    part, a0 = x[int(at * SR) : int(s * SR)].copy(), int(at * SR)
    part[-f:] *= np.linspace(1, 0, f)
    if at:
        part[:f] *= np.linspace(0, 1, f)
    for where, more in sorted(opened, reverse=True):
        if at < where < s:
            i, n, air = int(where * SR), int(more * SR), int(0.08 * SR)
            fill = np.tile(np.concatenate([x[i - air : i], x[i - air : i][::-1]]), n // (2 * air) + 1)[:n]  # the silence's own air, there and back
            part = np.concatenate([part[: i - a0], fill, part[i - a0 :]])
    y.append(part)
    at = e
y = np.concatenate(y)
moved = lambda t: t - sum(min(t, e) - s for s, e in cuts if t > s) + sum(more for where, more in opened if t > where)
OUT.mkdir(exist_ok=True)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "-", "-ac", "2", str(OUT / "voice_tight.wav")], input=(np.clip(y, -1, 1) * 32767).astype("<i2").tobytes(), check=True)
rows = [{"w": w.rstrip(".") + "." if w.endswith("...") else w, "s": round(moved(s), 3), "e": round(moved(e), 3), "p": 1} for w, s, e in words[:-1]]
for said, shown in (("nineteen ninety-one,", "1991,"), ("thirty-three million.", "33 million."), ("a HUNDRED million.", "100 million.")):  # figures, as the script writes them
    said, shown = said.split(), shown.split()
    k = next(k for k in range(len(rows)) if [r["w"] for r in rows[k : k + len(said)]] == said)
    tail = len(shown) - 1
    rows[k : k + len(said) - tail] = [{"w": shown[0], "s": rows[k]["s"], "e": rows[k + len(said) - tail - 1]["e"], "p": 1}]
(OUT / "words.json").write_text(json.dumps({"duration": round(len(y) / SR, 3), "words": rows}, indent=1), encoding="utf-8")
print(f"voice_tight.wav {len(y) / SR:.2f} s, {len(rows)} words, peak {np.abs(y).max():.2f}")
print("  ".join(f"{r['w']} {r['s']:.2f}" for r in rows))
