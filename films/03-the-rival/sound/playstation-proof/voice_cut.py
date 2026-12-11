"""The locked voice of the proof act: take 1, its first paragraph, with two pauses capped and two mouth noises softened.
Usage: python -I sound/playstation-proof/voice_cut.py .     (from the workspace root)
Reads Raw/voice/playstation-proof/v4-take1.mp3 and its .align.json. Writes playstation-proof/data/voice_tight.wav and data/words.json.
Only takes sound away: a cut comes out of the middle of a silence, and nothing is added anywhere."""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]).resolve()
TAKE = ROOT / "Raw" / "voice" / "playstation-proof" / "v4-take1"
OUT = ROOT / "playstation-proof" / "data"
SR = 48000
LAST = "telling Sony."  # the paragraph's end
CAPS = {"DUMPED Sony": 0.42, "new partner": 0.20}  # the silence after these words, s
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
cuts = []
for name, to in CAPS.items():
    k = next(k for k in range(1, len(words)) if re.sub(r"[^\w ]", "", f"{words[k - 1][0]} {words[k][0]}") == name)
    s, e = gap(k)
    if e - s > to:
        cuts.append(((s + e) / 2 - (e - s - to) / 2, (s + e) / 2 + (e - s - to) / 2))
        print(f'after "{name}": {e - s:.2f} s -> {to:.2f} s')
end = gap(len(words) - 2)[1] - 0.05
y, at, f = [], 0, int(0.004 * SR)
for s, e in sorted(cuts) + [(end, None)]:
    part = x[int(at * SR) : int(s * SR)].copy()
    part[-f:] *= np.linspace(1, 0, f)
    if at:
        part[:f] *= np.linspace(0, 1, f)
    y.append(part)
    at = e
y = np.concatenate(y)
moved = lambda t: t - sum(min(t, e) - s for s, e in cuts if t > s)
OUT.mkdir(exist_ok=True)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "-", "-ac", "2", str(OUT / "voice_tight.wav")], input=(np.clip(y, -1, 1) * 32767).astype("<i2").tobytes(), check=True)
rows = [{"w": w.rstrip(".") + "." if w.endswith("...") else w, "s": round(moved(s), 3), "e": round(moved(e), 3), "p": 1} for w, s, e in words[:-1]]
if rows[1]["w"] == "nineteen":
    rows[1:3] = [{"w": "1991,", "s": rows[1]["s"], "e": rows[2]["e"], "p": 1}]
(OUT / "words.json").write_text(json.dumps({"duration": round(len(y) / SR, 3), "words": rows}, indent=1), encoding="utf-8")
print(f"voice_tight.wav {len(y) / SR:.2f} s, {len(rows)} words, peak {np.abs(y).max():.2f}")
print("  ".join(f"{r['w']} {r['s']:.2f}" for r in rows))
