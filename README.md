# Open Films

**Films built like software—not hallucinated by AI video models.**

Real archives, real US patents, 3D cameras, and sound effects made by code. Change the physics and hear it in under 2 seconds.

> **What's here and what isn't:** this repo is the full readable source of Film 02 (scenes, timing, sound, sources, receipts) plus tools you can run today (the verifier and the sound remix). The render engine is private for now, so the scenes read like source but don't render on your machine yet.

<!-- DRAG-DROP the-drop-test-share.mp4 HERE ON GITHUB WEB AFTER PUSH FOR INLINE SOUND PLAYER -->

<table>
<tr>
<td width="50%" align="center"><img src="media/01-drop-rig.gif" width="300" alt="The claw lets go of the iPhone; it falls five feet onto concrete and its glass breaks"><br><sub><b>0:00</b> The drop: five feet, onto concrete</sub></td>
<td width="50%" align="center"><img src="media/02-secret-report.gif" width="300" alt="A printed report on a desk at night; the lamp picks out the highlighted lines"><br><sub><b>0:17</b> The report, read under the lamp</sub></td>
</tr>
<tr>
<td width="50%" align="center"><img src="media/03-exploded-teardown.gif" width="300" alt="The phone lifts apart layer by layer; a tag reading EXPENSIVE TO MAKE hangs from the glass"><br><sub><b>0:25</b> The teardown, layer by layer</sub></td>
<td width="50%" align="center"><img src="media/04-nokia-callback.gif" width="300" alt="The same claw lets go of a Nokia 3310; it lands and the concrete floor cracks"><br><sub><b>1:07</b> The same drop, another phone</sub></td>
</tr>
</table>

## Try it with your coding agent

Paste into Claude Code, Cursor, or Codex:

```text
Follow https://raw.githubusercontent.com/angelo-manalo/open-films/main/llms.txt. Verify Film 02, remix the drop physics, and open the video.
```

Your agent checks every source and receipt, re-makes the drop's sound for a 10 ft fall, and opens the video. No API keys.

## From code to frame

<table>
<tr>
<td width="58%">

```python
# films/02-the-drop-test/stages/bench.py
START = word(8, expect="nokia's") - .10
LEAVES = word(8, 2, expect="took") - .20  # the first layer goes up
STEP, GAP = .30, .0310
TAG = word(9, expect="expensive") + .24   # its price is tied to it
LEFT = word(9, 3, expect="stuck") - .12   # all dark but the aerial

LAYERS = (("glass", .0108), ("panel", .0086), ("board", .0066),
          ("cell", .0044), ("shell", .0))

def high(t, k):
    """How far layer k from the top has gone up."""
    x = t - LEAVES - STEP * k
    if x <= 0 or k == len(LAYERS) - 1:
        return 0.0
    to = GAP * (len(LAYERS) - 1 - k)
    way = 1 - math.exp(-5.2 * x) * (1 + 5.2 * x)
    return to * way + .0005 * math.sin(1.7 * t + 1.9 * k) * min(x, 1)
```

</td>
<td width="42%" align="center"><img src="media/03-exploded-teardown.gif" width="150" alt="The teardown that this code times"></td>
</tr>
</table>

No keyframes. Every move waits for a spoken word, like `word(9, expect="expensive")`. Re-record the voice and the film re-times itself. ([`stages/bench.py`](films/02-the-drop-test/stages/bench.py), shortened.)

## AI video vs. code-compiled film

| | AI video generators | Film 02 |
|---|---|---|
| Visuals | Fake, melted AI imagery | Real archive photos and USPTO patents, every source verified |
| Text | Garbled letters | Sharp 1998 and 2004 Nokia patents, real internal quotes |
| Sound effects | Stock whooshes | Made in code; zero audio files |
| Editing | Re-roll and pray | Plain-text code you can read, edit, and diff |
| Cost | Paid in video credits | **$0.14** of licensed audio in the cut, receipts in the repo |

## The films

| Film | Length | What's open |
|---|---|---|
| [02 The drop test](films/02-the-drop-test/README.md) | 73.2 s | Code, script, sources, receipts, [the cut](films/02-the-drop-test/media/the-drop-test.mp4) |
| [01 The tractor clutch](films/01-the-tractor-clutch/README.md) | 67.2 s | Credits; code later |
| 03 | Compiling next... | |

<details>
<summary>Film 02 in numbers</summary>

| | Measured | Checked by |
|---|---|---|
| Word-locked timeline | 120 cues, all matching the narration | `verify_vault.py` check 1 |
| Verified archive sources | 14 photos, 2 USPTO patents, all 16 with a recorded SHA-256. With `--fetch`, 9 photos re-download and match; 5 (C13, G123, H36, D2, R4) were hashed from search thumbnails, so they differ from the originals | checks 2 and 3 |
| Archive search | 2,741 candidates; 894 turned down for their licence | the film's README |
| Audio files | 0 sound-effect files | check 4 |
| Licensed audio | $0.14 in the cut, $0.35 spent | check 5 |

</details>

## Run it yourself

Python 3.12+, numpy, Pillow, and ffmpeg. From this folder:

```sh
python tools/verify_vault.py films/02-the-drop-test
python tools/synth_preview.py films/02-the-drop-test --demo-shatter --height-ft 10 --open
python tools/synth_preview.py films/02-the-drop-test --demo-shatter --material glass --open
```

The first checks the film. The others re-make the drop's sound with your physics and open it on the film's first 5 seconds.

<details>
<summary>How the remix works</summary>

`synth_preview.py` runs the film's own sound code from [`sound/world.py`](films/02-the-drop-test/sound/world.py). The glass rings at its Kirchhoff plate modes:

f<sub>mn</sub> = (π/2) · h · √(E / (12ρ(1 − ν²))) · (m²/a² + n²/b²)

Pick a material (`film`, `glass`, `steel`, `concrete`, `aluminium`) or set `--youngs`, `--density`, `--poisson`, `--thickness-mm`. The fall height sets how hard the blow is. The picture stays the film's own 5 ft drop.

</details>

## What's in here

- `films/02-the-drop-test/`: the film's code, script, sources, receipts, and video. The code needs the private engine to render; the tools run without it.
- `films/01-the-tractor-clutch/`: credits.
- `tools/`: `verify_vault.py` checks a film, `synth_preview.py` remixes the drop, `set_repo_url.py` points the links at your fork.
- Not here: the engine, the raw voice and music, and the photos (each one's link and SHA-256 is in the film's `provenance/sources.json`).

## Licences

- Code, scripts, timings and receipts: MIT ([LICENSE](LICENSE)).
- Quoted text stays its authors'.
- The videos and clips are shared to watch and remix, not under MIT: they include licensed voice and music and archive photos.
- Each photo keeps its own licence, listed in each film's `provenance/SOURCES.md`.
