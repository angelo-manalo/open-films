# Open Films

**Films built like software—not hallucinated by AI video models.**

Real archives, real US patents, 3D cameras, and sound effects made by code. Change the physics and hear it in under 2 seconds.

> **What's here and what isn't:** this repo is the readable source of Films 02 and 03 (scenes, timing, sound, sources, receipts) plus tools you can run today on Film 02 (the verifier and the sound remix). The render engine is private for now, so the scenes read like source but don't render on your machine yet.

## The films

### 03 · The rival

How Nintendo dumped Sony in 1991, and by doing it built its own biggest rival.

<table>
<tr>
<td width="25%" align="center" valign="top"><a href="films/03-the-rival/README.md"><img src="films/03-the-rival/media/gifs/1-prototype.gif" width="180" alt="A wind-up console on a boardroom table in barred sunlight; the camera pushes past it to Ken Kutaragi holding up a torn photo"></a><br><sub><b>0:27</b> The prototype winds down</sub></td>
<td width="25%" align="center" valign="top"><a href="films/03-the-rival/README.md"><img src="films/03-the-rival/media/gifs/2-disc.gif" width="180" alt="Play meets Station; the console's lid lifts and its 650 MB disc spins up into the lens"></a><br><sub><b>0:42</b> 650 MB, straight at you</sub></td>
<td width="25%" align="center" valign="top"><a href="films/03-the-rival/README.md"><img src="films/03-the-rival/media/gifs/3-cartridges.gif" width="180" alt="A cartridge opens on top of a tall stack; cards reading Enix, Capcom, Namco and Final Fantasy walk away from it"></a><br><sub><b>0:47</b> The game makers walk</sub></td>
<td width="25%" align="center" valign="top"><a href="films/03-the-rival/README.md"><img src="films/03-the-rival/media/gifs/4-two-towers.gif" width="180" alt="The wind-up console walks toward us, with towers marked 33 and 100 million behind it, until the picture starts to tear"></a><br><sub><b>1:07</b> 33 million against 100 million</sub></td>
</tr>
</table>

**[▶ Watch the film](films/03-the-rival/media/the-rival.mp4?raw=true)** (73 s, with sound, 26 MB download) · [How it's made](films/03-the-rival/README.md)

### 02 · The drop test

What Nokia did when it saw the first iPhone, and what it had already built.

<table>
<tr>
<td width="25%" align="center" valign="top"><a href="films/02-the-drop-test/README.md"><img src="films/02-the-drop-test/media/gifs/1-drop-rig.gif" width="180" alt="The claw lets go of the iPhone; it falls five feet onto concrete and its glass breaks"></a><br><sub><b>0:00</b> The drop: five feet, onto concrete</sub></td>
<td width="25%" align="center" valign="top"><a href="films/02-the-drop-test/README.md"><img src="films/02-the-drop-test/media/gifs/2-secret-report.gif" width="180" alt="A printed report on a desk at night; the lamp picks out the highlighted lines"></a><br><sub><b>0:17</b> The report, read under the lamp</sub></td>
<td width="25%" align="center" valign="top"><a href="films/02-the-drop-test/README.md"><img src="films/02-the-drop-test/media/gifs/3-exploded-teardown.gif" width="180" alt="The phone lifts apart layer by layer; a tag reading EXPENSIVE TO MAKE hangs from the glass"></a><br><sub><b>0:25</b> The teardown, layer by layer</sub></td>
<td width="25%" align="center" valign="top"><a href="films/02-the-drop-test/README.md"><img src="films/02-the-drop-test/media/gifs/4-nokia-callback.gif" width="180" alt="The same claw lets go of a Nokia 3310; it lands and the concrete floor cracks"></a><br><sub><b>1:07</b> The same drop, another phone</sub></td>
</tr>
</table>

**[▶ Watch the film](films/02-the-drop-test/media/the-drop-test.mp4?raw=true)** (73 s, with sound, 14 MB download) · [How it's made](films/02-the-drop-test/README.md)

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

### 01 · The tractor clutch

One bad clutch, and Enzo Ferrari made a rival out of a tractor maker. 67 s. [Credits](films/01-the-tractor-clutch/README.md); code later.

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
<td width="42%" align="center"><img src="films/02-the-drop-test/media/gifs/3-exploded-teardown.gif" width="150" alt="The teardown that this code times"></td>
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

Every film is one folder, `films/NN-name/`, laid out the same way (Film 01 has only its page so far):

| In a film's folder | What it is |
|---|---|
| `README.md` | The film's page: clips, how it's made |
| `media/` | The cut (`.mp4`), and its clips in `gifs/` |
| `script.md`, `provenance/` | The script, picture sources, credits, receipts |
| everything else | The film's code. It needs the private engine to render |

- `tools/`: `verify_vault.py` checks a film, `synth_preview.py` remixes the drop, `set_repo_url.py` points the links at your fork.
- Not here: the engine, the raw voice and music, and the photos (each one's link and SHA-256 is in the film's `provenance/sources.json`).

## Licences

- Code, scripts, timings and receipts: MIT ([LICENSE](LICENSE)).
- Quoted text stays its authors'.
- The videos and clips are shared to watch and remix, not under MIT: they include licensed voice and music and archive photos.
- Each photo keeps its own licence, listed in each film's `provenance/SOURCES.md`.
