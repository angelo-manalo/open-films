# 02 The drop test

What Nokia did when it saw the first iPhone, and what it had already built.

<table>
<tr>
<td width="25%" align="center" valign="top"><img src="media/gifs/1-drop-rig.gif" width="180" alt="The claw lets go of the iPhone; it falls five feet onto concrete and its glass breaks"><br><sub><b>0:00</b> The drop: five feet, onto concrete</sub></td>
<td width="25%" align="center" valign="top"><img src="media/gifs/2-secret-report.gif" width="180" alt="A printed report on a desk at night; the lamp picks out the highlighted lines"><br><sub><b>0:17</b> The report, read under the lamp</sub></td>
<td width="25%" align="center" valign="top"><img src="media/gifs/3-exploded-teardown.gif" width="180" alt="The phone lifts apart layer by layer; a tag reading EXPENSIVE TO MAKE hangs from the glass"><br><sub><b>0:25</b> The teardown, layer by layer</sub></td>
<td width="25%" align="center" valign="top"><img src="media/gifs/4-nokia-callback.gif" width="180" alt="The same claw lets go of a Nokia 3310; it lands and the concrete floor cracks"><br><sub><b>1:07</b> The same drop, another phone</sub></td>
</tr>
</table>

**[▶ Watch the film](media/the-drop-test.mp4?raw=true)** (with sound, 14 MB download)

73.2 seconds (1080x1920 at 30 fps), timed to a 19-line narrated script.

**For reading.** The code here needs `stage_core`, the private engine that renders the film, so it doesn't run on its own. The two tools in `../../tools/` do.

## What is here

| Path | What it is |
|---|---|
| `film.py` | The manifest: the 15 stages in order, the voice take, the pauses, the isolated 3D photo layers |
| `stages/` | 12 files: 7 hold the stages, 5 are helpers (`captions`, `drawn`, `pieces`, `rig`, `tag`) |
| `sound/world.py` | Every sound effect, made in code |
| `sound/score.py` | The score, made in code, with one licensed music stem laid over it |
| `voice/words.json` | The voice take's words and when each is said: the film's word-locked timeline |
| `script.md` | The script, its fact notes and sources |
| `media/` | `the-drop-test.mp4`, the cut with its sound; `gifs/`, four clips from it; `drop-shot-video.mp4`, its first 5 s without sound, which `synth_preview.py` lays new sound on; `drop-shot.json`, when the claw lets go and the phone lands in it |
| `provenance/` | `sources.json` (16 verified archive sources), `SOURCES.md`, `credits.txt` (the short credits for the film), `photos-credits.txt` (the full list), `Q3-licence-proof.txt`, `receipts.json` |

## Stage by stage

Each stage waits for words: `word(line, n, expect="...")` is the second at which word `n` (from 0) of line `line` (from 1) is said, and fails if the word there isn't the expected one. The times below come from `voice/words.json` through those calls. The descriptions are the stages' own docstrings, shortened.

| # | Stage | From - to (s) | What happens | Word-locked cues |
|---|---|---|---|---|
| 1 | `drop.py` Drop | 0.00 - 8.95 | A phone falls out of the dark onto concrete, lands on one corner, and its glass goes. Then the first sheet of a report slides in beside it. | let go 0.20; lands 2.73 (as "concrete" is over); the sheet is still at 5.32 ("report") |
| 2 | `wall.py` Wall | 8.95 - 12.39 | Close on the one everybody had; then back, and lamp after lamp there are more of them, and a place for one. | the lamps from 10.19 ("one") |
| 3 | `held.py` Held | 12.39 - 15.72 | Steve Jobs with the cut: the screen on behind him, light on him. What is in his hands is found on "held up". | |
| 4 | `held.py` House | 15.72 - 17.35 | The next day: the house where the report was written. | |
| 5 | `report.py` Report | 17.35 - 25.42 | A printed deck in its file, on a desk at night. The lamp picks out what is read: three words, who wrote it, how large they were then. | the page turns at 22.06 ("write") |
| 6 | `bench.py` Bench | 25.42 - 30.81 | The phone comes apart, layer by layer, upwards; then everything goes dark but the strip its signal goes through. | |
| 7 | `drop.py` Test | 30.81 - 36.82 | Nokia's drop test: five feet, onto concrete. The camera goes down the scale with it, in one move, into the corner that lands. | let go 32.88 ("onto"); lands 33.90 |
| 8 | `report.py` Afraid | 36.82 - 39.75 | The lamp comes back, to the line it left. | |
| 9 | `wall.py` Lost | 39.75 - 51.34 | The sheet facing the wall is turned round: a Nokia patent, and the phone drawn on it comes off the page. Another is pinned up under it; it comes off too, gets its price, goes dark and falls. | turned 40.42 ("shown"); lifts 41.10 ("seven"); the second pinned 43.60 ("built"); its light killed 47.86 ("killed") |
| 10 | `wall.py` Dark | 51.34 - 54.13 | The iPhone has the tenth place. The lamps over the others go out. | from 52.45 ("out") |
| 11 | `wall.py` Delayed | 54.13 - 59.82 | Nokia's own answer goes up under it. It is put off, and put off: a press stamps it, four times. | stamps 56.84, 57.57, 58.25, 58.87 (each "delayed") |
| 12 | `wall.py` Bare | 59.82 - 62.29 | The opening shot and the same lamps, with nothing in the cases. Then the lamps go too. | from 60.98 ("phone") |
| 13 | `bosses.py` Sold | 62.29 - 66.14 | The last of Nokia's men on Nokia's stage, close, its name in light behind him. On "business" a breaker is thrown, and there is nothing. | breaker 65.69 ("business") |
| 14 | `again.py` Again | 66.14 - 72.76 | The drop again: the same claw, five feet, the same floor, another phone. It isn't broken. The floor is. Then the camera goes up the scale to the first phone, held. | let go 69.33 ("But"); lands 70.09 ("fell") |
| 15 | `again.py` Loop | 72.76 - 73.20 | The film's first picture, a moment before it: the same phone, held. The last frame leads into the first. | |

## Sound

**Sound effects: equations, no samples.** Every effect is a function in `sound/world.py` built from four helpers: `noise` (seeded Gaussian noise), `band` (a Butterworth filter), `ring` (decaying sine modes, each from a random phase) and `plate`. The phone's blow on the floor is a filtered slap, seven modes of its case and a falling low tone; the glass is a first bright tick and then smaller breaks, slower and slower, each striking seven of the glass's own modes; the bits are 70 small high rings landing round it.

**The glass's notes** come from `plate()`, the Kirchhoff thin-plate modes of a simply supported a x b sheet of thickness h:

    f_mn = (pi / 2) h sqrt(E / (12 rho (1 - nu^2))) (m^2 / a^2 + n^2 / b^2),   m, n = 1 ... 39

with the engine's constants E = 2.0e11 Pa, rho = 7850 kg/m^3, nu = 0.3. The film's comment: glass and steel bend alike, as both are as stiff for their weight. The sheet is the phone's glass inside its rim, `FRONT` in `stages/pieces.py`: 57.2 x 111.2 mm, 1.1 mm thick. Its lowest mode is 1019 Hz; the film keeps the 23 modes between 1500 and 15000 Hz (`GLASS` in `sound/world.py`).

**The score** (`sound/score.py`) is made in code: a plucked pulse, bowed strings (desk after desk of players, each with its own bow arm), a clock, drums, a wet-finger glass, a hall. Its eight layers are pulse, strings, glass, clock, climb, blows, swell and floor. One thing in it was bought: `recorded("swell-2", None)` loads a bought ElevenLabs Music chord, laid from "2013" on (62.55 s). Without the file, `recorded` hands back `None` and the code's own basses go on down instead. Nothing else in the score is a recording.

**The voice** is bought: two synthetic ElevenLabs voices, a narrator and a second voice for the quoted words. The take the film uses, "master", was welded from take 2. The receipts are in `provenance/receipts.json`. The recordings on their own are not shipped; the cut in `media/` carries them in its mix.

## Telemetry

| What | Measured | From |
|---|---|---|
| Length | 73.2 s, 2,196 frames at 30 fps, 1080 x 1920; the cut in `media/` is 720 x 1280 | the release video |
| Voice | 19 lines, take "master" | `voice/words.json` |
| Stages | 15 in `film.py`'s `STAGES`, in 7 files; 12 files in `stages/` | `film.py`, `stages/` |
| Word-locked cues | 120 `word(...)` calls. 118 are static and all match; they name 65 distinct (line, word) places. 2 are computed in loops over written-out lists (`stages/wall.py:528`, `sound/score.py:312`); resolved, they name 23 places, all matching. 70 places in all | `tools/verify_vault.py` |
| Sound effects | 32 functions in `sound/world.py`; `laid()` lays sounds at 35 places in its code, some inside loops | `sound/world.py` |
| Score | 8 layers, made in code; 1 licensed music stem, optional | `sound/score.py` |
| Verified archive sources | 16: 14 photographs and 2 USPTO patent drawings (US 6,415,138 B2; US 2005/0237310 A1). Public domain 5, CC0 3, CC BY 2.0 4, CC BY 3.0 1, CC BY 4.0 1, patent documents 2. Each with its SHA-256, page, licence and credit | `provenance/sources.json` |
| Picture search | 2,741 candidates from 50 searches in three archives (Wikimedia Commons 2,219, Openverse 344, Internet Archive 178). The licence check passed 1,626, refused 894 (share-alike 720, no licence stated 169, non-commercial 4, no derivatives 1) and left 221 for a person to read. 258 were shown as thumbnails; 13 of the 16 records came from this search | the search's own records, not shipped |
| Receipts | voice $0.2272 (2 takes, 2,839 characters), music $0.1211 (6 pieces, 1 used), total $0.3483; in the cut $0.1372 (take 2 and the music stem) | `provenance/receipts.json` |

The film's renders are not bit-identical from run to run (about 0.01% of pixels differ, GPU-side). Seeded sound synthesis repeats on one machine.

## Check it, hear it

From the repository's root:

    python tools/verify_vault.py films/02-the-drop-test
    python tools/synth_preview.py films/02-the-drop-test --demo-shatter --open
    python tools/synth_preview.py films/02-the-drop-test --demo-shatter --material glass --height-ft 10 --open

The first checks the word-locked timeline, the archive sources, the receipts, that no loose audio or photo is shipped, and what the two videos in `media/` are. The others run `blow`, `glass`, `bits`, `air` and `lets_go` from `sound/world.py` with the helpers written again in the tool, work out the glass's Kirchhoff plate modes from the material and thickness, and lay the sound on the film's first 5 s (`media/drop-shot-video.mp4`) at the frame the phone lands (`media/drop-shot.json`), as `out/02-the-drop-test/remix-film.mp4` and `remix-glass-10ft.mp4` with their WAVs. The picture is the film's own 5 ft drop; the height changes only how hard the blow is. `--animatic` also writes the physical-timeline WAV, a six-panel wireframe storyboard and its mp4; the storyboard's crack pattern is drawn, not simulated.

## Not here

The engine (`stage_core` and the rest); the recordings on their own (voice takes, the licensed music, the rendered score); the photographs and the picture search's thumbnails; `voice.json` (it holds voice ids); the weld script; the full-quality master render; the pitch, the internal report, the reserve, and `direction.md` (only a search table the private picture search reads).
