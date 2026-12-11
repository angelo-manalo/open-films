# 03 The rival

How Nintendo dumped Sony in 1991, and by doing it built its own biggest rival. Titled "Nintendo Dumped Sony on Stage in 1991".

<table>
<tr>
<td width="25%" align="center" valign="top"><img src="media/gifs/1-prototype.gif" width="180" alt="A wind-up console on a boardroom table in barred sunlight; the camera pushes past it to Ken Kutaragi holding up a torn photo"><br><sub><b>0:27</b> The prototype winds down</sub></td>
<td width="25%" align="center" valign="top"><img src="media/gifs/2-disc.gif" width="180" alt="Play meets Station; the console's lid lifts and its 650 MB disc spins up into the lens"><br><sub><b>0:42</b> 650 MB, straight at you</sub></td>
<td width="25%" align="center" valign="top"><img src="media/gifs/3-cartridges.gif" width="180" alt="A cartridge opens on top of a tall stack; cards reading Enix, Capcom, Namco and Final Fantasy walk away from it"><br><sub><b>0:47</b> The game makers walk</sub></td>
<td width="25%" align="center" valign="top"><img src="media/gifs/4-two-towers.gif" width="180" alt="The wind-up console walks toward us, with towers marked 33 and 100 million behind it, until the picture starts to tear"><br><sub><b>1:07</b> 33 million against 100 million</sub></td>
</tr>
</table>

**[▶ Watch the film](media/the-rival.mp4?raw=true)** (with sound, 26 MB download)

72.8 seconds (720x1280 at 30 fps), with a synthetic narrator. It opens on a photo torn into view and tears back to it at the end, so it loops.

**For reading.** The scenes need the private engine (the `gl/` and `lib/` modules they import, and the shared sound and mix scripts under `engine/scripts`), so they don't render on their own. The scripts also read photos and recordings that aren't here.

## What is here

| Path | What it is |
|---|---|
| `scenes/playstation-proof/` | The first four scenes, 0 to 23.5 s: the machine, the show, the stage, the torn photo |
| `scenes/playstation-toys/` | Three scenes at Sony's boardroom table, 23.5 to 43 s |
| `scenes/playstation-rival/` | The last two, 43 to 72.1 s. Its `GLScenes.tsx` lists the whole film, and its `timeline.json` times it |
| `scripts/` | Python that prepares the pictures from the photos and builds the timelines; `playstation-rival/v3.py` makes the opening and the loop |
| `sound/` | The voice cuts, and the film's sound: `playstation-rival/sound_v7.py` builds it, and `sound_v8.py` makes the final mix on top |
| `voice/words.json` | The narrator's words and when each is said |
| `script.md` | [The script](script.md), its fact notes and sources |
| `video.json` | The film's settings for the engine: voice, score, look |
| `media/` | `the-rival.mp4`, the cut with its sound; `gifs/`, four clips from it |
| `provenance/` | [`SOURCES.md`](provenance/SOURCES.md), where every picture comes from; `sources.json`, the record of each; `credits.txt`, the short credits to post under the film; `photos-credits.txt`, the full list; `receipts.json` |

## Stage by stage

The film opens with 1.2 s that no scene draws: the last shot tears apart over a photo of the prototype, under the words NINTENDO BUILT ITS BIGGEST RIVAL. Then it cuts to scene 1. As the last word ends the tear starts again and runs into that first frame ([`v3.py`](scripts/playstation-rival/v3.py)).

The scenes were made in three parts, each in its own folder. The first has four scenes; each later part's `GLScenes.tsx` takes the list before it and adds its own, three and then two.

Timing is by hand. A move happens at a number written in the scene's file, in frames (60 a second) or in seconds, often with the spoken word it goes with in a comment beside it. No scene reads `voice/words.json`, so a new voice take wouldn't re-time the film. The sound isn't typed in twice: `sound/playstation-rival/moves.mjs` reads its moments out of the scene code, so move something in a scene and its sound goes with it.

The times below come from the three `timeline.json` files and the scenes' constants. The descriptions are the code's own comments, shortened. The cues are ones the code ties to a word, in seconds. All times here are the scenes' own; in the film, add 1.2 s.

| # | Scene | From - to (s) | What happens | Cues |
|---|---|---|---|---|
| 1 | `playstation-proof/machine.tsx` | 0.00 - 4.50 | A prototype console alone under one lamp in a black hall, 1991 standing behind it. The lamp slides over the printed SONY, and Nintendo's cartridge comes down out of the dark and clicks into the slot. | the cartridge comes 2.37 ("Nintendo"); it's in 3.88 ("together") |
| 2 | `playstation-proof/booth.tsx` | 4.50 - 7.43 | The show: the prototype on its table under a running monitor, seen past a press photographer's shoulder. The camera goes in past him, and the lamp is cut. | his second flash 6.48 ("biggest"); the lamp is cut 7.33 (as "show" ends) |
| 3 | `playstation-proof/man.tsx` | 7.43 - 11.13 | The next morning. Somebody is already standing in the dark. Then the lamp is struck, and a man walks on stage, seen from behind, Nintendo's pad hanging from his hand by its cord. | the time is lit up 7.93 ("The next") and 8.40 ("morning"); the lamp is struck 9.33 ("Nintendo") |
| 4 | `playstation-proof/table.tsx` | 11.13 - 23.52 | A photo of the machine lies over the old deal, and tears. The camera whips along the pad's cord to Philips and back. One line of the small print comes up off the page, and discs slide out from under it. The pad is dragged away. | the tear 11.60 ("dumped"); a plug snaps down 13.78 ("Philips"); the discs 18.58 ("every game"); the pad goes 20.92 ("walked") |
| 5 | `playstation-toys/first.tsx` | 23.52 - 26.30 | Sony's half of the photo, on a long table among the bosses' prints. One print is turned face down, and the half is shoved away. | the print is down 25.23 ("out"); the shove 25.75 ("games") |
| 6 | `playstation-toys/second.tsx` | 26.30 - 32.47 | One shot: down on the table, past the machine as a wind-up toy running down, to Ken Kutaragi at the far end, holding up the torn half. | over his name card 29.67 ("Ken Kutaragi"); closest to his hand by 31.27 ("not") |
| 7 | `playstation-toys/third.tsx` | 32.47 - 43.00 | The half comes back down the table, a newspaper headline pasted on its back. It is turned over and torn three times, until only the name is left. A new print is pushed in under it, and its "Station" goes on where the old "Play" ends. | turned over 36.92 ("yes"); the first tear goes 38.90 ("alone"); "Station" arrives 41.55 ("PlayStation") |
| 8 | `playstation-rival/makers.tsx` | 43.00 - 54.90 | The game makers' bench. The new machine's lid lifts and its disc flies at the lens. Ten cartridges land on it, the top one is opened, and the disc is snatched from under the pile. Cards with game makers' names get up and walk off. Last, alone, FINAL FANTASY walks over to a PlayStation. | the disc starts to spin 44.02 ("discs"); FINAL FANTASY's last step 53.96 ("PlayStation") |
| 9 | `playstation-rival/town.tsx` | 54.90 - 71.37 | The bosses' table at night: two paper houses, and every lit window is a million homes. 33 light up in Nintendo's; 102 in Sony's, with three times the floors. The wind-up toy walks at us, Nintendo's house goes out, and the picture starts to tear. | the 33 sign 56.98 ("33"); the 100 sign 60.46 ("100"); a lamp on the toy 69.03 ("Today"); Nintendo's house goes out 70.72 ("biggest") |

## How it's made

The scenes are TSX, drawn with react-three-fiber inside Remotion. The first three are cut-out photos in layers under a lamp. From the table on they're 3D rooms: photographs lie around as paper, stand up as cut-outs or are wrapped round boxes, with shaders for the light, the shade and what the tabletop reflects.

- **One light for a whole room.** The boardroom is lit by the sun through a blind. Every surface asks the same function where the bars fall, so one bar runs from the wood over a print, up a sleeve and across a face (`scenes/playstation-toys/light.ts`).
- **The rainbow on a disc isn't painted on.** The shader knows the grooves run round it 1600 nm apart, so the colours stand where the light and the lens are in line across them, and move when the lamp does (`scenes/playstation-proof/discs.tsx`).
- **The toy is a box wearing its own photograph.** `scripts/playstation-toys/solve.py` works out where the camera stood from the machine's corners in the photo, and the photo is thrown back onto a box from there, so it can rock, walk and be passed by.
- **The pictures are prepared in Python** (`scripts/`): cut out of their photos, painted over where something stood in the way, and, for many, given a second picture that says which way each surface faces, so a lamp in the scene can light them.

The ending is a bar chart you can walk past. From [`scenes/playstation-rival/town.tsx`](scenes/playstation-rival/town.tsx), shortened:

```tsx
const N = { x: -950, y: 0, bays: 5, floors: 7, deep: 820, base: 400 };
const T = { x: 950, y: 0, bays: 5, floors: 21, deep: 820, base: 640 };

const OUT_N = [3 + 5 * 4, 1 + 5 * 6]; // 33 of 35
const OUT_T = [2 + 5 * 3, 4 + 5 * 9, 0 + 5 * 16]; // 102 of 105
const FIRST_T = 2 + 5 * 8; // one's at home before the voice says so
```

`N` is Nintendo's house and `T` is Sony's. With five windows to a floor, seven floors make 35 and twenty-one make 105. A few stay dark, so that what's lit is the sales figure in millions: 33 for 32.93 million Nintendo 64s, 102 for 102.49 million PlayStations.

The sound uses the same lines. `sound/playstation-rival/moves.mjs` reads them out of `town.tsx`, runs them, and writes down when each window goes on and off, so that `sound_v7.py` can give each one its own switch.

## Sound

**The voice** is one synthetic ElevenLabs narrator. Three takes were bought and the first is used, cut down in code (`sound/playstation-remake/voice_cut.py`): two silences are shortened, two are opened wider just before "PlayStation" and "Over 100 million", and an inhale and a mouth click are turned down.

**The score** is three pieces from ElevenLabs Music, one for each act. Four times it stops for a short pause, and its reverb rings on into the quiet.

**Strings made in code** play under the score, on its own chords, and swell at "PlayStation" and "Over 100 million" ([`sound_v8.py`](sound/playstation-rival/sound_v8.py)).

**Most sound effects are made in code**: 77 of the 95 effect cues. The other 18 are cut from ElevenLabs recordings. [`sound_v7.py`](sound/playstation-rival/sound_v7.py) places them all; [`eleven_v6.py`](sound/playstation-rival/eleven_v6.py) holds the prompts the recordings and the score were made from.

**One room runs through the whole film.** A room tone plays unbroken from the first frame to the last, and every effect goes through the same small room. At the loop point, the sound of the tear runs from the last frame into the first.

**The score is never turned down for the voice.** The narrator is sharpened instead, and comes up further on words that would be covered. While the narrator talks, the strings give way in the middle frequencies and the effects dip between 1.5 and 3.5 kHz.

## Telemetry

| What | Measured | From |
|---|---|---|
| The scenes' timeline | 72.1 s: 4,326 frames at 60 a second, 1080 x 1920 | `scenes/playstation-rival/timeline.json` |
| The cut in `media/` | 72.8 s: 2,184 frames at 30 fps, 720 x 1280, 25.7 MB | `ffprobe` on the file |
| Its loudness | -14.0 LUFS integrated, true peak -1.8 dBFS | ffmpeg's `ebur128` filter on the file |
| Voice | 170 words | `voice/words.json` |
| Scenes | 9, in 3 folders | the `GLScenes.tsx` files |
| Code | `scenes/`: 30 TS and TSX files, 4,896 lines. `scripts/`: 9 files, 2,792 lines. `sound/`: 7 files, 1,820 lines | line counts |
| Sound plan | 95 effect cues and a room tone, from 14 audio files besides the voice and what the code makes | `sound/playstation-rival/sound_v7.py` |
| Pictures | 15, each with its SHA-256. CC BY 2.0 8, public domain 5, CC0 1, Unsplash License 1 | `provenance/sources.json` |
| Voice bought | 3 takes, 4,656 characters, 2,049 credits; 1 take (683 credits) in the cut | `provenance/receipts.json` |
| Music bought | 3 pieces in the cut; their charge wasn't reported. 1 earlier score, no longer used | `provenance/receipts.json` |
| Sound effects bought | 13 files, 656 credits, 10 of them in the cut; and 1 older take | `provenance/receipts.json` |
| Cost in dollars | not recorded | `provenance/receipts.json` |

## Not here

The engine (`gl/`, `lib/`, `engine/scripts`); the audio on its own (voice takes, the score, the sound effects, the mixes); the photographs and the pictures made from them (each photo's page and SHA-256 are in [`provenance/sources.json`](provenance/sources.json)); the fonts; the voice settings; the full-size render; internal notes.
