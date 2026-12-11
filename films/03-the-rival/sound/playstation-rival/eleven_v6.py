"""The sound's textures and score, generated with ElevenLabs: one drone loop, four textures with three takes
each, three score stems. sound_v6.py cuts them to the picture.

Usage (from the workspace root):  python -I sound/playstation-rival/eleven_v6.py .          the plan and its cost, spends nothing
                                  python -I sound/playstation-rival/eleven_v6.py . --go     generates what isn't there yet
A file that's there is never made again, so a second run costs nothing. It stops at the first error, and before it would pass LIMIT."""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
API = "https://api.elevenlabs.io"
SOURCE = "eleven-psr6"
SFX_DIR, MUSIC_DIR = ROOT / "Raw" / "sfx", ROOT / "Raw" / "music"
LICENSE = "ElevenLabs generated audio, paid plan (commercial use per ElevenLabs Terms of Service)"
MUSIC_MODEL = "music_v2_5"
SFX_PER_S, MUSIC_PER_MIN = 11, 909  # credits, as measured on earlier films
LIMIT = 2000  # about 1,750 planned

# key, takes, seconds, prompt influence, loop, prompt
SFX = [
    ("psr_drone", 1, 22.0, 0.75, True,
     "Subtle 1990s recording studio room tone with warm analog tape hiss, faint 60Hz CRT monitor hum, and ultra-low sub-bass warmth, minimal documentary ambience, seamless loop."),
    ("psr_steps", 3, 4.0, 0.45, False,
     "Distant single dress shoe footsteps walking slowly across a large hollow wooden auditorium stage, cavernous hall reverb, faint microphone feedback ring, very low volume."),
    ("psr_tear", 3, 1.5, 0.45, False,
     "Sharp crisp heavy bond paper sheet ripping cleanly in half, close-up dry studio foley, high transient detail."),
    ("psr_slide", 3, 3.0, 0.45, False,
     "Dry newsprint paper clipping sliding and snapping flat onto a polished wooden conference table, subtle paper fiber friction, close mic."),
    ("psr_bloom", 3, 4.0, 0.45, False,
     "Nostalgic 1994 glassy synthesizer chord swell with shimmering harmonic overtones, iconic console startup atmosphere, clean stereo tail."),
]
# key, seconds, prompt
MUSIC = [
    ("psr_act1", 10,
     "Minimalist dark analog synthesizer pulse, slow investigative documentary underscore, muted bass note with subtle mechanical ticking, suspenseful, no drums, 85 BPM."),
    ("psr_act2", 30,
     "Tense corporate thriller documentary music, pulsing low analog synth bassline with muted percussion and dark ambient cello drone, building suspense, 95 BPM."),
    ("psr_act3", 31,
     "Triumphant modern documentary score, warm analog synth arpeggio swelling with lush cinematic orchestral strings, deep sub-bass, and authoritative percussion, wide stereo."),
]

plan = []
for key, takes, s, influence, loop, prompt in SFX:
    for take in range(1, takes + 1):
        plan.append({"key": key, "take": take, "seconds": s, "prompt": prompt, "music": False, "cost": round(s * SFX_PER_S),
                     "body": {"text": prompt, "duration_seconds": s, "prompt_influence": influence, "loop": loop}})
for key, s, prompt in MUSIC:
    plan.append({"key": key, "take": 1, "seconds": s, "prompt": prompt, "music": True, "cost": round(s / 60 * MUSIC_PER_MIN),
                 "body": {"prompt": prompt, "music_length_ms": s * 1000, "model_id": MUSIC_MODEL, "force_instrumental": True}})
for p in plan:
    p["dest"] = (MUSIC_DIR if p["music"] else SFX_DIR) / f"{p['key']}__{SOURCE}-{p['take']:02d}.mp3"
todo = [p for p in plan if not (p["dest"].exists() and p["dest"].stat().st_size > 0)]
print(f"{len(plan)} files, {len(todo)} to make, about {sum(p['cost'] for p in todo)} credits")
if "--go" not in sys.argv:
    for p in todo:
        print(f"  {p['dest'].name:34s}{p['seconds']:5.1f} s  about {p['cost']}")
    sys.exit(0)

import requests  # noqa: E402

key = os.environ.get("ELEVENLABS_API_KEY")
if not key:
    sys.exit("ELEVENLABS_API_KEY is not set")
H = {"xi-api-key": key, "Content-Type": "application/json"}
today = time.strftime("%Y-%m-%d")
spent = 0
for p in todo:
    if spent + p["cost"] > LIMIT:
        sys.exit(f"stopping before {p['dest'].name}: {spent} credits spent, and it would pass {LIMIT}")
    url = f"{API}/v1/music" if p["music"] else f"{API}/v1/sound-generation"
    r = requests.post(url, params={"output_format": "mp3_44100_128"}, headers=H, json=p["body"], timeout=600)
    if not r.ok:
        sys.exit(f"failed at {p['dest'].name} after {spent} credits: {r.status_code} {r.text[:400]}")
    p["dest"].write_bytes(r.content)
    c = r.headers.get("character-cost") or r.headers.get("x-character-cost")
    c = int(c) if c and c.isdigit() else None
    spent += c if c is not None else p["cost"]
    print(f"made {p['dest'].name}: {c if c is not None else 'cost not reported, counted as ' + str(p['cost'])} credits", flush=True)
    if p["music"]:
        path = MUSIC_DIR / "used.json"
        book = json.loads(path.read_text("utf-8"))
        book["beds"].append({"file": p["dest"].name, "video": "playstation-rival", "added": today, "source": "elevenlabs", "id": p["key"],
                             "title": p["prompt"], "model": MUSIC_MODEL, "license": LICENSE, "credits": c})
    else:
        path = SFX_DIR / "bank.json"
        book = json.loads(path.read_text("utf-8"))
        book["sounds"].append({"file": p["dest"].name, "key": p["key"], "added": today, "used_in": ["playstation-rival"], "source": SOURCE,
                               "id": f"{p['key']}-{p['take']:02d}", "title": p["prompt"], "prompt": p["prompt"], "seconds": p["seconds"],
                               "page": "https://elevenlabs.io/docs/api-reference/text-to-sound-effects/convert",
                               "license": LICENSE, "credits": c, "loop": p["body"]["loop"]})
    path.write_text(json.dumps(book, indent=2), "utf-8")
print(f"done: {spent} credits")
