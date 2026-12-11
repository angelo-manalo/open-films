"""The whole film's timeline: the passed 43 seconds as they are, then this part's two scenes. Sounds are put in by sounds.py.
Usage: python -I scripts/playstation-rival/timeline.py .     (from the workspace root)
Writes scenes/playstation-rival/timeline.json and playstation-rival/data/words.json."""
import json
import sys
from pathlib import Path

R = Path(sys.argv[1]).resolve()
V = R / "scenes"
HERE = R / "playstation-rival"
END = 4326  # 72.1 s, 60ths of a second
PART = [("makers", 2580), ("town", 3294)]

t = json.loads((V / "playstation-toys/timeline.json").read_text("utf-8"))
old = V / "playstation-rival/timeline.json"
keep = json.loads(old.read_text("utf-8")) if old.exists() else {}
assert t["durationInFrames"] == PART[0][1]
starts = [f for _, f in PART] + [END]
t["scenes"] += [{"id": i, "page": "ink", "from": f, "dur": starts[n + 1] - f, "cues": {}, "caption": [], "tr": "cut"} for n, (i, f) in enumerate(PART)]
t["durationInFrames"] = END
t["voice"] = "psr/mix.wav"
for k in ("sfx", "musicDips", "rings", "beds", "musicOut"):
    if k in keep:
        t[k] = keep[k]
old.parent.mkdir(parents=True, exist_ok=True)
old.write_text(json.dumps(t, indent=1), "utf-8")
(HERE / "data").mkdir(exist_ok=True)
w = json.loads((R / "playstation-remake/data/words.json").read_text("utf-8"))
(HERE / "data/words.json").write_text(json.dumps(w, indent=1), "utf-8")
print("scenes:", [(s["id"], s["from"], s["dur"]) for s in t["scenes"]], "words:", len(w["words"]), "to", w.get("duration"))
