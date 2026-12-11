"""The film's timeline: the opening's four scenes as they are, then the act's. Sounds are put in by sounds.py.
Usage: python -I scripts/playstation-toys/timeline.py .     (from the workspace root)
Writes scenes/playstation-toys/timeline.json and data/words.json (the film's words up to its end)."""
import json
import sys
from pathlib import Path

R = Path(sys.argv[1]).resolve()
V = R / "scenes"
END = 2580  # 43.0 s; "Its" begins at 43.05
# the act's scenes: id, its first frame (60ths of a second)
ACT = [("board", 1411), ("toy", 1578), ("back", 1948)]

t = json.loads((V / "playstation-proof/timeline.json").read_text("utf-8"))
old = V / "playstation-toys/timeline.json"
keep = json.loads(old.read_text("utf-8")) if old.exists() else {}
starts = [f for _, f in ACT] + [END]
assert t["durationInFrames"] == ACT[0][1]
t["scenes"] += [{"id": i, "page": "ink", "from": f, "dur": starts[n + 1] - f, "cues": {}, "caption": [], "tr": "cut"} for n, (i, f) in enumerate(ACT)]
t["durationInFrames"] = END
t["voice"] = "pst/mix.wav"
for k in ("sfx", "musicDips", "rings", "beds", "musicOut"):
    if k in keep:
        t[k] = keep[k]
old.parent.mkdir(parents=True, exist_ok=True)
old.write_text(json.dumps(t, indent=1), "utf-8")
w = json.loads((R / "playstation-remake/data/words.json").read_text("utf-8"))
w["words"] = [x for x in w["words"] if x["s"] < END / 60]
w["duration"] = END / 60
(R / "playstation-toys/data/words.json").write_text(json.dumps(w, indent=1), "utf-8")
print("scenes:", [(s["id"], s["from"], s["dur"]) for s in t["scenes"]], "words:", len(w["words"]))
