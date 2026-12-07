#!/usr/bin/env python3
"""Check one film folder of this vault.

    python tools/verify_vault.py films/02-the-drop-test [--photos DIR] [--fetch]

1. word clock   every word(...) call in the film's .py files against voice/words.json
2. provenance   every record in provenance/sources.json: page, licence, sha256, credit
3. hashes       the photos' SHA-256, if you have the files (--photos) or ask for them (--fetch)
4. samples      no loose audio file anywhere and no photo outside media/; each video in media/ with its length,
                whether it has sound and what it is; and what audio the code would load by name
5. receipts     the totals in provenance/receipts.json, and no id-like fields

Standard library only. One line per check: PASS, FAIL or SKIP, with details indented under it.
The exit code is 0 only if no check failed. Nothing here touches the network unless --fetch is given.
"""
import argparse
import ast
import collections
import hashlib
import json
import pathlib
import re
import string
import struct
import sys
import time
import urllib.request

AUDIO = {".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a", ".aif", ".aiff"}
PHOTO = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".heic", ".bmp", ".gif"}
VIDEO = {".mp4", ".m4v", ".mov", ".webm", ".mkv"}
STEM = "drop-shot-video.mp4"            # what tools/synth_preview.py lays its remixes on

# How a cue names a word: no capitals, straight quotes, and no punctuation or spaces round it.
CURLY = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
                       "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"'})
EDGES = string.punctuation + string.whitespace + "…–—«»¿¡"

ID_KEYS = {"id", "request", "request_id", "song", "song_id", "voice_id", "history_item_id", "generation_id", "cast", "sent"}
ID_VALUE = re.compile(r"(?=[A-Za-z0-9]*\d)(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{20,}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def plain(text):
    return text.translate(CURLY).strip(EDGES).casefold()


class Report:
    def __init__(self):
        self.rows = []

    def add(self, status, number, name, line, details=()):
        self.rows.append(status)
        print(f"{status:<4}  {number} {name}: {line}")
        for d in details:
            print(f"        {d}")


# ---- 1. word clock ---------------------------------------------------------------------------------------------------

def callee(call):
    f = call.func
    return f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None


def bind_word(call):
    """word(line, n=0, expect=None): the three argument nodes, or None where left out."""
    names = ["line", "n", "expect"]
    got = dict(zip(names, call.args))
    got.update({k.arg: k.value for k in call.keywords if k.arg in names})
    if "n" not in got:
        got["n"] = ast.Constant(0)
    return got


def targets(node):
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, (ast.Tuple, ast.List)):
        return set().union(*(targets(e) for e in node.elts))
    return set()


def bind(target, value):
    if isinstance(target, ast.Name):
        return {target.id: value}
    out = {}
    for t, v in zip(target.elts, value):
        out.update(bind(t, v))
    return out


def literal_items(node):
    """What a loop runs over, if it is written out: a literal, enumerate(literal[, start]) or range(...)."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        if node.func.id == "enumerate":
            return list(enumerate(ast.literal_eval(node.args[0]), *(ast.literal_eval(a) for a in node.args[1:])))
        if node.func.id == "range":
            return list(range(*(ast.literal_eval(a) for a in node.args)))
    return list(ast.literal_eval(node))


def value(node, env):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    raise ValueError(ast.unparse(node))


def resolve(call, parents, args):
    """The places a word(...) inside a loop over a written-out list asks for, or ValueError."""
    free = {n.id for a in args.values() for n in ast.walk(a) if isinstance(n, ast.Name)}
    envs, node = [{}], call
    while free - set(envs[0]) and node in parents:
        node = parents[node]
        loops = node.generators if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)) else [node] if isinstance(node, ast.For) else []
        for loop in loops:
            if targets(loop.target) & free:
                items = literal_items(loop.iter)
                envs = [{**env, **bind(loop.target, item)} for env in envs for item in items]
    return [{k: value(a, env) for k, a in args.items()} for env in envs]


def check_place(lines, line, n, expect):
    if not isinstance(line, int) or not 1 <= line <= len(lines):
        return f"line {line} is not in voice/words.json, which has {len(lines)} lines (counted from 1)"
    words = lines[line - 1]["words"]
    if not isinstance(n, int) or not 0 <= n < len(words):
        return f"line {line} has {len(words)} words (counted from 0), and word {n} is asked for"
    if expect is not None and plain(words[n][0]) != plain(expect):
        return f'line {line}, word {n}: the code expects "{expect}", voice/words.json has "{words[n][0]}"'
    return None


def word_clock(folder, report):
    words = folder / "voice" / "words.json"
    if not words.is_file():
        return report.add("FAIL", 1, "word clock", "voice/words.json is missing")
    lines = json.loads(words.read_text(encoding="utf-8"))["lines"]
    calls = static = computed = resolved_calls = 0
    places, loop_places, bad, unchecked = set(), set(), [], []
    for path in sorted(folder.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        where = path.relative_to(folder).as_posix()
        for call in ast.walk(tree):
            if not (isinstance(call, ast.Call) and callee(call) == "word"):
                continue
            calls += 1
            args = bind_word(call)
            if all(isinstance(a, ast.Constant) for a in args.values()):
                static += 1
                got = [{k: a.value for k, a in args.items()}]
                into = places
            else:
                computed += 1
                try:
                    got = resolve(call, parents, args)
                except (ValueError, SyntaxError, TypeError):
                    unchecked.append(f"{where}:{call.lineno}  {ast.unparse(call)}")
                    continue
                resolved_calls += 1
                into = loop_places
            for p in got:
                problem = check_place(lines, p["line"], p["n"], p.get("expect"))
                if problem:
                    bad.append(f"{where}:{call.lineno}  {problem}")
                else:
                    into.add((p["line"], p["n"]))
    details = [f"static calls: {static}, distinct (line, word) places: {len(places)}",
               f"computed in loops: {computed}; resolved from written-out lists: {resolved_calls}, giving {len(loop_places)} places; not checked: {len(unchecked)}",
               f"distinct places in all: {len(places | loop_places)}"]
    details += [f"not checked statically: {u}" for u in unchecked]
    if bad:
        return report.add("FAIL", 1, "word clock", f"{len(bad)} cue(s) don't match voice/words.json", bad + details)
    line = f"{calls} word() calls: {static} static, all match; {computed} computed, {resolved_calls} resolved and matching"
    report.add("PASS", 1, "word clock", line, details)


# ---- 2. provenance ---------------------------------------------------------------------------------------------------

def licence_kind(rec):
    lic = rec.get("licence", "").strip().lower()
    url = rec.get("licence_url", "").strip().lower()
    both = f"{lic} {url}"
    if re.search(r"by-sa|\bsa\b|share.?alike|by-nc|\bnc\b|non.?commercial|by-nd|\bnd\b|no.?deriv|unsplash", both):
        return None, f"licence not allowed: {rec.get('licence')!r} {rec.get('licence_url', '')}"
    if lic.startswith("public domain"):
        return "Public domain", None
    if re.fullmatch(r"cc0( 1\.0)?", lic):
        return "CC0", None
    if m := re.fullmatch(r"cc by ([234])\.0", lic):
        return f"CC BY {m.group(1)}.0", None
    if lic.startswith("patent document") and re.search(r"patents\.google\.com/patent/us|uspto\.gov", rec.get("page", "").lower()):
        return "US patent document", None
    return None, f"licence not on the list: {rec.get('licence')!r}"


def provenance(folder, report):
    path = folder / "provenance" / "sources.json"
    if not path.is_file():
        return report.add("FAIL", 2, "provenance", "provenance/sources.json is missing")
    recs = json.loads(path.read_text(encoding="utf-8"))
    full = folder / "provenance" / "photos-credits.txt"
    short = folder / "provenance" / "credits.txt"
    full_text = full.read_text(encoding="utf-8") if full.is_file() else ""
    short_text = short.read_text(encoding="utf-8") if short.is_file() else ""
    bad, kinds = [], collections.Counter()
    for rec in recs:
        name = rec.get("code") or rec.get("file") or "?"
        kind, why = licence_kind(rec)
        if why:
            bad.append(f"{name}: {why}")
            continue
        kinds[kind] += 1
        if not str(rec.get("page", "")).startswith("http"):
            bad.append(f"{name}: no page")
        if not rec.get("licence_url") and kind not in ("Public domain", "US patent document"):
            bad.append(f"{name}: no licence_url")
        if kind in ("Public domain", "US patent document") and not (rec.get("licence_url") or rec.get("basis")):
            bad.append(f"{name}: no licence_url and no basis")
        if not re.fullmatch(r"[0-9a-f]{64}", str(rec.get("sha256", ""))):
            bad.append(f"{name}: sha256 is not 64 hex digits")
        if not rec.get("credit"):
            bad.append(f"{name}: no credit")
        if kind.startswith("CC BY"):
            if rec["credit"] not in full_text:
                bad.append(f"{name}: its credit is not in provenance/photos-credits.txt")
            if rec.get("title") and rec["title"] not in short_text:
                bad.append(f"{name}: its title is not in provenance/credits.txt")
    patents = kinds["US patent document"]
    by = ", ".join(f"{k} {v}" for k, v in sorted(kinds.items()))
    line = f"{len(recs)} records: {len(recs) - patents} photos, {patents} patent drawings ({by})"
    if bad:
        return report.add("FAIL", 2, "provenance", line, bad)
    cc_by = sum(v for k, v in kinds.items() if k.startswith("CC BY"))
    report.add("PASS", 2, "provenance", line, [f"all {cc_by} CC BY credits are in photos-credits.txt, and their titles in credits.txt"])


# ---- 3. hashes -------------------------------------------------------------------------------------------------------

def sha256(data):
    return hashlib.sha256(data).hexdigest()


def hashes(folder, report, photos, fetch):
    recs = json.loads((folder / "provenance" / "sources.json").read_text(encoding="utf-8"))
    if not photos and not fetch:
        return report.add("SKIP", 3, "hashes", f"the {len(recs)} picture files are not shipped, so there is nothing to hash here",
                          ["to check them: --photos DIR (a folder holding the files named in sources.json),",
                           "or --fetch (downloads each media URL; uses the network)"])
    bad, details, ok = [], [], 0
    if photos:
        d = pathlib.Path(photos)
        for rec in recs:
            f = d / rec["file"]
            if not f.is_file():
                bad.append(f"{rec['file']}: not in {d.name}/")
            elif sha256(f.read_bytes()) != rec["sha256"]:
                bad.append(f"{rec['file']}: SHA-256 differs from its record")
            else:
                ok += 1
        details.append(f"--photos: {ok} of {len(recs)} files match their recorded SHA-256")
    if fetch:
        got = 0
        for i, rec in enumerate(recs):
            if not rec.get("media"):
                details.append(f"{rec['file']}: no media URL in its record (a sheet rendered from the patent's PDF); see its page")
                continue
            if i:
                time.sleep(2.0)
            try:
                req = urllib.request.Request(rec["media"], headers={"User-Agent": "open-films-vault-verify/1.0"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
            except Exception as e:  # report every failure and go on
                bad.append(f"{rec['file']}: download failed ({e})")
                continue
            if sha256(data) == rec["sha256"]:
                got += 1
            else:
                bad.append(f"{rec['file']}: the downloaded file's SHA-256 differs" + (f"; its record says: {rec['note']}" if rec.get("note") else ""))
        details.append(f"--fetch: {got} downloads match their recorded SHA-256")
    status = "FAIL" if bad else "PASS"
    report.add(status, 3, "hashes", "; ".join(details) if not bad else f"{len(bad)} problem(s)", bad + (details if bad else []))


# ---- 4. samples ------------------------------------------------------------------------------------------------------

def boxes(buf, lo, hi):
    """The mp4 boxes between lo and hi: (kind, where its content starts, where it ends)."""
    while lo + 8 <= hi:
        size, kind = struct.unpack_from(">I4s", buf, lo)
        head = 8
        if size == 1:
            size, head = struct.unpack_from(">Q", buf, lo + 8)[0], 16
        elif size == 0:
            size = hi - lo
        if size < head or lo + size > hi:
            return
        yield kind, lo + head, lo + size
        lo += size


def mp4_info(path):
    """(seconds, has sound) from an mp4's moov box: mvhd for its length, each track's hdlr for what it carries. None if unread."""
    try:
        with open(path, "rb") as f:
            end, at, moov = path.stat().st_size, 0, None
            while at + 8 <= end and moov is None:
                f.seek(at)
                head = f.read(16)
                size, kind = struct.unpack_from(">I4s", head)
                size = struct.unpack_from(">Q", head, 8)[0] if size == 1 else end - at if size == 0 else size
                if size < 8:
                    return None
                if kind == b"moov":
                    f.seek(at)
                    moov = f.read(size)
                at += size
        if moov is None:
            return None
        seconds, kinds = None, []
        for kind, lo, hi in boxes(moov, 16 if struct.unpack_from(">I", moov)[0] == 1 else 8, len(moov)):
            if kind == b"mvhd":
                v1 = moov[lo] == 1
                scale, dur = struct.unpack_from(">IQ" if v1 else ">II", moov, lo + (20 if v1 else 12))
                seconds = dur / scale if scale else None
            elif kind == b"trak":
                for k2, lo2, hi2 in boxes(moov, lo, hi):
                    if k2 == b"mdia":
                        kinds += [moov[lo3 + 8:lo3 + 12] for k3, lo3, hi3 in boxes(moov, lo2, hi2) if k3 == b"hdlr"]
        return (seconds, b"soun" in kinds) if seconds is not None else None
    except (OSError, struct.error, ValueError):
        return None


def renders(folder, media):
    """Each video file in media/: its length, whether it has sound, and what it is."""
    r = folder / "provenance" / "receipts.json"
    cut = []
    if r.is_file():
        got = json.loads(r.read_text(encoding="utf-8"))
        cut = [f"{kind} {i['item']}" for kind in ("voice", "music") for i in got.get(kind, []) if i.get("in_cut")]
    rows = []
    for p in sorted(media):
        where, info = p.relative_to(folder).as_posix(), mp4_info(p)
        if info is None:
            rows.append(f"{where}: video file, {p.stat().st_size / 1e6:.1f} MB (its length and sound not read)")
            continue
        seconds, sound = info
        what = ("the published cut, which carries the bought voice and music in its mix" + (f" (in the cut: {', '.join(cut)})" if cut else "")) if sound             else "the silent drop stem, which tools/synth_preview.py lays its remixes on" if p.name == STEM else "a silent render"
        rows.append(f"{where}: video, {seconds:.2f} s, {'with sound' if sound else 'no sound'}: {what}")
    return rows


def samples(folder, report):
    files = [p for p in folder.rglob("*") if p.is_file()]
    inside = lambda p: p.relative_to(folder).parts[0] == "media"
    audio = [p.relative_to(folder).as_posix() for p in files if p.suffix.lower() in AUDIO]
    photo = [p.relative_to(folder).as_posix() for p in files if p.suffix.lower() in PHOTO and not inside(p)]
    loose = [p.relative_to(folder).as_posix() for p in files if p.suffix.lower() in VIDEO and not inside(p)]
    media = [p for p in files if p.suffix.lower() in VIDEO and inside(p)]
    named = []
    for path in sorted(folder.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        where = path.relative_to(folder).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and callee(node) in ("recorded", "piece") and node.args and isinstance(node.args[0], ast.Constant):
                optional = callee(node) == "recorded" and len(node.args) > 1
                named.append(f'"{node.args[0].value}" ({where}:{node.lineno}): bought music, '
                             + ("optional: recorded() hands back the fallback when the file is missing, and the code plays its own notes" if optional else "required"))
            elif isinstance(node, ast.Call) and callee(node) == "write" and node.args:
                parts = [a.value for a in ast.walk(node.args[0]) if isinstance(a, ast.Constant) and isinstance(a.value, str)]
                if parts and pathlib.PurePosixPath(parts[-1]).suffix.lower() in AUDIO:
                    named.append(f'"{"/".join(parts)}" ({where}:{node.lineno}): written by this file, made in code')
        if path.name == "film.py":
            for node in tree.body:
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "VOICE" for t in node.targets) and isinstance(node.value, ast.Constant):
                    named.append(f'voice take "{node.value.value}" ({where}:{node.lineno}): the bought voice, not shipped; its word timings are voice/words.json')
    bad = [f"audio file: {a}" for a in audio] + [f"photo file: {p}" for p in photo] + [f"video file outside media/: {v}" for v in loose]
    line = (f"{len(audio)} audio files and {len(photo)} photo files in the folder; {len(media)} video file(s) in media/; "
            f"the code names {len(named)} audio source(s)")
    report.add("FAIL" if bad else "PASS", 4, "samples", line, bad + renders(folder, media) + named)


# ---- 5. receipts -----------------------------------------------------------------------------------------------------

def id_like(obj, where, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.lower() in ID_KEYS or k.lower().endswith("_id"):
                out.append(f"{where}: field {k!r}")
            id_like(v, where, out)
    elif isinstance(obj, list):
        for v in obj:
            id_like(v, where, out)
    elif isinstance(obj, str) and ID_VALUE.search(obj):
        out.append(f"{where}: id-like value {obj[:24]!r}")


def receipts(folder, report):
    path = folder / "provenance" / "receipts.json"
    if not path.is_file():
        return report.add("FAIL", 5, "receipts", "provenance/receipts.json is missing")
    r = json.loads(path.read_text(encoding="utf-8"))
    voice = round(sum(i["usd"] for i in r.get("voice", [])), 4)
    music = round(sum(i["usd"] for i in r.get("music", [])), 4)
    total = round(voice + music, 4)
    cut = round(sum(i["usd"] for i in r.get("voice", []) + r.get("music", []) if i.get("in_cut")), 4)
    t = r.get("totals", {})
    bad = []
    for key, got in (("voice_usd", voice), ("music_usd", music), ("total_usd", total), ("in_cut_usd", cut)):
        if round(t.get(key, -1), 4) != got:
            bad.append(f"totals.{key} says {t.get(key)}, its items add up to {got}")
    id_like(r, "receipts.json", bad)
    words = folder / "voice" / "words.json"
    if words.is_file():
        id_like(json.loads(words.read_text(encoding="utf-8")), "voice/words.json", bad)
    chars = sum(i.get("characters", 0) for i in r.get("voice", []))
    used = sum(1 for i in r.get("music", []) if i.get("loaded_by_code"))
    line = (f"voice ${voice:.4f} ({len(r.get('voice', []))} takes, {chars:,} characters), music ${music:.4f} "
            f"({len(r.get('music', []))} pieces, {used} loaded by the code), total ${total:.4f}, in the cut ${cut:.4f}")
    report.add("FAIL" if bad else "PASS", 5, "receipts", line, bad or ["no id-like fields in receipts.json or voice/words.json"])


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("film", help="a film folder, e.g. films/02-the-drop-test")
    ap.add_argument("--photos", metavar="DIR", help="a folder holding the picture files named in provenance/sources.json")
    ap.add_argument("--fetch", action="store_true", help="download each picture's media URL and hash it (network, opt-in)")
    a = ap.parse_args()
    folder = pathlib.Path(a.film)
    if not folder.is_dir():
        ap.error(f"{folder} is not a folder")
    report = Report()
    print(f"verify {folder.as_posix()}")
    for check in (word_clock, provenance):
        check(folder, report)
    hashes(folder, report, a.photos, a.fetch)
    for check in (samples, receipts):
        check(folder, report)
    c = collections.Counter(report.rows)
    print(f"{len(report.rows)} checks: {c['PASS']} PASS, {c['SKIP']} SKIP, {c['FAIL']} FAIL")
    return 1 if c["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
