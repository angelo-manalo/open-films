"""V3: the ending tears open, the photograph of the Sony prototype is under it, and the tear runs over the loop point into frame 1.

  body  V1 from 0 to 71.37 s, untouched
  tail  7 frames: on the last syllable of "business" the ending starts to tear, along the film's own scanned tear
  head  36 frames: it comes apart off the photograph, which the camera settles on until 1.2 s. Then V1 from its first frame
Sound: the film's own tear laid across the loop point, the ending's last half second (gears, score) carried on under it,
and "In 1991" pulled forward so that "1991" lands on the frame the year is first seen.

Usage (from the workspace root):  python -I scripts/playstation-rival/v3.py . [--stills]
Writes Rendered/playstation-rival_v3_<time>.mp4 (720x1280) and, in playstation-rival/v3/, frame 1, a strip and a clip of the loop.
"""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyloudnorm
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.signal import butter, fftconvolve, sosfilt

ROOT = Path(sys.argv[1]).resolve()
VID = ROOT / "playstation-rival"
SRC = ROOT / "Rendered" / "playstation-rival_continuous_20261211-1046.mp4"
OUT = VID / "v3"
FPS, W, H, SR = 30, 720, 1280, 48000
SPF = SR // FPS
CUT = 2141          # V1's frame where the last syllable of "business" starts
TAIL, HEAD = 7, 36
PHOTO_AT = 346      # V1's last frame of the photograph before it tears
EARLIER = 7         # frames "In 1991" comes forward
PHRASE = 1.45       # s into V1: "In 1991," has ended and "Sony" hasn't started
TEAR_AT = 11.567    # s into V1: where the tear's sound starts
LINES = ["NINTENDO BUILT ITS", "BIGGEST RIVAL."]
TEXT_AT, TEXT_WIDE = (344, 962), 546  # under the machine, clear of the Shorts buttons


def grab(first, last, w=W, h=H):
    """V1's frames first to last, as RGB."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(SRC), "-vf",
                          f"select=between(n\\,{first}\\,{last}),scale={w}:{h}:flags=lanczos:in_color_matrix=bt709:in_range=tv,format=rgb24",
                          "-fps_mode", "passthrough", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


# ------------------------------------------------------------------------------------------------ the tear
# The scanned tear, read as src/gl/torn.tsx reads it: two pictures one above the other, the half with the pale core, then the other half.
SCAN = Image.open(ROOT / "public" / "stocks" / "tear-1.png").convert("RGB")
K, MID, DOWN = W / 1080, 360, 0.1
CORE = np.array([0.906, 0.886, 0.84], np.float32) * 255


def scan(n, left, right):
    x0 = MID - 246 * K
    c = Image.new("RGB", (W, H), right)
    ImageDraw.Draw(c).rectangle((0, 0, round(x0) + 1, H), fill=left)
    top = int((n + DOWN) * 2560)
    c.paste(SCAN.crop((0, top, 473, top + round(H / K))).resize((round(473 * K), H), Image.LANCZOS), (round(x0), 0))
    return np.asarray(c, np.float32) / 255


FIRST, OTHER = scan(0, (255, 255, 0), (0, 0, 0)), scan(1, (0, 0, 0), (255, 0, 0))


def halves(face):
    """The picture as two torn halves, each (colour times alpha, alpha)."""
    f = face.astype(np.float32)
    g = FIRST[..., 1:2]
    left = f * g + CORE * (0.2 + 0.8 * np.sqrt(FIRST[..., 2:3])) * (1 - g)
    right = f * (1 - g) + CORE * 0.96 * g
    return [(c * a, a) for c, a in ((left, FIRST[..., 0:1]), (right, OTHER[..., 0:1]))]


ROWS, COLS = np.arange(H)[:, None], np.arange(W)[None, :]


def slid(layer, by):
    """A layer with each row moved sideways: row y shows what was by[y] px to its right."""
    x = COLS + by[:, None]
    i = np.floor(x).astype(int)
    t = (x - i)[..., None].astype(np.float32)
    inside = [((i + k >= 0) & (i + k < W))[..., None] for k in (0, 1)]
    return [layer_[ROWS, np.clip(i, 0, W - 1)] * inside[0] * (1 - t) + layer_[ROWS, np.clip(i + 1, 0, W - 1)] * inside[1] * t for layer_ in layer]


def key(u, points):
    return float(np.interp(u, *zip(*points)))


def pose(u):
    """u: frames since the tear started. How far down it has come (in frame heights), how far it has opened it, how far the halves have gone."""
    tip = key(u, [(-1, 0), (0, .16), (2, .48), (4, .88), (6, 1.3)])
    apart = key(u, [(-1, 0), (0, 10), (2, 45), (4, 85), (6, 115), (8, 125), (12, 105), (42, 90)])
    gone = key(u, [(4, 0), (6, 28), (7, 75), (8, 125), (10, 195), (13, 235), (19, 252), (42, 285)])
    return tip, apart, gone


# ------------------------------------------------------------------------------------------------ the photograph under it
still = grab(PHOTO_AT, PHOTO_AT, 1080, 1920)[0]
PHOTO = Image.fromarray(np.concatenate([still, still[-1:-161:-1]]))  # a little more table at the foot, so it can sit higher


def photo(u):
    """Close as the tear opens, settling back, then creeping in: the picture never stands still."""
    s = 1.02 + 0.11 * np.exp(-max(0.0, u - 3) / 4.5) + 0.0012 * max(0.0, u)
    ax, ay, lift = 360, 560, 48
    m = (1 / s, 0, 1.5 * (ax - ax / s), 0, 1 / s, 1.5 * (ay + (lift - ay) / s))
    return np.asarray(PHOTO.transform((1080, 1920), Image.AFFINE, m, resample=Image.BICUBIC).resize((W, H), Image.LANCZOS), np.float32)


# ------------------------------------------------------------------------------------------------ the words
def words():
    """Plain cream lettering with its own soft shade: nothing behind it."""
    sheet = Image.new("L", (W, 330), 0)
    d = ImageDraw.Draw(sheet)
    y = 40
    for text in LINES:
        size = 200
        while True:
            font = ImageFont.truetype(str(ROOT / "public" / "fonts" / "BebasNeue-Regular.ttf"), size)
            left, top, right, bottom = font.getbbox(text)
            if right - left <= TEXT_WIDE:
                break
            size -= 1
        d.text((TEXT_AT[0] - (right - left) // 2 - left, y - top), text, font=font, fill=255)
        y += bottom - top + 20
    box = sheet.getbbox()
    a = np.asarray(sheet.crop((0, box[1] - 40, W, box[3] + 40)), np.float32) / 255
    soft = lambda r, down: np.asarray(Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r)).transform(
        (W, a.shape[0]), Image.AFFINE, (1, 0, 0, 0, 1, -down)), np.float32) / 255
    shade = np.clip(soft(3, 3) * 0.85 + soft(16, 6) * 1.1, 0, 0.9)
    return a[..., None], shade[..., None]


INK, SHADE = words()


def lettered(frame, a):
    h = INK.shape[0]
    y = TEXT_AT[1] - h // 2
    patch = frame[y : y + h] * (1 - SHADE * a)
    frame[y : y + h] = patch * (1 - INK * a) + np.array([249, 244, 232], np.float32) * INK * a
    return frame


def torn(face, u):
    """The ending, torn, over the photograph, u frames after the tear started."""
    two = halves(face)
    shots = []
    for v in u + np.linspace(-0.13, 0.13, 6):  # six moments across a short shutter
        tip, apart, gone = pose(v)
        by = apart * np.clip(tip - np.arange(H) / H, 0, None) + gone
        (lc, la), (rc, ra) = slid(two[0], by), slid(two[1], -by)
        cover = la + ra * (1 - la)
        cast = Image.fromarray((cover[..., 0] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(13))
        cast = np.roll(np.asarray(cast, np.float32) / 255, (14, 5), (0, 1))[..., None]
        under = photo(v) * (1 - 0.6 * cast * min(1.0, gone / 20 + apart / 40))
        shots.append(lc + (rc + under * (1 - ra)) * (1 - la))
    frame = np.mean(shots, axis=0)
    return np.clip(lettered(frame, key(u, [(3, 0), (6.5, 1)])) + 0.5, 0, 255).astype(np.uint8)


ending = grab(CUT, CUT + 3)  # four more frames of the ending, then it holds while it comes apart
tail = [torn(ending[min(u, 3)], u) for u in range(TAIL)]
head = [torn(ending[3], u) for u in range(TAIL, TAIL + HEAD)]
OUT.mkdir(parents=True, exist_ok=True)
Image.fromarray(head[0]).save(OUT / "frame1.png")
last = grab(CUT - 1, CUT - 1)[0]
shown = [("end", last)] + [(f"end+{i + 1}", tail[i]) for i in (0, 2, 4, 6)] + [(f"frame {i}", head[i]) for i in (0, 2, 4, 7, 14, 35)] + [("1991", grab(0, 0)[0])]
strip = Image.new("RGB", (6 * 364, 2 * 644), (255, 0, 255))
label = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 26)
for n, (name, f) in enumerate(shown):
    im = Image.fromarray(f).resize((360, 640), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 12 + d.textlength(name, font=label), 34), fill=(0, 0, 0))
    d.text((6, 3), name, font=label, fill=(255, 255, 0))
    strip.paste(im, ((n % 6) * 364, (n // 6) * 644))
strip.save(OUT / "strip.png")
if "--stills" in sys.argv:
    sys.exit(print("wrote frame1.png and strip.png"))

# ------------------------------------------------------------------------------------------------ the sound
script = ROOT / "sound" / "playstation-rival" / "sound_v7.py"
code = script.read_text("utf-8")
sys_argv, sys.argv = sys.argv, [str(script), str(ROOT), str(SRC)]
v = {"__file__": str(script), "__name__": "__main__"}
exec(compile(code[: code.index("out, held = before.copy()")], str(script), "exec"), v)  # builds V1's stems in memory, writes no mix
sys.argv = sys_argv
mix = v["load"](VID / "data" / "mix_v7.wav")
level = float((mix * v["before"][: len(mix)]).sum() / (v["before"][: len(mix)] ** 2).sum())  # how loud the stems are in the finished mix
n = len(mix)
whole, voice = v["before"][:n] * level, v["voice"][:n] * level
rip, room = (v["foley"] + v["subs"]) * level, v["room_tone"] * level
S = lambda t: int(round(t * SR))
ramp = lambda a, b, m: np.linspace(a, b, m)[:, None]

n_head, n_body, n_tail = HEAD * SPF, (CUT + TAIL) * SPF, TAIL * SPF
total = n_head + n_body
sound = np.zeros((total, 2))

# V1 as it was, except that "In 1991," is taken from its place and put EARLIER frames sooner
P, edge = S(PHRASE), S(0.01)
body = whole[:n_body].copy()
body[:P] -= voice[:P]
phrase = voice[:P].copy()
phrase[-edge:] *= ramp(1, 0, edge)
sound[n_head:] += body
sound[n_head - EARLIER * SPF : n_head - EARLIER * SPF + P] += phrase

# over the loop point: the half second V1 had left (gears, score) carries straight on at the head, and gives way to the room
carry = whole[n_body : min(n, n_body + n_head)]
c = len(carry)
going = np.cos(np.clip((np.arange(c) / SR - 0.1) / (c / SR - 0.1), 0, 1) * np.pi / 2)[:, None]
sound[:c] += carry * going
under = room[S(11.8) : S(11.8) + n_head].copy()
under[:c] *= np.sqrt(np.clip(1 - going**2, 0, 1))
under[-S(0.15) :] *= ramp(1, 0, S(0.15))
sound[:n_head] += under

# the tear: starts on "-ness" and runs on into frame 1, a little under its old level and in a hall so it isn't dry
tear = rip[S(TEAR_AT) : S(TEAR_AT) + n_tail + S(0.95)].copy()
tear[:edge] *= ramp(0, 1, edge)
tear[-S(0.35) :] *= ramp(1, 0, S(0.35))
rng = np.random.default_rng(11)
t = np.arange(S(1.1)) / SR
hall = sosfilt(butter(2, [250, 5500], "bandpass", fs=SR, output="sos"), rng.standard_normal((len(t), 2)) * np.exp(-t * 5.5)[:, None], axis=0)
hall /= np.sqrt((hall**2).sum(0))
wet = np.stack([fftconvolve(tear[:, k], hall[:, k]) for k in (0, 1)], 1) * 0.22
wet[: len(tear)] += tear * 0.75
sound[-n_tail:] += wet[:n_tail]
sound[: len(wet) - n_tail] += wet[n_tail:]

meter = pyloudnorm.Meter(SR)
round_ = np.concatenate([sound[-SR:], sound, sound[:SR]])  # levelled and limited with the loop point in the middle, as one piece
for _ in range(3):
    round_ = v["limit"](round_ * 10 ** ((-14 - meter.integrated_loudness(round_[SR:-SR])) / 20), -2.1)[0]
sound = round_[SR:-SR]
wav = OUT / "v3.wav"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2", "-i", "-", str(wav)],
               input=sound.astype(np.float32).tobytes(), check=True)

# ------------------------------------------------------------------------------------------------ the film
dst = ROOT / "Rendered" / f"playstation-rival_v3_{time.strftime('%Y%m%d-%H%M')}.mp4"
enc = subprocess.Popen(["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", str(wav),
                        "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "slow", "-crf", "21",
                        "-maxrate", "2600k", "-bufsize", "5200k", "-colorspace", "bt709", "-color_range", "tv", "-c:a", "aac", "-b:a", "192k",
                        "-movflags", "+faststart", str(dst)], stdin=subprocess.PIPE)
dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(SRC), "-frames:v", str(CUT), "-vf",
                        f"scale={W}:{H}:flags=lanczos:in_color_matrix=bt709:in_range=tv,format=rgb24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
for f in head:
    enc.stdin.write(f.tobytes())
kept = 0
while len(raw := dec.stdout.read(W * H * 3)) == W * H * 3:
    enc.stdin.write(raw)
    kept += 1
assert dec.wait() == 0 and kept == CUT, f"read {kept} of {CUT} frames"
for f in tail:
    enc.stdin.write(f.tobytes())
enc.stdin.close()
assert enc.wait() == 0

# the last two seconds and the first two and a half, as a viewer gets them when it goes round
loop = OUT / "loop_check.mp4"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-sseof", "-2.0", "-i", str(dst), "-t", "2.5", "-i", str(dst), "-filter_complex",
                "[0:v]setpts=PTS-STARTPTS[a];[1:v]setpts=PTS-STARTPTS[c];[0:a]asetpts=PTS-STARTPTS[b];[1:a]asetpts=PTS-STARTPTS[d];[a][b][c][d]concat=n=2:v=1:a=1[v][s]",
                "-map", "[v]", "-map", "[s]", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", str(loop)], check=True)
print(f"wrote {dst.name}: {(HEAD + CUT + TAIL) / FPS:.2f} s, {dst.stat().st_size / 1e6:.1f} MB; sound {meter.integrated_loudness(sound):.1f} LUFS")
