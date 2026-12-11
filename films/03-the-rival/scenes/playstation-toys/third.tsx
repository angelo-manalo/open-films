import React from "react";
import { preImage } from "../../gl/assets";
import { GLProps, GLSceneDef, World } from "../../gl/engine";
import { on2s } from "../../gl/flat";
import { bezier } from "../../lib/Depth";
import { glide, keys, mix, part, smooth } from "./easing";
import { HALF } from "./first";
import { CamPose, PERIOD, SunPose } from "./light";
import { Card, Chairs, Man, MAN_FILES, Places } from "./people";
import { barAt, BARS, nearest, PLACE_FILES, TOY_AT, TOY_WIDE } from "./places";
import { DEG, img, Room, ROOM_FILES, Sheet, SheetPose } from "./room";
import { Toy, TOY_FILES } from "./toy";

/**
 * "He reminded his boss how Nintendo made a fool of him. And the boss said yes. Sony would go it alone. They even kept the name. PlayStation."
 * One shot, from the half's way back down the table to the last word.
 */
const AT = 1948;
const f = (frame: number) => frame - AT;
const [GO, FOOL, YES, OPENS, ALONE, KEPT, NAME, COMES, STATION, END] = [f(1944), f(2087), f(2215), f(2240), f(2334), f(2390), f(2452), f(2460), f(2493), f(2580)];
// the three tears: it starts to give on "would", before "They", on "even"; it goes on "alone", after "They", after "kept". Then there's only "the name"
const [STRAIN, PULL, EVEN, LAST] = [f(2302), f(2364), f(2393), f(2425)];

// ------------------------------------------------------------------------------------------------ the half
const REST = { x: -500, y: 60, rot: -4 };
/** a point of the half as it lies at last (px from its middle, y up) on the table */
const on = (x: number, y: number): [number, number] => {
  const a = -REST.rot * DEG;
  return [REST.x + x * Math.cos(a) - y * Math.sin(a), REST.y + x * Math.sin(a) + y * Math.cos(a)];
};
const slid = (t: number) => 1 - (1 - part(t, GO, FOOL)) ** 2.15;
const half = (t: number): SheetPose => {
  const k = slid(t);
  const s = on2s(t, YES - 4);
  const [turn, up, bow] = keys(s, [[YES - 4, 180, 60, 0], [YES, 150, 150, 34], [YES + 4, 98, 232, -40], [YES + 8, 22, 120, -30], [YES + 12, 6, 30, -8], [YES + 16, 0, 5, 0]]);
  // flat on the wood by the time it's torn again
  return { x: REST.x + 140 * (1 - k), y: REST.y + 6300 * (1 - k), rot: REST.rot + 46 * (1 - k) ** 1.3, turn, up: t < YES - 4 ? 60 : up - 2 * smooth(part(t, OPENS, STRAIN)), bow, settled: 0.5 * smooth(part(t, OPENS + 4, STRAIN)) + 0.47 * smooth(part(t, ALONE, PULL - 2)) };
};

// what's torn off it: first the top, with Nintendo's cartridge; then all of it but the name. Each tear creeps in from the edge it starts at and
// opens behind its end, a little at a time; and then it runs, and the piece goes
type Tear = { way: 1 | -1; low?: number; line: (x: number) => number; mid: [number, number]; from: number; gone: number; through: number; at: (s: number) => number[] };
const line_ = (k: number) => k;
const LIES = 3; // how high the sheet lies by then: level with the table the wood would show in it
/**
 * way: it runs to the right (1) or to the left. low: the sheet as it was is only needed from here up, so nothing under it is cut. line: where it is, at x. through: when it's all the way through.
 * at: open (degrees, round the tear's end), drawn away (x, y), up, turn, and where the tear's end is (x)
 */
const torn = ({ way, low, line, mid, from, gone, through, at }: Tear) => {
  const now = (t: number) => at(on2s(t, from));
  return {
    /** the piece: only as far as it's torn */
    piece: (t: number): SheetPose => {
      const [open, dx, dy, up, turn, end] = now(t);
      const h = on(end, line(end));
      const m = on(...mid);
      const a = open * DEG;
      const [rx, ry] = [m[0] - h[0], m[1] - h[1]];
      const torn_: [number, number] = way > 0 ? [-999, end + 2] : [end - 2, 999];
      return { x: h[0] + rx * Math.cos(a) + ry * Math.sin(a) + dx, y: h[1] - rx * Math.sin(a) + ry * Math.cos(a) + dy, rot: REST.rot + open, up: LIES + up, turn, settled: from === STRAIN ? 0.5 * (1 - part(t, through, through + 8)) : 0, show: t >= from && t < gone, part: on2s(t, from) < through ? torn_ : undefined };
    },
    /** the sheet as it was, from the tear's end on. It lies over the piece */
    whole: (t: number): Pick<SheetPose, "show" | "part" | "up"> => {
      const [, , , up, , end] = now(t);
      return { up: LIES + up + 0.8, show: t >= from && on2s(t, from) < through, part: way > 0 ? [end, 999, low] : [-999, end, low] };
    },
  };
};
const top = torn({
  way: 1,
  low: 203,
  line: (x) => 262 - 0.112 * (x + 246),
  mid: [0, 756 - 380],
  from: STRAIN,
  gone: ALONE + 40,
  through: ALONE + 8,
  // prettier-ignore
  at: (s) => keys(s, [[STRAIN, 1.2, 0, 0, 1.5, 0, -215], [STRAIN + 4, 1.6, 0, 0, 1.5, 0, -188], [STRAIN + 8, 2.0, 0, 0, 1.7, 0, -188], [STRAIN + 12, 2.1, 0, 0, 2, 0, -148], [STRAIN + 16, 2.5, 0, 0, 2.2, 0, -148], [STRAIN + 20, 2.6, 0, 0, 2.5, 0, -104], [STRAIN + 24, 3.0, 0, 0, 2.8, 0, -92],
    [STRAIN + 28, 3.4, 0, 0, 3.2, 0, -48], [ALONE, 4.3, 0, 0, 3.6, 0, -14], [ALONE + 4, 5.3, 0, 0, 4, 0, 0], [ALONE + 8, 10.7, 18, 43, 45, 7, 112], [ALONE + 10, 13, 30, 62, 60, 9, 112], [ALONE + 16, 19, 130, 190, 90, 12, 112], [ALONE + 22, 27, 330, 470, 70, 8, 112], [ALONE + 28, 33, 620, 900, 30, 4, 112], [ALONE + 34, 36, 900, 1400, 12, 0, 112]], line_),
});
const sony = torn({
  way: -1,
  low: 64,
  line: (x) => 140 - 0.25 * (x + 280),
  mid: [0, 756 - 615],
  from: PULL,
  gone: EVEN + 34,
  through: PULL + 32,
  // under the word at one go: a letter is never cut by its end
  // prettier-ignore
  at: (s) => keys(s, [[PULL, -1.3, 0, 0, 2.5, 0, 80], [PULL + 4, -1.7, 0, 0, 2.5, 0, 72], [PULL + 8, -2.1, 0, 0, 2.7, 0, 72], [PULL + 12, -1.6, 0, 0, 3, 0, -50], [PULL + 16, -2.0, 0, 0, 3.2, 0, -50], [PULL + 20, -2.3, 0, 0, 3.5, 0, -74], [PULL + 24, -2.7, 0, 0, 3.8, 0, -90], [PULL + 28, -4.2, 0, 0, 4.2, 0, -160],
    [PULL + 32, -7.2, -3, 15, 27, -4, -270], [EVEN + 8, -13, -26, 60, 60, -9, -270], [EVEN + 14, -18, -110, 220, 80, -10, -270], [EVEN + 20, -23, -260, 500, 60, -8, -270], [EVEN + 28, -28, -520, 1050, 20, 0, -270]], line_),
});
const THIRD_ = PULL + 36;
const rest = torn({
  way: -1,
  line: (x) => 54 - 0.1 * (x + 280) - 0.1 * Math.max(0, x + 40),
  mid: [0, 756 - 1091],
  from: THIRD_,
  gone: LAST + 26,
  through: THIRD_ + 28,
  // prettier-ignore
  at: (s) => keys(s, [[THIRD_, 0.7, 0, 0, 2.5, 0, 46], [THIRD_ + 4, 0.9, 0, 0, 2.5, 0, 42], [THIRD_ + 8, 1.1, 0, 0, 2.7, 0, 42], [THIRD_ + 12, 1.0, 0, 0, 3, 0, 2], [THIRD_ + 16, 1.2, 0, 0, 3.2, 0, 2], [THIRD_ + 20, 1.4, 0, 0, 3.6, 0, -34], [THIRD_ + 24, 2.6, 0, 0, 4, 0, -112],
    [THIRD_ + 28, 7.4, -12, -50, 38, 5, -270], [LAST + 6, 10, -30, -120, 60, 7, -270], [LAST + 12, 15, -110, -420, 70, 8, -270], [LAST + 18, 19, -230, -900, 40, 4, -270], [LAST + 24, 22, -380, -1500, 12, 0, -270]], line_),
});
/** what's under the second tear, until the third is through */
const under = (t: number): SheetPose => {
  const [x, y] = on(0, 756 - 1046);
  const p = { x, y, rot: REST.rot };
  return t < THIRD_ ? { ...p, up: LIES + 1, show: t >= PULL } : { ...p, ...rest.whole(t) };
};

// ------------------------------------------------------------------------------------------------ the new print: it's pushed up the table, in under the strip, until its "Station" goes on where the old "Play" ends
const PLAY: [number, number] = [331 - 280, 756 - 729]; // where the old P begins, on its line
const NEW = { w: 3200, h: 2000, at: [1520 - 1600, 1000 - 850] as [number, number] };
const fresh = (t: number): SheetPose => {
  const k = part(t, COMES, STATION);
  const left = 1 - k; // it doesn't slow down: the word stops it
  const hit = t > STATION ? 5 * Math.exp(-(t - STATION) / 4) * Math.sin((t - STATION) * 0.7) : 0;
  const [x, y] = on(PLAY[0] - NEW.at[0] + 330 * left, PLAY[1] - NEW.at[1] - 1330 * left - hit);
  return { x, y, rot: REST.rot + 7 * left, up: 2.5, show: t > COMES - 1 };
};
/** the strip with the name: it jumps as the last of the rest comes off it, and it's lifted by the print that comes in under it */
const strip = (t: number): SheetPose => {
  const s = on2s(t, THIRD_);
  const pull = keys(s, [[THIRD_, 0, 0], [THIRD_ + 24, 0, 0], [THIRD_ + 28, -0.5, -4], [THIRD_ + 32, 0.4, 2], [THIRD_ + 36, 0, 0]], line_);
  const lift = part(t, COMES + 10, COMES + 15);
  const ride = lift * (1 - smooth(part(t, STATION - 6, STATION + 1)));
  const [x, y] = on(0, 756 - 690);
  return { x: x - 2 * ride, y: y + pull[1] + 7 * ride, rot: REST.rot + pull[0] - 1.2 * ride, up: LIES + 1 + smooth(part(t, LAST + 8, LAST + 30)) + 2 * lift + 9 * ride + 9 * up_(t), show: t >= THIRD_ }; // higher as it gets small, or it has no shade and is part of the lid
};

// ------------------------------------------------------------------------------------------------ the eyes
const HEAD = on(85, 196); // the headline, from behind
const SONY = on(13, 168);
const SEAM = on(-34, 196); // what's left under the first tear, as it opens
const WORD = on(160, -18);
const WHOLE = on(51 + 170, 27 - 60); // the new machine's middle
const away = bezier([0.34, 0, 0.12, 1]);
/** off the name and up, until the whole machine is in the frame */
const up_ = (t: number) => away(part(t, STATION + 15, f(2571)));
const cam = (t: number): CamPose => {
  const k = slid(t);
  const run = half(t);
  const down1 = glide(part(t, f(2010), FOOL + 14));
  // in front of it, going backwards
  const far = mix(mix(4150, 1500, 1 - (1 - part(t, 0, f(2000))) ** 1.9), 705, down1);
  const come = part(t, 0, f(2000));
  const down0 = mix(17, 27, smooth(come));
  const a: CamPose = { at: [mix(run.x + 130, HEAD[0] + 20, down1), mix(run.y, HEAD[1], down1) - far, mix(mix(1180, 900, smooth(come)), 1045, down1)], yaw: 0, down: mix(down0, 56, down1), lens: mix(1700, 1900, down1), mid: mix(0.5, 0.47, down1), focus: 0 };
  // and nearer, as long as the boss says nothing
  const near = smooth(part(t, FOOL - 6, YES + 22));
  a.at[1] += 96 * near;
  a.at[2] -= 142 * near;
  if (t < YES + 4) return { ...a, focus: Math.hypot(far - 96 * near, a.at[2]) + 60 * (1 - k), range: mix(1700, 900, down1) };
  // towards SONY; harder, into the tear, on "go it alone"; down to what's kept of it, closer with each tear; and then all the way up off the name
  const s1 = smooth(part(t, OPENS, f(2330)));
  const s2 = smooth(part(t, f(2278), f(2366)));
  const s3 = smooth(part(t, f(2356), f(2448)));
  const rise = up_(t);
  const arc = Math.sin(Math.PI * rise ** 0.7); // round by its left, so the first port is there before the second
  const late = away(part(t, STATION + 23, f(2571)));
  const go = (i: 0 | 1) => mix(mix(mix(mix(HEAD[i] + (i ? 0 : 20), SONY[i] + (i ? 30 : 40), s1), SEAM[i], s2), WORD[i], s3), WHOLE[i], rise) + (i ? 150 : -150) * arc;
  const tilt = mix(mix(56, 60, s2), 66, s3);
  const near_ = mix(mix(mix(1090, 1030, s1), 800, s2), 745, s3) * (1 - 0.045 * smooth(part(t, f(2436), STATION - 2))); // it never quite stops
  const dist = near_ * (3750 / near_) ** rise * (1 + 0.035 * part(t, STATION + 30, END + 40));
  const c = Math.cos(tilt * DEG) * dist;
  return { at: [go(0), go(1) - c, Math.sin(tilt * DEG) * dist], yaw: 0, down: tilt, lens: 1900, mid: mix(mix(0.47, 0.57, s3), 0.48, late), focus: dist, range: 0.9 * dist };
};

/** how many bars the half goes through in a second */
const bars = (t: number) => ((half(t - 1).y - half(t + 1).y) * 30 * 0.776) / PERIOD;
const line = barAt(HEAD[0], HEAD[1] + 40, 0);
const HIS = nearest(BARS, line);
const KEEPS = on(PLAY[0] + 70, PLAY[1] + 22); // the middle of "Play"
const ONPLAY = nearest(barAt(KEEPS[0], KEEPS[1], 0), line);
const sun = (t: number): SunPose => {
  const yes = keys(t, [[OPENS, 0], [OPENS + 5, 0.3], [OPENS + 9, 0.34], [OPENS + 22, 1]])[0];
  const along = part(t, STATION - 6, STATION + 46);
  // "They even kept the name": it goes off everything else, until the other half is there
  const kept = keys(t, [[KEPT - 12, 0], [NAME - 4, 1], [STATION - 14, 1], [STATION + 10, 0]])[0];
  return {
    // wide enough to read the whole clipping by, then closing on the headline until he says it
    open: mix(mix(mix(0.36, 0.7, smooth(part(t, f(2000), f(2062)))), 0.4, smooth(part(t, f(2122), YES - 6))), mix(mix(0.89, 0.985, up_(t)), 0.5, kept), yes),
    // still on his eyes, then down to where the headline will be
    up: mix(mix(HIS, line, smooth(part(t, f(1966), f(2044)))) + 8 * yes, ONPLAY, smooth(part(t, KEPT - 12, NAME - 4))),
    soft: mix(34, 40, yes),
    cords: mix(1, 0.35, up_(t)),
    pool: [mix(HEAD[0], WORD[0] - 420 + 900 * along, part(t, KEPT, NAME)), mix(HEAD[1], WORD[1], part(t, KEPT, NAME)), mix(mix(mix(2600, 3400, yes), 1150, part(t, KEPT, NAME)), 4200, part(t, STATION, STATION + 50)), mix(0.35, 0.5, yes)],
    sun: mix(1, 0.9, yes),
    sky: mix(1, 1.7, yes),
    // he's still there, and the light's gone off him
    calm: smooth(part(bars(t), 1.8, 4.5)) * smooth(part(t, 2, 18)),
    far: [8300, mix(0.3, 0.03, smooth(part(t, 0, 46)))],
  };
};

const scene: React.FC<GLProps> = () => (
  <World>
    <Room cam={cam} sun={sun} around={(t) => (t < FOOL ? [0, half(t).y, 1900] : [WORD[0] + 100, WORD[1], mix(1500, 2700, up_(t))])} dust={[-1700, -900, 60, 3400, 9000, 1300]}>
      <Chairs />
      <Places />
      <Toy wide={TOY_WIDE} pose={() => ({ x: TOY_AT[0], y: TOY_AT[1], yaw: 25, roll: 2, pitch: 0, key: 55, led: 0.05 })} />
      <Card />
      <Man />
      <Sheet front={img("half_end.png")} back={img("half_back.png")} w={HALF.w} h={HALF.h} curl={HALF.curl} gloss={0.35} pose={(t) => (t < STRAIN ? half(t) : { ...half(t), ...top.whole(t) })} order={18} />
      <Sheet front={img("half_low.png")} w={HALF.w} h={HALF.h} curl={[HALF.curl[0], HALF.curl[2]]} gloss={0.35} pose={(t) => (t < PULL ? { ...half(t), show: t >= STRAIN } : { ...half(t), ...sony.whole(t) })} order={17} />
      <Sheet front={img("half_top.png")} w={HALF.w} h={760} curl={HALF.curl.slice(0, 2)} gloss={0.35} pose={top.piece} order={17} />
      <Sheet front={img("new.jpg")} w={NEW.w} h={NEW.h} gloss={0.35} pose={fresh} order={13} fast />
      <Sheet front={img("half_name.png")} w={HALF.w} h={220} gloss={0.35} pose={strip} order={14} />
      <Sheet front={img("half_rest.png")} w={HALF.w} h={842} gloss={0.35} pose={rest.piece} order={15} />
      <Sheet front={img("half_under.png")} w={HALF.w} h={932} gloss={0.35} pose={under} order={16} />
      <Sheet front={img("half_sony.png")} w={HALF.w} h={290} gloss={0.35} pose={sony.piece} order={16} />
    </Room>
  </World>
);
export const THIRD: GLSceneDef = {
  C: scene,
  seed: 4.2,
  open: "cut",
  bloom: 0.14,
  grade: "contrast(1.06) lift(0.026) split(#183e8e, #8f8c8d, 0.07)",
  world: { fov: 55, near: 30, far: 30000, dof: { range: 900, bokeh: 4 } },
  assets: () => [...ROOM_FILES, ...PLACE_FILES, ...TOY_FILES, ...MAN_FILES, ...["card.jpg", "half_end.png", "half_back.png", "half_low.png", "half_top.png", "half_sony.png", "half_name.png", "half_rest.png", "half_under.png", "new.jpg"].map(img)].map(preImage),
};
