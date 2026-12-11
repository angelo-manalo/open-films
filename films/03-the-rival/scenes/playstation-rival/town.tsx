import React from "react";
import { random } from "remotion";
import { GLProps, GLSceneDef, World } from "../../gl/engine";
import { preImage } from "../../gl/assets";
import { CamPose } from "../playstation-toys/light";
import { glide, keys, mix, part, smooth } from "../playstation-toys/easing";
import { BAY, FLOOR, high, House, HOUSE_FILES, Sign } from "./house";
import { on2s } from "../../gl/flat";
import { Air, Beam, CHAIR_FILES, Chairs, FarWindow, Under } from "./dark";
import { LampPose, V3, Wall } from "./lights";
import { CutOut, img, Night, NIGHT_FILES, Sheet, toys } from "./night";
import { Machine, SOLID_FILES } from "./solid";
import { Toy, TOY_FILES, ToyPose } from "./toy";

/**
 * The bosses' table at night: two paper houses, the film's own two papers, and every lit window is a million homes.
 * One shot, from "Nintendo's next console" to the end. Times are the film's seconds.
 */
const START = 54.9;
const S = (f: number) => START + f / 60;

const N = { x: -950, y: 0, bays: 5, floors: 7, deep: 820, base: 400 };
const T = { x: 950, y: 0, bays: 5, floors: 21, deep: 820, base: 640 };
const WIDE = 5 * BAY;
const MID = { n: N.x + WIDE / 2, t: T.x + WIDE / 2 };
const TOP = { n: high(N), t: high(T) };
const ROOF = { n: [960, 866], t: [1400, 1273] } as const; // the two signs, w and h

// ---------------------------------------------------------------------------------------------------------------- which windows are lit, and when
const OUT_N = [3 + 5 * 4, 1 + 5 * 6]; // 33 of 35
const OUT_T = [2 + 5 * 3, 4 + 5 * 9, 0 + 5 * 16]; // 102 of 105
const FIRST_T = 2 + 5 * 8; // one's at home before the voice says so
const order = (n: number, id: string) => Array.from({ length: n }, (_, i) => Math.floor(i / 5) + 1.7 * random(`${id}${i}`));
const ON_N = (() => {
  const o = order(35, "n-on");
  const rank = o.map((v, i) => ({ v, i })).filter((q) => !OUT_N.includes(q.i)).sort((a, b) => a.v - b.v); // prettier-ignore
  const at = new Array(35).fill(Infinity);
  rank.forEach((q, k) => (at[q.i] = 55.0 + 2.45 * Math.pow(k / 32, 0.62))); // one by one, then in handfuls
  return at as number[];
})();
const ON_T = Array.from({ length: 105 }, (_, i) => (OUT_T.includes(i) ? Infinity : i === FIRST_T ? 59.2 : 59.86 + 0.32 * Math.pow(Math.floor(i / 5) / 20, 0.85) + 0.045 * random(`t-on${i}`)));
// from the toy on the town is only what's behind it. On "biggest" Nintendo's house goes out, from the roof down, and after the last word Sony's
const behind = (s: number) => 1 - 0.5 * smooth(part(s, 66.4, 66.9));
const OFF = 70.72;
const OFF_B = 71.49;
const OFF_T = (i: number) => OFF_B + 0.03 + 0.19 * (1 - Math.floor(i / 5) / 20) + 0.04 * random(`t-off${i}`);
const OFF_N = (i: number) => OFF + 0.06 + 0.26 * (1 - Math.floor(i / 5) / 6) + 0.05 * random(`n-off${i}`);
const out = (s: number, at: number) => (s < at ? 1 : Math.exp(-(s - at) * 30));
const strike = (s: number) => (s < 0 ? 0 : s < 0.034 ? 0.5 : s < 0.067 ? 0.3 : 1 - 0.25 * Math.exp(-(s - 0.067) * 14));
const lightN = (i: number, t: number) => {
  const s = S(t);
  return behind(s) * out(s, OFF_N(i)) * strike(s - ON_N[i]) * (0.72 + 0.5 * random(`n-k${i}`)) * (1 - 0.45 * smooth(part(s, 59.9, 60.4)));
};
const lightT = (i: number, t: number) => {
  const s = S(t);
  const cut = Math.floor(s * (1.1 + 1.3 * random(`t-c${i}`)) + 9 * random(`t-d${i}`)); // what's on changes, each at its own time
  const tv = 0.86 + 0.28 * random(`t-v${i}-${cut}`);
  return behind(s) * out(s, OFF_T(i)) * strike(s - ON_T[i]) * (0.72 + 0.5 * random(`t-k${i}`)) * tv;
};
const share = (from: number, to: number, f: (i: number, t: number) => number, t: number) => {
  let v = 0;
  for (let i = from; i < to; i++) v += f(i, t);
  return v / (to - from);
};

// ---------------------------------------------------------------------------------------------------------------- what the houses do to what's near them
const PART = { n: 3, t: 6 };
const WALLS: Wall[] = [
  ...Array.from({ length: PART.n }, (_, i): Wall => ({ at: [MID.n, 0, N.base + ((i + 0.5) * 7 * FLOOR) / PART.n], n: [0, -1, 0], half: [WIDE / 2, (7 * FLOOR) / PART.n / 2] })),
  ...Array.from({ length: PART.t }, (_, i): Wall => ({ at: [MID.t, 0, T.base + ((i + 0.5) * 21 * FLOOR) / PART.t], n: [0, -1, 0], half: [WIDE / 2, (21 * FLOOR) / PART.t / 2] })),
];
const AMBER: V3 = [1, 0.56, 0.22];
const BLUE: V3 = [0.16, 0.36, 1];
const glow = (t: number): V3[] => {
  const by = (c: V3, k: number): V3 => [c[0] * k, c[1] * k, c[2] * k];
  const g: V3[] = [];
  for (let i = 0; i < PART.n; i++) g.push(by(AMBER, 0.42 * share(Math.floor((35 * i) / PART.n), Math.floor((35 * (i + 1)) / PART.n), lightN, t)));
  for (let i = 0; i < PART.t; i++) g.push(by(BLUE, 0.5 * share(Math.floor((105 * i) / PART.t), Math.floor((105 * (i + 1)) / PART.t), lightT, t)));
  return g;
};
/** the night through the blinds, from the left, along the walls; then on the toy, as the afternoon was; and on "Today" the film's first lamp */
const CUT_TO = 66.62; // the whip is at its quickest
const TODAY = 69.03;
const LAST = 71.8;
const lamp = (t: number): LampPose => {
  const s = S(t);
  const [n, q] = [share(0, 35, lightN, t), share(0, 105, lightT, t)];
  if (s >= CUT_TO) {
    const low = { amb: [0.018 + 0.016 * n, 0.021 + 0.014 * n + 0.02 * q, 0.030 + 0.045 * q] as V3, low: [0.012 + 0.08 * n, 0.012 + 0.045 * n + 0.02 * q, 0.014 + 0.02 * n + 0.08 * q] as V3 };
    if (s < TODAY) return { at: [500, -10400, 5200], to: [TABLE - 60, -4700, 100], edge: [10, 17], size: 420, color: [1.0, 1.22, 1.62], far: 7700, slats: [0.72, 24, 0.2], ...low };
    const k = strike(s - TODAY) * out(s, LAST);
    const by = k * (1 + 0.012 * Math.sin(s * 31) * Math.sin(s * 7.3));
    return { at: [TABLE + 620, -9300, 5900], to: [TABLE - 40, -5060, 0], edge: [4.5, 10], size: 300, color: [2.45 * by, 1.5 * by, 0.7 * by], far: 7200, amb: low.amb.map((v) => v * (0.25 + 0.75 * out(s, LAST))) as V3, low: low.low };
  }
  // the eye gets used to the windows, and the night goes back
  const eye = keys(s, [[55.9, 1], [57.4, 0.62], [57.9, 0.62], [58.4, 0.95], [58.7, 0.95], [59.0, 0.36], [59.9, 0.3], [60.5, 0.4], [62.4, 0.4], [63.1, 0.72], [64.2, 0.72], [65, 0.4], [66.4, 0.4]])[0];
  return { at: [-8200, -6800, 8600], to: [1000, -1200, 1900], edge: [26, 38], size: 900, color: [0.8 * eye, 1.02 * eye, 1.5 * eye], far: 12500, slats: [0.66, 21, 0.2], amb: [0.012 + 0.016 * n + 0.012 * q, 0.014 + 0.012 * n + 0.02 * q, 0.022 + 0.008 * n + 0.05 * q], low: [0.01 + 0.10 * n, 0.01 + 0.055 * n + 0.02 * q, 0.014 + 0.02 * n + 0.10 * q] };
};

// ---------------------------------------------------------------------------------------------------------------- the camera: one shot
// second, x, y, z, yaw, down, roll, lens, mid, and how it gets there
type Key = [number, number, number, number, number, number, number, number, number, (p: number) => number];
const even = (p: number) => p;
const out3 = (p: number) => 1 - (1 - p) ** 3;
const TABLE = 1300;
const PATH: Key[] = [
  [54.9, MID.n - 90, -3080, 660, 0, 1, 0.4, 2262, 0.56, even],
  [55.5, MID.n - 60, -3280, 740, 0, 0.6, 0.3, 2262, 0.55, even],
  [57.3, MID.n + 60, -5750, 1580, 0, 0, 0, 2262, 0.5, (p) => p * p * (3 - 2 * p) * 0.8 + 0.2 * p],
  [57.9, MID.n + 75, -5700, 1600, 0, 0, 0, 2262, 0.5, even],
  [58.48, MID.t + 40, -3250, 850, 0, 0, 0, 2262, 0.39, glide],
  [58.74, MID.t + 30, -3220, 850, 0, 0, 0, 2262, 0.39, even],
  [59.93, MID.t - 80, -4350, 4080, 0, 0, 0, 2262, 0.5, (p) => p * p * (3 - 2 * p)],
  [60.2, MID.t - 80, -4400, 4110, 0, 0, 0, 2262, 0.5, even],
  [61.05, 330, -10900, 3080, 1.2, 0, 0, 2262, 0.5, glide],
  [62.36, 360, -10650, 3080, 1.2, 0, 0, 2262, 0.5, even],
  [63.1, MID.t, -3230, 1250, 0, 14, 0, 2262, 0.47, glide],
  [64.18, MID.t, -3130, 1230, 0, 14, 0, 2262, 0.47, even],
  [65.12, MID.t + 20, -1180, 520, 0, -54, 0, 1600, 0.5, glide],
  [66.3, MID.t - 30, -980, 560, 0, -60, -1.2, 1600, 0.5, even],
  [66.98, TABLE - 330, -6120, 250, 0, 1, 0, 1200, 0.63, glide],
  [67.75, TABLE - 310, -6040, 240, 0, 1, 0, 1200, 0.63, even],
  [69.0, TABLE - 60, -7300, 230, 0, 0, 0, 1200, 0.65, (p) => p * p * (3 - 2 * p)],
  [72.2, TABLE - 60, -7270, 230, 0, 0, 0, 1200, 0.65, even],
];
const along = (s: number) => {
  let i = 1;
  while (i < PATH.length - 1 && s > PATH[i][0]) i++;
  const [a, b] = [PATH[i - 1], PATH[i]];
  const k = b[9](part(s, a[0], b[0]));
  return Array.from({ length: 8 }, (_, n) => mix(a[n + 1] as number, b[n + 1] as number, k));
};
const cam = (t: number): CamPose => {
  const s = S(t);
  const [x0, y0, z0, yaw, down, roll, lens, mid] = along(s);
  const by = Math.sin(Math.PI * part(s, 58.82, 59.88)) ** 2; // on its way up it swings out, and Nintendo's roof goes by
  const [x, y] = [x0 - 820 * by, y0 - 1050 * by];
  const over = s > 66.3 && s < 66.98 ? Math.sin(Math.PI * part(y, -980, -6120)) ** 2 : 0; // the toy stands in its way
  const z = z0 + 520 * over;
  const low = smooth(part(s, 66.45, 66.9));
  const up = smooth(part(s, 64.4, 65.1)) * (1 - low);
  const wall = s < 57 ? mix(-y - 620, -y, smooth(part(s, 55.6, 56.3))) : mix(-y - 620 * smooth(part(s, 58.1, 58.4)), -y, smooth(part(s, 58.74, 59)));
  const focus = mix(mix(wall, 2600, up), Math.abs(y - toy(t).y) - 410, low);
  return { at: [x, y, z], yaw, down, roll, lens, mid, focus, range: mix(mix(0.42, 1.2, up), 1.7, low) * focus };
};

// ---------------------------------------------------------------------------------------------------------------- the toy
const [BEGIN, DONE] = [TODAY + 0.2, 71.26];
const STEPS = 10;
/** It's been standing there since the bosses got up. It walks at us, quicker than it ever did */
const toy = (raw: number): ToyPose => {
  const t = on2s(raw, 0);
  const s = S(t);
  const k = part(s, BEGIN, DONE);
  const far = 1 - (1 - k) ** 1.35;
  const n = far * STEPS;
  const gait = part(s, DONE, DONE - 0.12) * smooth(part(s, BEGIN - 0.04, BEGIN + 0.1));
  const tooth = part(s, 68.3, 68.36); // the key gives one
  return { x: TABLE - 60 + 55 * far, y: -4450 - 1050 * far, yaw: 24 - 4 * far + 4 * Math.cos(n * Math.PI) * gait, roll: 5.5 * Math.sin(n * Math.PI) * gait, pitch: 0.8 * Math.sin(2 * n * Math.PI) * gait, key: 55 + 14 * tooth + 541 * k, led: s < TODAY ? 0.03 : strike(s - TODAY) };
};

const NK = 1220 / 2400;
const CHAIR: [number, number] = [1900, 2600];
const CHAIRS: [number, number, number, boolean][] = [[-3900, 3400, 60, false], [-1900, 3900, 60, false], [300, 4100, 60, true], [3600, 3900, 60, true], [5400, 2800, 60, true]];

const Town: React.FC<GLProps> = () => (
  <World>
    <Night cam={cam} lamp={lamp} walls={WALLS} glow={glow} around={() => [750, -600, 3600, 1500]} kind={0} box={[-3600, 4900, -9000, 2400]} mirror={0.8}>
      <House id="n" {...N} front={img("n_front.jpg")} side={img("n_side.jpg")} light={lightN} hue={(i) => (random(`n-h${i}`) < 0.06 ? 0.5 : 0.04 * random(`n-j${i}`))} />
      <House id="t" {...T} front={img("t_front.jpg")} side={img("t_side.jpg")} light={lightT} hue={(i) => 0.86 + 0.14 * random(`t-h${i}`)} names={(t) => smooth(part(S(t), 62.5, 62.75)) * (S(t) < CUT_TO ? 1 : 0)} />
      <Sign src={img("sign33.png")} x={MID.n} y={60} z={TOP.n} w={ROOF.n[0]} h={ROOF.n[1]} color={[1.35, 0.86, 0.42]} lit={(t) => behind(S(t)) * out(S(t), OFF) * strike(S(t) - 56.98) * (1 - 0.6 * smooth(part(S(t), 60.4, 60.8)))} />
      <Sign src={img("sign100.png")} x={MID.t} y={60} z={TOP.t} w={ROOF.t[0]} h={ROOF.t[1]} sky color={[1.6, 1.85, 2.4]} lit={(t) => behind(S(t)) * out(S(t), OFF_B) * strike(S(t) - 60.46)} />
      <Under at={[MID.n, 60]} size={[WIDE * 1.16, 330]} k={0.8} />
      <Under at={[MID.t, 60]} size={[WIDE * 1.16, 330]} k={0.8} />
      <Under at={[MID.n + 110, -560]} size={[800, 590]} rot={-24} />
      <Machine kind="n64" at={[MID.n + 110, -560, 4]} turn={24} k={2.75} tint={1.9} gloss={0.05} order={8} />
      <Under at={[MID.n - 400, -850]} size={[560, 200]} />
      <CutOut src={img("n64_pad.png")} relief={img("n64_n.jpg")} round={0.6} k={NK * 0.925} size={[2400, 1292]} foot={[1200, 1256]} gloss={0.05} order={8.2} pose={() => ({ x: MID.n + 10, y: -960, tip: 46 })} />
      <Under at={[MID.t + 130, -590]} size={[830, 590]} rot={-24} />
      <Machine kind="ps" at={[MID.t + 130, -590, 4]} turn={24} k={2.75} tint={1.35} gloss={0.05} order={8} />
      <Under at={[MID.t - 420, -880]} size={[360, 170]} rot={14} />
      <CutOut src={img("ps_pad.png")} relief={img("ps_pad_n.jpg")} round={0.6} k={0.52} size={[840, 1043]} foot={[420, 958]} gloss={0.05} order={8.2} pose={() => ({ x: MID.t - 420, y: -950, tip: 52, lean: 10, rot: -14, up: 2 })} />
      <Toy wide={900} pose={toy} tint={1.25} order={14} />
      <Beam from={[TABLE + 380, 3300, 230]} to={[TABLE - 20, 0, 980]} y={-4700} color={[0.05, 0.029, 0.013]} lit={(t) => (S(t) < TODAY ? 0 : strike(S(t) - TODAY) * out(S(t), LAST))} />
      <Sheet front={toys("b2.jpg")} back={toys("k8.jpg")} w={900} h={680} curl={[{ corner: "bl", leg: 420, lift: -64 }, { corner: "tl", leg: 300, lift: -30 }]} gloss={0.3} pose={() => ({ x: 560, y: -4350, rot: -31, turn: 180, up: 4 })} order={10} />
      <Sheet front={toys("b3.jpg")} back={toys("k4.jpg")} w={900} h={680} curl={[{ corner: "br", leg: 380, lift: -50 }]} gloss={0.3} pose={() => ({ x: 2080, y: -4050, rot: 19, turn: 180, up: 4 })} order={10} />
      <Sheet front={toys("b4.jpg")} back={toys("k2.jpg")} w={900} h={680} curl={[{ corner: "tl", leg: 420, lift: -70 }]} gloss={0.3} pose={() => ({ x: 2030, y: -5200, rot: -12, turn: 180, up: 4 })} order={10} />
      <FarWindow at={[600, 11000, 3600]} size={[18000, 8200]} color={[0.020, 0.030, 0.062]} lit={(t) => 1 - 0.95 * smooth(part(S(t), OFF_B + 0.04, OFF_B + 0.28))} />
      <Chairs at={CHAIRS} size={[CHAIR[0], CHAIR[1]]} tint={0.8} />
      <Air at={[MID.n, 1500, 1900]} size={[6200, 6600]} color={[0.085, 0.042, 0.014]} lit={(t) => share(0, 35, lightN, t)} />
      <Air at={[MID.t, 1500, 3700]} size={[7400, 11500]} color={[0.012, 0.032, 0.11]} lit={(t) => share(0, 105, lightT, t)} />
    </Night>
  </World>
);

export const TOWN: GLSceneDef = {
  C: Town,
  seed: 7.3,
  open: "cut",
  bloom: 0.16,
  grade: "contrast(1.06) lift(0.026) split(#183e8e, #8f8c8d, 0.07)",
  world: { fov: 46, near: 30, far: 30000, dof: { range: 900, bokeh: 4 } },
  assets: () => [...NIGHT_FILES, ...SOLID_FILES, ...HOUSE_FILES, ...CHAIR_FILES, ...TOY_FILES, ...["b2.jpg", "k8.jpg", "b3.jpg", "k4.jpg", "b4.jpg", "k2.jpg"].map(toys), ...["n64_pad.png", "n64_n.jpg", "ps_pad.png", "ps_pad_n.jpg"].map(img)].map(preImage),
};
