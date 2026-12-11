import React, { useMemo, useRef } from "react";
import { random } from "remotion";
import * as THREE from "three";
import { preImage } from "../../gl/assets";
import { GLProps, GLSceneDef, useAnim, World } from "../../gl/engine";
import { on2s } from "../../gl/flat";
import { CamPose } from "../playstation-toys/light";
import { glide, keys, mix, part, smooth } from "../playstation-toys/easing";
import { Card, CARD_FILES, CardPose, lying, Name, still, waddle, WIDE } from "./cards";
import { Cart, CART_FILES, CartPose, HIGH } from "./cart";
import { Under } from "./dark";
import { Disc, DISC_FILES, DiscPose, ShotDisc, THICK } from "./disc";
import { Machine, SOLID_FILES } from "./solid";
import { LampPose, V3 } from "./lights";
import { CutOut, DEG, HEAD, img, Night, NIGHT_FILES, Quick, Sheet, toys, useNightMat, usePic } from "./night";

/**
 * The game makers' bench. First the new machine's print as it lay at the end of the act before, and its lid lifts. Then, behind a disc that's
 * thrown at the lens, further along the same bench: what one disc holds, what a cartridge is made of, and who leaves. Times are the film's seconds.
 */
const START = 43;
const S = (t: number) => START + t / 60;
const F = (s: number) => (s - START) * 60;

// ---------------------------------------------------------------------------------------------------------------- one: the print (its place is playstation-toys/third.tsx's last frame)
const REST = { x: -500, y: 60, rot: -4 };
const on = (x: number, y: number): [number, number] => {
  const a = -REST.rot * DEG;
  return [REST.x + x * Math.cos(a) - y * Math.sin(a), REST.y + x * Math.sin(a) + y * Math.cos(a)];
};
const PRINT = on(131, -123);
const LID = { at: [191.4, 246.6] as [number, number], r: [698.7, 393.6] as [number, number], turn: 4.39 };
const WHOLE = on(221, -33);
const OPEN = [43.3, 43.4, 43.5, 43.64, 43.8];
/** the lid, degrees: a flap of paper in four poses, and it springs back a little */
const flap = (t: number) => {
  const s = S(on2s(t, 0));
  return s < OPEN[0] ? 0 : s < OPEN[1] ? 17 : s < OPEN[2] ? 52 : s < OPEN[3] ? 96 : s < OPEN[4] ? 112 : 106;
};
// the disc in the print: it lies there to be read, starts on "discs", and is full when it comes
const spun = (s: number) => {
  const k = part(s, 44.02, 44.46);
  return -26 * (k * k * 0.22) - 26 * Math.max(0, s - 44.46) + 0.02;
};
const drawn = (s: number) => 0.42 * part(s, 44.02, 44.46) ** 1.5;
// and on the bench: it turns a little further as it lies down
const lain = (s: number) => -0.42 + (s < LAND ? 6 * (LAND - s) + 0.75 : 0.75 * Math.exp(-8 * (s - LAND)));
const OUT = 44.5; // it comes out of the print
const COVER = [44.79, 44.87]; // it's right in front of the lens
const LAND = 45.1;

// ---------------------------------------------------------------------------------------------------------------- two: further along the bench
const O: V3 = [0, 12000, 0];
const SNATCH = 48.56;
// ten of them, quicker and quicker
const FALL = Array.from({ length: 10 }, (_, i) => 45.2 + 1.0 * (1 - Math.pow(1 - (i + 0.35) / 10, 1.55)));
const REST_Z = (i: number) => THICK + 2 + i * (HIGH + 1);
const HOLD = { x: 0, y: O[1] - 30 };
/** the pile after its floor is gone: it falls the disc's height, and shakes; the higher, the more */
const jolt = (s: number, i: number): [number, number, number, number] => {
  if (s < SNATCH) return [0, 0, 0, 0];
  const d = s - SNATCH;
  const drop = -THICK * Math.min(1, (d / 0.05) ** 2);
  // its foot goes with the disc, its head stays behind; then it swings, and stands
  const foot = -95 * (1 - Math.exp(-d * 26)) * Math.max(0, 1 - i / 5);
  const a = Math.exp(-d * 3.6) * Math.sin(Math.min(d, 2) * 17 + 0.15);
  const bend = (i / 9) ** 1.5;
  return [foot + 215 * a * bend, 0, drop, 5.2 * a * (0.25 + 0.75 * bend)];
};
const SHELL = [46.8, 46.87, 46.97, 47.1];
const cart = (i: number) => (t: number): CartPose => {
  const s = S(t);
  const r = (k: string) => random(`cart-${k}${i}`) - 0.5;
  const turn = (i % 2 ? 0 : 180) + 21 * r("turn") + (i === 9 ? -2 - 21 * r("turn") : 0) + (i === 5 ? 9 : 0);
  const at = FALL[i];
  const k = part(s, at - 0.15, at);
  const left = 1 - k * k;
  const after = s - at;
  // what's already there gives a little each time one lands on it
  let knock = 0;
  for (let j = i + 1; j < 10; j++) if (s > FALL[j]) knock += 5 * Math.exp(-(s - FALL[j]) * 22) * Math.sin((s - FALL[j]) * 70) * Math.exp(-(j - i) * 0.5);
  const q = jolt(s, i);
  const bounce = after > 0 ? 16 * Math.exp(-after * 20) * Math.abs(Math.sin(after * 52)) : 0;
  const x = HOLD.x + 74 * r("x") + (i === 5 ? 46 : 0) + 900 * r("from") * left + q[0];
  const y = HOLD.y + 60 * r("y") + (i === 9 ? 0 : 0) - 500 * left + q[1];
  const pose: CartPose = { at: [x, y, REST_Z(i) + 1500 * left + bounce - Math.abs(knock) * 0.4 + q[2]], turn: turn + 60 * r("spin") * left, tip: 38 * r("tip") * left + (after > 0 ? 1.6 * Math.exp(-after * 16) * Math.sin(after * 60) : 0), roll: 60 * r("roll") * left + q[3] + knock * 0.12, show: s > at - 0.15 };
  if (i === 9) {
    const u = S(on2s(t, 0));
    const p = u < SHELL[0] ? 0 : u < SHELL[1] ? 1 : u < SHELL[2] ? 2 : u < SHELL[3] ? 3 : 4;
    const poses = [
      { at: [0, 0, 0] as V3, tip: 0, roll: 0, turn: 0 },
      { at: [0, 20, 60] as V3, tip: 13, roll: -2, turn: 1 },
      { at: [60, 330, 420] as V3, tip: 58, roll: -10, turn: -5 },
      { at: [260, 1000, 560] as V3, tip: 100, roll: -24, turn: -16 },
      { at: [1150, 900, -REST_Z(9) + 190] as V3, tip: 180, roll: 0, turn: -40 },
    ];
    pose.lid = poses[p];
  }
  return pose;
};

// ---------------------------------------------------------------------------------------------------------------- the eyes
type Key = [number, number, number, number, number, number, number, number, number, (p: number) => number];
const even = (p: number) => p;
const ss = (p: number) => p * p * (3 - 2 * p);
const D0 = 3827; // how far off the print the camera stood when the act before ended
const over = (d: number, x = WHOLE[0], y = WHOLE[1]): [number, number, number] => [x, y - d * Math.cos(66 * DEG), d * Math.sin(66 * DEG)];
const AT_DISC: [number, number] = [PRINT[0] + LID.at[0] + 20, PRINT[1] + LID.at[1] - 40];
const [XA, XB] = [O[0] - 330, O[0] - 4900]; // where the eye stands for the one machine, and for the other
// second, x, y, z, yaw, down, roll, lens, mid, and how it gets there
const PATH: Key[] = [
  [43.0, ...over(D0), 0, 66, 0, 1900, 0.48, even],
  [43.28, ...over(D0 - 14), 0, 66, 0, 1900, 0.48, even],
  [44.2, ...over(2560, AT_DISC[0], AT_DISC[1] - 60), 0, 66, -1.5, 1900, 0.5, ss],
  [44.82, ...over(2440, AT_DISC[0], AT_DISC[1] - 60), 0, 66, -1.5, 1900, 0.5, even],
  // behind the disc
  [44.8201, O[0] + 30, O[1] - 3350, 520, 0, 6, 0, 2640, 0.52, even],
  [45.2, O[0] + 20, O[1] - 3350, 560, 0, 5, 0, 2640, 0.54, even],
  [46.35, O[0] - 40, O[1] - 3650, 1560, 0, 5, 0, 2640, 0.5, ss],
  [46.9, O[0] + 20, O[1] - 2640, 3820, 0, 37.5, 1, 2640, 0.5, glide],
  [47.88, O[0] + 20, O[1] - 2552, 3752, 0, 37.5, 1, 2640, 0.5, even], // held long enough to see the board inside
  // the machine it was all for, and the pile
  [48.36, O[0] - 440, O[1] - 3640, 1850, 0, 10.5, 0, 2000, 0.555, glide],
  [49.42, O[0] - 400, O[1] - 3500, 1820, 0, 10.5, 0, 2000, 0.555, even],
  // back, and they're all sitting there
  [50.1, XA, O[1] - 6250, 2300, 0, 16.5, 0, 2000, 0.445, glide],
  [51.75, XA - 20, O[1] - 6000, 2240, 0, 16.5, 0, 2000, 0.44, even],
  [52.35, XA - 230, O[1] - 5980, 2260, 0, 16.5, 0, 2000, 0.42, (p) => p * p],
  [52.75, XA - 1290, O[1] - 5900, 2150, 0, 16, 1, 2000, 0.4, (p) => 0.35 * p + 0.65 * p * p],
  [53.5, XA - 3360, O[1] - 5850, 2100, 0, 15.8, 1, 2000, 0.395, even],
  [54.15, XB + 20, O[1] - 6050, 2300, 0, 17, 0, 2000, 0.395, (p) => 1 - Math.pow(1 - p, 2.1)],
  [54.95, XB, O[1] - 5820, 2230, 0, 17, 0, 2000, 0.395, even],
];
const along = (s: number) => {
  let i = 1;
  while (i < PATH.length - 1 && s > PATH[i][0]) i++;
  const [a, b] = [PATH[i - 1], PATH[i]];
  const k = b[9](part(s, a[0], b[0]));
  return Array.from({ length: 8 }, (_, n) => mix(a[n + 1] as number, b[n + 1] as number, k));
};
const CUT = 44.82;
const cam = (t: number): CamPose => {
  const s = S(t);
  const [x, y, z, yaw, down, roll, lens, mid] = along(s);
  const a = s < CUT;
  const far = a ? z / Math.sin(66 * DEG) : keys(s, [[45, 3380], [46.35, 3650], [46.9, 3260], [47.88, 3200], [48.34, 5250], [48.5, 5250], [48.75, 3700], [49.42, 3560], [50.0, 5200], [51.5, 4700], [51.9, 3500], [52.3, 3350], [53.96, 3400], [54.28, 6100]])[0];
  return { at: [x, y, z], yaw, down, roll, lens, mid, focus: far, range: a ? 0.9 * far : 0.36 * far };
};

// ---------------------------------------------------------------------------------------------------------------- the tube over the bench
const lamp = (t: number): LampPose => {
  const s = S(t);
  if (s < CUT) return { at: [WHOLE[0] - 3000, WHOLE[1] - 2400, 6400], to: [WHOLE[0], WHOLE[1], 0], edge: [26, 40], size: 900, color: [1.3, 1.39, 1.32], far: 7400, amb: [0.06, 0.068, 0.066], low: [0.04, 0.045, 0.042] };
  const x = along(s)[0];
  const k = keys(s, [[44.9, 0.62], [45.4, 0.64], [45.7, 0.68], [46.4, 0.7], [46.95, 0.84], [47.4, 1], [52.1, 1], [52.6, 0.82], [53.7, 0.8], [54.1, 1]])[0]; // a little less while everything goes past
  const y = keys(s, [[49.4, -400], [50.1, -900], [51.5, -1000], [52, -1700], [53.8, -1700], [54.4, -1250]])[0]; // it's on whoever it's about
  // and it isn't on the last of them, until we hear who it is
  const flap = O[1] - 2610 - 3600 * smooth(part(s, 51.62, 51.86));
  return { flap: [flap, 100], at: [x - 3300, O[1] - 3600 + 0.4 * (y + 400), 6000], to: [x + 60, O[1] + y, 500], edge: [12, 28], size: 900, color: [1.62 * k, 1.67 * k, 1.5 * k], far: 7400, amb: [0.026, 0.032, 0.033], low: [0.02, 0.025, 0.024] };
};

// ---------------------------------------------------------------------------------------------------------------- the disc
const DISC_AT: V3 = [HOLD.x, HOLD.y, 2];
const basis = (right: V3, up: V3) => {
  const [r, u] = [new THREE.Vector3(...right).normalize(), new THREE.Vector3(...up)];
  const n = new THREE.Vector3().crossVectors(r, u).normalize();
  u.crossVectors(n, r);
  return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(r, u, n));
};
/** right, up and towards us, for a camera that looks so far down */
const frame = (down: number) => {
  const d = down * DEG;
  return { r: [1, 0, 0] as V3, u: [0, Math.sin(d), Math.cos(d)] as V3, f: [0, Math.cos(d), -Math.sin(d)] as V3 };
};
const from = (c: number[], down: number, x: number, y: number, d: number): V3 => {
  const { r, u, f } = frame(down);
  return [0, 1, 2].map((i) => c[i] + r[i] * x + u[i] * y + f[i] * d) as V3;
};
const [CA, CB] = [along(CUT - 0.001), along(CUT + 0.001)];
const NEAR = { x: 60, y: 425, d: 255 }; // in front of the lens: it covers the frame with its data side, neither its hole nor its edge is seen
const PRINTED = (() => {
  // as the print has it, but nearer by so much that it's clear of the paper: the same outline in the frame
  const c: V3 = [PRINT[0] + 0, PRINT[1] + 0, 0];
  const a = -REST.rot * DEG;
  const [lx, ly] = [LID.at[0] - 2.2, LID.at[1] - 29.4];
  const p: V3 = [c[0] + lx * Math.cos(a) - ly * Math.sin(a), c[1] + lx * Math.sin(a) + ly * Math.cos(a), 2.5];
  const k = 0.17;
  const at = p.map((v, i) => v + (CA[i] - v) * k) as V3;
  const r = 0.9 * LID.r[0] * (1 - k);
  // its outline is 0.9 * 393.6 high on the paper, which we see at 66 degrees
  const lean = Math.acos((LID.r[1] * Math.sin(66 * DEG)) / LID.r[0]) / DEG; // between its own up and our eye
  const tip = lean - 24; // and the paper's up is 24 degrees off our eye already
  const turn = (-LID.turn + 4) * DEG;
  const q = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), turn).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), -tip * DEG));
  return { at, r, q };
})();
const FACING = (down: number, turn: number) => basis(frame(down).r, frame(down).u).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), turn * DEG));
const FLAT = new THREE.Quaternion();
const UNDER_US = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), -(90 + CB[4]) * DEG); // its black side to the lens, its near edge up
const END = { at: [XB + 620, O[1] - 620, 4] as V3 };
const disc = (t: number): DiscPose => {
  const s = S(t);
  const spin = spun(s);
  if (s < OUT) return { at: [0, 0, 0], q: FLAT, r: 1, show: false };
  if (s < CUT) {
    const k = part(s, OUT, COVER[0]);
    const e = k * k * (1.6 - 0.6 * k);
    const near = from(CA, 66, NEAR.x, NEAR.y, NEAR.d);
    return { at: PRINTED.at.map((v, i) => mix(v, near[i], e)) as V3, q: PRINTED.q.clone().slerp(FACING(66, 0), smooth(k)).premultiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI * smooth(part(k, 0.12, 0.86)))), r: mix(PRINTED.r, 600, e), spin, blur: drawn(s), bare: smooth(part(k, 0.6, 0.95)), shot: 1 - smooth(part(k, 0.05, 0.7)), show: true };
  }
  if (s < LAND + 0.6) {
    const k = part(s, COVER[1], LAND);
    const e = 1 - (1 - k) ** 1.6;
    const near = from(CB, CB[4], NEAR.x, NEAR.y, NEAR.d);
    const d = s - LAND;
    const wob = d > 0 ? 6.5 * Math.exp(-d * 9) * Math.sin(d * 52) : 0;
    const q = UNDER_US.clone().slerp(FLAT, smooth(part(k, 0.1, 1)));
    if (d > 0) q.setFromAxisAngle(new THREE.Vector3(Math.cos(d * 30), Math.sin(d * 30), 0), Math.abs(wob) * DEG);
    const at = near.map((v, i) => mix(v, DISC_AT[i], e)) as V3;
    at[2] += 260 * Math.sin(Math.PI * k) * (1 - k);
    const up = new THREE.Vector3(0, 0, 1).applyQuaternion(q).z;
    at[2] = Math.max(at[2], 600 * Math.sqrt(Math.max(0, 1 - up * up)) + 3); // its low edge never goes into the bench
    return { at, q, r: 600, spin: lain(s), bare: 1 - smooth(part(k, 0.1, 0.5)), show: true };
  }
  if (s < 51.6) {
    // snatched out from under them, to the left
    const k = part(s, SNATCH, SNATCH + 0.3);
    const up = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0.25, 0).normalize(), 34 * DEG * smooth(part(k, 0.2, 0.75))); // its far edge comes up, so it's seen going
    return { at: [DISC_AT[0] - 3400 * k * (0.35 + 0.65 * k), DISC_AT[1] - 560 * k, 2 + 420 * part(k, 0.2, 0.9)], q: up, r: 600, spin: lain(s) + 5 * k, show: s < SNATCH + 0.3 };
  }
  return { at: END.at, q: FLAT, r: 600, spin: 0.2, show: true };
};

// ---------------------------------------------------------------------------------------------------------------- the game makers
const SIZE = { enix: 0.88, capcom: 0.88, namco: 0.88, ff: 0.83 } as const;
/** where it sits, where it goes (px from there, to the left), and when: it lies on its back, gets up, looks round, and walks off sideways, its name to us all the way */
type Walk = { x: number; y: number; yaw: number; up: number; go: number; to: number; at: number; end?: [number, number, number] };
const walker = (name: Name, w: Walk) => {
  const wide = WIDE[name] * SIZE[name];
  const TICK = 4; // on twos
  const poses = Math.max(4, Math.round(((w.at - w.go) * 60) / TICK));
  const steps = Math.round(poses / 2) / 2; // whole steps and half ones: it ends flat
  return (raw: number): CardPose => {
    const t = Math.round(raw); // one pose for every sample of a frame
    const s = S(t);
    if (s < 46.8) return { ...still(w.x, w.y, w.yaw), show: false };
    if (w.end && s > 52.2) return still(...w.end);
    if (s < w.go) {
      const n = Math.floor((s - w.up) * 15 + 0.001);
      if (n < 4) return lying(w.x, w.y, w.yaw, n < 0 ? 0 : [0.16, 0.5, 0.86, 1][n]);
      return { ...still(w.x, w.y, w.yaw - [0, 9, 15, 11][Math.min(n - 4, 3)]), lean: [-3, 3, -1, 0][Math.min(n - 4, 3)] };
    }
    const n = Math.floor((t - F(w.go) + 0.001) / TICK);
    if (n >= steps * 4) {
      const after = Math.floor((s - w.at) * 15 + 0.001);
      return { ...still(w.x - w.to, w.y, [-5, 3, -1, 0][Math.max(0, Math.min(3, after))]), lean: [-3, 1.6, -0.6, 0][Math.max(0, Math.min(3, after))] };
    }
    const q = waddle(n, wide);
    return { ...still(w.x - (w.to * (Math.floor(n / 4) + q.at)) / steps, w.y, q.turn - 4), lean: q.lean, z: q.z };
  };
};
const ROWS = { enix: [-600, -1180], capcom: [430, -1240], namco: [-150, -2140], ff: [-110, -3060] } as const;
/** where they're sitting: nearer than where they go, so the eye is back before it sees one of them */
const SAT = { enix: -320, capcom: -320, namco: -240 } as const;
const MAKERS: [Name, Walk][] = [
  ["enix", { x: XA + ROWS.enix[0], y: O[1] + ROWS.enix[1] + SAT.enix, yaw: 4, up: 49.5, go: 50.1, to: 2400, at: 51.2, end: [XB + ROWS.enix[0], O[1] + ROWS.enix[1], 5] }],
  ["capcom", { x: XA + ROWS.capcom[0], y: O[1] + ROWS.capcom[1] + SAT.capcom, yaw: -3, up: 49.64, go: 50.24, to: 3300, at: 51.62, end: [XB + ROWS.capcom[0], O[1] + ROWS.capcom[1], -3] }],
  ["namco", { x: XA + ROWS.namco[0], y: O[1] + ROWS.namco[1] + SAT.namco, yaw: 3, up: 49.8, go: 50.42, to: 2500, at: 51.55, end: [XB + ROWS.namco[0], O[1] + ROWS.namco[1], 2] }],
];
/** the disc comes and lands, the cartridges fall, the shell goes, the disc is snatched */
const QUICK: [number, number][] = [[44.45, 46.4], [46.75, 47.2], [48.5, 48.95]].map(([a, b]) => [F(a), F(b)]);
const LAST: Walk = { x: XA + ROWS.ff[0], y: O[1] + ROWS.ff[1], yaw: -2, up: 51.7, go: 52.22, to: XA - XB, at: 53.96 };

// ---------------------------------------------------------------------------------------------------------------- paper on the bench
const ROAD_FS = /* glsl */ `
${HEAD}
uniform sampler2D map; uniform vec2 size;
void main() {
  vec2 p = vUv * size;
  vec3 c = texture2D(map, vec2(p.x / 2772.0, vUv.y)).rgb;
  vec3 n = normalize(vN); vec3 v = normalize(eye - vP);
  // fan-folded: it doesn't lie flat at its folds
  float f = abs(fract(p.x / 2772.0 + 0.5) - 0.5) * 2772.0;
  float s = sign(fract(p.x / 2772.0 + 0.5) - 0.5);
  n = normalize(n + vec3(s * 0.22 * exp(-f / 150.0), 0.02 * (vnoise(p / 260.0) - 0.5), 0.0));
  Lit l = lights(vP, n, 0.05);
  put(c * tint * (l.key + l.amb + l.win) * (1.0 - 0.10 * exp(-f / 60.0)), 1.0);
}`;
const Road: React.FC<{ at: [number, number]; long: number; rot?: number; order?: number; up?: number; tint?: number }> = ({ at, long, rot = 0, order = 2, up = 3, tint = 1 }) => {
  const map = usePic(img("road.jpg"), THREE.RepeatWrapping);
  const mat = useNightMat({ fs: ROAD_FS, solid: true, own: { map: { value: map }, size: { value: new THREE.Vector2(long, 2413) }, tint: { value: new THREE.Color(tint, tint, 0.97 * tint) } } });
  return (
    <mesh material={mat} position={[...at, up]} rotation={[0, 0, rot * DEG]} renderOrder={order} frustumCulled={false}>
      <planeGeometry args={[long, 2413]} />
    </mesh>
  );
};
/** The wall: office paint, with listings hung on it, and what's left of the tubes above. */
const WALL_Y = O[1] + 4600;
const WALL_FS = /* glsl */ `
${HEAD}
void main() {
  vec3 c = mix(vec3(0.11, 0.135, 0.125), vec3(0.25, 0.265, 0.24), smoothstep(1490.0, 1500.0, vP.z)) * (0.94 + 0.08 * vnoise(vP.xz / 340.0) + 0.04 * vnoise(vP.xz / 22.0));
  c *= 1.0 - 0.5 * smoothstep(14.0, 8.0, abs(vP.z - 1495.0));
  Lit l = lights(vP, normalize(vN));
  float d = length(vec2((vP.z - 3560.0) / 1500.0, max(0.0, abs(mod(vP.x - ${(O[0] - 300).toFixed(1)} + 2800.0, 5600.0) - 2800.0) - 2300.0) / 900.0));
  put(c * (l.key + l.amb + vec3(0.10, 0.125, 0.112) * exp(-d * d * 1.6)), 1.0);
}`;
const Wall: React.FC = () => {
  const mat = useNightMat({ fs: WALL_FS, solid: true, ground: "dark", own: {} });
  return (
    <mesh material={mat} position={[-2500, WALL_Y, 3000]} rotation={[Math.PI / 2, 0, 0]} renderOrder={0.4} frustumCulled={false}>
      <planeGeometry args={[19000, 6400]} />
    </mesh>
  );
};
const HUNG: [number, number, number][] = [[O[0] - 1150, 2080, 1.2], [O[0] + 420, 2220, -1.6], [O[0] - 4650, 2180, -1.1], [O[0] - 6200, 2060, 1.7]]; // prettier-ignore
const HUNG_FS = /* glsl */ `
${HEAD}
uniform sampler2D map;
void main() {
  vec3 c = texture2D(map, vec2(1.0 - vUv.y, vUv.x)).rgb;
  Lit l = lights(vP, normalize(vN + vec3(0.12 * sin(vUv.x * 7.0), 0.0, 0.0)));
  put(c * 0.7 * (l.key + l.amb + vec3(0.045, 0.054, 0.05)), 1.0);
}`;
const Hung: React.FC<{ at: V3; rot: number }> = ({ at, rot }) => {
  const map = usePic(img("road.jpg"), THREE.RepeatWrapping);
  const mat = useNightMat({ fs: HUNG_FS, solid: true, own: { map: { value: map } } });
  return (
    <mesh material={mat} position={at} rotation={[Math.PI / 2, rot * DEG, 0]} renderOrder={0.5} frustumCulled={false}>
      <planeGeometry args={[1200, 1380]} />
    </mesh>
  );
};
/** Somebody's screen at the back, with the same listing on it. */
const SCREEN_FS = /* glsl */ `
${HEAD}
uniform sampler2D map; uniform float deep;
void main() {
  vec2 p = (vUv - vec2(0.5, 0.53)) * vec2(1.0, 0.84) ;
  vec2 q = abs(p) - vec2(0.375, 0.29);
  float d = length(max(q, 0.0)) - 0.03;
  vec2 uv = p / vec2(0.81, 0.64) + 0.5;
  float in_ = (1.0 - smoothstep(-0.003, 0.003, d)) * step(0.99 * deep, vO.z); // only its front is a screen
  Lit l = lights(vP, normalize(vN), 0.2);
  vec3 box = vec3(0.15, 0.145, 0.125) * (0.9 + 0.1 * vnoise(vUv * 60.0)) * (l.key + l.amb) * (1.0 - 0.5 * exp(-max(d, 0.0) * 60.0));
  put(mix(box, texture2D(map, uv).rgb * 0.55 + 0.004, in_), 1.0);
}`;
const Screen: React.FC<{ at: V3; w: number; rot?: number }> = ({ at, w, rot = 0 }) => {
  const map = usePic(img("screen.jpg"));
  const mat = useNightMat({ fs: SCREEN_FS, solid: true, ground: "dark", own: { map: { value: map }, deep: { value: w * 0.15 } } });
  return (
    <mesh material={mat} position={[at[0], at[1], at[2] + w * 0.42]} rotation={[Math.PI / 2, rot * DEG, 0]} renderOrder={1} frustumCulled={false}>
      <boxGeometry args={[w, w * 0.84, w * 0.3]} />
    </mesh>
  );
};

/** The print with its lid: the flap hangs at its far edge, the scrap with the old name still on it. */
const Open: React.FC = () => {
  const g = useRef<THREE.Group>(null);
  const hinge = useRef<THREE.Group>(null);
  const lid = useRef<THREE.Group>(null);
  const a = LID.turn * DEG;
  useAnim((t) => {
    g.current!.visible = S(t) < CUT;
    const f = flap(t);
    hinge.current!.rotation.set(-f * DEG, 0, 0);
  });
  return (
    <group ref={g} position={[PRINT[0], PRINT[1], 2.5]} rotation={[0, 0, -REST.rot * DEG]}>
      <Sheet front={img("new_open.jpg")} w={3200} h={2000} gloss={0.25} pose={() => ({ x: 0, y: 0, up: 0 })} order={4} />
      <group position={[LID.at[0] - 2.2, LID.at[1] - 29.4, 0.6]} rotation={[0, 0, -a]}>
        <ShotDisc r={[0.9 * LID.r[0], 0.9 * LID.r[1]]} pose={(t) => ({ spin: spun(S(t)), blur: drawn(S(t)), show: S(t) < OUT && flap(t) > 0, flash: smooth(part(S(t), 43.5, 44.15)) })} />
      </group>
      <group ref={lid} position={[LID.at[0] + LID.r[1] * Math.sin(a), LID.at[1] + LID.r[1] * Math.cos(a), 1.2]} rotation={[0, 0, -a]}>
        <group ref={hinge}>
          <group position={[0, -LID.r[1], 0]} rotation={[0, 0, a]}>
            <Sheet front={img("lid.png")} back={img("lid_back.png")} w={1440} h={840} gloss={0.25} thin={0.05} pose={(t) => ({ x: 0, y: 0, up: 0, bow: flap(t) > 0 ? -26 : 0 })} order={6} />
            <Sheet front={toys("half_name.png")} w={560} h={220} gloss={0.25} pose={() => ({ x: -322.4, y: -57.6, up: 13, rot: 0 })} order={7} />
          </group>
        </group>
      </group>
    </group>
  );
};

const Makers: React.FC<GLProps> = () => {
  const piles = useMemo(() => Array.from({ length: 10 }, (_, i) => ({ pose: cart(i), seed: random(`cart-s${i}`) })), []);
  return (
    <World>
      <Night cam={cam} lamp={lamp} around={(t) => (S(t) < CUT ? [WHOLE[0], WHOLE[1], 2400, 1600] : [along(S(t))[0], O[1] - 700, 3600, 2600])} kind={1} box={[-12000, 7000, -5000, 16500]}>
        <Open />
        <Road at={[-2300, 2350]} long={9000} rot={2.5} />
        <Road at={[-2600, O[1] - 560]} long={17000} order={2} tint={0.5} />
        <Road at={[-2100, O[1] - 2950]} long={17000} order={2.1} up={4} rot={-1.2} tint={0.5} />
        <Wall />
        {HUNG.map(([x, z, r], i) => (
          <Hung key={i} at={[x, WALL_Y - 12 - i, z]} rot={r} />
        ))}
        <Screen at={[O[0] - 2950, O[1] + 2900, 0]} w={2100} rot={8} />
        <Screen at={[O[0] + 1900, O[1] + 3300, 0]} w={2000} rot={-10} />
        <Screen at={[O[0] - 6900, O[1] + 3100, 0]} w={2100} rot={14} />
        {piles.map((p, i) => (
          <Cart key={i} pose={p.pose} seed={p.seed} order={10 + 0.01 * i} row={i % 2 ? -1 : i / 2} named={i === 9} />
        ))}
        <Under at={[O[0] - 1010, O[1] + 2080]} size={[2150, 1560]} rot={-24} />
        <Machine kind="n64" at={[O[0] - 1010, O[1] + 2080, 10]} turn={24} k={7.4} tint={1.7} gloss={0.1} order={8} show={(t) => S(t) > 46.48} />
        <Under at={[XB + 60, O[1] + 700]} size={[2060, 1460]} rot={-24} />
        <Machine kind="ps" at={[XB + 60, O[1] + 700, 10]} turn={24} k={6.9} gloss={0.06} order={8} />
        <Under at={[XB - 1330, O[1] + 120]} size={[900, 420]} rot={14} />
        <CutOut src={img("ps_pad.png")} relief={img("ps_pad_n.jpg")} round={0.6} k={1.3} size={[840, 1043]} foot={[420, 958]} gloss={0.06} order={8.2} pose={() => ({ x: XB - 1330, y: O[1] - 60, tip: 52, lean: 10, rot: -14, up: 4 })} />
        <Quick when={QUICK} />
        <Disc pose={disc} order={9} />
        {MAKERS.map(([n, w]) => (
          <Card key={n} name={n} pose={walker(n, w)} k={SIZE[n]} order={12} />
        ))}
        <Card name="ff" pose={walker("ff", LAST)} k={SIZE.ff} order={13} />
      </Night>
    </World>
  );
};

export const MAKERS_SCENE: GLSceneDef = {
  C: Makers,
  seed: 5.9,
  open: "cut",
  bloom: 0.12,
  grade: "contrast(1.06) lift(0.026) split(#1e4e4a, #8f8f8c, 0.06)",
  world: { fov: 40, near: 30, far: 40000, dof: { range: 900, bokeh: 4 } },
  assets: () => [...NIGHT_FILES, ...SOLID_FILES, ...CART_FILES, ...CARD_FILES, ...DISC_FILES, toys("half_name.png"), ...["new_open.jpg", "lid.png", "lid_back.png", "road.jpg", "screen.jpg", "ps_pad.png", "ps_pad_n.jpg"].map(img)].map(preImage),
};
