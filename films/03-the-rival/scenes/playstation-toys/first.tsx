import React from "react";
import { preImage } from "../../gl/assets";
import { GLProps, GLSceneDef, World } from "../../gl/engine";
import { on2s } from "../../gl/flat";
import { heavy, keys, mix, part } from "./easing";
import { CamPose, SunPose } from "./light";
import { Chairs, Places } from "./people";
import { PLACE_FILES } from "./places";
import { DEG, img, Room, ROOM_FILES, Sheet, SheetPose } from "./room";

/** "Many of Sony's bosses wanted out of games." The half, where the opening left it; then the table it lies on. */
const AT = 1411;
const f = (frame: number) => frame - AT;
const [BOSSES, WANTED, OUT, GAMES] = [f(1466), f(1494), f(1514), f(1550)];

// ------------------------------------------------------------------------------------------------ the half: exactly where the other desk had it
export const HALF = { w: 560, h: 1512, curl: [{ corner: "r" as const, leg: 320, lift: 57.5 }, { corner: "tl" as const, leg: 420, lift: 60 }, { corner: "bl" as const, leg: 380, lift: 40 }] }; // prettier-ignore
const LEFT = { x: -481.6 - 160 * Math.cos(5 * DEG), y: -957.9 - 160 * Math.sin(5 * DEG), rot: -5 };
const half = (t: number): SheetPose => {
  const slap = 1 - part(t, 0, 5);
  const go = part(t, GAMES - 5, GAMES + 34);
  const away = 1 - (1 - go) ** 1.7;
  return { x: LEFT.x + 330 * away, y: LEFT.y + 8600 * away, rot: LEFT.rot - 34 * away, up: 9 + 26 * slap * slap + (go > 0 ? 4 : 0) };
};

// ------------------------------------------------------------------------------------------------ the print that's turned over: picked up and looked at, then over, and down on "out"
const NEAR = { x: 385, y: 420, rot: -5 };
const near = (t: number): SheetPose => {
  const s = on2s(t, OUT - 22);
  const [tip, up, bow] = keys(s, [[OUT - 22, 0, 15, 0], [OUT - 18, 38, 230, -50], [OUT - 14, 72, 316, -26], [OUT - 10, 80, 328, -14], [OUT - 6, 102, 330, 44], [OUT - 2, 146, 190, 40], [OUT + 2, 180, 37, 0]]);
  return { x: NEAR.x - 10 * part(s, OUT - 14, OUT + 2), y: NEAR.y + 60 * part(s, OUT - 14, OUT + 2), rot: NEAR.rot + 5 * part(s, OUT - 14, OUT + 2), tip, up, bow };
};

const JOIN: CamPose = { at: [-845.31, -1563.11, 583.95], yaw: 17, down: 25, lens: 1662.77, mid: 0.4, focus: 900, range: 700 };
const cam = (t: number): CamPose => {
  const k = heavy(part(t, BOSSES - 14, WANTED + 8));
  const late = part(t, WANTED, f(1578));
  return {
    at: [mix(JOIN.at[0], -60, k), mix(JOIN.at[1], -1790, k) + 150 * late, mix(JOIN.at[2], 1420, k) - 60 * late],
    yaw: mix(JOIN.yaw, 1.5, k),
    down: mix(JOIN.down, 30, k),
    roll: -1.8 * Math.sin(Math.PI * k),
    lens: mix(JOIN.lens, 1480, k),
    mid: mix(0.4, 0.47, k),
    focus: mix(JOIN.focus, 2150, k),
    range: mix(700, 1500, k),
  };
};
const sun = (t: number): SunPose => ({
  open: keys(t, [[OUT - 2, 0.66], [OUT + 12, 0.46], [GAMES, 0.44], [GAMES + 14, 0.38]])[0],
  up: 205,
  pool: [mix(-560, 60, part(t, BOSSES, WANTED)), mix(-900, -100, part(t, BOSSES, WANTED)), mix(1500, 3000, part(t, BOSSES, WANTED)), 0.1],
});

const scene: React.FC<GLProps> = () => (
  <World>
    <Room cam={cam} sun={sun} around={(t) => (t < BOSSES ? [-500, -800, 1500] : [0, 900, 3000])} dust={[-1700, -1500, 60, 3400, 7600, 1500]}>
      <Chairs />
      <Places up={5} />
      <Sheet front={img("back.jpg")} w={770} h={1000} order={4} pose={() => ({ x: JUNE.x + 10, y: JUNE.y - 14, rot: JUNE.rot + 2.2, up: 2 })} />
      <Sheet front={img("june.jpg")} w={770} h={1001} curl={[{ corner: "tr", leg: 330, lift: 7 }, { corner: "br", leg: 300, lift: 7 }]} order={5} pose={() => ({ x: JUNE.x, y: JUNE.y, rot: JUNE.rot, up: 5 })} />
      <Sheet front={img("b1.jpg")} back={img("k1.jpg")} w={900} h={680} curl={[{ corner: "tr", leg: 420, lift: 34 }, { corner: "bl", leg: 380, lift: 26 }]} gloss={0.5} pose={near} order={6} />
      <Sheet front={img("half.png")} back={img("half_back.png")} w={HALF.w} h={HALF.h} curl={HALF.curl} gloss={0.35} pose={half} order={7} fast />
    </Room>
  </World>
);
const JUNE = { x: -400, y: 70, rot: 13 };
export const FIRST: GLSceneDef = {
  C: scene,
  seed: 1.7,
  open: "cut",
  bloom: 0.14,
  grade: "contrast(1.06) lift(0.026) split(#183e8e, #8f8c8d, 0.07)",
  world: { fov: 60, near: 30, far: 30000, dof: { range: 900, bokeh: 4 } },
  assets: () => [...ROOM_FILES, ...PLACE_FILES, img("june.jpg"), img("half.png"), img("half_back.png")].map(preImage),
};
