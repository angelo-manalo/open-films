import React from "react";
import { preImage } from "../../gl/assets";
import { GLProps, GLSceneDef, World } from "../../gl/engine";
import { on2s } from "../../gl/flat";
import { clamp01, glide, heavy, keys, mix, part, smooth } from "./easing";
import { CamPose, SunPose } from "./light";
import { Card, Chairs, Hand, Man, MAN_FILES, Places } from "./people";
import { barAt, BARS, CARD_AT, MAN_AT, nearest, onMan, PLACE_FILES, TOY_AT, TOY_WIDE } from "./places";
import { DEG, img, Room, ROOM_FILES, Sheet } from "./room";
import { Toy, TOY_FILES, ToyPose } from "./toy";

/** "To them, games were toys. But one engineer, Ken Kutaragi, would not let it go." One shot: down on the table, past the toy, to him. */
const AT = 1578;
const f = (frame: number) => frame - AT; // the film's frames, as the words have them
const [STILL, CLICK, ONE, KEN, WOULD, NOT] = [f(1676), f(1692), f(1725), f(1780), f(1850), f(1876)];

// ------------------------------------------------------------------------------------------------ the toy: nine steps, each slower
const YAW = 25;
const STEPS = 11.35;
const run = (t: number) => {
  const k = part(t, -14, STILL);
  return 1 - (1 - k) ** 2.1;
};
const toy = (raw: number): ToyPose => {
  const t = on2s(raw, 0);
  const n = run(t) * STEPS;
  const gait = part(t, STILL + 10, STILL - 40) * 0.55 + 0.45;
  const go = (run(t) - 1) * 1150;
  const yaw = YAW + 3.4 * Math.cos(n * Math.PI) * gait - 2;
  const last = smooth(part(t, CLICK - 2, CLICK + 3));
  return {
    x: TOY_AT[0] + go * Math.sin(YAW * DEG),
    y: TOY_AT[1] - go * Math.cos(YAW * DEG),
    yaw,
    roll: 5 * Math.sin(n * Math.PI) * gait,
    pitch: 0.8 * Math.sin(2 * n * Math.PI) * gait,
    key: 71 - 540 * (1 - run(t)) + 19 * last,
    led: t < CLICK ? 1 : 1 - 0.94 * part(t, CLICK, CLICK + 6),
  };
};

// ------------------------------------------------------------------------------------------------ the eyes
/** Three places: down on the table in front of the toy; over the card, on "Ken Kutaragi"; and as near to his hand as it gets, by "not". */
const TOP = onMan(592, 92)[1]; // what he holds up, its upper end
const cam = (t: number): CamPose => {
  const push = 1 - (1 - part(t, 0, STILL)) ** 2;
  const past = glide(part(t, ONE - 13, KEN + 8));
  const creep = part(t, KEN - 20, WOULD);
  const near = heavy(part(t, WOULD - 14, NOT + 6));
  const last = smooth(part(t, NOT, f(1960)));
  const z = mix(mix(236, 600, smooth(part(past, 0.2, 0.9))) + 330 * Math.sin(Math.PI * clamp01((past - 0.14) / 0.72)), 1320, near);
  const y = mix(mix(620 + 150 * push, 4190, past) + 130 * creep, 4700, near) + 70 * last;
  const lens = mix(mix(1850, 2150, smooth(past)), 2955, near);
  const there = MAN_AT[1] - 120 - y;
  // where the lens looks: at the toy; with the end of what he holds near the top; with his hand and his face round the middle
  const onto = (height: number, at: number) => (at + ((height - z) * lens) / there) / 1920;
  const high = mix(onto(TOP, 112), onto(onMan(0, 322)[1], 850), near);
  const [focus, range] = keys(t, [[0, 2500 - 1150 * (run(t) - 1), 900], [STILL, 2500, 900], [ONE - 8, 2450, 900], [ONE + 30, 5200, 2400], [KEN, 4200, 2300], [WOULD, 4150, 2300], [NOT, 4250, 1000]]);
  return { at: [mix(mix(395, -20, smooth(past)), -110, near), y, z], yaw: 0, down: mix(1.4, 0, past), lens, mid: mix(0.5, high, smooth(part(past, 0.1, 1))), focus, range };
};

/** the ones the key stops in, and his name is read in */
const NAMEBAR = nearest(barAt(CARD_AT[0], CARD_AT[1] - 60, 150), BARS);
const KEYBAR = nearest(barAt(-203, 3342, 185), NAMEBAR);
const sun = (t: number): SunPose => ({
  open: keys(t, [[ONE - 14, 0.62], [KEN, 0.5], [WOULD - 8, 0.48], [NOT, 0.34]])[0],
  up: keys(t, [[ONE - 14, KEYBAR], [KEN - 6, NAMEBAR], [WOULD - 10, NAMEBAR], [NOT, BARS]])[0],
  pool: [mix(200, 250, part(t, ONE, NOT)), mix(3300, 8600, smooth(part(t, ONE - 20, KEN + 10))), 2900, mix(0.12, 0.2, part(t, ONE, KEN))],
  sky: mix(1, 0.5, smooth(part(t, WOULD - 8, NOT))),
  far: [6300, mix(0.012, 1, smooth(part(t, ONE - 20, ONE + 22)))],
});

// ------------------------------------------------------------------------------------------------ the half in his hand
/** It's where the thing was that he held up when he was photographed: its long side runs behind his fingers and out past his wrist. */
const K = 0.9;
const [HW, HH] = [560 * K, 1512 * K];
const LEAN = 27;
const corner = onMan(669, 405);
const held = () => {
  const [c, s] = [Math.cos(LEAN * DEG), Math.sin(LEAN * DEG)];
  return { x: corner[0] + (c * HW - s * HH) / 2, up: corner[1] + (s * HW + c * HH) / 2, y: MAN_AT[1] - 120, tip: 90, lean: LEAN, bow: -20 };
};

const scene: React.FC<GLProps> = () => (
  <World>
    <Room cam={cam} sun={sun} around={(t) => (t < ONE + 60 ? [300, 3600, 1900] : [100, 8600, 2600])} dust={[-1700, 1500, 60, 3400, 7600, 2600]}>
      <Chairs from={1000} />
      <Places />
      <Sheet front={img("b2.jpg")} back={img("k8.jpg")} w={900} h={680} curl={[{ corner: "bl", leg: 420, lift: -64 }, { corner: "tl", leg: 300, lift: -30 }]} gloss={0.5} pose={() => ({ x: -165, y: 2330, rot: -31, turn: 180, up: 4 })} order={10} />
      <Toy wide={TOY_WIDE} pose={toy} />
      <Card />
      <Man />
      <Sheet front={img("half.png")} back={img("half_back.png")} w={HW} h={HH} curl={[{ corner: "tr", leg: 340, lift: 48 }]} gloss={0.35} pose={held} order={6} />
      <Hand />
    </Room>
  </World>
);
export const SECOND: GLSceneDef = {
  C: scene,
  seed: 3.1,
  open: "cut",
  bloom: 0.14,
  grade: "contrast(1.06) lift(0.026) split(#183e8e, #8f8c8d, 0.07)",
  world: { fov: 55, near: 30, far: 30000, dof: { range: 900, bokeh: 4 } },
  assets: () => [...ROOM_FILES, ...PLACE_FILES, ...TOY_FILES, ...MAN_FILES, img("card.jpg"), img("half.png"), img("half_back.png")].map(preImage),
};
