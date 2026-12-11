import React from "react";
import { Easing, interpolate, staticFile } from "remotion";
import { flatTex, getImage, preImage, useTex } from "../../gl/assets";
import { Cord2, P3 } from "../../gl/cord";
import { Flat, GLProps, GLSceneDef } from "../../gl/engine";
import { Group2, Layer2, Slam2, Sprite } from "../../gl/flat";
import { Beam, Lamp, Stage, Staged } from "../../gl/stage";
import { struck } from "./lamp";

/**
 * Act 1, the next morning. The lamp has been cut, and before the dark has settled a thin light runs along a shoulder: somebody is
 * already standing there. Light goes over the time, a line at a time, as it's said. Then the lamp is struck, and a man walks on stage,
 * seen from behind, with Nintendo's pad hanging from his hand by its cord. The lamp is ahead of him and to the right, so he is an
 * outline, and so is the pad: a lit rim and a darker face.
 */
const IMG = (n: string) => staticFile(`img/psp/${n}.png`);
const FILES = ["man", "pad", "pad_n", "man_rim"].map(IMG);
const DEG = Math.PI / 180;

/** when, in the scene's frames: "The next", "morning", and the lamp is struck on "Nintendo" */
const [NEXT, MORNING, STRIKE] = [30, 58, 114];

/** the man's picture in the frame: a px of it, and its corner */
const K = 0.72;
const AT = [-182, -436];
const m = (x: number, y: number, z = 0): P3 => [AT[0] + K * x, AT[1] + K * y, z];
/** the middle of his feet: he leans from there */
const FEET = [470, 1900];

/** the pad: its picture's size in the frame, and where its cord goes in (of its picture) */
const PAD = { w: 270, h: (270 * 1112) / 1800 };
const PLUG = [0.5695 * PAD.w, 0.178 * PAD.h];
/** the fist it swings from, and how far below it hangs */
const FIST = [209, 1316];
const CORD = 92;
/** the score's clock ticks every 5/6 s, once on the strike (sound/playstation-proof/sounds.py): on each the pad is at the end of its swing */
const TICK = 50;
const swing = (t: number) => 11 * Math.cos((Math.PI * (t - STRIKE)) / TICK);
/** where the pad hangs: it follows its cord a little late */
const hung = (t: number) => {
  const a = swing(t) * DEG;
  return { x: FIST[0] - CORD * Math.sin(a), y: FIST[1] + CORD * Math.cos(a), r: -12 + 1.25 * swing(t - 4) };
};
/** a point of the pad's picture, in the frame */
const onPad = (t: number, x: number, y: number): P3 => {
  const h = hung(t);
  const c = Math.cos(h.r * DEG);
  const s = Math.sin(h.r * DEG);
  return [h.x + c * (x - PLUG[0]) - s * (y - PLUG[1]), h.y + s * (x - PLUG[0]) + c * (y - PLUG[1]), 0];
};

/** his walk, and the camera's behind him: a step every 0.56 s, up between two of them and over to the other foot */
const STEP = 33.6;
const walk = (t: number) => {
  const k = (Math.PI * (t - STRIKE)) / STEP;
  return { x: FEET[0] + 7 * Math.sin(k - 0.7), y: FEET[1] - 7 * Math.abs(Math.sin(k)), r: 0.45 * Math.sin(k - 0.35) };
};

const LAMP: Lamp = { from: [900, -520, 420], at: [285, 1385, 0], wide: [0, 13], power: 3.2, color: "#FFCF9C" };
/** how far in front of him the pad hangs: further than the lamp, so its light comes over the pad from behind */
const PAD_LIFT = 480;

/** the cord round his palm, the front of each turn, in the picture's px: none of them level, as he wound it walking */
const TURNS: { path: [number, number][]; turn: [number, number] }[] = [
  { path: [[439, 2262], [462, 2276], [520, 2272], [566, 2246], [577, 2232]], turn: [0.2, 0.18] }, // prettier-ignore
  { path: [[439, 2240], [466, 2262], [524, 2287], [572, 2287], [588, 2282]], turn: [0.2, 0.14] }, // prettier-ignore
  { path: [[444, 2296], [470, 2312], [520, 2318], [556, 2304], [566, 2292]], turn: [0.2, 0.3] }, // prettier-ignore
];

// ---- before the lamp is struck
const ease = { easing: Easing.inOut(Easing.cubic), extrapolateLeft: "clamp", extrapolateRight: "clamp" } as const;
/** the light on him: it finds the shoulder nearest to it, and runs along both and over his head */
const finds = (t: number): Lamp => {
  const k = interpolate(t, [0, 90], [0, 1], { ...ease, easing: Easing.out(Easing.quad) });
  return { from: [900, -900, 1500], at: [690 - 270 * k, 420 - 60 * k, 0], wide: [1 + 3 * k, 6 + 14 * k], power: 1.15 * interpolate(t, [0, 8, 20, 60], [0, 0.6, 0.85, 1], { extrapolateRight: "clamp" }), color: "#FFD9AE" };
};
/** the light on a line of the time: it comes on over the first letters and goes along it */
const reads = (at: number, y: number) => (t: number): Lamp => {
  const k = interpolate(t, [at - 3, at + 15], [0, 1], { ...ease, easing: Easing.bezier(0.3, 0, 0.3, 1) });
  return { from: [-260 + 500 * k, y - 900, 1300], at: [60 + 300 * k, y, 0], wide: [1 + 3 * k, 8 + 20 * k], power: 1.25 * interpolate(t, [at - 3, at + 3], [0, 1], ease), color: "#FFDDB8" };
};
const Line: React.FC<{ text: string; at: number; x: number; y: number; size: number }> = ({ text, at, x, y, size }) => (
  <Stage lamp={reads(at, y)} depth={1.3} low={0}>
    <Slam2 text={text} at={-60} x={x} y={y} size={size} color="#D9C7A8" drift={0.02} shadow={false} />
  </Stage>
);

const scene: React.FC<GLProps> = () => {
  const [man, pad, padN, rim] = FILES.map((f) => useTex(() => flatTex(getImage(f)), [f])); // eslint-disable-line react-hooks/rules-of-hooks
  return (
    <Flat>
      <Sprite quad={[0, 0, 1080, 1920]} fill="#040302" pose={() => ({ x: 0, y: 0 })} />
      <Stage lamp={(t) => ({ ...LAMP, power: LAMP.power * struck(t, STRIKE) })}>
        <Beam from={-420} to={20} amount={0.15} gone={[1150, 1800]} seed={3} />
        <Layer2 depth={1}>
          <Group2 pose={walk}>
            <group position={[-FEET[0], -FEET[1], 0]}>
              <Cord2 path={(t) => [m(512, 2330), m(530, 2400), onPad(t, PLUG[0] + 3, PLUG[1] - 20), onPad(t, PLUG[0], PLUG[1] + 5)]} r={3.6} />
              <Cord2 path={(t) => [onPad(t, PLUG[0] + 2, PLUG[1] - 17), onPad(t, PLUG[0] + 1, PLUG[1] - 6), onPad(t, PLUG[0], PLUG[1] + 6)]} r={5.6} />
              <Staged low="#FFE0B8" face={[0, 1, 0]}>
                <Sprite tex={man} quad={[AT[0], AT[1], K * 1992, K * 3000]} photo wrap={10} pose={() => ({ x: 0, y: 0 })} />
              </Staged>
              {TURNS.map(({ path, turn }, i) => (
                <Cord2 key={i} path={() => path.map(([x, y]) => m(x, y))} r={3.5} turn={turn} low="#1E1814" gloss={0.16} />
              ))}
              <Staged low="#8C6C50" gloss={1.1} lift={PAD_LIFT} spill={1} face={[0, 0, 1]}>
                <Sprite tex={pad} faces={padN} quad={[0, 0, PAD.w, PAD.h]} origin={[PLUG[0], PLUG[1]]} photo wrap={10} pose={hung} />
              </Staged>
            </group>
          </Group2>
        </Layer2>
        <Beam from={20} to={420} amount={0.018} gone={[1150, 1800]} seed={8} />
        {/* his own light is in the photograph: it comes up with the lamp */}
        <Sprite quad={[0, 0, 1080, 1920]} fill="#040302" pose={(t) => ({ x: 0, y: 0, o: 1 - Math.min(1, struck(t, STRIKE)) })} />
      </Stage>
      <Stage lamp={finds} low={0}>
        <Layer2 depth={1}>
          <Group2 pose={(t) => ({ ...walk(t), show: t < STRIKE })}>
            <group position={[-FEET[0], -FEET[1], 0]}>
              <Sprite tex={rim} quad={[AT[0], AT[1], K * 1992, K * 3000]} pose={() => ({ x: 0, y: 0 })} />
            </group>
          </Group2>
        </Layer2>
      </Stage>
      <Layer2 depth={1.3}>
        <Group2 pose={(t) => ({ x: 0, y: 0, show: t < STRIKE })}>
          <Line text="THE NEXT MORNING" at={NEXT} x={484} y={922} size={141} />
          <Line text="9:00 AM" at={MORNING} x={484} y={1138} size={322} />
        </Group2>
      </Layer2>
    </Flat>
  );
};
export const MAN: GLSceneDef = { C: scene, seed: 0.7, open: { push: 0.04 }, assets: () => FILES.map(preImage) };
