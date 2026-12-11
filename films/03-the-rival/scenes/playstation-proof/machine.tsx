import React from "react";
import { Easing, interpolate, staticFile } from "remotion";
import { flatTex, getImage, preImage, useTex } from "../../gl/assets";
import { Flat, GLProps, GLSceneDef } from "../../gl/engine";
import { Group2, Layer2, Slam2, Sprite } from "../../gl/flat";
import { Beam, Lamp, Stage, Staged } from "../../gl/stage";
import { struck } from "./lamp";

/**
 * Act 1, the machine: the prototype alone under one lamp in a black hall, 1991 standing behind it. The lamp is struck on the date, slides
 * over the printed SONY, and Nintendo's cartridge comes down out of the dark and clicks into the slot. The pictures are cut and their faces mapped by scripts/playstation-proof/prep.py, in the units its outlines are traced in.
 */
const IMG = (n: string) => staticFile(`img/psp/${n}.png`);
const STAGE_FILES = ["machine", "machine_n", "cart", "cart_n", "lip", "lip_n"].map(IMG);
/** where the machine is: how big a traced unit is in the frame, and where unit 0, 0 is */
type Place = { k: number; x: number; y: number };
const STAND: Place = { k: 1.02, x: -545, y: 742 };
type Box = [number, number, number, number];
const box = ({ k, x, y }: Place, x0: number, y0: number, x1: number, y1: number): Box => [x + k * x0, y + k * y0, k * (x1 - x0), k * (y1 - y0)];

/** where the cartridge goes into the deck, and how far over the deck its shadow falls, units */
const FOOT = [[838, 243], [1050, 306], [1250, 367], [1284, 374], [1300, 364]]; // prettier-ignore
const FALL = [-92, 66];
const SHADOW: Box = [640, 180, 1400, 520];
const shadows = () => {
  const [x0, y0, x1, y1] = SHADOW;
  const [c, d] = [0, 1].map(() => document.createElement("canvas"));
  for (const k of [c, d]) [k.width, k.height] = [x1 - x0, y1 - y0];
  let g = c.getContext("2d")!;
  const N = 14;
  // what is higher up throws its shadow further and softer
  for (let i = N; i >= 0; i--) {
    const k = i / N;
    g.filter = `blur(${1.5 + 9 * k}px)`;
    g.fillStyle = `rgba(0,0,0,${i === N ? 0.3 : 0.09})`;
    g.beginPath();
    for (const [x, y] of FOOT) g.lineTo(x - x0, y - y0 - 5);
    for (const [x, y] of [...FOOT].reverse()) g.lineTo(x - x0 + FALL[0] * k, y - y0 + FALL[1] * k);
    g.fill();
  }
  g = d.getContext("2d")!; // where it touches, once it does
  g.filter = "blur(2.5px)";
  g.strokeStyle = "rgba(0,0,0,0.85)";
  g.lineWidth = 7;
  g.beginPath();
  for (const [x, y] of FOOT) g.lineTo(x - x0, y - y0 + 1);
  g.stroke();
  return [c, d].map(flatTex);
};

const LAMP: Lamp = { from: [800, -470, 250], at: [500, 1080, 0], wide: [2, 20], power: 2.2, color: "#FFCF9C" };

/** The machine with its cartridge. up: how far above its slot the cartridge is, units (0: in it). */
const Machine: React.FC<{ place: Place; up?: (t: number) => number }> = ({ place, up = () => 0 }) => {
  const [machine, machineN, cart, cartN, lip, lipN] = STAGE_FILES.map((f) => useTex(() => flatTex(getImage(f)), [f])); // eslint-disable-line react-hooks/rules-of-hooks
  const [fall, touch] = React.useMemo(shadows, []);
  return (
    <>
      <Staged gloss={0.5} low="#382A20" lean={1.27} foot={place.y + 600 * place.k}>
        <Sprite tex={machine} faces={machineN} quad={box(place, 480, 20, 1600, 1149)} photo wrap={10} pose={() => ({ x: 0, y: 0 })} />
      </Staged>
      <Staged gloss={0.35} low="#A58B72" lift={-324 * place.k}>
        <Sprite tex={cart} faces={cartN} quad={box(place, 800, 30, 1380, 440)} photo wrap={10} pose={(t) => ({ x: 0, y: -up(t) * place.k })} />
      </Staged>
      <Staged gloss={0.5} low="#382A20" lean={1.27} foot={place.y + 600 * place.k}>
        <Sprite tex={lip} faces={lipN} quad={box(place, 800, 200, 1380, 520)} photo pose={() => ({ x: 0, y: 0 })} />
      </Staged>
      <Sprite
        tex={fall}
        quad={box(place, ...SHADOW)}
        pose={(t) => {
          const h = Math.min(1, up(t) / 230); // further off and fainter the higher the cartridge is
          return { x: FALL[0] * h * place.k, y: FALL[1] * h * place.k, o: (1 - h) ** 1.5 };
        }}
      />
      <Sprite tex={touch} quad={box(place, ...SHADOW)} pose={(t) => ({ x: 0, y: 0, o: Math.max(0, 1 - up(t) / 14) })} />
    </>
  );
};

const SONY = 94; // the light is on the name
const DOWN = 142; // "Nintendo": the cartridge comes
const CLICK = 233; // "together": it's in

const ease = { easing: Easing.inOut(Easing.cubic), extrapolateLeft: "clamp", extrapolateRight: "clamp" } as const;
const lampOf = (t: number): Lamp => {
  const k = [0, 44, SONY, SONY + 26, 188];
  const key = (v: number[]) => interpolate(t, k, v, ease);
  return { ...LAMP, at: [key([560, 560, 352, 352, 500]), key([470, 470, 1142, 1142, 1080]), key([-260, -260, -270, -270, 0])], wide: [key([1, 1, 0.5, 0.5, 2]), key([15.5, 15.5, 11, 11, 20])], power: LAMP.power * struck(t, 0) };
};
/** it comes down, stops over the slot for a moment, and goes in */
const upOf = (t: number) =>
  t < CLICK - 16 ? interpolate(t, [DOWN, CLICK - 20], [1270, 46], { easing: Easing.bezier(0.3, 0.25, 0.25, 1), extrapolateLeft: "clamp", extrapolateRight: "clamp" }) : interpolate(t, [CLICK - 16, CLICK], [46, 0], { easing: Easing.in(Easing.cubic), extrapolateRight: "clamp" });
/** the click goes through all of it */
const click = (t: number) => (t < CLICK ? 0 : 5 * Math.exp(-(t - CLICK) / 5) * Math.cos((t - CLICK) / 2.4));
/** the push, already going on the first frame: how much a layer grows by the end */
const push = (much: number) => (t: number) => ({ x: 540, y: 1060, s: 1 + (much * t) / 276 });
const Push: React.FC<{ much: number; children: React.ReactNode }> = ({ much, children }) => (
  <Group2 pose={push(much)}>
    <group position={[-540, -1060, 0]}>{children}</group>
  </Group2>
);

const scene: React.FC<GLProps> = () => (
  <Flat>
    <Sprite quad={[0, 0, 1080, 1920]} fill="#040302" pose={() => ({ x: 0, y: 0 })} />
    <Stage lamp={lampOf}>
      <Beam from={-900} to={-260} amount={0.06} gone={[700, 1500]} seed={2} />
      <Layer2 depth={0.4}>
        <Push much={0.02}>
          <Staged lift={-260} lean={-0.85} foot={220} face={[0.1, -0.62, 0.78]} spill={0.12}>
            <Slam2 text="1991" at={-60} y={610} size={690} color="#D9C7A8" drift={0} shadow={false} />
          </Staged>
        </Push>
      </Layer2>
      <Beam from={-260} to={-60} amount={0.06} gone={[700, 1500]} seed={5} />
      <Layer2 depth={1}>
        <Push much={0.05}>
          <Group2 pose={(t) => ({ x: 0, y: click(t) })}>
            <Machine place={STAND} up={upOf} />
          </Group2>
        </Push>
      </Layer2>
      <Beam from={0} to={500} amount={0.022} seed={9} />
    </Stage>
  </Flat>
);
export const MACHINE: GLSceneDef = { C: scene, seed: 0.4, open: "drift", assets: () => STAGE_FILES.map(preImage) };

/** The photo that tears: the machine under the same lamp, with SONY left of the frame's middle and the cartridge on it and to its
 *  right. img/psp/print.png is made from a still of this scene by itself (scripts/playstation-proof/prep.py print). */
const PRINT: Place = { k: 1.2, x: -690, y: 480 };
const onPrint = ([x, y, z]: [number, number, number]): [number, number, number] => {
  const k = PRINT.k / STAND.k;
  return [PRINT.x + k * (x - STAND.x), PRINT.y + k * (y - STAND.y), k * z];
};
const print: React.FC<GLProps> = () => (
  <Flat>
    <Sprite quad={[0, 0, 1080, 1920]} fill="#040302" pose={() => ({ x: 0, y: 0 })} />
    <Stage lamp={() => ({ ...LAMP, from: onPrint(LAMP.from), at: onPrint(LAMP.at) })}>
      <Beam from={-830} to={-60} amount={0.1} gone={[700, 1500]} seed={2} />
      <Machine place={PRINT} />
      <Beam from={0} to={460} amount={0.022} seed={9} />
    </Stage>
  </Flat>
);
export const PRINT_SHOT: GLSceneDef = { C: print, seed: 0.4, open: "cut", assets: () => STAGE_FILES.map(preImage) };
