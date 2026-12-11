import React, { useEffect, useMemo } from "react";
import { Easing, interpolate, staticFile } from "remotion";
import * as THREE from "three";
import { flatTex, getImage, preImage, useTex } from "../../gl/assets";
import { Flat, GLProps, GLSceneDef, useAnim, useOrder } from "../../gl/engine";
import { Group2, Sprite } from "../../gl/flat";
import { Beam, Lamp, Stage, Staged } from "../../gl/stage";

/**
 * Act 1, the show: the prototype on its table under a running monitor, seen past a press photographer's shoulder. Cut to on his flash; the camera
 * goes in past him and stops on the machine as "show" ends, and the lamp is cut.
 * Everything in it is photographed, in plates with room between them: the hall, the monitor, the table, the photographer, and another one behind him
 * (scripts/playstation-proof/prep.py booth press). Measured in px of the booth's photo at 1600 wide, z towards us.
 */
const IMG = (n: string) => staticFile(`img/psp/${n}.png`);
const PLATES = ["booth", "booth_n", "booth_back", "booth_back_n", "booth_screen", "press_hall"];

/** the camera: how far it is from the table, what it looks straight at, and where in the frame that is */
const CUT = 170; // the lamp is cut, as "show" ends
const LENS = 3600;
const FAR = [4190, 3396];
const EYE = [540, 800];
const cam = (t: number) => {
  const k = interpolate(t, [0, CUT - 8], [0, 1], { easing: Easing.bezier(0.25, 0.3, 0.35, 1), extrapolateLeft: "clamp", extrapolateRight: "clamp" });
  const hand = [7 * Math.sin(t / 23) + 4 * Math.sin(t / 9.3 + 1), 6 * Math.sin(t / 19 + 2) + 3 * Math.sin(t / 8.1)]; // it's held by hand
  return { d: FAR[0] + (FAR[1] - FAR[0]) * k - 0.35 * t, x: 800 + 35 * k + hand[0], y: 525 + hand[1] };
};
type P = [number, number, number];
const seen = (t: number, [x, y, z]: P) => {
  const c = cam(t);
  const s = LENS / Math.max(60, c.d - z);
  return { x: EYE[0] + (x - c.x) * s, y: EYE[1] + (y - c.y) * s, s };
};

// ---- light
/** his flash: the first one is the cut itself, the second goes off on "biggest". All of it for two frames of the film, and what's left of it in the next */
const FLASH = [0, 119];
const pop = (t: number, f: number) => (t < f ? 0 : Math.exp(-(t - f) / 2.6));
const flash = (t: number) => Math.min(1, FLASH.reduce((sum, f) => sum + (t < f ? 0 : t < f + 4 ? 1 - 0.07 * (t - f) : 0.42 * Math.exp(-(t - f - 4) / 1.7)), 0));
const cut = (t: number) => (t < CUT ? 1 : Math.max(0, 1 - (t - CUT) / 3));
const BULB: P = [820, -1150, 520];
const lampOf = (t: number): Lamp => {
  const [a, b] = [seen(t, BULB), seen(t, [860, 800, 0])];
  return { from: [a.x, a.y, BULB[2] * a.s], at: [b.x, b.y, 0], wide: [4, 17], power: 2.1 * cut(t), color: "#FFCF9C" };
};

// ---- the monitor
const GLASS = [425.625, 9.75, 449.375, 382.5];
const SCREEN_FS = /* glsl */ `
uniform sampler2D map; uniform float time; uniform float on; uniform float hit;
varying vec2 vUv;
void main() {
  // the game scrolls under its glass, and jumps when somebody is hit; the tube rolls, as it does on film
  vec2 p = (vUv - 0.5) * vec2(0.84, 0.94) + 0.5;
  p.x += 0.06 * sin(time * 1.1) + 0.02 * sin(time * 2.9 + 1.0);
  p.y += 0.012 * hit;
  vec3 c = texture2D(map, p).rgb;
  vec3 wide = textureLod(map, p, 5.0).rgb;
  c = mix(c, wide, 0.35);
  float roll = fract(vUv.y * 0.9 + time * 0.85);
  c *= 1.0 - 0.22 * smoothstep(0.0, 0.1, roll) * (1.0 - smoothstep(0.22, 0.4, roll));
  c = 1.0 - exp(-c * (2.5 + 1.1 * hit)) ;
  c = mix(vec3(dot(c, vec3(0.3, 0.59, 0.11))), c, 0.8) * vec3(0.94, 0.98, 1.04);
  float a = texture2D(map, vUv).a;
  gl_FragColor = vec4(c * on, a);
}`;
const HITS = [12, 40, 66, 74, 103, 131, 152];
const Screen: React.FC<{ tex: THREE.Texture }> = ({ tex }) => {
  const order = useOrder();
  const mat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: /* glsl */ `varying vec2 vUv; void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
        fragmentShader: SCREEN_FS,
        uniforms: { map: { value: tex }, time: { value: 0 }, on: { value: 1 }, hit: { value: 0 } },
        transparent: true,
        depthTest: false,
        depthWrite: false,
        side: THREE.DoubleSide,
      }),
    [tex],
  );
  useEffect(() => () => mat.dispose(), [mat]);
  useAnim((t) => {
    mat.uniforms.time.value = t / 60;
    mat.uniforms.on.value = cut(t);
    mat.uniforms.hit.value = HITS.reduce((sum, f) => sum + pop(t, f), 0);
  });
  return (
    <mesh material={mat} renderOrder={order} position={[GLASS[0] + GLASS[2] / 2, GLASS[1] + GLASS[3] / 2, 0]} frustumCulled={false}>
      <planeGeometry args={[GLASS[2], GLASS[3]]} />
    </mesh>
  );
};

// ---- the press
/** Who stands where: how far in front of the table, where his box's corner is on the first frame, and how wide it is. Round it his picture has EDGE of that. */
type Who = { name: string; z: number; x: number; y: number; w: number; edge: number; sway: number };
const HERO: Who = { name: "hero", z: 600, x: -190, y: 1102, w: 1040, edge: 40 / 1400, sway: 0.4 };
const SECOND: Who = { name: "second", z: 250, x: 650, y: 1200, w: 600, edge: 40 / 900, sway: 5.2 };
const PRESS = [SECOND, HERO];
const FILES = [...PLATES, ...PRESS.flatMap(({ name }) => [`press_${name}`, `press_${name}_n`])].map(IMG);

const stands = ({ z, x, y, sway }: Who, t: number) => {
  const c = cam(t);
  const first = cam(0);
  const q = Math.max(60, first.d - z) / Math.max(60, c.d - z);
  const s = LENS / Math.max(60, c.d - z);
  const own = [5 * Math.sin(t / 31 + sway), 4 * Math.sin(t / 22 + 2 * sway)]; // nobody stands still
  return { x: EYE[0] + (x - EYE[0]) * q - (c.x - first.x) * s + own[0] * q, y: EYE[1] + (y - EYE[1]) * q - (c.y - first.y) * s + own[1] * q, s: q };
};
/** what the lit table throws back at them: low, warm, from the machine's side. A flash comes back cold, and hard. */
const backOf = (t: number): Lamp => {
  const [x, y] = [seen(t, [820, 700, 0]).x, seen(t, [820, 700, 0]).y];
  const f = flash(t);
  return { from: [x, y, 300], at: [x, y + 500, 300], wide: [80, 89], power: 1.05 + 2.6 * f, color: `#${new THREE.Color("#FFB878").lerp(new THREE.Color("#E6EEFF"), f).getHexString()}` };
};
const Person: React.FC<{ who: Who }> = ({ who }) => {
  const [tex, faces] = ["", "_n"].map((v) => useTex(() => flatTex(getImage(IMG(`press_${who.name}${v}`))), [who.name])); // eslint-disable-line react-hooks/rules-of-hooks
  const image = getImage(IMG(`press_${who.name}`)) as HTMLImageElement;
  const w = who.w * (1 + 2 * who.edge);
  const e = who.w * who.edge;
  return <Sprite tex={tex} faces={faces} quad={[-e, -e, w, (w * image.naturalHeight) / image.naturalWidth]} pose={(t) => ({ ...stands(who, t), tint: cut(t) ** 0.45, show: t < CUT + 4 })} />;
};

/** his flashgun goes off: the light at its head, and what hangs of it in the air and in the lens. It falls off as light does. px round its middle */
const GUN = { at: [0.46, 0.052], size: 1900 };
const blast = () => {
  const n = 950;
  const c = document.createElement("canvas");
  c.width = c.height = n;
  const g = c.getContext("2d")!;
  const d = g.createImageData(n, n);
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++) {
      const [x, y] = [((i + 0.5) / n - 0.5) * GUN.size, ((j + 0.5) / n - 0.5) * GUN.size];
      const [u, v] = [x * 0.95 + y * 0.31, -x * 0.31 + y * 0.95]; // across its window, and along it
      const r = Math.hypot(u / 0.8, v / 1.2);
      const side = 1 + 0.45 * (u / (Math.hypot(u, v) + 20)); // it shines away from us, at the machine
      const edge = Math.max(0, 1 - Math.hypot(x, y) / (GUN.size / 2));
      const a = (1 - Math.exp((-12 * side) / (1 + (r / 42) ** 2.2))) * Math.min(1, 3 * edge) + 0.05 * edge ** 2;
      const k = Math.min(1, a * 1.4);
      d.data.set([190 + 44 * k, 212 + 33 * k, 255, 255 * Math.min(1, a)], 4 * (j * n + i));
    }
  g.putImageData(d, 0, 0);
  return c;
};

const soft = (stops: [number, string][], streak = 0) => {
  const c = document.createElement("canvas");
  c.width = c.height = 512;
  const g = c.getContext("2d")!;
  const put = (sx: number, sy: number) => {
    g.setTransform(sx, 0, 0, sy, 256, 256);
    const k = g.createRadialGradient(0, 0, 0, 0, 0, 256);
    for (const [o, col] of stops) k.addColorStop(o, col);
    g.fillStyle = k;
    g.fillRect(-256, -256, 512, 512);
  };
  put(1, 1);
  if (streak) put(1, 0.02);
  return c;
};

/** the table's edge keeps the light off them from the chest down */
const floor = () => {
  const c = document.createElement("canvas");
  [c.width, c.height] = [8, 960];
  const g = c.getContext("2d")!;
  const k = g.createLinearGradient(0, 0, 0, 960);
  for (let i = 0; i <= 20; i++) {
    const p = i / 20;
    k.addColorStop((1400 + 320 * p) / 1920, `rgba(4,3,2,${p * p * (3 - 2 * p)})`);
  }
  g.fillStyle = k;
  g.fillRect(0, 0, 8, 960);
  return c;
};

const LIT: [number, number, number] = [0, 0, -1]; // turned away from the lamp: it shows as it's painted
const scene: React.FC<GLProps> = () => {
  const [booth, boothN, back, backN, screen, hall] = PLATES.map((f) => useTex(() => flatTex(getImage(IMG(f))), [f])); // eslint-disable-line react-hooks/rules-of-hooks
  const gun = useTex(() => flatTex(blast()), []);
  const glow = useTex(() => flatTex(soft([[0, "rgba(196,214,255,0.42)"], [0.35, "rgba(180,204,255,0.16)"], [1, "rgba(170,196,255,0)"]])), []);
  const dark = useTex(() => flatTex(floor()), []);
  const on = (t: number) => t < CUT + 4;
  /** the table and what's behind it as his flash lights them, over what the lamp makes of them */
  const gunAt = (t: number) => {
    const p = stands(HERO, t);
    return [p.x + GUN.at[0] * HERO.w * p.s, p.y + GUN.at[1] * HERO.w * p.s];
  };
  const gunOf = (t: number): Lamp => {
    const [x, y] = gunAt(t);
    const m = seen(t, [860, 620, 0]);
    return { from: [x, y - 260, 1150], at: [m.x, m.y, 0], wide: [80, 89], power: 3.2 * flash(t), color: "#E9F0FF" };
  };
  const hit = (t: number) => ({ o: flash(t), show: on(t) && flash(t) > 0.01 });
  return (
    <Flat>
      <Sprite quad={[0, 0, 1080, 1920]} fill="#040302" pose={() => ({ x: 0, y: 0 })} />
      <Stage lamp={lampOf} low={1}>
        <Staged face={LIT}>
          <Sprite tex={hall} quad={[-3300, -1075, 6600, 2150]} pose={(t) => ({ ...seen(t, [900, 250, -5200]), o: 0.15 * cut(t), show: on(t) })} />
        </Staged>
        <Beam from={-420} to={0} amount={0.1} gone={[1000, 1330]} seed={4} />
        <Stage lamp={gunOf}>
          <Beam from={-420} to={0} amount={0.16} gone={[1000, 1330]} seed={4} />
        </Stage>
        <Staged low="#15110E" gloss={0.2}>
          <Sprite tex={back} faces={backN} quad={[40, -4, 1400, 1184]} origin={[0, 0]} photo pose={(t) => ({ ...seen(t, [0, 0, -120]), s: seen(t, [0, 0, -120]).s, show: on(t) })} />
        </Staged>
        <Stage lamp={gunOf}>
          <Staged low="#15110E" spill={1}>
            <Sprite tex={back} faces={backN} quad={[40, -4, 1400, 1184]} origin={[0, 0]} photo pose={(t) => ({ ...seen(t, [0, 0, -120]), ...hit(t) })} />
          </Staged>
        </Stage>
        <Group2 pose={(t) => ({ ...seen(t, [0, 0, -120]), show: on(t) })}>
          <Screen tex={screen!} />
        </Group2>
        <Staged face={LIT}>
          <Sprite tex={glow} quad={[-620, -560, 1240, 1120]} pose={(t) => ({ ...seen(t, [650, 200, -120]), o: 0.5 * cut(t), show: on(t) })} />
        </Staged>
        <Staged low="#15110E" gloss={0.3} lean={1.2} foot={1000}>
          <Sprite tex={booth} faces={boothN} quad={[40, -4, 1400, 1184]} origin={[0, 0]} photo pose={(t) => ({ ...seen(t, [0, 0, 0]), show: on(t) })} />
        </Staged>
        <Stage lamp={gunOf}>
          <Staged low="#15110E" gloss={0.3} spill={1} lean={1.2} foot={1000}>
            <Sprite tex={booth} faces={boothN} quad={[40, -4, 1400, 1184]} origin={[0, 0]} photo pose={(t) => ({ ...seen(t, [0, 0, 0]), ...hit(t) })} />
          </Staged>
        </Stage>
        <Beam from={0} to={420} amount={0.03} gone={[1050, 1400]} seed={11} />
        <Stage lamp={backOf}>
          <Staged low="#4E3A25" gloss={0.25} spill={1}>
            {PRESS.map((who) => (
              <Person key={who.name} who={who} />
            ))}
          </Staged>
        </Stage>
        <Staged face={LIT}>
          <Sprite tex={dark} quad={[0, 0, 1080, 1920]} pose={(t) => ({ x: 0, y: stands({ ...HERO, sway: 0 }, t).y - HERO.y })} />
          <Sprite quad={[0, 0, 1080, 1920]} fill="#040302" pose={(t) => ({ x: 0, y: 1919 + stands({ ...HERO, sway: 0 }, t).y - HERO.y })} />
        </Staged>
      </Stage>
      <Sprite tex={gun} quad={[-GUN.size / 2, -GUN.size / 2, GUN.size, GUN.size]} pose={(t) => ({ x: gunAt(t)[0], y: gunAt(t)[1], s: stands(HERO, t).s, ...hit(t) })} />
    </Flat>
  );
};
export const BOOTH: GLSceneDef = { C: scene, seed: 1.3, open: "cut", assets: () => FILES.map(preImage) };
