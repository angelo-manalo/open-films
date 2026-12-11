import React, { useEffect, useMemo } from "react";
import { random } from "remotion";
import * as THREE from "three";
import { useAnim } from "../../gl/engine";
import { V3 } from "./lights";
import { HEAD, img, useNight, useNightMat, usePic } from "./night";

/**
 * A house made of one of the film's papers, glued on card, its windows cut out with a knife between the typed lines. Behind the cuts there's
 * tracing paper with a light behind it, so a window has an edge with a thickness, and what's in it moves against it as we go by.
 * Windows are counted from the ground up, left to right as we look at the front.
 */
export const FLOOR = 250;
export const BAY = 300;
/** how much of a bay and a floor its window is: left, low, right, top */
export const CUT: [number, number, number, number] = [0.16, 0.24, 0.84, 0.76];

const WALL_FS = /* glsl */ `
${HEAD}
uniform sampler2D map; uniform sampler2D on; uniform vec2 cells; uniform vec2 face; uniform vec4 hole; uniform float base; uniform float flip; uniform float blind; uniform float names; uniform vec3 paper;
vec3 glowOf(vec2 q, vec2 h, vec4 w) { // the tracing paper: q px from the window's middle
  float s = w.b;
  vec3 warm = vec3(1.0, 0.52, 0.17); vec3 tv = vec3(0.07, 0.22, 1.0);
  vec3 c = mix(warm, tv, w.g);
  vec2 at = vec2((rnd(s * 31.0) - 0.5) * 1.1, -0.35) * h; // where the light stands behind it
  float d = length((q - at) / vec2(h.x, 1.2 * h.y));
  float b = 0.42 + 1.05 * exp(-1.7 * d * d);
  c = mix(c, mix(vec3(1.0, 0.86, 0.62), vec3(0.62, 0.78, 1.15), w.g) * mix(0.75, 0.62, w.g), 0.55 * exp(-3.0 * d * d));
  // curtains, pulled more or less
  float open = 0.35 + 0.65 * rnd(s * 17.0);
  float edge = abs(q.x / h.x);
  float cloth = smoothstep(open - 0.04, open + 0.04, edge) * step(open, 0.93);
  float fold = 0.5 + 0.5 * sin(q.x * (0.22 + 0.1 * rnd(s * 5.0)) + 2.0 * rnd(s));
  b *= mix(1.0, 0.34 + 0.3 * fold, cloth);
  b *= 1.0 - 0.3 * rnd(s * 3.0) * smoothstep(0.2, 1.0, q.y / h.y); // the room's ceiling is darker
  b *= 0.94 + 0.12 * vnoise(q * 0.11 + 50.0 * s); // fibres
  return c * b * w.r;
}
void main() {
  vec2 px = vUv * face;
  // who signed it, at its foot: bare paper until we come for it
  float foot = smoothstep(424.0, 434.0, px.y) * smoothstep(650.0, 640.0, px.y) * (1.0 - names);
  vec4 m = mix(texture2D(map, vUv), texture2D(map, vUv - vec2(0.0, 224.0 / face.y)), foot);
  vec3 n = normalize(vN); vec3 v = normalize(eye - vP);
  // glued by hand: it isn't quite flat
  vec3 ax = normalize(vec3(-n.y, n.x, 0.0)); // to its right, as we look at it
  float b0 = vnoise(px / 330.0) + 0.5 * vnoise(px / 120.0 + 5.0), bx = vnoise((px + vec2(8.0, 0.0)) / 330.0) + 0.5 * vnoise((px + vec2(8.0, 0.0)) / 120.0 + 5.0), by = vnoise((px + vec2(0.0, 8.0)) / 330.0) + 0.5 * vnoise((px + vec2(0.0, 8.0)) / 120.0 + 5.0);
  if (abs(n.z) < 0.5) n = normalize(n - 3.2 * ((bx - b0) * ax + vec3(0.0, 0.0, by - b0)));
  vec2 cell = vec2(face.x / cells.x, ${FLOOR.toFixed(1)});
  vec2 g = vec2(px.x, px.y - base) / cell;
  vec2 id = floor(g);
  float in_ = step(0.0, id.x) * step(id.x, cells.x - 0.5) * step(0.0, id.y) * step(id.y, cells.y - 0.5) * (1.0 - blind);
  vec4 w = texture2D(on, (vec2(mix(id.x, cells.x - 1.0 - id.x, flip), id.y) + 0.5) / cells);
  // no two cuts are the same
  float s = w.b;
  vec2 mid = 0.5 * (hole.xy + hole.zw) * cell + 5.0 * (vec2(rnd(s * 7.1), rnd(s * 9.7)) - 0.5);
  vec2 h = 0.5 * (hole.zw - hole.xy) * cell * (1.0 + 0.05 * (vec2(rnd(s * 4.3), rnd(s * 6.9)) - 0.5));
  vec2 q = fract(g) * cell - mid;
  float a = 0.018 * (rnd(s * 13.0) - 0.5);
  q = vec2(q.x + a * q.y, q.y - a * q.x);
  vec2 wob = 1.3 * (vec2(vnoise(vec2(q.y * 0.06, s * 91.0)), vnoise(vec2(q.x * 0.06, s * 57.0))) - 0.5);
  vec2 e = abs(q + wob) - h;
  float d = max(e.x, e.y);
  float bar = 5.0 - abs(q.x + 8.0 * (rnd(s * 2.2) - 0.5)); // the strip that's left standing in its middle
  d = max(d, bar);
  float aa = max(fwidth(px.x), fwidth(px.y)) * 0.7 + 0.2;
  float cutK = in_ * (1.0 - smoothstep(-aa, aa, d));
  vec3 col = m.rgb * tint * (1.0 - 0.62 * exp(-max(vP.z, 0.0) / 11.0) - 0.22 * exp(-max(vP.z, 0.0) / 70.0)); // dark where it stands
  Lit l = lights(vP, n, 0.0);
  vec3 o = col * (l.key + l.amb + l.win);
  // what comes through the card round a lit window
  vec3 tone = mix(vec3(1.0, 0.5, 0.2), vec3(0.2, 0.4, 1.0), w.g) * w.r;
  o += in_ * col * tone * 0.12 * exp(-max(d, 0.0) / 26.0) * (1.0 - smoothstep(4.0, 46.0, d));
  // and through the cut: the card's own edge first, then the paper behind
  vec3 vl = vec3(dot(v, ax), v.z, max(dot(v, n), 0.12));
  vec2 q1 = q - vl.xy / vl.z * 9.0; // where we look through the back of the card
  vec2 e1 = abs(q1) - h;
  float deep = max(max(e1.x, e1.y), 5.0 - abs(q1.x + 8.0 * (rnd(s * 2.2) - 0.5)));
  float rim = smoothstep(-aa, aa, deep);
  vec3 back = glowOf(q - vl.xy / vl.z * 34.0, h, w);
  vec3 side = paper * (0.5 * tone + 0.6 * (l.key + l.amb + l.win));
  float shut = step(0.35 + 0.65 * rnd(s * 17.0), abs(q.x / h.x)); // curtains, in the dark
  vec3 dead = vec3(0.030, 0.032, 0.038) * (1.0 + 1.6 * shut * (0.6 + 0.4 * sin(q.x * 0.3))) * (l.key + l.amb + l.win); // tracing paper with nothing behind it
  vec3 open = mix(back + dead, side, rim);
  o = mix(o, open, cutK);
  put(o, 1.0);
}`;
/** Card without windows: a roof, a side that's only paper */
const face = (o: V3, ax: V3, up: V3, w: number, h: number, n: V3) => {
  const at = (a: number, b: number) => [o[0] + a * w * ax[0] + b * h * up[0], o[1] + a * w * ax[1] + b * h * up[1], o[2] + a * w * ax[2] + b * h * up[2]];
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute([...at(0, 0), ...at(1, 0), ...at(1, 1), ...at(0, 1)], 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute([...n, ...n, ...n, ...n], 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute([0, 0, 1, 0, 1, 1, 0, 1], 2));
  g.setIndex([0, 1, 2, 0, 2, 3]);
  return g;
};

/** the front's card, and how far it stands out over the sides */
const [CARD, LIP] = [16, 9];
const slab = (x: number, y: number, z: number, w: number, d: number, t: number) => [
  face([x, y, z], [1, 0, 0], [0, 0, 1], w, t, [0, -1, 0]),
  face([x + w, y, z], [0, 1, 0], [0, 0, 1], d, t, [1, 0, 0]),
  face([x, y + d, z], [0, -1, 0], [0, 0, 1], d, t, [-1, 0, 0]),
  face([x, y, z + t], [1, 0, 0], [0, 1, 0], w, d, [0, 0, 1]),
  face([x, y, z], [1, 0, 0], [0, 1, 0], w, d, [0, 0, -1]),
];
const EDGE_FS = /* glsl */ `
${HEAD}
void main() { // card, cut through: pale, in layers
  Lit l = lights(vP, normalize(vN), 0.1);
  put(vec3(0.66, 0.63, 0.56) * (0.9 + 0.14 * vnoise(vec2(dot(vP.xy, vec2(0.5)), vP.z) * 0.12)) * (l.key + l.amb + l.win), 1.0);
}`;

/** light(i, t): how bright window i is; hue: 0 lamplight, 1 a television */
export type HouseProps = { id: string; x: number; y: number; bays: number; floors: number; deep: number; base: number; front: string; side: string; light: (i: number, t: number) => number; hue: (i: number) => number; order?: number; /** how much of the names at its foot is there */ names?: (t: number) => number };
export const high = (p: { floors: number; base: number }) => p.floors * FLOOR + p.base + 230;
export const House: React.FC<HouseProps> = ({ id, x, y, bays, floors, deep, base, front, side, light, hue, order = 2, names }) => {
  const [w, h] = [bays * BAY, high({ floors, base })];
  const maps = [usePic(front), usePic(side), usePic(side)];
  const on = useMemo(() => {
    const d = new Float32Array(bays * floors * 4);
    for (let i = 0; i < bays * floors; i++) d.set([0, hue(i), 0.05 + 0.9 * random(`${id}-w${i}`), 0], 4 * i);
    const t = new THREE.DataTexture(d, bays, floors, THREE.RGBAFormat, THREE.FloatType);
    t.minFilter = t.magFilter = THREE.NearestFilter;
    t.needsUpdate = true;
    return t;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id]);
  useEffect(() => () => on.dispose(), [on]);
  const own = (map: THREE.Texture, wide: number, flip: number, blind: number) => ({
    map: { value: map }, on: { value: on }, cells: { value: new THREE.Vector2(bays, floors) }, face: { value: new THREE.Vector2(wide, h) }, hole: { value: new THREE.Vector4(...CUT) }, base: { value: base }, flip: { value: flip }, blind: { value: blind }, names: { value: 1 }, paper: { value: new THREE.Color(0.8, 0.76, 0.68) },
  }); // prettier-ignore
  const mats = [
    useNightMat({ fs: WALL_FS, solid: true, own: own(maps[0], w, 0, 0) }),
    useNightMat({ fs: WALL_FS, solid: true, own: own(maps[1], w, 1, 0) }),
    useNightMat({ fs: WALL_FS, solid: true, own: own(maps[2], deep, 0, 1) }),
    useNightMat({ fs: WALL_FS, solid: true, own: { ...own(maps[2], deep, 0, 1), tint: { value: new THREE.Color(0.6, 0.6, 0.6) } } }),
    useNightMat({ fs: EDGE_FS, solid: true, own: {} }),
  ];
  const geo = useMemo(
    () => [
      face([x - LIP, y - CARD, 0], [1, 0, 0], [0, 0, 1], w + 2 * LIP, h, [0, -1, 0]),
      face([x + w, y + deep, 0], [-1, 0, 0], [0, 0, 1], w, h, [0, 1, 0]),
      face([x + w, y, 0], [0, 1, 0], [0, 0, 1], deep, h, [1, 0, 0]),
      face([x, y + deep, 0], [0, -1, 0], [0, 0, 1], deep, h, [-1, 0, 0]),
      face([x, y, h], [1, 0, 0], [0, 1, 0], w, deep, [0, 0, 1]),
      face([x - LIP, y, 0], [0, -1, 0], [0, 0, 1], CARD, h, [-1, 0, 0]), // the front card's edges
      face([x + w + LIP, y - CARD, 0], [0, 1, 0], [0, 0, 1], CARD, h, [1, 0, 0]),
      ...slab(x - 44, y - 52, h, w + 88, deep + 90, 26), // and the roof's, a bigger card laid on top
    ],
    [x, y, w, h, deep],
  );
  useEffect(() => () => geo.forEach((g) => g.dispose()), [geo]);
  useAnim((t) => {
    const d = on.image.data as Float32Array;
    for (let i = 0; i < bays * floors; i++) d[4 * i] = light(i, t);
    on.needsUpdate = true;
    if (names) mats[0].uniforms.names.value = names(t);
  });
  return (
    <>
      {[0, 1, 2, 2, 3, 4, 4, 4, 4, 4, 4, 4].map((m, i) => (
        <mesh key={i} geometry={geo[i]} material={mats[m]} renderOrder={order} frustumCulled={false} />
      ))}
    </>
  );
};

/** Letters cut from thick card, standing on a roof on two rails, lit from their own foot. lit: 0 to 1 */
const LETTER_FS = /* glsl */ `
${HEAD}
uniform sampler2D map; uniform float lit; uniform vec3 color; uniform float front; uniform vec2 size; uniform float rim;
void main() {
  float a = texture2D(map, vUv).a;
  float fw = clamp(fwidth(a), 0.02, 0.5);
  a = mix(smoothstep(0.5 - fw, 0.5 + fw, a), step(0.5, a), step(0.5, mode));
  if (a < 0.02) discard;
  vec3 v = normalize(eye - vP); vec3 n = normalize(vN);
  if (dot(n, v) < 0.0) n = -n;
  vec3 base = mix(vec3(0.10, 0.10, 0.11), vec3(0.62, 0.6, 0.55), front) * (0.93 + 0.1 * vnoise(vUv * size * 0.2));
  Lit l = lights(vP, n, 0.1);
  float foot = 0.55 + 0.75 * exp(-2.2 * vUv.y);
  vec3 o = base * (l.key + l.amb + l.win) + color * lit * mix(0.3, 1.0, front) * foot * (0.93 + 0.09 * vnoise(vUv * size * 0.05));
  // an edge to hold it off the night: caught by light along its top and left, in its own shadow along its bottom and right
  vec2 e = vec2(11.0) / size;
  float caught = (1.0 - smoothstep(0.3, 0.7, texture2D(map, vUv + vec2(-e.x, e.y)).a)) * rim * front;
  float under = (1.0 - smoothstep(0.3, 0.7, texture2D(map, vUv + vec2(e.x, -e.y)).a)) * rim * front * (1.0 - caught);
  o = o * (1.0 - 0.5 * under) + color * lit * 0.6 * caught;
  put(o, a);
}`;
const ROD_FS = /* glsl */ `
${HEAD}
void main() { Lit l = lights(vP, normalize(vN), 0.2); put(vec3(0.16) * (l.key + l.amb + l.win), 1.0); }`;
export const Sign: React.FC<{ src: string; x: number; y: number; z: number; w: number; h: number; thick?: number; stand?: number; color: V3; lit: (t: number) => number; order?: number; /** nothing but the night is behind it */ sky?: boolean }> = ({ src, x, y, z, w, h, thick = 46, stand = 70, color, lit, order = 3, sky = false }) => {
  const map = usePic(src);
  const own = (front: number) => ({ map: { value: map }, lit: { value: 0 }, color: { value: new THREE.Color(...color) }, front: { value: front }, size: { value: new THREE.Vector2(w, h) }, rim: { value: sky ? 1 : 0 } });
  const mats = [useNightMat({ fs: LETTER_FS, own: own(0) }), useNightMat({ fs: LETTER_FS, own: own(1) })];
  const rod = useNightMat({ fs: ROD_FS, solid: true, own: {} });
  useAnim((t) => mats.forEach((m) => (m.uniforms.lit.value = lit(t))));
  // the lens blurs the night behind it, and would smear the letters into it: round them the night is as near as they are
  const { u } = useNight();
  const near = useMemo(() => new THREE.ShaderMaterial({ vertexShader: "void main() { gl_Position = projectionMatrix * viewMatrix * modelMatrix * vec4(position, 1.0); }", fragmentShader: "uniform float mode; void main() { if (mode > 0.5) discard; gl_FragColor = vec4(0.0); }", uniforms: { mode: u.mode }, transparent: true, colorWrite: false, side: THREE.DoubleSide }), [u]);
  useEffect(() => () => near.dispose(), [near]);
  const N = 12;
  const legs = Math.round(w / 300);
  return (
    <group position={[x, y, z + stand]}>
      {sky && (
        <mesh material={near} position={[0, thick + 46, h / 2 + 40]} rotation={[Math.PI / 2, 0, 0]} renderOrder={order - 0.5} frustumCulled={false}>
          <planeGeometry args={[w * 1.3, h + 220]} />
        </mesh>
      )}
      {Array.from({ length: N }, (_, i) => (
        <mesh key={i} material={mats[i === N - 1 ? 1 : 0]} position={[0, (thick * (N - 1 - i)) / (N - 1), h / 2]} rotation={[Math.PI / 2, 0, 0]} renderOrder={order + 0.01 * i} frustumCulled={false}>
          <planeGeometry args={[w, h]} />
        </mesh>
      ))}
      {[0.12 * h, 0.8 * h].map((up, i) => (
        <mesh key={i} material={rod} position={[0, thick + 10, up]} renderOrder={order - 0.1}>
          <boxGeometry args={[w * 0.98, 12, 12]} />
        </mesh>
      ))}
      {Array.from({ length: legs + 1 }, (_, i) => (
        <mesh key={i} material={rod} position={[(i / legs - 0.5) * 0.94 * w, thick + 22, (0.86 * h - stand) / 2]} renderOrder={order - 0.2}>
          <boxGeometry args={[12, 12, 0.86 * h + stand]} />
        </mesh>
      ))}
    </group>
  );
};
export const HOUSE_FILES = ["n_front.jpg", "n_side.jpg", "t_front.jpg", "t_side.jpg", "sign33.png", "sign100.png"].map(img);
