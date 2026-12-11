import React, { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { useAnim } from "../../gl/engine";
import { DEG, HEAD, img, useNightMat, usePic } from "./night";
import SOLIDS from "./solids.json";

/**
 * The two machines, as solid as they were: a box with round corners, and every point of it shows the px at which its photograph saw it
 * (scripts/playstation-rival/prep.py, solids). So it stands on what it stands on, throws its own shadow, and we may look from lower down than the photographer.
 * Its numbers are mm: x along its front, y back, z up.
 */
type Kind = keyof typeof SOLIDS;
const SKIN_FS = /* glsl */ `
${HEAD}
uniform sampler2D map; uniform vec3 rowX; uniform vec3 rowY; uniform vec3 rowW; uniform vec3 last; uniform vec2 px;
void main() {
  vec3 q = vec3(dot(rowX, vO) + last.x, dot(rowY, vO) + last.y, dot(rowW, vO) + last.z);
  vec2 uv = q.xy / q.z / px;
  vec3 c = texture2D(map, vec2(uv.x, 1.0 - uv.y)).rgb * tint;
  vec3 n = normalize(vN); vec3 v = normalize(eye - vP);
  Lit l = lights(vP, n, 0.04);
  vec3 o = c * (l.key + l.amb + l.win) + gloss * glints(vP, n, v, shine, l);
  o *= mix(0.45, 1.0, smoothstep(0.0, 5.0, vO.z)); // its last mm go under it
  put(o, 1.0);
}`;

/** A slab with round upright corners and a soft upper edge; top: how high it is there, x from 0 to 1 */
const slab = (x0: number, x1: number, y0: number, y1: number, z0: number, z1: number, r: number, b: number, top = (_: number) => 0) => {
  const P: number[] = [];
  const N: number[] = [];
  const I: number[] = [];
  const rim: [number, number, number, number][] = []; // x, y and which way it looks
  const side = (ax: number, ay: number, bx: number, by: number, n: number) => {
    const l = Math.hypot(bx - ax, by - ay);
    for (let i = 0; i <= n; i++) rim.push([ax + ((bx - ax) * i) / n, ay + ((by - ay) * i) / n, (by - ay) / l, -(bx - ax) / l]);
  };
  const corner = (cx: number, cy: number, from: number) => {
    for (let i = 1; i < 8; i++) { const a = (from + (90 * i) / 8) * DEG; rim.push([cx + r * Math.cos(a), cy + r * Math.sin(a), Math.cos(a), Math.sin(a)]); } // prettier-ignore
  };
  side(x0 + r, y0, x1 - r, y0, 24);
  corner(x1 - r, y0 + r, -90);
  side(x1, y0 + r, x1, y1 - r, 4);
  corner(x1 - r, y1 - r, 0);
  side(x1 - r, y1, x0 + r, y1, 24);
  corner(x0 + r, y1 - r, 90);
  side(x0, y1 - r, x0, y0 + r, 4);
  corner(x0 + r, y0 + r, 180);
  const up = (x: number) => top((x - x0) / (x1 - x0));
  // z, how far in, and how much it looks up
  const rings: [number, number, number][] = [[z0, 0, 0], [z1 - b, 0, 0], ...[1, 2, 3, 4].map((i): [number, number, number] => { const a = (90 * i * DEG) / 4; return [z1 - b + b * Math.sin(a), b * (1 - Math.cos(a)), a]; })]; // prettier-ignore
  const n = rim.length;
  for (const [z, d, a] of rings)
    for (const [x, y, nx, ny] of rim) {
      P.push(x - nx * d, y - ny * d, z + (z > z0 ? up(x) : 0));
      N.push(nx * Math.cos(a), ny * Math.cos(a), Math.sin(a));
    }
  for (let k = 0; k < rings.length - 1; k++)
    for (let i = 0; i < n; i++) {
      const [a, b_, c, d] = [k * n + i, k * n + ((i + 1) % n), (k + 1) * n + i, (k + 1) * n + ((i + 1) % n)];
      I.push(a, b_, d, a, d, c);
    }
  // its top
  const o = P.length / 3;
  const last = (rings.length - 1) * n;
  for (let i = 0; i < n; i++) { P.push(P[3 * (last + i)], P[3 * (last + i) + 1], P[3 * (last + i) + 2]); N.push(0, 0, 1); } // prettier-ignore
  for (const t of THREE.ShapeUtils.triangulateShape(rim.map(([x, y, nx, ny]) => new THREE.Vector2(x - nx * b, y - ny * b)), [])) I.push(o + t[0], o + t[1], o + t[2]);
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(P, 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute(N, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(new Float32Array((P.length / 3) * 2), 2));
  g.setIndex(I);
  return g;
};

/** at: where its middle stands, and how high that is; turn: how far its right end is nearer to us, degrees; k: table px to the mm */
export const Machine: React.FC<{ kind: Kind; at: [number, number, number]; turn: number; k: number; tint?: number; gloss?: number; shine?: number; order?: number; show?: (t: number) => boolean }> = ({ kind, at, turn, k, tint = 1, gloss = 0.05, shine = 30, order = 8, show }) => {
  const m = SOLIDS[kind];
  const [w, d, h] = m.size;
  const map = usePic(img(`${kind}_skin.jpg`));
  const row = (i: number) => new THREE.Vector3(m.P[i][0], m.P[i][1], m.P[i][2]);
  const mat = useNightMat({
    fs: SKIN_FS,
    solid: true,
    own: { map: { value: map }, rowX: { value: row(0) }, rowY: { value: row(1) }, rowW: { value: row(2) }, last: { value: new THREE.Vector3(m.P[0][3], m.P[1][3], m.P[2][3]) }, px: { value: new THREE.Vector2(m.px[0], m.px[1]) }, tint: { value: new THREE.Color(tint, tint, tint) }, gloss: { value: gloss }, shine: { value: shine } },
  });
  const geo = useMemo(() => {
    const g = [slab(0, w, 0, d, 0, h, m.r, kind === "ps" ? 3 : 9)];
    if ("cart" in m) {
      const [x0, x1, y0, y1, up] = m.cart;
      g.push(slab(x0, x1, y0, y1, h - 3, h + up, 2.5, 2, (u) => 7 * (1 - (2 * u - 1) ** 2) - 3));
    }
    return g;
  }, [m, w, d, h, kind]);
  useEffect(() => () => geo.forEach((g) => g.dispose()), [geo]);
  const g = useRef<THREE.Group>(null);
  useAnim((t) => void (g.current!.visible = show ? show(t) : true));
  return (
    <group ref={g} position={at} rotation={[0, 0, -turn * DEG]} scale={k}>
      {geo.map((q, i) => (
        <mesh key={i} geometry={q} position={[-w / 2, -d / 2, 0]} material={mat} renderOrder={order + 0.01 * i} frustumCulled={false} />
      ))}
    </group>
  );
};
export const SOLID_FILES = (Object.keys(SOLIDS) as Kind[]).map((n) => img(`${n}_skin.jpg`));
