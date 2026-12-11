import React, { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { toCreasedNormals } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { useAnim } from "../../gl/engine";
import { HEAD, img, useNightMat, usePic } from "./night";

/**
 * A Nintendo 64 cartridge: its own photograph, flattened, on a body of its own shape (prep.py, cart). Two shells, so it can be opened. 10 px a mm.
 */
export const MM = 10;
export const HIGH = 19 * MM;
const [PX, PY, OX, OY] = [132, 100, -66, 88]; // the pictures' size and their left top corner, mm
const MIDX = 2.4; // its middle, as the photograph has it
// its outline, mm: bottom left corner first, round to the right
const LINE: [number, number][] = [[-50, 0], [-47, 0], [-30, 0], [30, 0], [52, 0], [55, 0], [57.2, 2.2], [57.3, 53], [56, 58.2], [52.5, 61.8], [47, 64.8], [33, 69.8], [17, 73], [1, 74], [-15, 73.1], [-31, 70.2], [-45, 65.2], [-49.6, 62.6], [-52.2, 58], [-52.6, 2.2]]; // prettier-ignore
const BEV = 1.5;

const BODY_FS = /* glsl */ `
${HEAD}
uniform sampler2D map; uniform sampler2D edge; uniform float seed; uniform sampler2D tape; uniform float row; uniform float gap; varying vec3 vLn;
void main() {
  vec3 n = normalize(vN); vec3 v = normalize(eye - vP);
  vec2 mm = vO.xy; // the body's own, mm
  float flat_ = smoothstep(0.55, 0.85, abs(vLn.z));
  vec3 face = texture2D(map, vec2((mm.x - ${OX.toFixed(1)}) / ${PX.toFixed(1)}, 1.0 - (${OY.toFixed(1)} - mm.y) / ${PY.toFixed(1)})).rgb;
  // round its sides: the contacts where they are, and everywhere the line between the two shells
  float front = step(0.5, -vLn.y) * step(mm.y, 3.0);
  vec2 e = vec2((front > 0.5 ? mm.x - 2.4 : 48.0 + 0.12 * mm.x + 0.05 * mm.y) + 66.0, 19.0 - vO.z);
  if (front > 0.5 && fract(seed * 7.31) > 0.5) e.x = 2.0 * 66.0 - e.x; // no two have their teeth in the same places
  vec3 side = texture2D(edge, vec2(e.x / ${PX.toFixed(1)}, 1.0 - e.y / 19.0)).rgb;
  float slot = front * smoothstep(34.6, 34.2, abs(mm.x - 2.4)) * smoothstep(4.4, 4.8, vO.z) * smoothstep(15.2, 14.8, vO.z);
  side = mix(side, min(side, vec3(0.20, 0.17, 0.12)) * (0.55 + 0.6 * fract(seed * 3.7)), slot * smoothstep(0.35, 0.5, fract(seed * 13.7 + 0.17 * floor((mm.x + 40.0) / 17.0))));
  side = mix(side, vec3(0.012), gap * front * smoothstep(34.6, 34.2, abs(mm.x - 2.4)) * smoothstep(4.4, 4.8, vO.z)); // opened: its contacts are on the board, and that's seen from above
  vec3 col = mix(side, face, flat_) * tint * (0.97 + 0.06 * seed);
  // a strip of paper on its round end, not quite straight
  vec2 at = vec2(2.4 + 5.0 * (seed - 0.5) - mm.x, vO.z - 9.5 + (seed - 0.5) * 0.03 * (mm.x - 2.4));
  vec2 half_ = vec2(35.0, 5.47) - 0.10 * vec2(vnoise(vec2(at.y * 2.0, seed * 60.0)), vnoise(vec2(at.x * 1.5, seed * 90.0)));
  vec2 off = abs(at) - half_; float out_ = max(off.x, off.y);
  float has = step(0.0, row) * step(50.0, mm.y) * (1.0 - flat_);
  float fw = fwidth(out_) + 0.02;
  col *= 1.0 - 0.45 * has * exp(-max(out_, 0.0) * 2.2);
  col = mix(col, texture2D(tape, vec2(at.x / 70.0 + 0.5, (4.0 - row + clamp(at.y / 10.94 + 0.5, 0.01, 0.99)) / 5.0)).rgb * vec3(0.63, 0.61, 0.555), has * smoothstep(fw, -fw, out_));
  // a skin like a fine file's
  vec3 m = normalize(n + 0.05 * (vec3(vnoise(mm * 9.0 + vO.z * 9.0), vnoise(mm * 9.0 + 4.0 + vO.z * 9.0), vnoise(mm * 9.0 + 8.0)) - 0.5));
  Lit l = lights(vP, m, 0.04);
  vec3 o = col * (l.key + l.amb + l.win + vec3(0.034, 0.038, 0.036)) + 0.07 * glints(vP, m, v, 22.0, l);
  put(o, 1.0);
}`;
const BODY_VS = /* glsl */ `
varying vec2 vUv; varying vec3 vP; varying vec3 vN; varying vec3 vO; varying vec3 vLn;
void main() { vUv = uv; vO = position; vLn = normal; vec4 w = modelMatrix * vec4(position, 1.0); vP = w.xyz; vN = mat3(modelMatrix) * normal; gl_Position = projectionMatrix * viewMatrix * w; }`;

/** at: its middle on what it lies on; turn: round (degrees), tip and roll: over (degrees); open: the upper shell, as a pose of its own */
export type CartPose = { at: [number, number, number]; turn: number; tip?: number; roll?: number; show: boolean; lid?: { at: [number, number, number]; tip: number; roll: number; turn: number } };
const D = Math.PI / 180;
const slice = (z0: number, z1: number, up: boolean) => {
  // its corners are round, and its upper edge is one long bow
  const pts = new THREE.CatmullRomCurve3(LINE.map(([x, y]) => new THREE.Vector3(x, y, 0)), true, "centripetal").getPoints(220);
  const shape = new THREE.Shape(pts.slice(0, -1).map((q) => new THREE.Vector2(q.x, Math.max(0, q.y))));
  const b = { bevelEnabled: true, bevelThickness: BEV, bevelSize: BEV, bevelOffset: -BEV, bevelSegments: 4 };
  const g = new THREE.ExtrudeGeometry(shape, { depth: z1 - z0 - 2 * BEV, curveSegments: 8, ...b });
  g.translate(0, 0, z0 + BEV);
  // only one of its two faces is rounded off: the other one is where the shells meet
  const p = g.getAttribute("position") as THREE.BufferAttribute;
  const cut = up ? z0 : z1;
  for (let i = 0; i < p.count; i++) if (Math.abs(p.getZ(i) - cut) < BEV + 0.01) p.setZ(i, cut);
  return toCreasedNormals(g, 0.7);
};
const RIM: [number, number] = [9.6, 0.7];
export const Cart: React.FC<{ pose: (t: number) => CartPose; seed?: number; order?: number; /** which strip it has on its round end, from the first */ row?: number; /** its own label can be read */ named?: boolean }> = ({ pose, seed = 0.5, order = 10, row = -1, named = false }) => {
  const [tape, shut, edge, open] = [usePic(img("cart_tape.jpg")), usePic(img(named ? "cart_shut.jpg" : "cart_plain.jpg")), usePic(img("cart_edge.jpg")), usePic(img("cart_open.jpg"))];
  const mat = (map: THREE.Texture) => ({ map: { value: map }, edge: { value: edge }, seed: { value: seed }, tape: { value: tape }, row: { value: row }, gap: { value: 0 } });
  const low = useNightMat({ fs: BODY_FS, vs: BODY_VS, solid: true, own: mat(open) });
  const top = useNightMat({ fs: BODY_FS, vs: BODY_VS, solid: true, own: mat(shut) });
  const geo = useMemo(() => [slice(0, RIM[0], false), slice(RIM[0], 19, true)], []);
  useEffect(() => () => geo.forEach((g) => g.dispose()), [geo]);
  const g = useRef<THREE.Group>(null);
  const lid = useRef<THREE.Group>(null);
  useAnim((t) => {
    const p = pose(t);
    g.current!.visible = p.show;
    g.current!.position.set(...p.at);
    g.current!.rotation.set((p.tip ?? 0) * D, (p.roll ?? 0) * D, p.turn * D, "ZXY");
    const q = p.lid;
    low.uniforms.gap.value = q && q.at[2] !== 0 ? 1 : 0;
    lid.current!.position.set(...(q ? (q.at.map((v) => v / MM) as [number, number, number]) : ([0, 0, 0] as [number, number, number])));
    lid.current!.rotation.set((q?.tip ?? 0) * D, (q?.roll ?? 0) * D, (q?.turn ?? 0) * D, "ZXY");
  });
  return (
    <group ref={g}>
      <group scale={MM}>
        <mesh geometry={geo[0]} material={low} position={[-MIDX, -37, 0]} renderOrder={order} frustumCulled={false} />
        <group ref={lid}>
          <mesh geometry={geo[1]} material={top} position={[-MIDX, -37, 0]} renderOrder={order} frustumCulled={false} />
        </group>
      </group>
    </group>
  );
};
export const CART_FILES = ["cart_tape.jpg", "cart_shut.jpg", "cart_plain.jpg", "cart_edge.jpg", "cart_open.jpg"].map(img);
