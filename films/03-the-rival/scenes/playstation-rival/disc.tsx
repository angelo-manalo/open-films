import React, { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { useAnim } from "../../gl/engine";
import { HEAD, img, useData, useNightMat } from "./night";

/**
 * A game disc: its printed side up, and black underneath, as that machine's are. The rainbow isn't painted on: the grooves run round it
 * 1600 nm apart, so it stands where the light and the lens are in line across them, and through the print there's only a little of it.
 * Once as a thing with a weight, and once in the print of the machine, as if the photograph were still running.
 */
const LOOK = /* glsl */ `
uniform sampler2D face; uniform float spin; uniform float blur; // blur: how far it turns while it's looked at
float band(float a, float b, float x, float w) { return smoothstep(a - w, a + w, x) - smoothstep(b - w, b + w, x); }
vec3 hue(float l) {
  vec3 d = (vec3(l) - vec3(606.0, 543.0, 462.0)) / vec3(62.0, 50.0, 40.0);
  vec3 c = exp(-d * d);
  float v = (l - 415.0) / 22.0;
  c.r += 0.22 * exp(-v * v);
  return c;
}
// q: where on it, 1 is its edge. under: its black side. L, V: to the light and to the lens, as the disc sees them (z is up out of it). lamp, room: their light
vec4 look(vec2 q, float under, float aa, vec3 L, vec3 V, vec3 lamp, vec3 room) {
  float r = length(q); vec2 e = q / max(r, 1e-4);
  vec3 R = vec3(e, 0.0), T = vec3(-e.y, e.x, 0.0);
  float all = (1.0 - smoothstep(1.0 - 2.0 * aa, 1.0, r)) * smoothstep(0.125 - aa, 0.125 + aa, r);
  vec3 H = L + V; float across = dot(H, T);
  float u = abs(dot(H, R)) * 1600.0;
  vec3 bow = hue(u) + 0.62 * hue(u / 2.0) + 0.34 * hue(u / 3.0);
  float fan = exp(-across * across / (2.0 * 0.34 * 0.34));
  bow *= exp(-across * across / 0.02) * 1.5 + exp(-across * across / 0.2) * 0.22;
  float data = smoothstep(0.397 - aa, 0.397 + aa, r) * (1.0 - smoothstep(0.975 - aa, 0.975 + aa, r));
  float hub = 1.0 - smoothstep(0.31 - aa, 0.31 + aa, r);
  float lod = log2(max(length(dFdx(q)), length(dFdy(q))) * 1024.0) - 0.4;
  float an = atan(q.y, q.x) + spin;
  float wedge = 0.5 + 0.5 * sin(2.0 * an + 1.0);
  vec3 metal = vec3(0.80, 0.83, 0.86);
  vec3 c = metal * (room * (0.35 + 0.45 * mix(wedge, 0.5, min(1.0, 2.0 * blur))) + lamp * (0.16 + 0.03 * mix(wedge, 0.5, min(1.0, 2.0 * blur)) + 0.36 * fan * fan)) + 0.26 * bow * lamp * data;
  // what's printed on it, drawn out round it while it turns
  float ink = 0.0;
  for (int i = 0; i < 14; i++) {
    float b = spin + blur * ((float(i) + 0.5) / 14.0 - 0.5);
    vec2 p = vec2(q.x * cos(b) - q.y * sin(b), q.x * sin(b) + q.y * cos(b));
    ink += textureLod(face, 0.5 + 0.5 * p, max(lod, blur * 4.0)).r / 14.0;
  }
  c = mix(c, vec3(0.016) * (lamp + room) + lamp * (0.012 * fan + 0.045 * fan * fan), 0.97 * ink);
  float mirr = band(0.31, 0.397, r, aa);
  c = mix(c, metal * (0.07 * lamp + 0.4 * room + 0.5 * lamp * fan), mirr);
  float rings = 0.55 * band(0.262, 0.275, r, aa) + 0.6 * band(0.125, 0.138, r, aa);
  float side = 0.5 + 0.5 * dot(R.xy, normalize(L.xy + 1e-4));
  vec3 clear = lamp * (0.05 + 0.05 * fan + rings * (0.1 + 0.6 * side * side * side)) + room * (0.35 + 0.4 * rings);
  float a = mix(1.0, 0.42 + 0.35 * rings, hub);
  c = mix(c, clear, hub);
  float rim = smoothstep(0.975 - aa, 0.975 + aa, r);
  c = mix(c, lamp * (0.12 + 0.95 * pow(side, 3.0)) + room * 0.6, rim);
  // its other side: black right through, the rainbow deep in it, and flat along it it shows the room
  float skim = pow(1.0 - clamp(V.z, 0.0, 1.0), 4.0);
  vec3 dark = vec3(0.010, 0.009, 0.013) * (lamp + 2.0 * room) + lamp * 0.028 * fan * fan + 0.50 * mix(vec3(dot(bow, vec3(0.3, 0.5, 0.2))), bow, 0.58) * lamp * data + (0.6 * room + 0.06 * lamp) * skim + lamp * (0.12 * rings + 0.16 * rim) * side * side;
  c = mix(c, dark, under);
  a = mix(a, 1.0, under);
  vec3 h = normalize(H);
  c += lamp * 1.2 * (0.8 * pow(max(h.z, 0.0), 2600.0) + 0.16 * pow(max(h.z, 0.0), 300.0) * fan);
  return vec4(c, all * a);
}`;
const DISC_FS = /* glsl */ `
${HEAD}
${LOOK}
varying vec3 vT; uniform float bare; uniform float shot;
void main() {
  vec2 q = 2.0 * vUv - 1.0;
  float aa = fwidth(length(q)) * 0.75;
  vec3 n = normalize(vN); vec3 v = normalize(eye - vP);
  float s = dot(n, v) < 0.0 ? -1.0 : 1.0; n *= s;
  vec3 t = normalize(vT - n * dot(n, vT)); vec3 b = cross(n, t) * s;
  Lit l = lights(vP, n, 0.3);
  vec3 L = normalize(keyP - vP);
  // right in front of the lens it's lit by whatever it throws back
  vec3 lamp = mix(l.key / max(0.25, (dot(L, n) + 0.3) / 1.3), keyC * 0.42, bare);
  L = normalize(mix(L, normalize(reflect(-v, n) + 0.10 * t + 0.60 * b), 0.8 * bare));
  vec4 c = look(q, step(s, 0.0), aa, vec3(dot(L, t), dot(L, b), dot(L, n)), vec3(dot(v, t), dot(v, b), dot(v, n)), lamp, l.amb + l.win + 0.14 * bare);
  // just out of the print it still has the photograph's light: the same as ShotDisc has at the end
  vec4 was = look(q, 0.0, aa, normalize(vec3(0.15, 0.43, 0.62)), vec3(0.0, -0.826, 0.563), vec3(0.62, 0.61, 0.58), vec3(0.10));
  c.rgb = mix(c.rgb, was.rgb * (l.key + l.amb + l.win), shot);
  if (c.a < 0.02) discard;
  put(c.rgb, c.a);
}`;
const DISC_VS = /* glsl */ `
varying vec2 vUv; varying vec3 vP; varying vec3 vN; varying vec3 vO; varying vec3 vT;
void main() {
  vUv = uv; vO = position; vec4 w = modelMatrix * vec4(position, 1.0); vP = w.xyz;
  mat3 m = mat3(modelMatrix); vN = m * normal; vT = m * vec3(1.0, 0.0, 0.0);
  gl_Position = projectionMatrix * viewMatrix * w;
}`;
const EDGE_FS = /* glsl */ `
${HEAD}
void main() {
  vec3 n = normalize(vN); Lit l = lights(vP, n, 0.9);
  vec3 L = normalize(keyP - vP);
  float thru = pow(max(dot(-n, L), 0.0), 3.0) + pow(max(dot(n, L), 0.0), 2.0);
  float line = smoothstep(0.3, 0.9, vUv.y);
  put(0.55 * (l.key * (0.2 + 1.2 * thru) + (l.amb + l.win) * 1.2) * mix(vec3(0.5, 0.62, 0.72), vec3(0.95, 1.0, 1.0), line) * (0.5 + 0.5 * line), 1.0);
}`;
export const THICK = 16;
export type DiscPose = { at: [number, number, number]; q: THREE.Quaternion; r: number; spin?: number; blur?: number; bare?: number; /** still in the photograph's light */ shot?: number; show: boolean };
export const Disc: React.FC<{ pose: (t: number) => DiscPose; order?: number }> = ({ pose, order = 9 }) => {
  const face = useData(img("disc_face.png"));
  const top = useNightMat({ fs: DISC_FS, vs: DISC_VS, own: { face: { value: face }, spin: { value: 0 }, blur: { value: 0 }, bare: { value: 0 }, shot: { value: 0 } } });
  const edge = useNightMat({ fs: EDGE_FS, own: {} });
  const g = useRef<THREE.Group>(null);
  useAnim((t) => {
    const p = pose(t);
    g.current!.visible = p.show;
    g.current!.position.set(...p.at);
    g.current!.quaternion.copy(p.q);
    g.current!.scale.setScalar(p.r);
    top.uniforms.spin.value = p.spin ?? 0;
    top.uniforms.blur.value = p.blur ?? 0;
    top.uniforms.bare.value = p.bare ?? 0;
    top.uniforms.shot.value = p.shot ?? 0;
  });
  return (
    <group ref={g}>
      <mesh material={top} position={[0, 0, THICK / 600]} renderOrder={order + 0.1} frustumCulled={false}>
        <planeGeometry args={[2, 2]} />
      </mesh>
      <mesh material={edge} position={[0, 0, THICK / 1200]} rotation={[Math.PI / 2, 0, 0]} renderOrder={order} frustumCulled={false}>
        <cylinderGeometry args={[1, 1, THICK / 600, 96, 1, true]} />
      </mesh>
    </group>
  );
};

/** In the print: an ellipse of it, in the photograph's own light. at, r, turn: the ellipse on the sheet, px; the sheet's own pose is its parent's */
const SHOT_FS = /* glsl */ `
${HEAD}
${LOOK}
uniform vec2 ell; uniform float on; uniform float flash;
void main() {
  vec2 q = 2.0 * vUv - 1.0;
  float aa = fwidth(length(q)) * 0.75;
  // the camera that took the machine looked down at it from in front; its lamp hung over the left shoulder
  float el = asin(ell.y / ell.x);
  vec3 V = vec3(0.0, -cos(el), sin(el));
  vec3 L = normalize(vec3(-0.35 + 0.5 * flash, 0.55 - 0.12 * flash, 0.62));
  vec4 c = look(q, 0.0, aa, L, V, vec3(0.62, 0.61, 0.58), vec3(0.10));
  Lit l = lights(vP, normalize(vN), 0.06);
  if (c.a < 0.02) discard;
  put(c.rgb * on * (l.key + l.amb + l.win), c.a);
}`;
export const ShotDisc: React.FC<{ r: [number, number]; pose: (t: number) => { spin: number; blur: number; show: boolean; flash: number }; order?: number }> = ({ r, pose, order = 5.5 }) => {
  const face = useData(img("disc_face.png"));
  const mat = useNightMat({ fs: SHOT_FS, own: { face: { value: face }, spin: { value: 0 }, blur: { value: 0 }, ell: { value: new THREE.Vector2(...r) }, on: { value: 1 }, flash: { value: 0 } } });
  const m = useRef<THREE.Mesh>(null);
  useEffect(() => {
    mat.polygonOffset = true;
    mat.polygonOffsetFactor = -2;
    mat.polygonOffsetUnits = -2;
  }, [mat]);
  useAnim((t) => {
    const p = pose(t);
    m.current!.visible = p.show;
    mat.uniforms.spin.value = p.spin;
    mat.uniforms.blur.value = p.blur;
    mat.uniforms.flash.value = p.flash;
  });
  return (
    <mesh ref={m} material={mat} renderOrder={order} frustumCulled={false}>
      <planeGeometry args={[2 * r[0], 2 * r[1]]} />
    </mesh>
  );
};
export const DISC_FILES = [img("disc_face.png")];
export const useQ = () => useMemo(() => new THREE.Quaternion(), []);
