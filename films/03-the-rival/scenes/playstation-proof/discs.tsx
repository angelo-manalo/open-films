import React, { useEffect, useMemo, useRef } from "react";
import { random } from "remotion";
import * as THREE from "three";
import { setGround, useAnim } from "../../gl/engine";
import { POOL_GLSL, useBoard, W_VS } from "../../gl/world";

/**
 * Discs lying on the desk, their data side up. The rainbow isn't painted on: the grooves run round the disc 1600 nm apart, so it stands
 * where the light and the lens are in line across them, and turns as the lamp moves. Sizes are shares of the radius, as on a real one.
 */

/** x, y: desk px, y down. up: how high what it lies on is. lean: degrees it's tipped by what's under it,
 *  its high side towards `to` (degrees, 90 is up the desk). */
export type DiscPose = { x: number; y: number; rot: number; up: number; lean?: number; to?: number; hide?: boolean };

const THICK = 0.026; // of its radius: 1.6 mm, a little more than a real one, so its edge can be seen

const DISC_FS = /* glsl */ `
uniform float seed; uniform float full; uniform vec3 metal; uniform sampler2D paperMap; uniform float lampUp; uniform float on;
${POOL_GLSL}
varying vec2 vUv; varying vec3 vW; varying vec3 vF; varying vec3 vT; varying vec3 vB;
float band(float a, float b, float x, float w) { return smoothstep(a - w, a + w, x) - smoothstep(b - w, b + w, x); }
// the colour of light of one wavelength, nm
vec3 hue(float l) {
  vec3 d = (vec3(l) - vec3(606.0, 543.0, 462.0)) / vec3(62.0, 50.0, 40.0);
  vec3 c = exp(-d * d);
  float v = (l - 415.0) / 22.0;
  c.r += 0.22 * exp(-v * v);
  return c;
}
// what the grooves send to the lens from a light in direction L: where the two are in line across them (across near 0), each colour
// where its wave fits into the groove's step along the radius, three times over, weaker each time
vec3 grooves(vec3 L, vec3 V, vec3 R, vec3 T, float wide) {
  vec3 H = L + V;
  float across = dot(H, T);
  float u = abs(dot(H, R)) * 1600.0;
  vec3 c = hue(u) + 0.62 * hue(u / 2.0) + 0.34 * hue(u / 3.0);
  return c * exp(-across * across / (2.0 * wide * wide));
}
void main() {
  vec2 p = (vUv - 0.5) * 2.0;
  float r = length(p);
  float aa = fwidth(r) * 0.75;
  float inside = 1.0 - smoothstep(1.0 - 2.0 * aa, 1.0, r);
  inside *= smoothstep(0.125 - aa, 0.125 + aa, r);
  if (inside < 0.004) discard;
  vec2 q = p / max(r, 1e-4);
  vec3 R = normalize(q.x * vT + q.y * vB);
  vec3 T = normalize(-q.y * vT + q.x * vB);
  vec3 V = normalize(cameraPosition - vW);
  vec3 at = lampP[max(lampN - 1, 0)];
  vec3 L = normalize(at + vF * lampUp - vW);
  vec3 K = normalize(poolLight(vF) - vW); // the room
  float k = poolK(vW);
  float dim = 1.0 - 0.92 * dusk(vW);
  vec3 lamp = gain * warm * k * dim;
  // the other lamp, where there are two
  vec3 e = vW - lampP[0];
  vec3 L0 = normalize(lampP[0] + vF * lampUp - vW);
  vec3 lamp0 = gain * warm * exp(-dot(e, e) / (2.0 * lampR * lampR)) * dim * min(1.0, distance(at, lampP[0]) / 300.0);
  // handled: a smear here and there, hairlines round it and across it
  vec3 tex = texture2D(paperMap, p * 0.31 + seed).rgb;
  float smear = smoothstep(0.86, 0.93, texture2DLodEXT(paperMap, p * 0.17 + seed * 1.7, 4.0).g);
  float lines = smoothstep(0.965, 1.0, sin(r * 900.0 + 40.0 * tex.g)) * 0.5;
  // the zones, from the hole out
  float hub = 1.0 - smoothstep(0.372 - aa, 0.372 + aa, r);
  float mirror = band(0.372, 0.397, r, aa);
  float data = smoothstep(0.397 - aa, 0.397 + aa, r) * (1.0 - smoothstep(0.982 - aa, 0.982 + aa, r));
  float rim = smoothstep(0.982 - aa, 0.982 + aa, r);
  float bare = smoothstep(full - 0.004, full + 0.004, r); // past the last of what's written the grooves are paler
  // the metal under the plastic: a mirror of a dark room, with a soft fan of the lamp in it
  vec3 H = normalize(L + V);
  float fan = exp(-pow(dot(L + V, T), 2.0) / (2.0 * 0.34 * 0.34));
  float glare = 0.8 * pow(max(dot(H, vF), 0.0), 3600.0) + 0.2 * pow(max(dot(H, vF), 0.0), 500.0) * fan + 0.12 * pow(max(dot(H, vF), 0.0), 90.0) * fan;
  float wedge = 0.5 + 0.5 * sin(2.0 * atan(p.y, p.x) + seed * 3.0); // the dark room isn't even either
  vec3 room = metal * (vec3(amb) * (0.2 + 0.5 * wedge) + lamp * (0.025 + 0.03 * wedge + 0.24 * fan * fan));
  room *= 1.0 - 0.3 * bare;
  vec3 bow = grooves(L, V, R, T, 0.1) * lamp * 1.5 + grooves(L, V, R, T, 0.32) * lamp * 0.2 + grooves(L0, V, R, T, 0.075) * lamp0 * 1.2 + grooves(K, V, R, T, 0.1) * (vec3(amb) * 1.6 + 0.06 * lamp);
  bow *= (1.0 - 0.5 * bare) * (1.0 - 0.3 * smear);
  vec3 c = room + bow * data + 0.05 * lines * lamp * fan * data;
  c += lamp * (0.06 * smear * data);
  c = mix(c, metal * (0.06 * lamp + 0.3 * vec3(amb) + 0.5 * lamp * fan), mirror);
  // the plastic: clear in the middle and at the edge; its moulded rings catch the lamp
  float ring = 0.55 * band(0.276, 0.286, r, aa) + 0.6 * band(0.125, 0.136, r, aa);
  float side = 0.5 + 0.5 * dot(R, normalize(L - vF * dot(L, vF)));
  vec3 clear = lamp * (0.06 + 0.05 * fan + ring * (0.1 + 0.6 * side * side * side)) + vec3(amb) * (0.3 + 0.4 * ring);
  float alpha = mix(1.0, 0.5 + 0.3 * ring, hub);
  c = mix(c, clear, hub);
  c = mix(c, lamp * (0.12 + 0.95 * pow(side, 3.0)) + vec3(amb) * 0.5, rim);
  c += lamp * glare * 1.5;
  gl_FragColor = vec4(c * on, 1.0) * inside * alpha;
}`;
/** its edge, as a wall of clear plastic: light runs round inside it and comes out here */
const EDGE_FS = /* glsl */ `
uniform float lampUp; uniform float on;
${POOL_GLSL}
varying vec2 vUv; varying vec3 vW; varying vec3 vN; varying vec3 vB;
void main() {
  vec3 lamp = gain * warm * poolK(vW) * (1.0 - 0.92 * dusk(vW));
  vec3 L = normalize(lampP[max(lampN - 1, 0)] + vB * lampUp - vW); // vB: the cylinder's own axis
  float lit = pow(max(dot(vN, L), 0.0), 2.0) + 0.55 * pow(max(dot(-vN, L), 0.0), 3.0); // on this side, and through it from the other
  float line = smoothstep(0.35, 0.9, vUv.y);
  vec3 c = (lamp * (0.07 + 0.9 * lit) + vec3(amb) * 0.5) * mix(vec3(0.5, 0.62, 0.72), vec3(0.95, 1.0, 1.0), line) * (0.45 + 0.55 * line);
  gl_FragColor = vec4(c * on, 1.0);
}`;
/** the shadow it throws: tight and dark under its edge, and softer on the side away from the lamp */
const SHADE_FS = /* glsl */ `
uniform float span; uniform vec2 off; uniform float soft; uniform float dark;
varying vec2 vUv;
void main() {
  vec2 p = (vUv - 0.5) * 2.0 * span;
  float near = 1.0 - smoothstep(0.985, 1.035, length(p - 0.3 * off));
  float far = 1.0 - smoothstep(1.0 - soft, 1.0 + soft, length(p - off));
  gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0 - (1.0 - 0.8 * dark * near) * (1.0 - dark * far));
}`;

const DEG = Math.PI / 180;
const METAL = ["#C9D2DC", "#D2D6D8", "#C4CFD9", "#D8D3C6", "#C6D4D2"];

/** One disc. n: its place in the pile, from the bottom: what comes later lies over what came before, and the sheets lie over all of them. */
const DataDisc: React.FC<{ w: number; n: number; pose: (t: number) => DiscPose; lampUp: number; lit: (t: number) => number; shadow: (t: number) => [number, number] }> = ({ w, n, pose, lampUp, lit, shadow }) => {
  const { pool, paper } = useBoard();
  const R = w / 2;
  const [top, edge, shade] = useMemo(() => {
    const r = (k: string) => random(`cd${k}${n}`);
    const how = { transparent: true, premultipliedAlpha: true, depthWrite: false };
    return [
      new THREE.ShaderMaterial({
        vertexShader: W_VS,
        fragmentShader: DISC_FS,
        uniforms: { seed: { value: 7 * r("s") }, full: { value: 0.62 + 0.33 * r("f") }, metal: { value: new THREE.Color(METAL[n % METAL.length]) }, paperMap: { value: paper }, lampUp: { value: lampUp }, on: { value: 1 }, ...pool },
        ...how,
      }), // prettier-ignore
      new THREE.ShaderMaterial({ vertexShader: W_VS, fragmentShader: EDGE_FS, uniforms: { lampUp: { value: lampUp }, on: { value: 1 }, ...pool }, ...how }),
      new THREE.ShaderMaterial({ vertexShader: W_VS, fragmentShader: SHADE_FS, uniforms: { span: { value: 1.3 }, off: { value: new THREE.Vector2() }, soft: { value: 0.1 }, dark: { value: 0.72 } }, ...how }),
    ];
  }, [R, n, paper, pool, lampUp]);
  [top, edge].forEach((m) => setGround(m, "photo"));
  useEffect(() => () => [top, edge, shade].forEach((m) => m.dispose()), [top, edge, shade]);
  const body = useRef<THREE.Group>(null);
  const under = useRef<THREE.Mesh>(null);
  useAnim((t) => {
    const p = pose(t);
    top.uniforms.on.value = edge.uniforms.on.value = lit(t);
    body.current!.visible = under.current!.visible = !p.hide;
    const lean = (p.lean ?? 0) * DEG;
    const to = (p.to ?? 0) * DEG;
    body.current!.position.set(p.x, -p.y, p.up + THICK * R + R * Math.sin(lean));
    body.current!.quaternion.setFromAxisAngle(new THREE.Vector3(Math.sin(to), -Math.cos(to), 0), lean).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), -p.rot * DEG));
    under.current!.position.set(p.x, -p.y, p.up + 0.5);
    const [ox, oy] = shadow(t);
    shade.uniforms.off.value.set(ox / R, -oy / R);
    shade.uniforms.soft.value = 0.035 + (0.45 * Math.hypot(ox, oy)) / R;
  });
  const order = 1.1 + 0.02 * n; // over the desk and the pile so far, under every sheet
  return (
    <>
      <mesh ref={under} material={shade} renderOrder={order}>
        <planeGeometry args={[2 * R * 1.3, 2 * R * 1.3]} />
      </mesh>
      <group ref={body}>
        <mesh material={edge} rotation={[Math.PI / 2, 0, 0]} position={[0, 0, (-THICK * R) / 2]} renderOrder={order + 0.005}>
          <cylinderGeometry args={[R * 0.998, R * 0.998, THICK * R, 120, 1, true]} />
        </mesh>
        <mesh material={top} renderOrder={order + 0.01}>
          <planeGeometry args={[2 * R, 2 * R]} />
        </mesh>
      </group>
    </>
  );
};

/** The pile. at(i, t): where disc i lies. lampUp: how high the lamp hangs, desk px: lower makes the rainbows shorter and farther apart.
 *  lit: how much of its light they get. */
export const DataDiscs: React.FC<{ n: number; w: number; at: (i: number, t: number) => DiscPose; lampUp?: number; lit?: (t: number) => number; shadow?: (i: number, t: number) => [number, number] }> = ({ n, w, at, lampUp = 520, lit = () => 1, shadow = () => [9, 17] }) => (
  <>
    {Array.from({ length: n }, (_, i) => (
      <DataDisc key={i} n={i} w={w} pose={(t) => at(i, t)} lampUp={lampUp} lit={lit} shadow={(t) => shadow(i, t)} />
    ))}
  </>
);
