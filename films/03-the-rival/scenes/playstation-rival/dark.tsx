import React, { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { useAnim } from "../../gl/engine";
import { V3 } from "./lights";
import { HEAD, toys, useNight, useNightMat, usePic } from "./night";

/** What's behind the table at night: the boardroom's far window with its blind down, its chairs, and the air. */

const WIN_FS = /* glsl */ `
${HEAD}
uniform vec2 size; uniform vec3 color; uniform float lit;
void main() {
  if (mode > 0.5) discard;
  vec2 p = vUv * size;
  float n = floor(p.y / 250.0); float v = fract(p.y / 250.0 + 0.00002 * p.x * (rnd(n) - 0.5));
  float gap = smoothstep(0.50, 0.60, v) * smoothstep(1.0, 0.9, v);
  vec2 f = abs(vec2(fract(p.x / 3600.0) - 0.5, vUv.y - 0.5));
  float pane = smoothstep(0.478, 0.470, f.x) * smoothstep(0.5, 0.49, f.y);
  // what's out there: a town a long way off, under a sky that's never dark
  vec2 c = floor(p / vec2(190.0, 250.0)); float on = step(0.80 + 0.17 * vUv.y, hash12(c + 3.0));
  vec3 town = on * mix(vec3(1.0, 0.62, 0.3), vec3(0.55, 0.7, 1.0), step(0.6, hash12(c + 9.0))) * smoothstep(0.5, 0.2, length(fract(p / vec2(190.0, 250.0)) - 0.5)) * smoothstep(0.75, 0.2, vUv.y);
  vec3 sky = color * mix(1.0, 0.28, smoothstep(0.0, 0.9, vUv.y));
  vec3 o = pane * (gap * (sky + 0.10 * town) + (1.0 - gap) * color * 0.10) + color * 0.015;
  put(o * lit, 1.0);
}`;
export const FarWindow: React.FC<{ at: V3; size: [number, number]; color: V3; lit?: (t: number) => number }> = ({ at, size, color, lit = () => 1 }) => {
  const mat = useNightMat({ fs: WIN_FS, solid: true, ground: "dark", own: { size: { value: new THREE.Vector2(...size) }, color: { value: new THREE.Color(...color) }, lit: { value: 1 } } });
  useAnim((t) => (mat.uniforms.lit.value = lit(t)));
  return (
    <mesh material={mat} position={at} rotation={[Math.PI / 2, 0, 0]} renderOrder={0.5} frustumCulled={false}>
      <planeGeometry args={size} />
    </mesh>
  );
};

/** Light in the air round something that's lit: a soft patch, facing us. */
const AIR_VS = `varying vec2 vUv; void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
const AIR_FS = /* glsl */ `
uniform vec3 color; uniform float lit; uniform float mode; varying vec2 vUv;
void main() { if (mode > 0.5) discard; vec2 q = 2.0 * vUv - 1.0; float d = length(q); gl_FragColor = vec4(color * lit * pow(max(0.0, 1.0 - d), 2.2), 0.0); }`;
export const Air: React.FC<{ at: V3; size: [number, number]; color: V3; lit: (t: number) => number; order?: number }> = ({ at, size, color, lit, order = 1 }) => {
  const { u } = useNight();
  const m = useRef<THREE.Mesh>(null);
  const mat = useMemo(
    () => new THREE.ShaderMaterial({ vertexShader: AIR_VS, fragmentShader: AIR_FS, uniforms: { color: { value: new THREE.Color(...color) }, lit: { value: 0 }, mode: u.mode }, transparent: true, premultipliedAlpha: true, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, side: THREE.DoubleSide }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  );
  useEffect(() => () => mat.dispose(), [mat]);
  useAnim((t) => (mat.uniforms.lit.value = lit(t)));
  return (
    <mesh ref={m} material={mat} position={at} rotation={[Math.PI / 2, 0, 0]} renderOrder={order} frustumCulled={false} onBeforeRender={() => undefined}>
      <planeGeometry args={size} />
    </mesh>
  );
};

/** A lamp's beam in the air, seen from the side. from, to: across, how high, half as wide, above and at its foot */
const BEAM_VS = `uniform vec3 a; uniform vec3 b; varying vec2 vUv; void main() { vUv = uv; vec3 c = mix(b, a, uv.y); vec4 w = modelMatrix * vec4(c.x + (uv.x - 0.5) * 2.0 * c.z, 0.0, c.y, 1.0); gl_Position = projectionMatrix * viewMatrix * w; }`;
const BEAM_FS = /* glsl */ `
uniform vec3 color; uniform float lit; uniform float mode; varying vec2 vUv;
float h(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
float noise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(h(i), h(i + vec2(1, 0)), f.x), mix(h(i + vec2(0, 1)), h(i + vec2(1, 1)), f.x), f.y); }
void main() {
  if (mode > 0.5) discard;
  float e = abs(2.0 * vUv.x - 1.0);
  float k = pow(max(0.0, 1.0 - e * e), 1.5);
  k *= mix(0.35, 1.0, pow(clamp(vUv.y, 0.001, 1.0), 0.8)) * smoothstep(0.0, 0.14, vUv.y) * (0.8 + 0.4 * noise(vUv * vec2(3.0, 5.0)));
  gl_FragColor = vec4(color * lit * k, 0.0);
}`;
export const Beam: React.FC<{ from: V3; to: V3; y: number; color: V3; lit: (t: number) => number; order?: number }> = ({ from, to, y, color, lit, order = 13 }) => {
  const { u } = useNight();
  const mat = useMemo(
    () => new THREE.ShaderMaterial({ vertexShader: BEAM_VS, fragmentShader: BEAM_FS, uniforms: { a: { value: new THREE.Vector3(...from) }, b: { value: new THREE.Vector3(...to) }, color: { value: new THREE.Color(...color) }, lit: { value: 0 }, mode: u.mode }, transparent: true, premultipliedAlpha: true, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, side: THREE.DoubleSide }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  );
  useEffect(() => () => mat.dispose(), [mat]);
  useAnim((t) => (mat.uniforms.lit.value = lit(t)));
  return (
    <mesh material={mat} position={[0, y, 0]} renderOrder={order} frustumCulled={false}>
      <planeGeometry args={[1, 1, 1, 12]} />
    </mesh>
  );
};

/** The soft dark under something that's standing on the table. */
const SHADE_FS = `varying vec2 vUv; uniform float lit; uniform float mode; void main() { if (mode > 0.5) discard; vec2 q = 2.0 * vUv - 1.0; float d = dot(q * q, q * q); gl_FragColor = vec4(0.0, 0.0, 0.0, lit * pow(max(0.0, 1.0 - d), 1.6)); }`;
export const Under: React.FC<{ at: [number, number]; size: [number, number]; rot?: number; k?: number }> = ({ at, size, rot = 0, k = 0.7 }) => {
  const { u } = useNight();
  const mat = useMemo(() => new THREE.ShaderMaterial({ vertexShader: AIR_VS, fragmentShader: SHADE_FS, uniforms: { lit: { value: k }, mode: u.mode }, transparent: true, premultipliedAlpha: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 }), [k]);
  useEffect(() => () => mat.dispose(), [mat]);
  return (
    <mesh material={mat} position={[...at, 1.5]} rotation={[0, 0, (rot * Math.PI) / 180]} renderOrder={1.5} frustumCulled={false}>
      <planeGeometry args={size} />
    </mesh>
  );
};

/** The bosses' chairs, as they were left. */
const CHAIR_FS = /* glsl */ `
${HEAD}
uniform sampler2D map;
void main() {
  vec4 c = texture2D(map, vUv);
  if (c.a < cut) discard;
  Lit l = lights(vP, normalize(eye - vP), 0.3);
  put(c.rgb / max(c.a, 0.02) * tint * (l.key + l.amb + l.win), c.a);
}`;
export const CHAIR_FILES = [toys("chair.png")];
export const Chairs: React.FC<{ at: [number, number, number, boolean][]; size: [number, number]; tint?: number }> = ({ at, size, tint = 1 }) => {
  const map = usePic(toys("chair.png"));
  const mat = useNightMat({ fs: CHAIR_FS, own: { map: { value: map }, tint: { value: new THREE.Color(tint, tint, tint) } } });
  return (
    <>
      {at.map(([x, y, z, flip], i) => (
        <mesh key={i} material={mat} position={[x, y, z]} rotation={[Math.PI / 2, 0, 0]} scale={[flip ? -1 : 1, 1, 1]} renderOrder={0.8 - 0.00001 * y} frustumCulled={false}>
          <planeGeometry args={size} />
        </mesh>
      ))}
    </>
  );
};
