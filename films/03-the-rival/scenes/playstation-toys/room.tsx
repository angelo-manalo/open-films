import { useThree } from "@react-three/fiber";
import React, { createContext, useContext, useEffect, useLayoutEffect, useMemo, useRef } from "react";
import { random, staticFile, useVideoConfig } from "remotion";
import * as THREE from "three";
import { getImage, useTex, worldTex } from "../../gl/assets";
import { setGround, useAnim, useGLScene } from "../../gl/engine";
import { Curl, useSheetGeo } from "../../gl/world";
import { CamPose, LIGHT_GLSL, SKY, SUN, SunPose } from "./light";

/**
 * The boardroom: its table, what lies and stands on it, and its one light (light.ts). Each sample it's seen three times before the
 * picture: from the sun and from the sky, for the shade, and upside down, for what the lacquer shows.
 */
export const DEG = Math.PI / 180;
export const img = (n: string) => staticFile(`img/pst/${n}`);
export const TABLE_W = 3600;
export const TABLE_Y: [number, number] = [-2400, 9000];

type Uniforms = Record<string, THREE.IUniform>;
type RoomState = { u: Uniforms; table: React.RefObject<THREE.Group | null>; cam: (t: number) => CamPose };
const RoomCtx = createContext<RoomState | null>(null);
export const useRoom = () => useContext(RoomCtx)!;

const target = (w: number, h: number) => new THREE.WebGLRenderTarget(w, h, { type: THREE.FloatType, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, generateMipmaps: false });
const MAP = 2048;

const VS = /* glsl */ `
uniform float arch; uniform vec2 span;
varying vec2 vUv; varying vec3 vP; varying vec3 vN; varying vec3 vO;
void main() {
  vUv = uv; vO = position;
  vec3 p = position; vec3 n = normal;
  if (arch != 0.0) { // bowed across its width
    float u = 2.0 * p.x / span.x;
    p.z += arch * (1.0 - u * u);
    n = normalize(n + vec3(4.0 * arch * u / span.x, 0.0, 0.0));
  }
  vec4 w = modelMatrix * vec4(p, 1.0);
  vP = w.xyz;
  vN = transpose(inverse(mat3(modelMatrix))) * n;
  gl_Position = projectionMatrix * viewMatrix * w;
}`;
const HEAD = /* glsl */ `
${LIGHT_GLSL}
uniform vec3 tint; uniform float gloss; uniform float shine; uniform float cut; // cut: what's thinner than this isn't there, or the lens takes the dark behind an outline for part of it
void put(vec3 c, float a) {
  if (mir > 0.5 && vP.z < 0.0) discard;
  if (mode > 0.5 && a < 0.5) discard;
  gl_FragColor = mix(vec4(c * a, a), vec4(gl_FragCoord.z, 0.0, 0.0, 1.0), step(0.5, mode));
}
float glint(vec3 n, vec3 v, float s) { return pow(max(0.0, dot(n, normalize(sun + v))), s); }`;

/** Paper: a print, a page. Its back is its own, bare. */
const PAPER_FS = /* glsl */ `
${HEAD}
uniform sampler2D map; uniform sampler2D back; uniform float fade; uniform vec3 part;
void main() {
  if (vUv.x < part.x || vUv.x > part.y || vUv.y < part.z) discard; // a tear that's still running: one side of it is the torn sheet, the other the whole one
  vec4 c = texture2D(map, vUv);
  vec4 b = texture2D(back, vec2(1.0 - vUv.x, vUv.y));
  if (c.a < cut) discard;
  vec3 v = normalize(eye - vP);
  vec3 n = normalize(vN);
  float face = step(0.0, dot(n, v));
  n *= 2.0 * face - 1.0;
  vec3 col = mix(b.rgb / max(b.a, 0.01), c.rgb / max(c.a, 0.01), face);
  float sh = gloss * face;
  own = 1.0;
  Lit l = lights(vP, n, 0.06);
  vec3 lit = l.sun + l.sky;
  vec3 o = col * tint * lit;
  // a glossy print shows the bright window for a moment as it's turned
  o += sh * (glint(n, v, shine) * l.sun * 1.6 + 0.04 * l.sky);
  put(o, c.a * fade);
}`;
/** A standing photograph: a man, a chair. relief: which way it looks and how far it comes forward (px), so light and bars go round it. */
const CUT_FS = /* glsl */ `
${HEAD}
uniform sampler2D map; uniform sampler2D relief; uniform float deep; uniform float skin; uniform float flat_; uniform float fill;
void main() {
  vec4 c = texture2D(map, vUv);
  vec4 r = texture2D(relief, vUv);
  if (c.a < cut) discard;
  vec2 d = (r.xy * 2.0 - 1.0) * step(0.001, deep);
  vec3 n = normalize(vec3(d.x, -sqrt(max(0.05, 1.0 - dot(d, d))), -d.y));
  n = normalize(mix(vec3(0.0, -1.0, 0.0), n, flat_));
  vec3 p = vP; p.y -= deep * r.b;
  vec3 col = c.rgb / max(c.a, 0.01);
  Lit l = lights(p, n, skin, mix(1.0, 1.5, step(1.5, fill)));
  vec3 o = col * tint * (l.sun + fill * l.sky);
  put(o, c.a);
}`;
/** The machine: its photograph, thrown back onto it from where it was taken. */
const TOY_FS = /* glsl */ `
${HEAD}
uniform sampler2D map; uniform vec3 toyF; uniform mat3 toyR; uniform vec3 toyT; uniform vec4 toyBox; uniform float led; uniform float lamp; uniform float bare;
void main() {
  vec3 q = toyR * vO + toyT;
  vec2 px = toyF.yz + toyF.x * q.xy / q.z;
  vec2 uv = vec2((px.x - toyBox.x) / (toyBox.z - toyBox.x), 1.0 - (px.y - toyBox.y) / (toyBox.w - toyBox.y));
  vec4 c = mix(texture2D(map, uv), vec4(0.5, 0.47, 0.4, 1.0), step(0.5, bare));
  if (c.a < cut) discard;
  vec3 n = normalize(vN); vec3 v = normalize(eye - vP);
  vec3 col = c.rgb / max(c.a, 0.02);
  float g = lamp * smoothstep(0.1, 0.3, col.g - col.r) * step(0.4, col.g);
  // a side that's seen nearly edge on has its bars so close together that they'd only flicker
  Lit l = lights(vP, n, 0.12, mix(7.0, 1.0, smoothstep(0.03, 0.28, abs(dot(n, v)))));
  vec3 o = mix(col, vec3(0.05, 0.07, 0.04), g) * tint * (l.sun + l.sky) + g * led * vec3(0.16, 0.95, 0.10);
  o += gloss * (0.5 * glint(n, v, shine) * l.sun + 0.05 * pow(1.0 - max(0.0, dot(n, v)), 4.0) * l.sky);
  put(o, c.a);
}`;
/** Old steel: its photograph on its flat sides, bare metal round its edge. */
const STEEL_FS = /* glsl */ `
${HEAD}
uniform sampler2D map; uniform float wide; varying vec3 vLn;
void main() {
  vec3 n = normalize(vN); vec3 v = normalize(eye - vP);
  if (dot(n, v) < 0.0) n = -n;
  vec4 c = texture2D(map, vec2(vO.x / wide, vO.y + 0.5));
  vec3 col = c.a > 0.5 ? c.rgb / c.a : vec3(0.16, 0.15, 0.13);
  float side = 1.0 - smoothstep(0.3, 0.8, abs(vLn.z));
  col = mix(col, vec3(0.2, 0.185, 0.16), side);
  Lit l = lights(vP, n, 0.1);
  vec3 r = reflect(-v, n);
  // what old steel sees: the window, from a dark room
  float win = smoothstep(0.55, 0.98, dot(r, sun)) ;
  float room = 0.10 + 0.5 * smoothstep(-0.2, 0.9, r.z);
  vec3 o = col * tint * (0.75 * l.sun + 0.9 * l.sky) + col * (2.6 * win * l.sun + 1.3 * glint(n, v, shine) * l.sun + 1.2 * room * l.sky);
  put(o, 1.0);
}`;
const STEEL_VS = VS.replace("varying vec3 vO;", "varying vec3 vO; varying vec3 vLn;").replace("vUv = uv;", "vUv = uv; vLn = normal;");
/** Walnut under lacquer. What stands on it shows in it, dull where it's been wiped. */
const TABLE_FS = /* glsl */ `
${HEAD}
uniform sampler2D map; uniform sampler2D polish; uniform sampler2D mirror; uniform vec2 res;
void main() {
  vec3 n = normalize(vN); vec3 v = normalize(eye - vP);
  vec2 q = vP.xy / vec2(2100.0, 3150.0);
  vec3 w = texture2D(map, q + vec2(0.476, 0.31)).rgb;
  vec4 d = texture2D(polish, vP.xy / 1750.0 + vec2(0.37, 0.12));
  float y = dot(w, vec3(0.3, 0.59, 0.11));
  vec3 col = pow(w, vec3(1.25)) * vec3(0.66, 0.565, 0.49) * tint;
  col *= 0.82 + 0.5 * smoothstep(0.02, 0.2, y);
  Lit l = lights(vP, n, 0.0);
  vec3 o = col * (l.sun + l.sky);
  // lacquer: a thin grey veil where the sun falls on its dust and scratches
  o += l.sun * (0.0035 + 0.006 * d.r + 0.05 * d.g * d.g);
  {
    float up = max(0.0, dot(n, v));
    float f = 0.045 + 0.955 * pow(1.0 - up, 5.0);
    vec2 at = gl_FragCoord.xy / res + (y - 0.1) * vec2(0.004, 0.006) ;
    float lod = 1.2 + 2.6 * d.r;
    vec3 r = vec3(0.0); float s = 0.0;
    for (int i = -3; i <= 3; i++) { float k = exp(-0.22 * float(i * i)); r += k * textureLod(mirror, at + vec2(0.0, 0.0042 * float(i) * (0.4 + d.r)), lod).rgb; s += k; }
    float top = step(0.9, n.z);
    o = o * (1.0 - f * top) + top * r / s * min(1.0, f * 1.5) * (1.0 - 0.35 * d.r);
  }
  gl_FragColor = vec4(o, 1.0);
}`;

/** All of it was filmed in one light, so paper takes the same grade as the prints it lies among. */
type MatProps = { fs: string; vs?: string; own: Uniforms; ground?: "photo" | "dark"; solid?: boolean };
export const useRoomMat = ({ fs, vs = VS, own, ground = "photo", solid = false }: MatProps) => {
  const { u } = useRoom();
  const mat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: vs,
        fragmentShader: fs,
        uniforms: { tint: { value: new THREE.Color(1, 1, 1) }, gloss: { value: 0 }, shine: { value: 40 }, arch: { value: 0 }, span: { value: new THREE.Vector2(1, 1) }, fade: { value: 1 }, cut: { value: 0.35 }, ...own, ...u },
        transparent: !solid,
        premultipliedAlpha: true,
        side: THREE.DoubleSide,
      }),
    // what a material is made of is fixed; what moves is set in the pose
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  );
  setGround(mat, ground);
  useEffect(() => () => mat.dispose(), [mat]);
  return mat;
};
export const usePic = (src: string, wrap?: THREE.Wrapping) =>
  useTex(() => {
    const t = worldTex(getImage(src));
    if (wrap) t.wrapS = t.wrapT = wrap;
    return t;
  }, [src])!;
/** For numbers that aren't a colour. */
export const useData = (src: string, wrap?: THREE.Wrapping) =>
  useTex(() => {
    const t = worldTex(getImage(src));
    t.colorSpace = THREE.NoColorSpace;
    t.premultiplyAlpha = false;
    if (wrap) t.wrapS = t.wrapT = wrap;
    return t;
  }, [src])!;

/** Sees the room from the sun, from the sky and in the table. The last pose of a sample: everything else has moved by then. */
const Seen: React.FC<{ around: (t: number) => [number, number, number] }> = ({ around }) => {
  const s = useGLScene();
  const gl = useThree((st) => st.gl);
  const { u, table } = useRoom();
  const k = useMemo(() => {
    const dark = new THREE.DataTexture(new Float32Array([1, 1, 1, 1]), 1, 1, THREE.RGBAFormat, THREE.FloatType);
    dark.needsUpdate = true;
    const mirror = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: true, samples: 0 });
    const cam = () => new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 12000);
    return { dark, mirror, sh: target(MAP, MAP), sk: target(MAP / 2, MAP / 2), shC: cam(), skC: cam(), mir: new THREE.PerspectiveCamera(), size: new THREE.Vector2(), was: new THREE.Color(), flip: new THREE.Matrix4().makeScale(1, 1, -1), c: new THREE.Vector3() };
  }, []);
  useEffect(
    () => () => {
      k.dark.dispose();
      k.mirror.dispose();
      k.sh.dispose();
      k.sk.dispose();
    },
    [k],
  );
  useAnim((t) => {
    const [world, cam] = [s.world!, s.camera!];
    const [x, y, r] = around(t);
    gl.getDrawingBufferSize(k.size);
    u.res.value.copy(k.size);
    const [mw, mh] = [Math.max(4, k.size.x >> 1), Math.max(4, k.size.y >> 1)];
    if (k.mirror.width !== mw || k.mirror.height !== mh) k.mirror.setSize(mw, mh);
    world.updateMatrixWorld();
    cam.updateMatrixWorld();
    const from = gl.getRenderTarget();
    gl.getClearColor(k.was);
    const a = gl.getClearAlpha();
    const behind = world.background;
    world.background = null;
    table.current!.visible = false;
    for (const n of ["shMap", "skMap", "mirror"]) u[n].value = k.dark;
    const look = (rt: THREE.WebGLRenderTarget, c: THREE.OrthographicCamera, to: THREE.Vector3, half: number, M: string, R: string) => {
      c.left = c.bottom = -half;
      c.right = c.top = half;
      c.updateProjectionMatrix();
      k.c.set(x, y, 400);
      c.up.set(0, 0, 1);
      c.position.copy(k.c).addScaledVector(to, 6000);
      c.lookAt(k.c);
      c.updateMatrixWorld();
      u[M].value.multiplyMatrices(c.projectionMatrix, c.matrixWorldInverse);
      u[R].value.set(2 * half, 12000);
      gl.setRenderTarget(rt);
      gl.setClearColor(0xffffff, 1);
      gl.clear();
      gl.render(world, c);
    };
    u.mode.value = 1;
    look(k.sh, k.shC, SUN, r, "shM", "shR");
    look(k.sk, k.skC, SKY, r, "skM", "skR");
    u.mode.value = 0;
    u.shMap.value = k.sh.texture;
    u.skMap.value = k.sk.texture;
    // the room under the table
    k.mir.matrixAutoUpdate = false;
    k.mir.matrixWorldAutoUpdate = false;
    k.mir.projectionMatrix.copy(cam.projectionMatrix);
    k.mir.projectionMatrixInverse.copy(cam.projectionMatrixInverse);
    k.mir.matrixWorldInverse.multiplyMatrices(cam.matrixWorldInverse, k.flip);
    k.mir.matrixWorld.copy(k.mir.matrixWorldInverse).invert();
    u.mir.value = 1;
    u.eye.value.set(cam.position.x, cam.position.y, -cam.position.z);
    gl.setRenderTarget(k.mirror);
    gl.setClearColor(0x000000, 1);
    gl.clear();
    gl.render(world, k.mir);
    u.mir.value = 0;
    u.eye.value.copy(cam.position);
    u.mirror.value = k.mirror.texture;
    table.current!.visible = true;
    world.background = behind;
    gl.setRenderTarget(from);
    gl.setClearColor(k.was, a);
  });
  return null;
};

/** The camera and the sun, posed. */
const Lens: React.FC<{ cam: (t: number) => CamPose; sun: (t: number) => SunPose }> = ({ cam, sun }) => {
  const s = useGLScene();
  const { width: W, height: H } = useVideoConfig();
  const { u } = useRoom();
  const b = useMemo(() => ({ f: new THREE.Vector3(), r: new THREE.Vector3(), up: new THREE.Vector3(), m: new THREE.Matrix4() }), []);
  useAnim((t) => {
    const c = cam(t);
    const C = s.camera!;
    const [y, d] = [c.yaw * DEG, c.down * DEG];
    b.f.set(Math.sin(y) * Math.cos(d), Math.cos(y) * Math.cos(d), -Math.sin(d));
    b.r.set(Math.cos(y), -Math.sin(y), 0).applyAxisAngle(b.f, (c.roll ?? 0) * DEG);
    b.up.crossVectors(b.r, b.f);
    b.m.makeBasis(b.r, b.up, b.f.negate());
    C.quaternion.setFromRotationMatrix(b.m);
    C.position.set(...c.at);
    C.fov = (2 * Math.atan(H / 2 / c.lens)) / DEG;
    C.setViewOffset(W, H, 0, (0.5 - (c.mid ?? 0.5)) * H, W, H);
    C.updateProjectionMatrix();
    s.dof!.cocMaterial.focusDistance = c.focus;
    s.dof!.cocMaterial.focusRange = c.range ?? 900;
    const l = sun(t);
    u.eye.value.copy(C.position);
    u.blind.value.set(l.open, l.up, l.soft ?? 34, l.cords ?? 1);
    u.pool.value.set(...(l.pool ?? [0, 0, 9000, 1]));
    u.far.value.set(...(l.far ?? [20000, 1]));
    u.calm.value = l.calm ?? 0;
    u.sunC.value.setRGB(3.1, 2.98, 2.76).multiplyScalar(l.sun ?? 1);
    u.skyC.value.setRGB(0.054, 0.06, 0.072).multiplyScalar(l.sky ?? 1);
  });
  return null;
};

const Walnut: React.FC = () => {
  const { table } = useRoom();
  const map = usePic(img("wood.jpg"), THREE.MirroredRepeatWrapping);
  const polish = useData(img("polish.png"), THREE.MirroredRepeatWrapping);
  const mat = useRoomMat({ fs: TABLE_FS, solid: true, ground: "dark", own: { map: { value: map }, polish: { value: polish } } });
  const geo = useMemo(() => {
    const [w, y0, y1] = [TABLE_W / 2, ...TABLE_Y];
    const edge = [[0, 0], [16, -3], [28, -11], [34, -24], [34, -110], [26, -124]]; // its rounded rim, out and down
    const P: number[] = [];
    const N: number[] = [];
    const ring = (o: number) => [[-w - o, y0 - o], [w + o, y0 - o], [w + o, y1 + o], [-w - o, y1 + o]];
    const quad = (a: number[], b: number[], c: number[], d: number[], n: number[][]) => {
      for (const [p, q] of [[a, n[0]], [b, n[1]], [c, n[2]], [a, n[0]], [c, n[2]], [d, n[3]]]) (P.push(...p), N.push(...q)); // prettier-ignore
    };
    const up = [0, 0, 1];
    const r0 = ring(0);
    quad([...r0[0], 0], [...r0[1], 0], [...r0[2], 0], [...r0[3], 0], [up, up, up, up]);
    const out = [[0, -1], [1, 0], [0, 1], [-1, 0]]; // prettier-ignore
    const tilt = [0, 0.4, 0.8, 1, 1, 1];
    for (let i = 0; i < edge.length - 1; i++)
      for (let s = 0; s < 4; s++) {
        const [a, b] = [ring(edge[i][0]), ring(edge[i + 1][0])];
        const nn = (k: number) => [out[s][0] * Math.sin((tilt[k] * Math.PI) / 2), out[s][1] * Math.sin((tilt[k] * Math.PI) / 2), Math.cos((tilt[k] * Math.PI) / 2)];
        quad([...a[s], edge[i][1]], [...a[(s + 1) % 4], edge[i][1]], [...b[(s + 1) % 4], edge[i + 1][1]], [...b[s], edge[i + 1][1]], [nn(i), nn(i), nn(i + 1), nn(i + 1)]);
      }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(P, 3));
    g.setAttribute("normal", new THREE.Float32BufferAttribute(N, 3));
    g.setAttribute("uv", new THREE.Float32BufferAttribute(new Float32Array((P.length / 3) * 2), 2));
    return g;
  }, []);
  useEffect(() => () => geo.dispose(), [geo]);
  return (
    <group ref={table}>
      <mesh geometry={geo} material={mat} renderOrder={0} frustumCulled={false} />
    </group>
  );
};

/** The room's far wall: the same wood, standing, in the dark. Only the bars say it's there. */
const WALL_FS = /* glsl */ `
${HEAD}
uniform sampler2D map;
void main() {
  vec2 q = vec2(vP.x / 1900.0, vP.z / 2900.0);
  vec3 w = texture2D(map, q).rgb;
  float seam = min(abs(fract(vP.x / 1150.0 + 0.2) - 0.5) * 1150.0, abs(vP.z - 760.0));
  vec3 col = pow(w, vec3(1.2)) * tint * (0.25 + 0.75 * smoothstep(4.0, 26.0, seam));
  Lit l = lights(vP, normalize(vN), 0.0, 2.4);
  put(col * (l.sun + 0.5 * l.sky), 1.0);
}`;
const Wall: React.FC<{ y: number }> = ({ y }) => {
  const map = usePic(img("wood.jpg"), THREE.MirroredRepeatWrapping);
  const mat = useRoomMat({ fs: WALL_FS, solid: true, ground: "dark", own: { map: { value: map }, tint: { value: new THREE.Color(0.1, 0.092, 0.088) } } });
  return (
    <mesh material={mat} position={[0, y, 3000]} rotation={[Math.PI / 2, 0, 0]} renderOrder={-1}>
      <planeGeometry args={[16000, 8000]} />
    </mesh>
  );
};

/** Dust in the sun: it only shows where a bar goes through it. */
const MOTES = 420;
const MOTE_VS = /* glsl */ `
attribute float seed; uniform float scale; varying float vA; varying vec3 vP; varying vec2 vUv; varying vec3 vN; varying vec3 vO;
void main() {
  vP = position; vN = vec3(0.0); vO = vec3(seed); vUv = vec2(0.0);
  vec4 mv = viewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * mv;
  float s = (1.1 + 1.8 * pow(fract(seed * 7.13), 4.0)) * scale / max(60.0, -mv.z);
  vA = min(1.0, 0.25 * s * s) * smoothstep(40.0, 220.0, -mv.z) * (0.4 + 0.6 * fract(seed * 3.7));
  gl_PointSize = clamp(s, 2.0, 12.0);
}`;
const MOTE_FS = /* glsl */ `
${LIGHT_GLSL}
varying float vA;
void main() {
  if (mode > 0.5 || mir > 0.5) discard;
  float d = length(gl_PointCoord - 0.5) * 2.0;
  float b = slats(vP, 1.0);
  gl_FragColor = vec4(sunC * b * vA * 0.10 * (1.0 - smoothstep(0.5, 1.0, d)), 0.0);
}`;
const Dust: React.FC<{ box: [number, number, number, number, number, number] }> = ({ box }) => {
  const { u } = useRoom();
  const s = useGLScene();
  const { fps } = useVideoConfig();
  const base = useMemo(() => Array.from({ length: MOTES }, (_, i) => [0, 1, 2, 3].map((k) => random(`mote-${k}-${i}`))), []);
  const geo = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(3 * MOTES), 3));
    g.setAttribute("seed", new THREE.BufferAttribute(Float32Array.from(base, (b) => b[3]), 1));
    return g;
  }, [base]);
  const mat = useMemo(() => new THREE.ShaderMaterial({ vertexShader: MOTE_VS, fragmentShader: MOTE_FS, uniforms: { scale: { value: 1500 }, ...u }, transparent: true, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor }), [u]);
  useEffect(() => () => void (geo.dispose(), mat.dispose()), [geo, mat]);
  useAnim((t) => {
    const p = geo.attributes.position as THREE.BufferAttribute;
    const sec = (s.sc.from + t) / fps;
    base.forEach(([a, b, c, d], i) => {
      const w = 6.283 * d;
      p.setXYZ(i, box[0] + a * box[3] + 26 * Math.sin(0.23 * sec + w) + 7 * sec, box[1] + b * box[4] + 20 * Math.cos(0.19 * sec + 2 * w), box[2] + c * box[5] + 18 * Math.sin(0.31 * sec + 3 * w) - 5 * sec);
    });
    p.needsUpdate = true;
    mat.uniforms.scale.value = (1920 / 2) / Math.tan((s.camera!.fov * DEG) / 2) * (u.res.value.y / 1920);
  });
  return <points geometry={geo} material={mat} renderOrder={60} frustumCulled={false} />;
};

/** around: where the shade is worked out (x, y, half as wide) */
export const Room: React.FC<{ cam: (t: number) => CamPose; sun: (t: number) => SunPose; around: (t: number) => [number, number, number]; dust?: [number, number, number, number, number, number]; children: React.ReactNode }> = ({ cam, sun, around, dust, children }) => {
  const s = useGLScene();
  const table = useRef<THREE.Group>(null);
  const u = useMemo<Uniforms>(() => {
    s.world!.userData.photo = true; // all of it was filmed: no light of its own to split
    s.world!.background = new THREE.Color(0.0016, 0.0015, 0.0016);
    const v2 = () => ({ value: new THREE.Vector2(1, 1) });
    const v3 = () => ({ value: new THREE.Vector3() });
    const v4 = () => ({ value: new THREE.Vector4() });
    return {
      mode: { value: 0 }, mir: { value: 0 }, eye: v3(), sun: { value: SUN }, sky: { value: SKY }, blind: v4(), pool: v4(), far: v2(), calm: { value: 0 }, sunC: { value: new THREE.Color() }, skyC: { value: new THREE.Color() },
      shMap: { value: null }, skMap: { value: null }, shM: { value: new THREE.Matrix4() }, skM: { value: new THREE.Matrix4() }, shR: v2(), skR: v2(), mirror: { value: null }, res: v2(),
    }; // prettier-ignore
  }, [s]);
  const state = useMemo(() => ({ u, table, cam }), [u, cam]);
  return (
    <RoomCtx.Provider value={state}>
      <Lens cam={cam} sun={sun} />
      <Walnut />
      <Wall y={12200} />
      {children}
      {dust ? <Dust box={dust} /> : null}
      <Seen around={around} />
    </RoomCtx.Provider>
  );
};
export const ROOM_FILES = ["wood.jpg", "polish.png", "back.jpg"].map(img);

// ---------------------------------------------------------------------------------------------------------------- what lies on it
/** Where a point of the table is in the frame, px from where the lens looks; null behind it. */
const seen = (c: CamPose, [x, y, z]: number[]) => {
  const [a, d] = [c.yaw * DEG, c.down * DEG];
  const [vx, vy, vz] = [x - c.at[0], y - c.at[1], z - c.at[2]];
  const on = vx * Math.sin(a) + vy * Math.cos(a);
  const deep = on * Math.cos(d) - vz * Math.sin(d);
  return deep < 60 ? null : [(c.lens * (vx * Math.cos(a) - vy * Math.sin(a))) / deep, (c.lens * (on * Math.sin(d) + vz * Math.cos(d))) / deep];
};
/** x, y: its middle; up: how far off the table; rot: round, degrees; turn: over, round its long side (180: face down); tip: round its short side (90: standing, its face to us); lean: in its own plane; bow: how far its middle stands up; settled: how flat its curled corners have got (0 to 1) */
export type SheetPose = { x: number; y: number; up?: number; rot?: number; turn?: number; tip?: number; lean?: number; bow?: number; settled?: number; show?: boolean; part?: [number, number, number?] };
/** part: only this much of it, from and to across, and up from there, px from its middle. fast: while it goes quickly the frame takes more samples, or its edge shows as copies */
export const Sheet: React.FC<{ front: string; back?: string; w: number; h: number; curl?: Curl[]; gloss?: number; shine?: number; tint?: number; order?: number; fast?: boolean; pose: (t: number) => SheetPose }> = ({ front, back, w, h, curl, gloss = 0, shine = 60, tint = 1, order = 5, fast = false, pose }) => {
  const map = usePic(front);
  const bk = usePic(back ?? img("back.jpg"));
  const geo = useSheetGeo(w, h, curl ?? []);
  const mat = useRoomMat({ fs: PAPER_FS, own: { map: { value: map }, back: { value: bk }, gloss: { value: gloss }, shine: { value: shine }, tint: { value: new THREE.Color(tint, tint, tint) }, span: { value: new THREE.Vector2(w, h) }, part: { value: new THREE.Vector3(-9, 9, -9) } } });
  const g = useRef<THREE.Group>(null);
  const m = useRef<THREE.Group>(null);
  const scene = useGLScene();
  const { cam } = useRoom();
  useLayoutEffect(() => {
    if (!fast) return;
    const corners = (t: number) => {
      const p = pose(t);
      const [c, s] = [Math.cos((p.rot ?? 0) * DEG), Math.sin((p.rot ?? 0) * DEG)];
      const eye = cam(t);
      return p.show === false ? [] : [[-1, -1], [1, -1], [1, 1], [-1, 1], [0, 0]].map(([a, b]) => seen(eye, [p.x + (a * w * c) / 2 + (b * h * s) / 2, p.y - (a * w * s) / 2 + (b * h * c) / 2, p.up ?? 2])); // prettier-ignore
    };
    const front = {
      far: (t0: number, t1: number) => {
        const [a, b] = [corners(t0), corners(t1)];
        return Math.max(0, ...a.map((p, i) => (p && b[i] && Math.min(Math.abs(p[0]), Math.abs(b[i][0])) < 900 && Math.min(Math.abs(p[1]), Math.abs(b[i][1])) < 1400 ? Math.hypot(p[0] - b[i][0], p[1] - b[i][1]) : 0)));
      },
      gone: 0,
      step: 0,
    };
    scene.fronts.add(front);
    return () => void scene.fronts.delete(front);
  }, [scene, cam, fast, pose, w, h]);
  useAnim((t) => {
    const p = pose(t);
    g.current!.visible = p.show !== false;
    g.current!.position.set(p.x, p.y, p.up ?? 2);
    g.current!.rotation.z = -(p.rot ?? 0) * DEG;
    m.current!.rotation.set((p.tip ?? 0) * DEG, (p.turn ?? 0) * DEG, (p.lean ?? 0) * DEG);
    m.current!.scale.z = 1 - (p.settled ?? 0);
    mat.uniforms.arch.value = p.bow ?? 0;
    const [l, r, low] = p.part ?? [-9 * w, 9 * w];
    mat.uniforms.part.value.set(l / w + 0.5, r / w + 0.5, low === undefined ? -9 : low / h + 0.5);
  });
  return (
    <group ref={g}>
      <group ref={m}>
        <mesh geometry={geo} material={mat} renderOrder={order} frustumCulled={false} />
      </group>
    </group>
  );
};

/** A photograph standing up, `k` px of the table a px of it. Its picture's point `foot` (px from its top left) is at (x, y, z). */
export const Standing: React.FC<{ src: string; relief?: string; deep?: number; skin?: number; k: number; foot: [number, number]; size: [number, number]; at: [number, number, number]; flip?: boolean; tint?: number; order?: number; round?: number; cut?: number; fill?: number }> = ({ src, relief, deep = 0, skin = 0.15, k, foot, size, at, flip = false, tint = 1, order = 3, round = 1, cut = 0.35, fill = 1 }) => {
  const map = usePic(src);
  const rel = useData(relief ?? img("polish.png"));
  const mat = useRoomMat({ fs: CUT_FS, own: { map: { value: map }, relief: { value: rel }, deep: { value: deep }, skin: { value: skin }, flat_: { value: round }, cut: { value: cut }, fill: { value: fill }, tint: { value: new THREE.Color(tint, tint, tint) } } });
  const [w, h] = size;
  const geo = useMemo(() => {
    const [l, r, top, low] = [-foot[0] * k, (w - foot[0]) * k, foot[1] * k, (foot[1] - h) * k];
    const g = new THREE.BufferGeometry();
    const sx = flip ? -1 : 1;
    g.setAttribute("position", new THREE.Float32BufferAttribute([l * sx, 0, low, r * sx, 0, low, r * sx, 0, top, l * sx, 0, top], 3));
    g.setAttribute("normal", new THREE.Float32BufferAttribute([0, -1, 0, 0, -1, 0, 0, -1, 0, 0, -1, 0], 3));
    g.setAttribute("uv", new THREE.Float32BufferAttribute([0, 0, 1, 0, 1, 1, 0, 1], 2));
    g.setIndex([0, 1, 2, 0, 2, 3]);
    return g;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [k, w, h, flip]);
  useEffect(() => () => geo.dispose(), [geo]);
  return <mesh geometry={geo} material={mat} position={at} renderOrder={order} frustumCulled={false} />;
};

export { PAPER_FS, STEEL_FS, STEEL_VS, TOY_FS };
