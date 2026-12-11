import { useThree } from "@react-three/fiber";
import React, { createContext, useContext, useEffect, useLayoutEffect, useMemo, useRef } from "react";
import { staticFile, useVideoConfig } from "remotion";
import * as THREE from "three";
import { getImage, useTex, worldTex } from "../../gl/assets";
import { MASK_ONLY, setGround, useAnim, useGLScene } from "../../gl/engine";
import { Curl, useSheetGeo } from "../../gl/world";
import { CamPose } from "../playstation-toys/light";
import { LampPose, LIGHTS_GLSL, Wall, WALLS } from "./lights";

/**
 * A dark room with one lamp, or none, and walls that glow (lights.ts). Each sample it's seen three times before the picture: from the lamp
 * and from above, for the shade, and upside down, for what the top of the table shows.
 */
export const DEG = Math.PI / 180;
export const img = (n: string) => staticFile(`img/psr/${n}`);
export const toys = (n: string) => staticFile(`img/pst/${n}`);

type Uniforms = Record<string, THREE.IUniform>;
type NightState = { u: Uniforms; ground: React.RefObject<THREE.Group | null> };
const NightCtx = createContext<NightState | null>(null);
export const useNight = () => useContext(NightCtx)!;

const target = (w: number) => new THREE.WebGLRenderTarget(w, w, { type: THREE.FloatType, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, generateMipmaps: false });

export const VS = /* glsl */ `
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
export const HEAD = /* glsl */ `
${LIGHTS_GLSL}
uniform vec3 tint; uniform float gloss; uniform float shine; uniform float cut;
void put(vec3 c, float a) {
  if (mir > 0.5 && vP.z < 0.0) discard;
  if (mode > 0.5 && a < 0.5) discard;
  float far = mode > 1.5 ? gl_FragCoord.z : distance(vP, keyP) / shF;
  gl_FragColor = mix(vec4(c * a, a), vec4(far, 0.0, 0.0, 1.0), step(0.5, mode));
}`;

/** Paper: a print, a page, a card. Its back is its own. thin: how much light comes through it. */
const PAPER_FS = /* glsl */ `
${HEAD}
uniform sampler2D map; uniform sampler2D back; uniform float thin;
void main() {
  vec4 c = texture2D(map, vUv);
  vec4 b = texture2D(back, vec2(1.0 - vUv.x, vUv.y));
  if (c.a < cut) discard;
  vec3 v = normalize(eye - vP);
  vec3 n = normalize(vN);
  float face = step(0.0, dot(n, v));
  n *= 2.0 * face - 1.0;
  vec3 col = mix(b.rgb / max(b.a, 0.01), c.rgb / max(c.a, 0.01), face) * tint;
  Lit l = lights(vP, n, 0.06);
  vec3 o = col * (l.key + l.amb + l.win);
  if (thin > 0.0) { Lit q = lights(vP, -n, 0.06); o += thin * col * (q.key + q.win); }
  o += gloss * face * glints(vP, n, v, shine, l);
  put(o, c.a);
}`;
/** A photograph cut out and stood up, on card: its back is grey, its edge pale. facing: which way what's on it looks (a normal map), and how strongly */
const CUT_FS = /* glsl */ `
${HEAD}
uniform sampler2D map; uniform sampler2D relief; uniform float round_; uniform float deep; uniform float soft;
void main() {
  vec4 c = texture2D(map, vUv);
  if (c.a < cut) discard;
  vec3 v = normalize(eye - vP);
  vec3 g = normalize(vN);
  float face = step(0.0, dot(g, v));
  vec3 n = g;
  if (round_ > 0.0) {
    vec3 r = texture2D(relief, vUv).xyz * 2.0 - 1.0;
    vec3 ax = normalize(dFdx(vP) * dFdy(vUv.y) - dFdy(vP) * dFdx(vUv.y)); vec3 up = cross(g, ax);
    n = normalize(g + round_ * (r.x * ax + r.y * up));
  }
  n *= 2.0 * face - 1.0;
  vec3 col = mix(vec3(0.3, 0.29, 0.27), c.rgb / max(c.a, 0.02), face) * tint;
  Lit l = lights(vP, n, soft);
  vec3 o = col * (l.key + l.amb + l.win) + gloss * face * glints(vP, n, v, shine, l);
  put(o, c.a);
}`;
/** What it all stands on. kind 0: walnut under lacquer, black at night. 1: an enamelled steel bench. */
const GROUND_FS = /* glsl */ `
${HEAD}
uniform sampler2D map; uniform sampler2D polish; uniform sampler2D mirror; uniform vec2 res; uniform float kind; uniform float mirK;
void main() {
  vec3 n = normalize(vN); vec3 v = normalize(eye - vP);
  vec4 d = texture2D(polish, vP.xy / 1750.0 + vec2(0.37, 0.12));
  vec3 w = texture2D(map, vP.xy / vec2(2100.0, 3150.0) + vec2(0.476, 0.31)).rgb;
  float y = dot(w, vec3(0.3, 0.59, 0.11));
  vec3 wood = pow(w, vec3(1.25)) * vec3(0.66, 0.565, 0.49) * (0.82 + 0.5 * smoothstep(0.02, 0.2, y));
  // enamel: sprayed, so it's dimpled, with the marks of what's been pushed about on it
  float dim = vnoise(vP.xy * 0.16) * 0.6 + vnoise(vP.xy * 0.37 + 7.0) * 0.4;
  float wear = 0.5 * vnoise(vP.xy / 900.0) + 0.3 * vnoise(vP.xy / 310.0 + 3.0) + 0.2 * vnoise(vP.xy / 130.0 + 8.0);
  vec3 steel = vec3(0.235, 0.27, 0.255) * (0.9 + 0.1 * dim - 0.16 * smoothstep(0.35, 0.75, wear)) + vec3(0.12) * d.g * d.g;
  vec3 col = mix(wood, steel, kind) * tint;
  vec3 m = n; m.xy += kind * 0.05 * (vec2(vnoise(vP.xy * 0.16 + 0.3), vnoise(vP.xy * 0.16 + 9.1)) - 0.5); m = normalize(m);
  Lit l = lights(vP, m);
  vec3 o = col * (l.key + l.amb + l.win) + (l.key + l.win) * (0.0035 + 0.006 * d.r + 0.05 * d.g * d.g) * (1.0 - kind);
  o += kind * 0.05 * glints(vP, m, v, 30.0, l);
  float up = max(0.0, dot(n, v));
  float f = mix(0.05, 0.04, kind) + 0.95 * pow(1.0 - up, 5.0);
  f *= mix(1.5, 0.75, kind) * mirK;
  vec2 at = gl_FragCoord.xy / res + mix(y - 0.1, 0.5 * (dim - 0.5), kind) * vec2(0.004, 0.006);
  float lod = mix(0.2 + 1.2 * d.r, 2.4 + d.r, kind);
  vec3 r = vec3(0.0); float s = 0.0; float jit = hash12(gl_FragCoord.xy) - 0.5;
  for (int i = -6; i <= 6; i++) { float k = exp(-0.06 * float(i * i)); r += k * textureLod(mirror, at + vec2(0.0022 * (hash12(gl_FragCoord.xy + float(i) * 7.0) - 0.5), mix(0.0021, 0.0055, kind) * (float(i) + jit) * (0.5 + d.r)), lod).rgb; s += k; }
  float top = step(0.9, n.z);
  o = o * (1.0 - min(1.0, f) * top) + top * r / s * min(1.0, f) * (1.0 - 0.35 * d.r);
  gl_FragColor = vec4(o, 1.0);
}`;

type MatProps = { fs: string; vs?: string; own: Uniforms; ground?: "photo" | "dark"; solid?: boolean; side?: THREE.Side };
export const useNightMat = ({ fs, vs = VS, own, ground = "photo", solid = false, side = THREE.DoubleSide }: MatProps) => {
  const { u } = useNight();
  const mat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: vs,
        fragmentShader: fs,
        uniforms: { tint: { value: new THREE.Color(1, 1, 1) }, gloss: { value: 0 }, shine: { value: 40 }, arch: { value: 0 }, span: { value: new THREE.Vector2(1, 1) }, cut: { value: 0.35 }, ...own, ...u },
        transparent: !solid,
        premultipliedAlpha: true,
        side,
      }),
    // what a material is made of is fixed; what moves is set in the pose
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [],
  );
  setGround(mat, ground);
  useEffect(() => () => mat.dispose(), [mat]);
  return mat;
};
const sharp = (t: THREE.Texture) => ((t.anisotropy = 8), t);
export const usePic = (src: string, wrap?: THREE.Wrapping) =>
  useTex(() => {
    const t = sharp(worldTex(getImage(src)));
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

/** around: where the shade from above is worked out (x, y, half as wide, how high it begins) */
export type Around = (t: number) => [number, number, number, number];
const Seen: React.FC<{ around: Around }> = ({ around }) => {
  const s = useGLScene();
  const gl = useThree((st) => st.gl);
  const { u, ground } = useNight();
  const k = useMemo(() => {
    const dark = new THREE.DataTexture(new Float32Array([1, 1, 1, 1]), 1, 1, THREE.RGBAFormat, THREE.FloatType);
    dark.needsUpdate = true;
    const mirror = new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: true, samples: 0 });
    return { dark, mirror, sh: target(4096), sk: target(1024), shC: new THREE.PerspectiveCamera(60, 1, 60, 30000), skC: new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 12000), mir: new THREE.PerspectiveCamera(), size: new THREE.Vector2(), was: new THREE.Color(), flip: new THREE.Matrix4().makeScale(1, 1, -1), c: new THREE.Vector3() };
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
    if (s.measuring) return; // only the camera is being asked about: these pictures would be drawn for nobody
    const [world, cam] = [s.world!, s.camera!];
    const [x, y, r, high] = around(t);
    u.take.value = (1 + 2 * (t - Math.round(t))) % 1; // where the shutter is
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
    ground.current!.visible = false;
    for (const n of ["shMap", "skMap", "mirror"]) u[n].value = k.dark;
    const look = (rt: THREE.WebGLRenderTarget, c: THREE.Camera, M: string) => {
      c.updateMatrixWorld();
      u[M].value.multiplyMatrices(c.projectionMatrix, c.matrixWorldInverse);
      gl.setRenderTarget(rt);
      gl.setClearColor(0xffffff, 1);
      gl.clear();
      gl.render(world, c);
    };
    if (u.keyC.value.r + u.keyC.value.b > 0) {
      u.mode.value = 1;
      const c = k.shC;
      c.fov = Math.min(150, 2 * (Math.acos(u.keyK.value.y) / DEG) + 6);
      c.updateProjectionMatrix();
      c.position.copy(u.keyP.value);
      c.up.set(0, 1, 0.01);
      k.c.copy(u.keyP.value).add(u.keyD.value);
      c.lookAt(k.c);
      look(k.sh, c, "shM");
    }
    u.mode.value = 2;
    const c = k.skC;
    c.left = c.bottom = -r;
    c.right = c.top = r;
    c.far = high + 400;
    c.updateProjectionMatrix();
    c.up.set(0, 1, 0);
    c.position.set(x, y, high);
    k.c.set(x, y, 0);
    c.lookAt(k.c);
    u.skR.value.set(2 * r, high + 400);
    look(k.sk, c, "skM");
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
    ground.current!.visible = true;
    world.background = behind;
    gl.setRenderTarget(from);
    gl.setClearColor(k.was, a);
  });
  return null;
};

/** The camera, the lamp and the walls that glow, posed. */
const Lens: React.FC<{ cam: (t: number) => CamPose; lamp: (t: number) => LampPose; walls: Wall[]; glow: (t: number) => [number, number, number][] }> = ({ cam, lamp, walls, glow }) => {
  const s = useGLScene();
  const { width: W, height: H } = useVideoConfig();
  const { u } = useNight();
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
    u.eye.value.copy(C.position);
    const l = lamp(t);
    u.keyP.value.set(...l.at);
    u.keyD.value.set(l.to[0] - l.at[0], l.to[1] - l.at[1], l.to[2] - l.at[2]).normalize();
    u.keyK.value.set(Math.cos(l.edge[0] * DEG), Math.cos(l.edge[1] * DEG), l.size, l.far);
    u.keyC.value.setRGB(...l.color);
    u.keyS.value.set(...(l.slats ?? [0, 1, 0]));
    u.keyF.value.set(...(l.flap ?? [-1e6, 100]));
    u.ambT.value.setRGB(...l.amb);
    u.ambL.value.setRGB(...(l.low ?? (l.amb.map((v) => 0.35 * v) as [number, number, number])));
    u.wallsN.value = walls.length;
    const g = glow(t);
    walls.forEach((w, i) => {
      u.wallP.value[i].set(...w.at);
      u.wallN.value[i].set(...w.n);
      u.wallS.value[i].set(...w.half);
      u.wallC.value[i].set(...g[i]);
    });
  });
  return null;
};

const Ground: React.FC<{ kind: 0 | 1; box: [number, number, number, number]; mirror: number }> = ({ kind, box, mirror }) => {
  const { ground } = useNight();
  const map = usePic(toys("wood.jpg"), THREE.MirroredRepeatWrapping);
  const polish = useData(toys("polish.png"), THREE.MirroredRepeatWrapping);
  const mat = useNightMat({ fs: GROUND_FS, solid: true, ground: "dark", own: { map: { value: map }, polish: { value: polish }, kind: { value: kind }, mirK: { value: mirror } } });
  const geo = useMemo(() => {
    const [x0, x1, y0, y1] = box;
    const edge = [[0, 0], [16, -3], [28, -11], [34, -24], [34, -110], [26, -124]]; // its rounded rim, out and down
    const P: number[] = [];
    const N: number[] = [];
    const ring = (o: number) => [[x0 - o, y0 - o], [x1 + o, y0 - o], [x1 + o, y1 + o], [x0 - o, y1 + o]];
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
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  useEffect(() => () => geo.dispose(), [geo]);
  return (
    <group ref={ground}>
      <mesh geometry={geo} material={mat} renderOrder={0} frustumCulled={false} />
    </group>
  );
};

export type NightProps = { cam: (t: number) => CamPose; lamp: (t: number) => LampPose; walls?: Wall[]; glow?: (t: number) => [number, number, number][]; around: Around; kind: 0 | 1; box: [number, number, number, number]; mirror?: number; children: React.ReactNode };
export const Night: React.FC<NightProps> = ({ cam, lamp, walls = [], glow = () => [], around, kind, box, mirror = 1, children }) => {
  const s = useGLScene();
  const ground = useRef<THREE.Group>(null);
  const u = useMemo<Uniforms>(() => {
    s.world!.userData.photo = true; // all of it was filmed: no light of its own to split
    s.world!.background = new THREE.Color(0.0011, 0.0012, 0.0016);
    const v2 = () => new THREE.Vector2(1, 1);
    const v3 = () => new THREE.Vector3();
    const many = <T,>(f: () => T) => ({ value: Array.from({ length: WALLS }, f) });
    return {
      maskOnly: MASK_ONLY, mode: { value: 0 }, mir: { value: 0 }, take: { value: 0 }, eye: { value: v3() }, keyP: { value: v3() }, keyD: { value: v3() }, keyK: { value: new THREE.Vector4() }, keyC: { value: new THREE.Color() }, keyF: { value: new THREE.Vector2(-1e6, 100) }, keyS: { value: v3() }, ambT: { value: new THREE.Color() }, ambL: { value: new THREE.Color() },
      wallP: many(v3), wallN: many(v3), wallC: many(v3), wallS: many(v2), wallsN: { value: 0 },
      shMap: { value: null }, shM: { value: new THREE.Matrix4() }, shF: { value: 30000 }, skMap: { value: null }, skM: { value: new THREE.Matrix4() }, skR: { value: v2() }, mirror: { value: null }, res: { value: v2() },
    }; // prettier-ignore
  }, [s]);
  const state = useMemo(() => ({ u, ground }), [u]);
  return (
    <NightCtx.Provider value={state}>
      <Lens cam={cam} lamp={lamp} walls={walls} glow={glow} />
      <Ground kind={kind} box={box} mirror={mirror} />
      {children}
      <Seen around={around} />
    </NightCtx.Provider>
  );
};
export const NIGHT_FILES = [toys("wood.jpg"), toys("polish.png"), toys("back.jpg")];

// ---------------------------------------------------------------------------------------------------------------- what lies and stands in it
/** x, y: its middle; up: how far off the table; rot: round, degrees; turn: over, round its long side (180: face down); tip: round its short side (90: standing, its face to us); lean: in its own plane; bow: how far its middle stands up */
export type SheetPose = { x: number; y: number; up?: number; rot?: number; turn?: number; tip?: number; lean?: number; bow?: number; show?: boolean };
export const Sheet: React.FC<{ front: string; back?: string; w: number; h: number; curl?: Curl[]; gloss?: number; shine?: number; thin?: number; tint?: number; order?: number; pose: (t: number) => SheetPose }> = ({ front, back, w, h, curl, gloss = 0, shine = 60, thin = 0, tint = 1, order = 5, pose }) => {
  const map = usePic(front);
  const bk = usePic(back ?? toys("back.jpg"));
  const geo = useSheetGeo(w, h, curl ?? []);
  const mat = useNightMat({ fs: PAPER_FS, own: { map: { value: map }, back: { value: bk }, thin: { value: thin }, gloss: { value: gloss }, shine: { value: shine }, tint: { value: new THREE.Color(tint, tint, tint) }, span: { value: new THREE.Vector2(w, h) } } });
  const g = useRef<THREE.Group>(null);
  const m = useRef<THREE.Group>(null);
  useAnim((t) => {
    const p = pose(t);
    g.current!.visible = p.show !== false;
    g.current!.position.set(p.x, p.y, p.up ?? 2);
    g.current!.rotation.z = -(p.rot ?? 0) * DEG;
    m.current!.rotation.set((p.tip ?? 0) * DEG, (p.turn ?? 0) * DEG, (p.lean ?? 0) * DEG);
    mat.uniforms.arch.value = p.bow ?? 0;
  });
  return (
    <group ref={g}>
      <group ref={m}>
        <mesh geometry={geo} material={mat} renderOrder={order} frustumCulled={false} />
      </group>
    </group>
  );
};

/** x, y: where its foot is; up: how far off the table; rot: round, degrees; tip: back (degrees) */
export type CutPose = { x: number; y: number; up?: number; rot?: number; tip?: number; lean?: number; show?: boolean };
/** A photograph cut out on card, standing. size: its picture (px), k: table px a px of it, foot: the point of the picture that stands at (x, y) */
export const CutOut: React.FC<{ src: string; relief?: string; round?: number; k: number; size: [number, number]; foot: [number, number]; gloss?: number; shine?: number; soft?: number; tint?: number; order?: number; cut?: number; /** it was photographed from higher up than we look: so flat it gets, and so much its right comes up, from this px on */ low?: [number, number, number]; pose: (t: number) => CutPose }> = ({ src, relief, round = 0, k, size, foot, gloss = 0, shine = 40, soft = 0.2, tint = 1, order = 6, cut = 0.35, low: sink = [1, 0, 0], pose }) => {
  const map = usePic(src);
  const rel = useData(relief ?? toys("polish.png"));
  const mat = useNightMat({ fs: CUT_FS, own: { map: { value: map }, relief: { value: rel }, round_: { value: round }, soft: { value: soft }, gloss: { value: gloss }, shine: { value: shine }, cut: { value: cut }, tint: { value: new THREE.Color(tint, tint, tint) } } });
  const geo = useMemo(() => {
    const [w, h] = size;
    const [l, r, top, low] = [-foot[0] * k, (w - foot[0]) * k, foot[1] * k, (foot[1] - h) * k];
    const g = new THREE.BufferGeometry();
    const m = (sink[2] - foot[0]) * k; // its left part stays
    const at = (x: number, z: number) => [x, 0, z * sink[0] + Math.max(0, x - m) * sink[1]];
    const u = sink[2] / w;
    g.setAttribute("position", new THREE.Float32BufferAttribute([l, m, r].flatMap((x) => [...at(x, low), ...at(x, top)]), 3));
    g.setAttribute("normal", new THREE.Float32BufferAttribute([0, 1, 2, 3, 4, 5].flatMap(() => [0, -1, 0]), 3));
    g.setAttribute("uv", new THREE.Float32BufferAttribute([0, 0, 0, 1, u, 0, u, 1, 1, 0, 1, 1], 2));
    g.setIndex([0, 2, 3, 0, 3, 1, 2, 4, 5, 2, 5, 3]);
    return g;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [k]);
  useEffect(() => () => geo.dispose(), [geo]);
  const g = useRef<THREE.Group>(null);
  const m = useRef<THREE.Mesh>(null);
  useAnim((t) => {
    const p = pose(t);
    g.current!.visible = p.show !== false;
    g.current!.position.set(p.x, p.y, p.up ?? 0);
    g.current!.rotation.z = -(p.rot ?? 0) * DEG;
    m.current!.rotation.set(-(p.tip ?? 0) * DEG, (p.lean ?? 0) * DEG, 0);
  });
  return (
    <group ref={g}>
      <mesh ref={m} geometry={geo} material={mat} renderOrder={order} frustumCulled={false} />
    </group>
  );
};
/** What goes so fast that eight pictures of it show as eight: between these frames there are `n` of them. The engine only measures the camera. */
export const Quick: React.FC<{ when: [number, number][]; n?: number }> = ({ when, n = 18 }) => {
  const s = useGLScene();
  useLayoutEffect(() => {
    const front = { far: (a: number, b: number) => (when.some(([p, q]) => b >= p && a <= q) ? 5 * n : 0), gone: 0, step: 0 }; // 5 px to a sample (engine.tsx, GAP)
    s.fronts.add(front);
    return () => void s.fronts.delete(front);
  }, [s, when, n]);
  return null;
};
export { CUT_FS, PAPER_FS };
