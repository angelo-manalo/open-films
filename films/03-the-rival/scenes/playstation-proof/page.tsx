import React, { useEffect, useMemo, useRef } from "react";
import { interpolate, random } from "remotion";
import * as THREE from "three";
import { getImage, PAPER, useTex, worldTex } from "../../gl/assets";
import { GROUND_LAYER, setGround, useAnim, useGLVideo } from "../../gl/engine";
import { on2s, paperRect } from "../../gl/flat";
import { Curl, POOL_GLSL, RELIEF_WORLD, useBoard, useSheetGeo, useShadowMat, W_VS } from "../../gl/world";
import { Fx } from "../../lib/Finish";
import { fam, ROLE } from "../../lib/Type";

/**
 * The old deal between Sony and Nintendo: one page of small, even, dull legal print, and the one line of it that counts, which
 * comes up off the page on a strip of its own. Page px, y down. Every letter on it is a word somebody could read.
 */

const TITLE = "AGREEMENT";
const CLAUSES = [
  "DEFINITIONS. In this Agreement the words set out below have the meanings given to them, unless the context plainly requires otherwise. Headings are for convenience only and do not affect the meaning of any clause.",
  "THE PRODUCT. The parties shall together develop a disc drive for use with a home video game system, in accordance with the specifications agreed in writing from time to time.",
  "CARTRIDGES. Nothing in this Agreement shall affect the manufacture, licence or sale of any game supplied on a cartridge.",
  "STANDARDS. Each party shall perform its part with reasonable skill and care and shall keep proper records of the work done and the sums spent in doing it.",
  "CONFIDENCE. Neither party shall disclose to any other person any information received under this Agreement, except as required by law or with prior consent in writing.",
  "OPTICAL MEDIA. The party of the first part is granted exclusive worldwide rights in all games published on CD-ROM optical media for use with the Product.",
  "TERM. This Agreement takes effect on signature and continues until it is ended in accordance with the clauses that follow.",
  "NOTICES. Any notice shall be given in writing and shall be taken to have been received on the third working day after posting.",
  "ASSIGNMENT. Neither party may assign, transfer or charge any right under this Agreement without the prior consent of the other, such consent not to be unreasonably withheld.",
  "WAIVER. No failure or delay in exercising any right shall be taken as a waiver of that right.",
  "WHOLE AGREEMENT. This document sets out the whole of the agreement between the parties and replaces every earlier understanding, whether written or spoken.",
];
/** the one that gives Sony the games on disc */
const COUNTS = 5;
const LINE = "DISC GAMES: SONY CONTROLS";

const TYPE = { size: 19, step: 27, gap: 13, left: 92, indent: 50, top: 236 };
const W = 1000;
const mix = (a: number, b: number, k: number) => a + (b - a) * k;
/** the rows of every clause, and where each starts down the page */
const SET = (() => {
  const n = Math.floor((W - 2 * TYPE.left - TYPE.indent) / (0.6 * TYPE.size)); // Courier: every letter as wide as the next
  let y = TYPE.top;
  return CLAUSES.map((text) => {
    const rows = [""];
    for (const word of text.split(" ")) {
      const i = rows.length - 1;
      if (rows[i] && rows[i].length + 1 + word.length > n) rows.push(word);
      else rows[i] += (rows[i] && " ") + word;
    }
    const at = y;
    y += rows.length * TYPE.step + TYPE.gap;
    return { rows, y: at };
  });
})();
const LAST = SET[SET.length - 1];
/** clause: how far down the page the middle of the clause that counts is */
export const DEAL = {
  w: W,
  h: LAST.y + LAST.rows.length * TYPE.step + 150,
  clause: SET[COUNTS].y + (SET[COUNTS].rows.length * TYPE.step) / 2 - 0.15 * TYPE.size,
};
export const DEAL_CURL: Curl[] = [{ corner: "tl", leg: 260, lift: 34 }, { corner: "br", leg: 300, lift: 26 }]; // prettier-ignore

const PAGE = "#E6DCC6";
const INK = [20, 17, 14];

/** The paper's fibre as heights, one tile of it at page size: the point itself, and its mean over about 2, 8 and 32 px. */
const TILE = 1024;
let fibre: Float32Array[] | undefined;
const fibreMaps = () => {
  if (fibre) return fibre;
  const im = getImage(PAPER);
  return (fibre = [0, 1, 4, 16].map((blur) => {
    const c = document.createElement("canvas");
    c.width = c.height = TILE;
    const g = c.getContext("2d", { willReadFrequently: true })!;
    g.filter = blur ? `blur(${blur}px)` : "none";
    for (const x of [-TILE, 0, TILE]) for (const y of [-TILE, 0, TILE]) g.drawImage(im, x, y, TILE, TILE); // the neighbours too, so the blur wraps round
    const d = g.getImageData(0, 0, TILE, TILE).data;
    return Float32Array.from({ length: TILE * TILE }, (_, k) => (d[4 * k] + d[4 * k + 1] + d[4 * k + 2]) / 765);
  }));
};
const step = (a: number, b: number, x: number) => {
  const k = Math.max(0, Math.min(1, (x - a) / (b - a)));
  return k * k * (3 - 2 * k);
};
/** Prints a canvas of type on paper by the rules of the engine's ink (flat.tsx INK_GLSL): the soft edge breaks up where the fibre
 *  stands proud, and the paper takes less of it there. The type's own grey is how much ink each letter got. fine: 1 for big type. */
const press = (type: HTMLCanvasElement, res: number, soak: number, fine: number) => {
  const [w, h] = [type.width, type.height];
  const out = document.createElement("canvas");
  [out.width, out.height] = [w, h];
  const g = out.getContext("2d", { willReadFrequently: true })!;
  g.filter = `blur(${soak * res}px)`; // how far the ink runs past a letter's edge
  g.drawImage(type, 0, 0);
  const im = g.getImageData(0, 0, w, h);
  const [h0, h1, h3, h5] = fibreMaps();
  const d = im.data;
  for (let y = 0, i = 0; y < h; y++)
    for (let x = 0; x < w; x++, i += 4) {
      if (d[i + 3] < 3) continue;
      const k = (((y / res) | 0) % TILE) * TILE + (((x / res) | 0) % TILE);
      const bx = (h0[k] - h3[k]) * 85;
      const by = (h1[k] - h3[k]) * 156;
      const bz = (h3[k] - h5[k]) * 154;
      const pin = step(2, 2.7, bx - 0.1 * by);
      const blotch = step(0, 2.4, 0.5 * bx + 0.45 * by + 0.2 * bz);
      const edge = 0.5 + 0.3 * fine * Math.max(-1, Math.min(1, 0.22 * bx + 0.45 * by));
      const dry = step(0.9, 2.6, 0.8 * bz + 0.35 * by); // a swell of the paper that the type hardly touched
      const ink = 0.945 * (d[i] / 255) * (1 - fine * (0.12 * blotch + 0.5 * pin)) * (1 - 0.3 * dry);
      d[i + 3] = 255 * step(edge - 0.34, edge + 0.34, d[i + 3] / 255) * ink;
      d[i] = INK[0];
      d[i + 1] = INK[1];
      d[i + 2] = INK[2];
    }
  g.putImageData(im, 0, 0);
  return out;
};
/** a bare canvas to set type on */
const bare = (w: number, h: number, res: number) => {
  const c = document.createElement("canvas");
  [c.width, c.height] = [Math.ceil(w * res), Math.ceil(h * res)];
  const g = c.getContext("2d", { willReadFrequently: true })!;
  g.scale(res, res);
  g.textBaseline = "alphabetic";
  /** one row, letter by letter: the machine is even, its ribbon isn't */
  const row = (text: string, x: number, y: number, size: number, bold = false, ink = 1) => {
    g.font = `${bold ? 700 : 400} ${size}px ${fam(ROLE.mono)}`;
    const r = (k: string) => random(`${text}${x}${k}`);
    const p = 6.3 * r("p");
    [...text].forEach((ch, i) => {
      if (ch === " ") return;
      const v = Math.round(255 * Math.min(1, ink * (0.9 + 0.08 * Math.sin(0.21 * i + p) + 0.14 * (r(`k${i}`) - 0.5))));
      g.fillStyle = `rgb(${v},${v},${v})`;
      g.fillText(ch, x + i * 0.6 * size + 0.02 * size * (r(`x${i}`) - 0.5), y + 0.03 * size * (r(`y${i}`) - 0.5));
    });
  };
  const rule = (x: number, y: number, long: number, thick: number) => {
    g.fillStyle = "rgb(205,205,205)";
    g.fillRect(x, y, long, thick);
  };
  return { c, row, rule };
};
const paperCanvas = (w: number, h: number, res: number, fx: Fx) => {
  const c = document.createElement("canvas");
  [c.width, c.height] = [Math.ceil(w * res), Math.ceil(h * res)];
  const g = c.getContext("2d")!;
  g.scale(res, res);
  paperRect(g, PAGE, 0, 0, w, h, fx);
  g.setTransform(1, 0, 0, 1, 0, 0);
  return { c, g };
};

export const dealCanvas = (res: number, fx: Fx) => {
  const { w, h } = DEAL;
  const { c, g } = paperCanvas(w, h, res, fx);
  const { c: type, row, rule } = bare(w, h, res);
  const m = TYPE.left;
  row(TITLE, m, 126, 42, true, 0.96);
  row("SONY / NINTENDO", m, 170, 25, true, 0.94);
  row("1988", w - m - 4 * 15, 170, 25, true, 0.94);
  rule(m, 192, w - 2 * m, 2);
  SET.forEach(({ rows, y }, i) => {
    row(`${i + 1}.`, m, y + TYPE.size, TYPE.size, false, 0.9);
    rows.forEach((text, l) => row(text, m + TYPE.indent, y + TYPE.size + l * TYPE.step, TYPE.size, false, 0.84 + 0.1 * random(`row${i}.${l}`)));
  });
  for (const x of [m, w - m - 360]) {
    row("Signed", x, h - 62, TYPE.size, false, 0.9);
    rule(x + 78, h - 60, 282, 1.6);
  }
  g.drawImage(press(type, res, 0.28, 0.55), 0, 0);
  return c;
};

// ---- the line, on its own strip
const STRIP = { w: 920, h: 124, size: 54 };
const LEAN = 0.42; // radians it's turned up to us
/** how far a torn edge is off its straight line, at x px along it */
const ragged = (seed: string) => {
  const wave = (k: number, cell: number) => (x: number) => {
    const i = Math.floor(x / cell);
    const u = x / cell - i;
    return mix(random(`${seed}${k}.${i}`), random(`${seed}${k}.${i + 1}`), u * u * (3 - 2 * u)) - 0.5;
  };
  const layers: [number, (x: number) => number][] = [[9, wave(0, 190)], [5, wave(1, 47)], [3.2, wave(2, 13)], [2, wave(3, 4.1)]]; // prettier-ignore
  return (x: number) => layers.reduce((s, [a, f]) => s + a * f(x), 0);
};
const stripCanvas = (res: number, fx: Fx) => {
  const { w, h, size } = STRIP;
  const { c, g } = paperCanvas(w, h, res, fx);
  const { c: type, row } = bare(w, h, res);
  row(LINE, (w - LINE.length * 0.6 * size) / 2, h / 2 + 0.3 * size, size, true, 1.2);
  g.drawImage(press(type, res, 0.4, 0.9), 0, 0);
  // torn out along a ruler: the paper's pale core shows past the printed face, a little wider here and there
  const [top, low, coreT, coreL] = ["t", "l", "ct", "cl"].map(ragged);
  const along = Array.from({ length: Math.ceil(w / 1.5) + 1 }, (_, i) => 1.5 * i);
  const shape = (t: (x: number) => number, l: (x: number) => number) => {
    const p = new Path2D();
    along.forEach((x, i) => (i ? p.lineTo(x, t(x)) : p.moveTo(x, t(x))));
    [...along].reverse().forEach((x) => p.lineTo(x, l(x)));
    p.closePath();
    return p;
  };
  const cut = (of: Path2D, blur: number, fill: (k: CanvasRenderingContext2D) => void) => {
    const out = document.createElement("canvas");
    [out.width, out.height] = [c.width, c.height];
    const k = out.getContext("2d")!;
    k.scale(res, res);
    k.filter = `blur(${blur * res}px)`;
    k.fill(of);
    k.filter = "none";
    k.globalCompositeOperation = "source-in";
    fill(k);
    k.globalCompositeOperation = "source-over";
    k.setTransform(1, 0, 0, 1, 0, 0);
    return { out, k };
  };
  const core = cut(shape((x) => 12 + top(x), (x) => h - 12 + low(x)), 0.5, (k) => {
    k.fillStyle = "#F4EEDF";
    k.fillRect(0, 0, w, h);
  });
  const face = cut(shape((x) => 15 + top(x) + 1.3 * Math.abs(coreT(x)), (x) => h - 15 + low(x) - 1.3 * Math.abs(coreL(x))), 0.6, (k) => k.drawImage(c, 0, 0, w, h));
  core.k.drawImage(face.out, 0, 0);
  return core.out;
};

const usePaperMat = (fs: string, uniforms: Record<string, THREE.IUniform>, solid = false) => {
  const { pool, paper } = useBoard();
  const mat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: W_VS,
        fragmentShader: fs,
        uniforms: { paperMap: { value: paper }, relief: { value: 5 }, sheen: { value: 0.14 }, shine: { value: 70 }, ...uniforms, ...pool },
        transparent: true,
        premultipliedAlpha: true,
        depthWrite: solid,
      }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [uniforms.map.value, paper, pool],
  );
  setGround(mat, "paper");
  useEffect(() => () => mat.dispose(), [mat]);
  return mat;
};
const SOFT_FS = /* glsl */ `
uniform sampler2D map; uniform float opacity; uniform vec2 size; uniform float far;
${POOL_GLSL}
varying vec2 vUv; varying vec3 vW;
${RELIEF_WORLD}
void main() {
  // out of focus: a disc of taps, a little wider the farther a place on the page is from the line
  float r = far * mix(0.75, 1.0, smoothstep(80.0, 420.0, abs((1.0 - vUv.y) * size.y - ${DEAL.clause.toFixed(1)})));
  vec4 c = vec4(0.0);
  for (int i = 0; i < 24; i++) {
    float a = 2.39996 * float(i);
    c += texture2DLodEXT(map, vUv + r * sqrt((float(i) + 0.5) / 24.0) * vec2(cos(a), sin(a)) / size, log2(max(1.0, r)));
  }
  c /= 24.0;
  c.rgb *= 1.0 - 0.05 * far; // and it drops back a little
  gl_FragColor = vec4(litW(c.rgb * poolRGB(vW), c.a, vUv * size, poolLight(vF)), c.a) * opacity;
}`;
/** The page once more over itself, as a lens sees it that is focused on something above it: out of focus by far(t) px. */
export const SoftDeal: React.FC<{ tex: THREE.Texture; z: number; far: (t: number) => number }> = ({ tex, z, far }) => {
  const geo = useSheetGeo(DEAL.w, DEAL.h, DEAL_CURL);
  const mat = usePaperMat(SOFT_FS, { map: { value: tex }, opacity: { value: 1 }, far: { value: 0 }, size: { value: new THREE.Vector2(DEAL.w, DEAL.h) } });
  const mesh = useRef<THREE.Mesh>(null);
  useAnim((t) => {
    const r = far(t);
    mat.uniforms.far.value = r;
    mat.uniforms.opacity.value = Math.min(1, r);
    mesh.current!.visible = r > 0.02;
  });
  return <mesh ref={mesh} geometry={geo} material={mat} position={[0, -(DEAL.h / 2 - DEAL.clause), z]} renderOrder={2.2} />;
};

const RIM = 24;
const RIM_FS = /* glsl */ `
uniform float marks; uniform vec2 size; varying vec2 vUv;
void main() {
  vec2 d = (0.5 - abs(vUv - 0.5)) * size; // from the rim's own edge
  d -= vec2(14.0, vUv.y > 0.5 ? 4.0 : 14.0); // the far edge is the softest, so it reaches farther there
  gl_FragColor = vec4(0.0, 0.0, 0.0, marks * smoothstep(0.0, 6.0, min(d.x, d.y)));
}`;
/** Nothing you see: it marks the page as paper a little past its edge. The lens blurs that edge over the dark desk, and the grade
 *  would turn the blur cobalt: a thin blue line round a page in low light. on(t): 0 to 1. */
export const DealRim: React.FC<{ z: number; on: (t: number) => number }> = ({ z, on }) => {
  const [w, h] = [DEAL.w + 2 * RIM, DEAL.h + 2 * RIM];
  const geo = useSheetGeo(w, h, DEAL_CURL);
  const mat = useMemo(
    () => setGround(new THREE.ShaderMaterial({ vertexShader: W_VS, fragmentShader: RIM_FS, uniforms: { marks: { value: 0 }, size: { value: new THREE.Vector2(w, h) } }, transparent: true, premultipliedAlpha: true, depthWrite: false }), "paper"),
    [w, h],
  );
  useEffect(() => () => mat.dispose(), [mat]);
  const mesh = useRef<THREE.Mesh>(null);
  const now = useRef(0);
  useAnim((t) => {
    now.current = on(t);
    mesh.current!.visible = now.current > 0;
  });
  return (
    <mesh
      ref={mesh}
      geometry={geo}
      material={mat}
      position={[0, -(DEAL.h / 2 - DEAL.clause), z]}
      renderOrder={2.15}
      onBeforeRender={(_gl, _scene, cam) => {
        mat.uniforms.marks.value = cam.layers.mask === 1 << GROUND_LAYER ? now.current : 0; // only while the papers are marked
        mat.uniformsNeedUpdate = true;
      }}
    />
  );
};

const STRIP_FS = /* glsl */ `
uniform sampler2D map; uniform vec2 size; uniform float lit;
${POOL_GLSL}
varying vec2 vUv; varying vec3 vW;
${RELIEF_WORLD}
void main() {
  vec4 c = texture2D(map, vUv);
  if (c.a < 0.01) discard;
  gl_FragColor = vec4(litW(c.rgb * poolRGB(vW) * lit, c.a, vUv * size, poolLight(vF)), c.a);
}`;
/** The line that counts, on a strip of the same paper: at `at` it comes up off the clause, on twos, to `up` px over the page. size(t): it
 *  comes nearer while the page falls away from it. */
export const Strip: React.FC<{ at: number; up: number; size?: (t: number) => number; lit?: (t: number) => number; rot?: number }> = ({ at, up, size = () => 1, lit = () => 1, rot = -0.8 }) => {
  const v = useGLVideo();
  const tex = useTex(() => worldTex(stripCanvas(2.4 * v.res, v.fx)), [v.res, v.fx])!;
  const geo = useSheetGeo(STRIP.w, STRIP.h, [{ corner: "l", leg: 420, lift: 14 }, { corner: "r", leg: 340, lift: 24 }]); // prettier-ignore
  const mat = usePaperMat(STRIP_FS, { map: { value: tex }, size: { value: new THREE.Vector2(STRIP.w, STRIP.h) }, sheen: { value: 0.05 }, lit: { value: 1 } }, true);
  const wide = useShadowMat(STRIP.w, STRIP.h - 24);
  const near = useShadowMat(STRIP.w, STRIP.h - 24);
  const card = useRef<THREE.Mesh>(null);
  const a = useRef<THREE.Mesh>(null);
  const b = useRef<THREE.Mesh>(null);
  useAnim((t) => {
    const show = Math.round(t) >= at;
    card.current!.visible = a.current!.visible = b.current!.visible = show;
    if (!show) return;
    mat.uniforms.lit.value = lit(t);
    const k = interpolate(on2s(t, at) - at, [0, 4, 8, 12, 16, 20], [0.12, 0.5, 0.86, 1.04, 1.01, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" });
    const s = mix(TYPE.size / STRIP.size, 1, k) * size(t);
    const lean = LEAN * k;
    const z = 9 + up * k + 0.5 * STRIP.h * s * Math.sin(lean); // its lower edge is the one that's near the page
    const r = (-rot * k * Math.PI) / 180;
    card.current!.position.set(0, 0, z);
    card.current!.rotation.set(lean, 0, r);
    card.current!.scale.setScalar(s);
    // the lamp is up the desk and to the left: one soft shadow, and a closer one inside it
    const under = (m: THREE.Mesh, sh: typeof wide, x: number, y: number, sigma: number, alpha: number) => {
      sh.place(m, x, y, r, sigma / s, alpha);
      m.scale.multiplyScalar(s);
      m.position.z = 8;
    };
    under(a.current!, wide, 0.26 * z, -0.34 * z, 4 + 0.24 * z, 0.62);
    under(b.current!, near, 0.1 * z, -0.16 * z - 4, 2 + 0.07 * z, 0.5);
  });
  return (
    <>
      <mesh ref={a} material={wide.mat} renderOrder={2.5}>
        <planeGeometry args={[1, 1]} />
      </mesh>
      <mesh ref={b} material={near.mat} renderOrder={2.5}>
        <planeGeometry args={[1, 1]} />
      </mesh>
      <mesh ref={card} geometry={geo} material={mat} renderOrder={2.6} />
    </>
  );
};
