import React, { useEffect, useMemo, useRef } from "react";
import { Easing, interpolate, random, staticFile } from "remotion";
import * as THREE from "three";
import { getImage, preImage, useTex, worldTex } from "../../gl/assets";
import { Cord3D, P3 } from "../../gl/cord";
import { DeskObject } from "../../gl/desk";
import { GLProps, GLSceneDef, setGround, useAnim, useGLVideo, World } from "../../gl/engine";
import { on2s, paperRect, PRINT_WHITE } from "../../gl/flat";
import { TornPose, TornPrint, tornAsset } from "../../gl/torn";
import { Board, Curl, Focus, OnBoard, PHOTO_FS, useBoard, useSheetGeo, W_VS } from "../../gl/world";
import { CamKey } from "../../lib/Depth";
import { Fx, photoLookOf } from "../../lib/Finish";
import { fam, ROLE } from "../../lib/Type";
import { DataDiscs, DiscPose } from "./discs";
import { DEAL, DEAL_CURL, dealCanvas, DealRim, SoftDeal, Strip } from "./page";

/**
 * The photo that tears, and act 2 under it: one table in the dark, one small cold lamp, no cut. The print lies over the old deal. It
 * tears, the camera whips along the cord of Nintendo's pad to Philips, where its plug snaps down, and back to the deal. One line of the
 * small print comes up off the page, and every disc slides out from under it. At last the pad is dragged away behind Sony's half.
 * Everything lies close together, so no frame is ever bare table. Desk px, y down; that one line lies at 0, 0.
 */
const SIZE: [number, number] = [14000, 14000];
/** everything lies there before the first frame */
const LONG_AGO = -400;
const DEG = Math.PI / 180;
const TILT = 50;

// ---- when, in the scene's frames (it starts at 11.13 s)
const TEAR = 28; // "dumped"
const ITS = 97; // "Its new partner": the light goes to the cord
const LEAVE = 137; // along it, as "partner" ends
const PHILIPS = 159; // "Philips."
const BACK = 231; // "Nintendo's boss": the same way back
const OVER = 253; // over the page
const READ = 294; // "read"
const AGAIN = 325; // "again": back to the line
const LIFT = 347; // the line comes up off the page, before "Sony would"
const UP = 40; // this far over it
const SOFT = 5; // and what's under it is this far out of focus, page px
const IN = 367; // the dolly zoom
const OUT_AT = 447; // "every game": the discs
const OUT = 531; // it ends, with "discs"
const DOWN = 538; // round to Sony's half
const DRAG = 587; // "walked"
const REST = 642; // the camera is locked, before "without"

const clamp = { extrapolateLeft: "clamp", extrapolateRight: "clamp" } as const;
const soft = { easing: Easing.inOut(Easing.cubic), ...clamp } as const;
const mix = (a: number, b: number, k: number) => a + (b - a) * k;

const INK = "#14110E";
const typer = (g: CanvasRenderingContext2D) => (text: string, x: number, y: number, size: number, right = false) => {
  g.font = `700 ${size}px ${fam(ROLE.mono)}`;
  g.textAlign = right ? "right" : "left";
  g.fillText(text, x, y);
  g.textAlign = "left";
};
const sheet = (w: number, h: number, res: number, color: string, fx: Fx) => {
  const c = document.createElement("canvas");
  c.width = Math.ceil(w * res);
  c.height = Math.ceil(h * res);
  const g = c.getContext("2d")!;
  g.scale(res, res);
  paperRect(g, color, 0, 0, w, h, fx);
  g.textBaseline = "alphabetic";
  return { c, g };
};

/** Laid over the deal, with its curl: another state of it coming up, or its shade. */
const Over: React.FC<{ tex: THREE.Texture; z: number; o: (t: number) => number }> = ({ tex, z, o }) => {
  const { pool, paper } = useBoard();
  const geo = useSheetGeo(DEAL.w, DEAL.h, DEAL_CURL);
  const mat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: W_VS,
        fragmentShader: PHOTO_FS,
        uniforms: { map: { value: tex }, opacity: { value: 0 }, lit: { value: 1 }, size: { value: new THREE.Vector2(DEAL.w, DEAL.h) }, paperMap: { value: paper }, relief: { value: 5 }, sheen: { value: 0.14 }, shine: { value: 70 }, ...pool },
        transparent: true,
        premultipliedAlpha: true,
        depthWrite: false,
      }), // prettier-ignore
    [tex, paper, pool],
  );
  setGround(mat, "paper");
  useEffect(() => () => mat.dispose(), [mat]);
  const mesh = useRef<THREE.Mesh>(null);
  useAnim((t) => {
    mat.uniforms.opacity.value = o(t);
    mesh.current!.visible = o(t) > 0.002;
  });
  return <mesh ref={mesh} geometry={geo} material={mat} position={[0, -(DEAL.h / 2 - DEAL.clause), z]} renderOrder={2.2} />;
};
const blackCanvas = () => {
  const c = document.createElement("canvas");
  c.width = c.height = 4;
  c.getContext("2d")!.fillRect(0, 0, 4, 4);
  return c;
};

// ---- the new one, and the plug that comes down on it
const NEW = { x: 1850, y: -900, w: 900, h: 1160, rot: 0 };
const newCanvas = (res: number, fx: Fx) => {
  const { w, h } = NEW;
  const { c, g } = sheet(w, h, res, "#E9E4D8", fx);
  g.fillStyle = INK;
  g.font = `400 250px ${fam(ROLE.title)}`;
  g.textAlign = "center";
  g.letterSpacing = "8px";
  g.fillText("PHILIPS", w / 2 + 4, 300);
  g.letterSpacing = "0px";
  g.textAlign = "left";
  const m = 82;
  g.fillRect(m, 352, w - 2 * m, 5);
  const type = typer(g);
  type("NEW PARTNER:", m, 450, 46);
  type("NINTENDO", w - m, 450, 46, true);
  type("DATE:", m, 526, 46);
  type("1991", w - m, 526, 46, true);
  return c;
};
const PLUG_IMG = staticFile("img/psp/plug.png");
/** it lies so that its collar meets the end of the cord (LAID) */
const PLUG_AT = { x: 1880, y: -574, rot: 13, w: 220 };
/** how high it is: it's been held over the page, and it's down on the word */
const plugUp = (t: number) => 18 + interpolate(on2s(t, PHILIPS) - PHILIPS, [-12, -8, -4, 0, 4, 8], [230, 200, 110, 0, 12, 0], clamp);

const SHADE_FS = /* glsl */ `
uniform sampler2D map; uniform float alpha; varying vec2 vUv;
void main() { gl_FragColor = vec4(0.0, 0.0, 0.0, alpha * texture2D(map, vUv).a); }
`;
/** The plug's shadow on the page: its outline, close and dark where it touches, further down the page and softer while it's in the air. */
const PlugShade: React.FC<{ plug: HTMLCanvasElement }> = ({ plug }) => {
  const [w, h] = [PLUG_AT.w, (PLUG_AT.w * plug.height) / plug.width];
  const B = 60;
  const [soft, tight] = [18, 5].map((blur) =>
    // eslint-disable-next-line react-hooks/rules-of-hooks
    useTex(() => {
      const c = document.createElement("canvas");
      [c.width, c.height] = [w + 2 * B, h + 2 * B].map(Math.ceil);
      const g = c.getContext("2d")!;
      g.filter = `blur(${blur}px)`;
      g.drawImage(plug, B, B, w, h);
      return worldTex(c);
    }, [plug]),
  );
  const mats = useMemo(() => [soft, tight].map((map) => new THREE.ShaderMaterial({ vertexShader: W_VS, fragmentShader: SHADE_FS, uniforms: { map: { value: map }, alpha: { value: 0 } }, transparent: true, premultipliedAlpha: true, depthWrite: false })), [soft, tight]);
  useEffect(() => () => mats.forEach((m) => m.dispose()), [mats]);
  const refs = [useRef<THREE.Mesh>(null), useRef<THREE.Mesh>(null)];
  useAnim((t) => {
    const up = plugUp(t);
    refs[0].current!.position.set(PLUG_AT.x + 0.3 * up + 4, -(PLUG_AT.y + 0.6 * up + 12), 8);
    refs[1].current!.position.set(PLUG_AT.x + 0.14 * up, -(PLUG_AT.y + 0.4 * up), 8);
    mats[0].uniforms.alpha.value = 0.62 / (1 + up / 160);
    mats[1].uniforms.alpha.value = 0.8 * Math.max(0, 1 - (up - 18) / 40);
  });
  return (
    <>
      {refs.map((ref, i) => (
        <mesh key={i} ref={ref} material={mats[i]} rotation={[0, 0, -PLUG_AT.rot * DEG]} renderOrder={2.4}>
          <planeGeometry args={[w + 2 * B, h + 2 * B]} />
        </mesh>
      ))}
    </>
  );
};

// ---- the discs: every game on them, fanned out from under the page that owns them
const DISC = 480;
/** rings round the page, the far one first: how many, how far out across and along the desk, how loosely they lie */
const RINGS = [[13, 1090, 1120, 150], [18, 740, 850, 60]]; // prettier-ignore
/** Where each ends up: round the page and half under it, open only at its far edge. They lie like roof tiles, each on the one above it. */
const FAN: (DiscPose & { go: number })[] = RINGS.flatMap(([n, rx, ry, loose], r) =>
  Array.from({ length: n }, (_, i) => {
    const j = (k: string) => random(`fan${k}${r}.${i}`) - 0.5;
    const a = (mix(-232, 52, i / (n - 1)) + 4 * j("a")) * DEG;
    return { x: rx * Math.cos(a) + loose * j("x"), y: -150 - ry * Math.sin(a) + loose * j("y"), rot: 360 * j("r"), up: 0, lean: 2.2 + 0.8 * j("l"), to: 90 + 60 * j("t"), go: 4 * Math.round(5 * random(`go${r}.${i}`)) };
  }).sort((a, b) => a.y - b.y),
);
/** the light on them, and on their page, goes out after him: 0 to 1 */
const gone = (t: number) => interpolate(t, [DRAG + 22, DRAG + 64], [0, 1], soft);
const discAt = (i: number, t: number): DiscPose => {
  const d = FAN[i];
  const at = OUT_AT + d.go;
  const k = interpolate(on2s(t, at) - at, [0, 4, 8, 12, 16, 20, 24], [0.16, 0.5, 0.74, 0.89, 0.965, 0.995, 1], clamp) * (Math.round(t) < at ? 0 : 1);
  return { ...d, hide: Math.round(t) < at, x: mix(0.26 * d.x, d.x, k), y: mix(Math.max(-460, Math.min(220, 0.4 * d.y)), d.y, k), rot: d.rot - 70 * Math.sign(d.x) * (1 - k) };
};

// ---- Nintendo's pad and its cord
const PAD_IMG = staticFile("img/psp/pad.png");
const PAD_W = 560;
type Lie = { x: number; y: number; rot: number; pitch: number };
const LIES: Lie = { x: 60, y: -1290, rot: 11, pitch: 0 }; // up the desk from the page, covering no word
/** it's dragged this way, out of the light: where it would be after `far` px */
const AWAY = { x: 0.1, y: -0.995, rot: 6 };
const farAt = (t: number) => interpolate(t - DRAG, [0, 4, 12, 40, 72, 104, 124], [0, 46, 84, 260, 760, 1700, 2500], clamp);
/** and there's no light where it goes: it's lost in the dark with the last "Sony" */
const seen = (t: number) => interpolate(t, [DRAG + 62, DRAG + 116], [1, 0], clamp);
const padAt = (t: number): Lie => {
  if (Math.round(t) < DRAG) return LIES;
  const q = on2s(t, DRAG);
  const far = farAt(q);
  const wag = 5 * Math.sin((q - DRAG) / 9) * Math.min(1, (q - DRAG) / 20);
  return { x: LIES.x + AWAY.x * far, y: LIES.y + AWAY.y * far, rot: mix(LIES.rot, AWAY.rot, Math.min(1, far / 260)) + wag, pitch: 24 * Math.min(1, (q - DRAG) / 8) };
};
/** how the cord lies between the pad and its plug */
const LAID: P3[] = [[300, -1500, 4], [600, -1500, 2], [900, -1410, 2], [1130, -1210, 2], [1230, -960, 2], [1270, -720, 2], [1380, -540, 3], [1560, -468, 6], [1786, -543, 18]]; // prettier-ignore
/** what it lies like while its plug is up: the last of it hangs from there */
const laid = (t: number) => {
  const up = plugUp(t) - 18;
  return up < 0.01 ? LAID : LAID.map(([x, y, z], i): P3 => [x, y, z + up * [0, 0, 0, 0, 0, 0, 0.12, 0.5, 1][i]]);
};
const cordAt = (t: number, ph: number): P3[] => {
  const p = padAt(t);
  const [px, py] = [(0.5695 - 0.5) * PAD_W, (0.178 - 0.5) * ph]; // where it goes in
  const [c, s] = [Math.cos(p.rot * DEG), Math.sin(p.rot * DEG)];
  const k = Math.min(1, p.pitch / 24);
  const [cp, sp] = [Math.cos(p.pitch * DEG), Math.sin(p.pitch * DEG)];
  const mid = 13 + 0.45 * (ph * Math.abs(c) + PAD_W * Math.abs(s)) * sp; // how high the pad's middle is, as DeskObject lifts it
  /** a point of the pad, from its collar, as it lies or is lifted: the cord never leaves it */
  const plug = (dx: number, dy: number, over = 1): P3 => {
    const down = s * (px + dx) + c * (py + dy);
    return [p.x + c * (px + dx) - s * (py + dy), p.y + down * cp + over * sp, mid - down * sp + over * cp];
  };
  const out = plug(mix(24, 0, k), mix(-100, -58, k));
  const own = [plug(0, 14), plug(0, mix(-30, -22, k)), [out[0], out[1], mix(8, out[2], k)] as P3];
  const [x0, y0, z0] = own[2];
  const slack = laid(t);
  const straight = (to: P3, sag: number) => slack.map((_, i): P3 => [0, 1].map((j) => mix([x0, y0][j], to[j], (i + 1) / slack.length)).concat(Math.max(3, mix(z0, to[2], (i + 1) / slack.length) - sag * Math.sin((Math.PI * (i + 1)) / slack.length))) as P3); // never under the table
  const blend = (a: P3[], b: P3[], q: number) => a.map((v, i) => v.map((n, j) => mix(n, b[i][j], q)) as P3);
  const rest = blend(slack, straight([LIES.x + 5200 * AWAY.x, LIES.y + 5200 * AWAY.y, 60], 90), interpolate(t, [DRAG - 14, DRAG], [0, 1], { easing: Easing.in(Easing.quad), ...clamp }));
  return [...own, ...rest];
};
const photoCanvas = (img: string, w: number, res: number, filter: string, light = 1) => {
  const im = getImage(img);
  const c = document.createElement("canvas");
  c.width = Math.ceil(w * res);
  c.height = Math.round((c.width * im.height) / im.width);
  const g = c.getContext("2d")!;
  g.imageSmoothingQuality = "high";
  g.filter = `${filter || ""} brightness(${light})`.trim();
  g.drawImage(im, 0, 0, c.width, c.height);
  return c;
};

// ---- the photo of the two of them
const PRINT_IMG = staticFile("img/psp/print.png");
/** its size and white border, and where its middle is while it's whole */
const PRINT = { w: 880, h: 1512, border: 34, x: 0, y: -155, up: 48 };
/** where the two halves come to rest: where the middle of the whole print would be */
const SONY = { x: -481.6, y: 957.9, rot: -5 };
const NINTENDO = { x: 512, y: 930, rot: 8 };
/** the printed name on Sony's half, desk px */
const NAME: [number, number] = [-643, 805];
const tornAt = (to: typeof SONY) => (t: number): TornPose => {
  const a = on2s(t, TEAR) - TEAR;
  const go = interpolate(a, [20, 50], [0, 1], { easing: Easing.bezier(0.3, 0, 0.25, 1), ...clamp });
  return {
    x: mix(PRINT.x, to.x, go),
    y: mix(PRINT.y, to.y, go),
    rot: mix(0, to.rot, go),
    up: mix(PRINT.up, 9, go) + 90 * Math.sin(Math.PI * go),
    bend: interpolate(a, [16, 48], [0, 1], soft),
    tip: PRINT.h * interpolate(a, [0, 4, 20, 32], [0, 0.07, 1, 1.6], clamp),
    apart: interpolate(a, [0, 6, 22, 34, 48], [0, 60, 250, 170, 0], clamp),
  };
};
const printCanvas = (res: number) => {
  const c = document.createElement("canvas");
  c.width = Math.ceil(PRINT.w * res);
  c.height = Math.ceil(PRINT.h * res);
  const g = c.getContext("2d")!;
  g.imageSmoothingQuality = "high";
  g.scale(res, res);
  g.fillStyle = PRINT_WHITE;
  g.fillRect(0, 0, PRINT.w, PRINT.h);
  g.drawImage(getImage(PRINT_IMG), PRINT.border, PRINT.border, PRINT.w - 2 * PRINT.border, PRINT.h - 2 * PRINT.border);
  return c;
};

const Table: React.FC<{ from: number }> = ({ from }) => {
  const v = useGLVideo();
  const deal = useTex(() => worldTex(dealCanvas(2.4 * v.res, v.fx)), [v.res, v.fx])!;
  const black = useTex(() => worldTex(blackCanvas()), [])!;
  const next = useTex(() => worldTex(newCanvas(1.7 * v.res, v.fx)), [v.res, v.fx])!;
  const plug = useMemo(() => photoCanvas(PLUG_IMG, PLUG_AT.w, 2 * v.res, photoLookOf(v.fx).filter), [v.res, v.fx]);
  const print = useMemo(() => printCanvas(1.6 * v.res), [v.res]);
  const pad = useMemo(() => photoCanvas(PAD_IMG, PAD_W, 1.6 * v.res, photoLookOf(v.fx).filter), [v.res, v.fx]);
  const padFar = useMemo(() => photoCanvas(PAD_IMG, PAD_W, 0.8 * v.res, photoLookOf(v.fx).filter, 1.6), [v.res, v.fx]); // far from the lamp it has to be seen to go
  const at = from + LONG_AGO;
  const ph = (PAD_W * pad.height) / pad.width;
  return (
    <>
      <DataDiscs n={FAN.length} w={DISC} at={discAt} lit={(t) => 1 - 0.72 * gone(t)} />
      <OnBoard tex={deal} x={0} y={DEAL.h / 2 - DEAL.clause} w={DEAL.w} h={DEAL.h} at={LONG_AGO} lift={6} curl={DEAL_CURL} />
      <DealRim z={6.2} on={(t) => interpolate(t, [BACK + 8, OVER], [0, 1], clamp)} />
      <SoftDeal tex={deal} z={6.5} far={(t) => SOFT * interpolate(t, [LIFT, LIFT + 18], [0, 1], soft)} />
      <Strip at={LIFT} up={UP} size={(t) => interpolate(t, [IN, OUT], [1, 1.2], soft)} lit={(t) => 1 - 0.45 * interpolate(t, [DOWN, DOWN + 50], [0, 1], soft) - 0.25 * gone(t)} />
      <Over tex={black} z={7} o={(t) => 0.4 * interpolate(t, [DOWN, DOWN + 50], [0, 1], soft) + 0.28 * gone(t)} />
      <OnBoard tex={next} x={NEW.x} y={NEW.y} w={NEW.w} h={NEW.h} rot={NEW.rot} at={LONG_AGO} lift={6} curl={[{ corner: "tr", leg: 240, lift: 30 }, { corner: "bl", leg: 260, lift: 24 }]} />
      <PlugShade plug={plug} />
      <DeskObject canvas={plug} qw={PLUG_AT.w} qh={(PLUG_AT.w * plug.height) / plug.width} x={PLUG_AT.x} y={PLUG_AT.y} at={at} rot={PLUG_AT.rot} up={7} pose={(t) => ({ ...PLUG_AT, up: plugUp(t) })} />
      <DeskObject canvas={pad} qw={PAD_W} qh={ph} x={LIES.x} y={LIES.y} at={at} rot={LIES.rot} up={8} pose={(t) => ({ ...padAt(t), o: seen(t) })} />
      <DeskObject canvas={padFar} qw={PAD_W} qh={ph} x={LIES.x} y={LIES.y} at={at} rot={LIES.rot} up={9} pose={(t) => ({ ...padAt(t), o: interpolate(t, [DRAG - 20, DRAG + 24], [0, 1], clamp) * seen(t) })} />
      <Cord3D path={(t) => cordAt(t, ph)} r={6} color="#1F1F25" gloss={0.5} glint={(t) => interpolate(t, [DRAG - 16, DRAG - 4], [0.05, 0.5], clamp) * seen(t)} seg={150} />
      <TornPrint print={print} side="left" x={PRINT.x} y={PRINT.y} w={PRINT.w} h={PRINT.h} lift={9} soft move={tornAt(SONY)} curl={[{ corner: "r", leg: 640, lift: 230 }, { corner: "tl", leg: 420, lift: 60 }, { corner: "bl", leg: 380, lift: 40 }]} />
      <TornPrint print={print} side="right" whole x={PRINT.x} y={PRINT.y} w={PRINT.w} h={PRINT.h} lift={10} soft move={(t) => ({ ...tornAt(NINTENDO)(t), up: tornAt(NINTENDO)(t).up + 0.8 })} curl={[{ corner: "l", leg: 640, lift: 230 }, { corner: "tr", leg: 420, lift: 60 }, { corner: "br", leg: 380, lift: 40 }]} />
    </>
  );
};

/** straight down on the whole print, and over the table once it has torn */
const FLAT = { x: 0, y: -117, z: -290, rx: -50, ry: 0, fov: 50 };
const HALVES = { x: 0, y: 250, z: -1860, rx: -28 };
const KEYS: CamKey[] = [
  { f: 0, ...FLAT },
  { f: TEAR + 8, x: FLAT.x },
  { f: TEAR + 52, ...HALVES, ease: "smooth" },
  { f: ITS, x: HALVES.x },
  { f: LEAVE, x: 150, y: -190, z: -1700, ease: "smooth" },
  { f: PHILIPS, x: NEW.x, y: NEW.y, z: -300, rx: -22, bank: 2.5, ease: "smooth" },
  { f: BACK, z: -220, ease: "linear" },
  { f: OVER, x: 43, y: 36, z: -1880, rx: 0, fov: 34, bank: 2.5, ease: "smooth" },
  { f: IN, z: -1660, ease: "linear" },
  { f: OUT, z: -200, fov: 80, ease: "smooth" },
  { f: DOWN, x: 43 },
  { f: REST, x: -612, y: 800, z: 430, rx: 15, ry: -17, fov: 60, bank: 2, ease: "smooth" },
  { f: 743, x: -612 },
];
const FOCUS: Focus[] = [
  { f: 0, on: [PRINT.x, PRINT.y, PRINT.up] },
  { f: TEAR + 52, on: [0, 0, 5], rack: 44 },
  { f: PHILIPS, on: [NEW.x, -1020, 6], rack: PHILIPS - LEAVE },
  { f: OVER, on: [0, 0, 5], rack: OVER - BACK },
  { f: DOWN + 12, on: [...NAME, 30], rack: 22 },
];

/** The one lamp: over the print, over the table, along the cord to Philips, back to read the deal line by line, then wide, and over the name. */
const LAMP: [number, number, number, number][] = [
  // frame, x, y, how wide
  [0, 0, -155, 1900], [TEAR + 10, 0, -155, 1900], [TEAR + 52, 0, 420, 1250], [ITS, 0, 420, 1250], [LEAVE, 420, -700, 1050],
  [PHILIPS, NEW.x, -980, 620], [BACK, NEW.x, -980, 620],
  [OVER, -160, -640, 270], // the heading
  [READ - 8, -230, -215, 215], [READ + 10, 210, -200, 200], // along the first lines
  [READ + 22, 40, 128, 190], [AGAIN, 66, 140, 190], // past the one that counts, and it stops
  [AGAIN + 12, 20, -4, 235], [IN, 0, 0, 250], [IN + 62, 0, -140, 730], [DOWN, 0, -140, 730],
  [DOWN + 62, NAME[0] + 120, NAME[1] - 260, 730],
]; // prettier-ignore
const lampNow = (f: number, k: 1 | 2 | 3) => {
  const i = Math.max(0, LAMP.findIndex(([at], n) => n === LAMP.length - 1 || f < LAMP[n + 1][0]) ?? 0);
  const [a, b] = [LAMP[i], LAMP[Math.min(LAMP.length - 1, i + 1)]];
  return a === b ? a[k] : interpolate(f, [a[0], b[0]], [a[k], b[k]], { easing: Easing.inOut(Easing.sin), ...clamp });
};

/** A second light, the same lamp passed over the discs, round the page from its far left corner to its far right one; the rest of the
 *  time the two are one. */
const SWEEP = [OUT_AT + 22, OUT + 2];
const sweep = (f: number): [number, number] => {
  const k = interpolate(f, [SWEEP[0] - 18, SWEEP[0], SWEEP[1], SWEEP[1] + 12], [0, 1, 1, 0], soft);
  const a = interpolate(f, SWEEP, [-205, 25], { easing: Easing.inOut(Easing.sin), ...clamp }) * DEG;
  return [mix(lampNow(f, 1), 720 * Math.cos(a), k), mix(lampNow(f, 2), -120 - 800 * Math.sin(a), k)];
};

const scene: React.FC<GLProps> = ({ sc }) => (
  <World>
    <Board color="#1B1D22" tilt={TILT} size={SIZE} keys={KEYS} focus={FOCUS} amb={0.045} lamp={{ x: 0, y: -260, warm: [1.9, 2.05, 2.3] }} lamps={{ at: (f) => [[lampNow(f, 1), lampNow(f, 2)], sweep(f)], r: (f) => lampNow(f, 3) }} grain={{ fine: 2.6, relief: 4, tone: 0.5 }}>
      <Table from={sc.from} />
    </Board>
  </World>
);
export const TABLE: GLSceneDef = {
  C: scene,
  seed: 2.2,
  open: "cut",
  bloom: 0.2,
  grade: "contrast(1.06) lift(0.03) split(#183e8e, #8f8c8d, 0.25)",
  world: { fov: 60, near: 20, far: 20000, dof: { range: 700, bokeh: 4 } },
  assets: () => [preImage(PAD_IMG), preImage(PLUG_IMG), preImage(PRINT_IMG), tornAsset("tear-1")],
};
