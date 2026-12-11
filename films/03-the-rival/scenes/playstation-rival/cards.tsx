import React, { useMemo, useRef } from "react";
import * as THREE from "three";
import { useAnim } from "../../gl/engine";
import { HEAD, img, useNightMat, usePic } from "./night";

/** A game maker: a card folded once, with its name on both leaves. Its two lower edges are its feet. */
export const LEAF = 520;
export const WIDE = { enix: 1000, capcom: 1150, namco: 1100, ff: 1900 } as const;
export type Name = keyof typeof WIDE;

const CARD_FS = /* glsl */ `
${HEAD}
uniform sampler2D map; uniform float way;
void main() {
  vec3 v = normalize(eye - vP); vec3 n = normalize(vN);
  float s = step(0.0, dot(n, v));
  float out_ = way > 0.0 ? s : 1.0 - s; // its printed side
  n *= 2.0 * s - 1.0;
  vec2 uv = vec2(way > 0.0 ? vUv.x : 1.0 - vUv.x, vUv.y);
  vec3 c = texture2D(map, uv).rgb;
  vec3 bare = vec3(0.86, 0.845, 0.81) * (0.96 + 0.05 * vnoise(vO.xy * 0.02));
  bare *= 1.0 - 0.07 * (1.0 - smoothstep(0.1, 0.5, textureLod(map, vec2(1.0 - uv.x, uv.y), 3.0).g)); // its ink, from behind
  // soft at the fold, where it was bent
  vec3 col = mix(bare, c, out_) * (1.0 - 0.10 * exp(-(1.0 - vUv.y) * 60.0));
  Lit l = lights(vP, n, 0.05);
  Lit q = lights(vP, -n, 0.05);
  put(col * (l.key + l.amb + l.win + 0.10 * (q.key + q.win)), 1.0);
}`;
/** x, y: between its feet; yaw: where its front looks (degrees, 0: at us, against the clock); feet: how far each stands before that point, and how high */
export type CardPose = { x: number; y: number; yaw: number; front: [number, number]; back: [number, number]; lean?: number; show?: boolean; z?: number; /** it lies on its back, 90, or stands, 0 */ tip?: number };
const D = Math.PI / 180;
export const Card: React.FC<{ name: Name; pose: (t: number) => CardPose; order?: number; k?: number }> = ({ name, pose, order = 12, k = 0.62 }) => {
  const map = usePic(img(`card_${name}.jpg`));
  const w = WIDE[name];
  const mats = [useNightMat({ fs: CARD_FS, solid: true, own: { map: { value: map }, way: { value: 1 } } }), useNightMat({ fs: CARD_FS, solid: true, own: { map: { value: map }, way: { value: -1 } } })];
  const geo = useMemo(() => {
    const g = new THREE.PlaneGeometry(w, LEAF, 1, 1);
    g.translate(0, -LEAF / 2, 0); // it hangs from the fold
    return g;
  }, [w]);
  const g = useRef<THREE.Group>(null);
  const leaves = [useRef<THREE.Mesh>(null), useRef<THREE.Mesh>(null)];
  useAnim((t) => {
    const p = pose(t);
    g.current!.visible = p.show !== false;
    g.current!.position.set(p.x, p.y, p.z ?? 0);
    g.current!.rotation.set(-(p.tip ?? 0) * D, (p.lean ?? 0) * D, p.yaw * D, "ZXY");
    // the fold is where both leaves reach: -y is in front of it
    const [a, b] = [[-p.front[0], p.front[1]], [-p.back[0], p.back[1]]];
    const [dx, dz] = [b[0] - a[0], b[1] - a[1]];
    const d = Math.min(Math.hypot(dx, dz), 1.96 * LEAF);
    const up = Math.sqrt(LEAF * LEAF - (d * d) / 4);
    const top = [(a[0] + b[0]) / 2 - (dz / d) * up, (a[1] + b[1]) / 2 + (dx / d) * up];
    leaves.forEach((m, i) => {
      const f = i ? b : a;
      m.current!.position.set(0, top[0], top[1]);
      m.current!.rotation.set(Math.atan2(top[1] - f[1], top[0] - f[0]), 0, 0);
    });
  });
  return (
    <group ref={g} scale={k}>
      <mesh ref={leaves[0]} geometry={geo} material={mats[0]} renderOrder={order} frustumCulled={false} />
      <mesh ref={leaves[1]} geometry={geo} material={mats[1]} renderOrder={order} frustumCulled={false} />
    </group>
  );
};
export const CARD_FILES = (Object.keys(WIDE) as Name[]).map((n) => img(`card_${n}.jpg`));

/** How a card stands: its feet this far apart. */
export const STAND = 300;
export const still = (x: number, y: number, yaw: number): CardPose => ({ x, y, yaw, front: [STAND / 2, 0], back: [-STAND / 2, 0] });
/** Closed and on its back, or on its way up: how far up, 0 to 1. Its front edge stays where it is. */
export const lying = (x: number, y: number, yaw: number, up: number): CardPose => {
  const d = 34 + (STAND - 34) * Math.max(0, up - 0.55) / 0.45;
  return { x, y, yaw, front: [STAND / 2, 0], back: [d - STAND / 2 > 0 ? -(d - STAND / 2) : STAND / 2 - d, 0], tip: 87 * (1 - Math.min(1, up / 0.8)) };
};
/** It goes as you'd walk a wardrobe: on one lower corner, round it, and down on the other. w: how wide it is on the table; n: the pose, 0 to 3; tall: how far it leans */
export const waddle = (n: number, w: number, tall = 7): { lean: number; turn: number; z: number; at: number } => {
  const i = ((n % 4) + 4) % 4;
  const lean = [0, tall, 0, -tall][i];
  return { lean, turn: [0, -13, 0, 13][i], z: (w / 2) * Math.abs(Math.sin(lean * D)), at: [0, 0.3, 0.5, 0.8][i] };
};
