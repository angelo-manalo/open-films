import { bezier } from "../../lib/Depth";

export const clamp01 = (v: number) => Math.min(1, Math.max(0, v));
export const mix = (a: number, b: number, k: number) => a + (b - a) * k;
/** how far t is from a to b, 0 to 1 */
export const part = (t: number, a: number, b: number) => clamp01((t - a) / (b - a));
export const smooth = (k: number) => k * k * (3 - 2 * k);
export const glide = bezier([0.5, 0.02, 0.22, 1]); // gets going, then a long soft stop
export const heavy = bezier([0.62, 0, 0.18, 1]);
/** through keys of [frame, ...values], each leg eased */
export const keys = (t: number, k: [number, ...number[]][], ease: (p: number) => number = smooth) => {
  if (t <= k[0][0]) return k[0].slice(1);
  for (let i = 1; i < k.length; i++) if (t <= k[i][0]) return k[i].slice(1).map((v, n) => mix(k[i - 1][n + 1], v, ease(part(t, k[i - 1][0], k[i][0]))));
  return k[k.length - 1].slice(1);
};
