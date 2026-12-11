import { PERIOD } from "./light";
import { img } from "./room";

/** Where everything is in the room: the same in all its shots. */
export const MAN_K = 4.3; // px of the table a px of his photograph
export const MAN_AT: [number, number, number] = [350, 9250, 0];
/** a point of his photograph, on him */
export const onMan = (x: number, y: number): [number, number] => [MAN_AT[0] + (x - 770) * MAN_K, (760 - y) * MAN_K];
/** how high the bars have to be (SunPose.up) for one of them to lie on a point */
export const barAt = (x: number, y: number, z: number) => PERIOD / 2 - (z + 0.208 * x + 0.776 * y);
/** the same bars, the fewest of them away from `to` */
export const nearest = (b: number, to: number) => b - PERIOD * Math.round((b - to) / PERIOD);
/** and for one on SONY in his hand, one on his hand and one on his eyes */
export const BARS = barAt(onMan(766, 451)[0], MAN_AT[1] - 190, onMan(766, 451)[1]);
export const TOY_AT: [number, number] = [520, 3600];
export const TOY_WIDE = 900;
/** where the bar that's on his eyes lies on his name too, seven bars away */
export const CARD_AT: [number, number] = [-30, 7669];
/** The bosses' prints: x, y, how it lies (degrees), which picture, what's on its back, face down */
export const PLACES: [number, number, number, string, string, boolean][] = [
  [-1220, 1500, 84, "b2.jpg", "k2.jpg", true], [1200, 1750, 97, "b1.jpg", "k3.jpg", true], [-1320, 3500, 95, "b4.jpg", "k4.jpg", true], [1330, 4700, 88, "b3.jpg", "k5.jpg", true],
  [-1350, 5400, 86, "b1.jpg", "k6.jpg", true], [1210, 6500, 94, "b2.jpg", "k7.jpg", true], [-1330, 7300, 98, "b3.jpg", "k9.jpg", true],
]; // prettier-ignore
export const CHAIRS: [number, boolean][] = [[700, false], [2500, false], [4300, false], [6100, false], [7900, false], [900, true], [2750, true], [4550, true], [6350, true], [8100, true]]; // prettier-ignore
export const PLACE_FILES = ["b1.jpg", "b2.jpg", "b3.jpg", "b4.jpg", "back.jpg", "k1.jpg", "k2.jpg", "k3.jpg", "k4.jpg", "k5.jpg", "k6.jpg", "k7.jpg", "k8.jpg", "k9.jpg", "chair.png"].map(img);
