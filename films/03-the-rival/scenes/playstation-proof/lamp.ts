import { interpolate } from "remotion";

/** How strong a stage lamp is after it's struck at `at`: it catches, sinks back, and settles, in a third of a second. 1 is its own power. */
export const struck = (t: number, at: number) => (t < at ? 0 : interpolate(t - at, [0, 2, 4, 8, 13, 22], [0.5, 1.25, 0.3, 0.45, 1.12, 1], { extrapolateRight: "clamp" }));
