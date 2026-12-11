import * as THREE from "three";

/**
 * Sony's boardroom has one light: the sun, through a blind behind the camera and to its left. Every surface in it asks the same
 * function where the bars fall, so a bar goes on from the wood over a print, up a sleeve and across a face.
 * Desk px, z up; the table's top is z = 0, y goes down the table, away from us.
 */
export const SUN = new THREE.Vector3(-0.55, -0.6, 0.58).normalize();
/** the sky's light, from the same window, for the soft shade under things */
export const SKY = new THREE.Vector3(-0.22, -0.3, 0.93).normalize();
/** how much lower a bar falls for each px down the table, and across it */
export const FALL = [0.208, 0.776] as const;
export const PERIOD = 340;

export const LIGHT_GLSL = /* glsl */ `
uniform float mode; uniform float mir; uniform vec3 eye; uniform vec3 sun; uniform vec3 sky; uniform vec4 blind; uniform vec4 pool; uniform vec2 far; uniform float calm; uniform vec3 sunC; uniform vec3 skyC;
uniform sampler2D shMap; uniform sampler2D skMap; uniform mat4 shM; uniform mat4 skM; uniform vec2 shR; uniform vec2 skR;
varying vec2 vUv; varying vec3 vP; varying vec3 vN; varying vec3 vO;
float rnd(float n) { return fract(sin(n * 127.1) * 43758.5453); }
float own = 0.0; // 1: the surface is in the picture from the light itself, so its slope is taken off before the two are compared
// how much of the sun comes through at a point. blind: how far open (0 to 1), where the bars are (px up), how soft (px), how many cords
float slats(vec3 p, float wide) {
  float h = p.z + ${FALL[0].toFixed(3)} * p.x + ${FALL[1].toFixed(3)} * p.y + blind.y;
  float n = floor(h / ${PERIOD.toFixed(1)});
  float u = 0.97 * p.x - 0.26 * p.y - 0.36 * (0.26 * p.x + 0.97 * p.y); // along the window
  float v = h / ${PERIOD.toFixed(1)} - n + 0.035 * (rnd(n) - 0.5) + 0.00002 * u * (rnd(n + 7.0) - 0.5); // no slat hangs quite true
  float open = blind.x * (1.0 + 0.12 * (rnd(n + 3.0) - 0.5));
  float s = wide * blind.z / ${PERIOD.toFixed(1)};
  float lit = 1.0 - smoothstep(0.5 * open - s, 0.5 * open + s, abs(v - 0.5));
  lit = mix(lit, 1.0, smoothstep(0.86, 1.0, blind.x)) * smoothstep(0.0, 0.1, blind.x);
  // what's rushed past runs together: otherwise the bars flash over a sheet that comes at us
  lit = mix(lit, 0.95 * blind.x, calm * mix(0.6, 0.88, own) * (1.0 - smoothstep(150.0, 400.0, p.z)) * (1.0 - smoothstep(3000.0, 5500.0, distance(p.xy, eye.xy))));
  // the cords that carry the slats
  float c = abs(mod(u + 300.0, 1500.0) - 750.0);
  lit *= 1.0 - 0.5 * blind.w * (1.0 - smoothstep(6.0, 6.0 + 1.1 * wide * blind.z, c));
  float d = length(p.xy - pool.xy) / pool.z;
  return lit * mix(pool.w, 1.0, exp(-d * d));
}
float hash12(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
// shade from a depth picture taken out of the light: tight where a thing touches, wide where it stands off. r: px of the world a map's width; and how far its depth goes
float shade(sampler2D m, mat4 M, vec2 r, vec3 p, vec3 n, float wide, float most, float turn) {
  vec3 q = (M * vec4(p + n * 5.0, 1.0)).xyz * 0.5 + 0.5;
  float seen = step(0.0, q.x) * step(0.0, q.y) * step(q.x, 1.0) * step(q.y, 1.0);
  float bias = 3.0 / r.y;
  // how the surface falls away as the light sees it, depth for each map's width
  vec3 R = normalize(vec3(M[0][0], M[1][0], M[2][0])); vec3 U = normalize(vec3(M[0][1], M[1][1], M[2][1]));
  vec2 fall = own * clamp(vec2(dot(n, R), dot(n, U)) / max(dot(n, cross(R, U)), 0.06), -9.0, 9.0) * r.x / r.y;
  bias *= 1.0 + own * (1.5 + length(fall) * r.y / r.x);
  float gap = 0.0; float hit = 0.0;
  for (int i = 0; i < 16; i++) { // closest together in the middle: what touches is never missed
    float a = turn * 6.283 + 2.39996 * float(i);
    float k = pow((float(i) + 0.3) / 16.0, 1.6) * most / r.x;
    vec2 d = k * vec2(cos(a), sin(a));
    float z = textureLod(m, q.xy + d, 0.0).r;
    float here = q.z + dot(fall, d);
    float in_ = step(z, here - bias);
    gap += in_ * (here - z) * r.y; hit += in_;
  }
  float size = clamp(gap / max(hit, 1.0) * wide, 4.0, most) / r.x;
  float lit = 0.0;
  for (int i = 0; i < 24; i++) {
    float a = turn * 6.283 + 2.39996 * float(i);
    float k = sqrt((float(i) + 0.5) / 24.0) * size;
    vec2 d = k * vec2(cos(a), sin(a));
    lit += step(q.z + dot(fall, d) - bias, textureLod(m, q.xy + d, 0.0).r);
  }
  return mix(1.0, lit / 24.0, seen * step(0.5, hit));
}
struct Lit { vec3 sun; vec3 sky; };
// n: which way the surface looks; soft: how far light goes round its edge
Lit lights(vec3 p, vec3 n, float soft, float wide) {
  float turn = hash12(gl_FragCoord.xy + 13.7 * mir);
  float f = max(0.0, (dot(n, sun) + soft) / (1.0 + soft));
  float b = slats(p, wide);
  // the far end of the table can lie out of the light altogether, though never the wall behind it
  float end = mix(far.y, 1.0, max(step(11500.0, p.y), 1.0 - smoothstep(far.x - 350.0, far.x + 350.0, p.y)));
  Lit l;
  l.sun = end * sunC * f * b * shade(shMap, shM, shR, p, n, 0.06, 110.0, turn);
  l.sky = end * skyC * (0.35 + 0.65 * max(0.0, 0.5 + 0.5 * dot(n, sky))) * mix(0.12, 1.0, shade(skMap, skM, skR, p, n, 0.9, 260.0, turn));
  return l;
}
Lit lights(vec3 p, vec3 n, float soft) { return lights(p, n, soft, 1.0); }`;

export type CamPose = {
  at: [number, number, number];
  /** round from straight down the table towards its right; down; rolled: degrees */
  yaw: number;
  down: number;
  roll?: number;
  /** how long the lens is, px of a 1920 px high frame */
  lens: number;
  /** how far down the frame the lens looks (0.5: its middle) */
  mid?: number;
  /** px away that's sharp, and how far to both sides of it */
  focus: number;
  range?: number;
};
export type SunPose = {
  open: number;
  up: number;
  soft?: number;
  cords?: number;
  /** where it's brightest, how wide that is, and what's left outside */
  pool?: [number, number, number, number];
  sun?: number;
  sky?: number;
  /** from how far down the table there's less light, and how much is left there */
  far?: [number, number];
  /** how far the bars on the table have run together, 0 to 1 */
  calm?: number;
};
