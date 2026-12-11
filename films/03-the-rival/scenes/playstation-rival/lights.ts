/**
 * The light of the film's last part. A bench has one hard tube over it; the bosses' table at night has nothing but the lit windows of two
 * paper houses. Every surface asks the same function for both: the lamp, with a real shadow; the walls that glow; and what's left in the room.
 * Table px, z up; the top of whatever the things stand on is z = 0, y goes away from us.
 */
export const WALLS = 12; // how many glowing pieces of wall there's room for

export const LIGHTS_GLSL = /* glsl */ `
uniform float mode; uniform float mir; uniform float take; uniform vec3 eye;
uniform vec3 keyP; uniform vec3 keyD; uniform vec4 keyK; uniform vec3 keyC; uniform vec2 keyF; uniform vec3 keyS; // keyF: a flap on its hood, which keeps it off everything nearer to us than this, and how soft that edge is. keyS: a blind it comes through: how much the slats take, how many to a radian, where they are. keyK: cos of where its edge begins and ends, how big it is (px), how far off it's as bright as said
uniform vec3 ambT; uniform vec3 ambL; // what's left in the room, from above and from below
uniform vec3 wallP[${WALLS}]; uniform vec3 wallN[${WALLS}]; uniform vec3 wallC[${WALLS}]; uniform vec2 wallS[${WALLS}]; uniform int wallsN;
uniform sampler2D shMap; uniform mat4 shM; uniform float shF; uniform sampler2D skMap; uniform mat4 skM; uniform vec2 skR;
varying vec2 vUv; varying vec3 vP; varying vec3 vN; varying vec3 vO;
float own = 0.0;
float rnd(float n) { return fract(sin(n * 127.1) * 43758.5453); }
float hash12(vec2 p) { vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
float vnoise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(hash12(i), hash12(i + vec2(1, 0)), f.x), mix(hash12(i + vec2(0, 1)), hash12(i + vec2(1, 1)), f.x), f.y); }
// the lamp's shadow: tight where a thing touches, wide where it stands off
float keyShade(vec3 p, vec3 n, float turn) {
  vec3 L = keyP - p; float D = length(L); vec3 l = L / D;
  vec3 a = normalize(cross(l, abs(l.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0))); vec3 b = cross(l, a);
  float nl = max(abs(dot(n, l)), 0.12);
  vec3 P = p + n * (1.5 + 0.0008 * D);
  vec2 fall = -vec2(dot(a, n), dot(b, n)) / nl; // how the surface goes towards the lamp, across the ray
  float bias = 2.0 + 0.0012 * D;
  float most = 0.16 * keyK.z + 14.0;
  float gap = 0.0; float hit = 0.0;
  for (int i = 0; i < 16; i++) {
    float an = turn * 6.283 + 2.39996 * float(i); float k = pow((float(i) + 0.3) / 16.0, 1.5) * most;
    vec2 o = k * vec2(cos(an), sin(an));
    vec4 q = shM * vec4(P + a * o.x + b * o.y, 1.0);
    float z = textureLod(shMap, q.xy / q.w * 0.5 + 0.5, 0.0).r * shF;
    float here = D - dot(fall, o) - bias;
    float in_ = step(z, here); gap += in_ * (here - z); hit += in_;
  }
  float g = gap / max(hit, 1.0);
  float dot_ = D * 2.2 * sqrt(1.0 - keyK.y * keyK.y) / keyK.y / 4096.0; // what one of the shadow picture's dots is here
  float wide = clamp(0.5 * keyK.z * g / max(D - g, 0.2 * D), max(2.5, 2.2 * dot_), most * 1.6);
  float lit = 0.0;
  for (int i = 0; i < 24; i++) {
    float an = turn * 6.283 + 2.39996 * float(i); float k = sqrt((float(i) + 0.5) / 24.0) * wide;
    vec2 o = k * vec2(cos(an), sin(an));
    vec4 q = shM * vec4(P + a * o.x + b * o.y, 1.0);
    lit += step(D - dot(fall, o) - bias, textureLod(shMap, q.xy / q.w * 0.5 + 0.5, 0.0).r * shF);
  }
  return mix(1.0, lit / 24.0, step(0.5, hit));
}
// how much of the room a point sees, from a depth picture taken straight down
float skyShade(vec3 p, vec3 n, float turn) {
  vec3 q = (skM * vec4(p + n * 6.0, 1.0)).xyz * 0.5 + 0.5;
  float seen = step(0.0, q.x) * step(0.0, q.y) * step(q.x, 1.0) * step(q.y, 1.0);
  float lit = 0.0; float all = 0.0;
  for (int i = 0; i < 24; i++) {
    float an = turn * 6.283 + 2.39996 * float(i); float k = pow((float(i) + 0.4) / 24.0, 1.4) * 300.0;
    vec2 d = k * vec2(cos(an), sin(an)) / skR.x;
    float up = (q.z - textureLod(skMap, q.xy + d, 0.0).r) * skR.y; // how far what's there stands over us
    float w = 1.0 / (1.0 + k / 120.0);
    lit += w * (1.0 - clamp((up - 6.0) / (k + 26.0), 0.0, 1.0)); all += w;
  }
  return mix(1.0, lit / all, seen);
}
struct Lit { vec3 key; vec3 amb; vec3 win; };
// n: which way the surface looks; soft: how far light goes round its edge
Lit lightsAt(vec3 p, vec3 n, float soft) {
  float turn = fract(hash12(gl_FragCoord.xy + 13.7 * mir) + take); // each of the shutter's samples looks a little further round
  Lit o;
  vec3 L = keyP - p; float D = length(L); vec3 l = L / D;
  float cone = smoothstep(keyK.y, keyK.x, dot(-l, keyD));
  float sl = abs(fract(atan(l.z, abs(dot(l.xy, normalize(keyD.xy)))) * keyS.y + keyS.z + 0.02 * atan(l.y, l.x)) - 0.5);
  cone *= 1.0 - keyS.x * smoothstep(0.20, 0.32, sl);
  cone *= smoothstep(keyF.x - keyF.y, keyF.x + keyF.y, p.y);
  float f = max(0.0, (dot(n, l) + soft) / (1.0 + soft));
  o.key = vec3(0.0);
  float ao = skyShade(p, n, turn);
  vec3 k = keyC * cone * f * (keyK.w * keyK.w) / (D * D);
  o.key = k * (max(k.r, k.b) > 0.0002 ? keyShade(p, n, turn) : 1.0);
  o.amb = mix(ambL, ambT, 0.5 + 0.5 * n.z) * mix(0.12, 1.0, ao);
  vec3 w = vec3(0.0);
  for (int i = 0; i < wallsN; i++) {
    vec3 d = wallP[i] - p; float r2 = dot(d, d); vec3 e = d / sqrt(r2);
    float A = 4.0 * wallS[i].x * wallS[i].y;
    float c = max(0.0, dot(wallN[i], -e) + 0.02) * max(0.0, (dot(n, e) + 0.12 + soft) / (1.12 + soft));
    w += wallC[i] * c * A / (3.1416 * r2 + 0.8 * A);
  }
  o.win = w * mix(0.3, 1.0, ao);
  return o;
}
// A drawing that keeps only depth (the shadow pictures) or only what covers what (maskOnly) never shows the light: it isn't worked out there.
uniform float maskOnly;
Lit lights(vec3 p, vec3 n, float soft) {
  Lit o = Lit(vec3(0.0), vec3(0.0), vec3(0.0));
  if (mode < 0.5 && maskOnly < 0.5) o = lightsAt(p, n, soft);
  return o;
}
Lit lights(vec3 p, vec3 n) { return lights(p, n, 0.0); }
// the lamp and the walls in something that shines a little
vec3 glints(vec3 p, vec3 n, vec3 v, float s, Lit l) {
  vec3 o = l.key * pow(max(0.0, dot(n, normalize(normalize(keyP - p) + v))), s);
  for (int i = 0; i < wallsN; i++) {
    vec3 r = reflect(-v, n); // where it looks; is that the wall?
    float d = dot(wallP[i] - p, wallN[i]) / min(dot(r, wallN[i]), -1e-3);
    vec3 h = p + r * d - wallP[i];
    vec3 ax = vec3(wallN[i].y, -wallN[i].x, 0.0);
    float e = 260.0 + 0.2 * d;
    float in_ = smoothstep(wallS[i].x + e, wallS[i].x - 0.5 * e, abs(dot(h, ax))) * smoothstep(wallS[i].y + e, wallS[i].y - 0.5 * e, abs(h.z)) * step(0.0, d);
    o += 0.6 * wallC[i] * in_ * min(1.0, s / 60.0);
  }
  return o;
}`;

export type V3 = [number, number, number];
export type LampPose = {
  at: V3;
  to: V3;
  /** degrees from its axis: where its edge begins, and ends */
  edge: [number, number];
  /** how big it is, px: the softness of its shadows */
  size: number;
  /** how bright, and how far away that is */
  color: V3;
  far: number;
  /** a blind in front of it: how much its slats take, how many to a radian, where they are */
  slats?: V3;
  /** a flap on its hood: nothing nearer to us than this y is lit, and how soft its edge is */
  flap?: [number, number];
  /** what's left in the room: from above, from below */
  amb: V3;
  low?: V3;
};
/** a glowing piece of wall: its middle, which way it looks, half its size; its light comes with the pose */
export type Wall = { at: V3; n: V3; half: [number, number] };
