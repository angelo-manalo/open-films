import React, { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import { useAnim } from "../../gl/engine";
import KEY from "./key.json";
import { DEG, img, STEEL_FS, STEEL_VS, TOY_FS, usePic, useRoomMat } from "./room";
import TOY from "./toy.json";

/**
 * The machine as a wind-up toy. It's a box with its own photograph on it, thrown back from where it was taken (solve.py), so it can rock
 * and be passed by; its key is cut from a photograph of one and is as thick as steel. Both in widths of the machine.
 */
export const TOY_FILES = ["toy.png", "toy_cart.png", "key.png"].map(img);
/** x, y: its middle; yaw: turned against the clock; roll: over on its side, pitch: on its nose, key: how far round (degrees); led: its light */
export type ToyPose = { x: number; y: number; yaw: number; roll: number; pitch: number; key: number; led: number; hop?: number };

type P3 = number[];
const face = (pts: P3[], n: P3) => {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pts.flat(), 3));
  g.setAttribute("normal", new THREE.Float32BufferAttribute(pts.flatMap(() => n), 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(new Float32Array(pts.length * 2), 2));
  g.setIndex(pts.slice(2).flatMap((_, i) => [0, i + 1, i + 2]));
  return g;
};
const FOOT = 0.016;
export const Toy: React.FC<{ wide: number; pose: (t: number) => ToyPose; order?: number }> = ({ wide, pose, order = 12 }) => {
  const body = usePic(img("toy.png"));
  const cart = usePic(img("toy_cart.png"));
  const steel = usePic(img("key.png"));
  const own = (map: THREE.Texture | null, bare = 0, lamp = 0) => ({
    map: { value: map }, bare: { value: bare }, led: { value: 1 }, lamp: { value: lamp }, gloss: { value: 0.12 }, shine: { value: 26 },
    toyF: { value: new THREE.Vector3(TOY.f, ...TOY.c) }, toyR: { value: new THREE.Matrix3().fromArray(TOY.R.flat()).transpose() }, toyT: { value: new THREE.Vector3(...TOY.t) }, toyBox: { value: new THREE.Vector4(...TOY.box) },
  }); // prettier-ignore
  const bodyMat = useRoomMat({ fs: TOY_FS, own: own(body, 0, 1) });
  const cartMat = useRoomMat({ fs: TOY_FS, own: own(cart) });
  const bareMat = useRoomMat({ fs: TOY_FS, own: own(body, 1) });
  const keyMat = useRoomMat({ fs: STEEL_FS, vs: STEEL_VS, solid: true, own: { map: { value: steel }, wide: { value: KEY.wide }, shine: { value: 46 } } });
  const footMat = useRoomMat({ fs: TOY_FS, own: { ...own(body, 1), tint: { value: new THREE.Color(0.06, 0.06, 0.06) } } });
  const geo = useMemo(() => {
    const [, d, h] = TOY.size;
    const n = new THREE.Vector3().subVectors(new THREE.Vector3(...TOY.cart[1]), new THREE.Vector3(...TOY.cart[0])).cross(new THREE.Vector3(0, 0, 1)).normalize();
    const deep = (p: P3) => [p[0] - n.x * 0.075, p[1] - n.y * 0.075, p[2] - (p[2] > 0.4 ? 0.006 : 0)];
    const shape = new THREE.Shape(KEY.line.map(([x, y]) => new THREE.Vector2(x, y)));
    for (const q of KEY.holes) shape.holes.push(new THREE.Path(q.map(([x, y]) => new THREE.Vector2(x, y))));
    const plate = new THREE.ExtrudeGeometry(shape, { depth: 0.022, bevelEnabled: true, bevelThickness: 0.006, bevelSize: 0.005, bevelSegments: 2, curveSegments: 1 });
    plate.translate(0, 0, -0.011);
    const shaft = new THREE.CylinderGeometry(0.041, 0.041, 0.58, 28, 1).rotateZ(Math.PI / 2).translate(0.28, -0.002, 0);
    return {
      top: face(TOY.top, [0, 0, 1]), left: face(TOY.left, [-1, 0, 0]), front: face(TOY.front, [0, -1, 0]),
      right: face([[1, 0, 0], [1, d, 0], [1, d, h], [1, 0, h]], [1, 0, 0]), rear: face([[0, d, 0], [1, d, 0], [1, d, h], [0, d, h]], [0, 1, 0]),
      cart: face(TOY.cart, n.toArray()), cartTop: face([TOY.cart[3], TOY.cart[2], deep(TOY.cart[2]), deep(TOY.cart[3])], [0, 0, 1]), cartBack: face(TOY.cart.map(deep), n.clone().negate().toArray()),
      plate, shaft, foot: new THREE.CylinderGeometry(0.035, 0.032, FOOT, 20).rotateX(Math.PI / 2), ring: new THREE.CylinderGeometry(0.034, 0.034, 0.012, 28).rotateZ(Math.PI / 2),
    }; // prettier-ignore
  }, []);
  useEffect(() => () => Object.values(geo).forEach((g) => g.dispose()), [geo]);
  const at = useRef<THREE.Group>(null);
  const tilt = useRef<THREE.Group>(null);
  const key = useRef<THREE.Group>(null);
  const [cx, cy] = [0.5, TOY.size[1] / 2];
  useAnim((t) => {
    const p = pose(t);
    at.current!.position.set(p.x, p.y, wide * (0.5 * Math.abs(Math.sin(p.roll * DEG)) + cy * Math.abs(Math.sin(p.pitch * DEG)) + (p.hop ?? 0)));
    at.current!.rotation.z = p.yaw * DEG;
    tilt.current!.rotation.set(p.pitch * DEG, p.roll * DEG, 0);
    key.current!.rotation.x = p.key * DEG;
    for (const m of [bodyMat, cartMat]) m.uniforms.led.value = p.led;
  });
  const KS = 0.37;
  const M = { frustumCulled: false };
  return (
    <group ref={at} scale={wide}>
      <group ref={tilt}>
        <group position={[-cx, -cy, FOOT]}>
          {[[0.12, 0.1], [0.88, 0.1], [0.12, 0.92], [0.88, 0.92]].map(([x, y], i) => (
            <mesh key={i} geometry={geo.foot} material={footMat} position={[x, y, -FOOT / 2]} renderOrder={order} {...M} />
          ))}
          <mesh geometry={geo.right} material={bareMat} renderOrder={order} {...M} />
          <mesh geometry={geo.rear} material={bareMat} renderOrder={order} {...M} />
          <mesh geometry={geo.top} material={bodyMat} renderOrder={order + 0.1} {...M} />
          <mesh geometry={geo.cartBack} material={bareMat} renderOrder={order + 0.2} {...M} />
          <mesh geometry={geo.cartTop} material={bareMat} renderOrder={order + 0.2} {...M} />
          <mesh geometry={geo.cart} material={cartMat} renderOrder={order + 0.3} {...M} />
          <mesh geometry={geo.left} material={bodyMat} renderOrder={order + 0.4} {...M} />
          <mesh geometry={geo.front} material={bodyMat} renderOrder={order + 0.5} {...M} />
          <group position={[0, 0.6, 0.19]}>
            <mesh geometry={geo.ring} material={keyMat} renderOrder={order + 0.6} {...M} />
            <group ref={key}>
              <group position={[0.03, 0, 0]} rotation={[0, Math.PI, 0]} scale={KS}>
                <mesh geometry={geo.shaft} material={keyMat} renderOrder={order + 0.6} {...M} />
                <mesh geometry={geo.plate} material={keyMat} renderOrder={order + 0.6} {...M} />
              </group>
            </group>
          </group>
        </group>
      </group>
    </group>
  );
};
