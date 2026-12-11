import React, { useEffect, useMemo } from "react";
import * as THREE from "three";
import { CARD_AT, CHAIRS, MAN_AT, MAN_K, PLACES } from "./places";
import { img, PAPER_FS, Sheet, Standing, usePic, useRoomMat } from "./room";

/** Ken Kutaragi at the far end of the table, his hand up. What he holds goes between him and his hand (order 4 to 6). */
const S = 2.6; // prep.py MAN
const BOX = [566, 222];
/** what comes back up at him off the table: without it a bar of shade across his mouth is a black mask at the size of a phone */
const FILL = 2.3;
export const Man: React.FC = () => (
  <>
    <Standing src={img("man.png")} relief={img("man_n.png")} deep={100 * MAN_K * 0.5} k={MAN_K / S} size={[1144, 2538]} foot={[(770 - BOX[0]) * S, (760 - BOX[1]) * S]} at={MAN_AT} skin={0.2} round={0.8} order={3} fill={FILL} />
  </>
);
export const Hand: React.FC = () => (
  <Standing src={img("hand.png")} k={MAN_K / S} size={[286, 281]} foot={[(770 - 590) * S, (760 - 296) * S]} at={[MAN_AT[0], MAN_AT[1] - 150, MAN_AT[2]]} skin={0.3} order={8} cut={0.01} fill={FILL} />
);
export const MAN_FILES = ["man.png", "man_n.png", "hand.png"].map(img);

export const Chairs: React.FC<{ from?: number }> = ({ from = -1e9 }) => (
  <>
    {CHAIRS.filter(([y]) => y > from).map(([y, right], i) => (
      <Standing key={i} src={img("chair.png")} k={2.1} size={[549, 931]} foot={[300, 560]} at={[right ? 2330 : -2330, y, 0]} flip={right} order={2.9 - y / 10000} tint={0.3} />
    ))}
  </>
);

/** The bosses' prints at their places, all but the ones a shot has in its hands. up: the one that still lies face up. */
export const Places: React.FC<{ without?: number[]; up?: number }> = ({ without = [], up }) => (
  <>
    {PLACES.map(([x, y, rot, src, rear, down], i) =>
      without.includes(i) ? null : <Sheet key={i} front={img(src)} back={img(rear)} w={900} h={680} curl={[{ corner: "tr", leg: 420, lift: 34 }, { corner: "bl", leg: 380, lift: 26 }]} gloss={0.5} pose={() => ({ x, y, rot, turn: down && i !== up ? 180 : 0, up: down && i !== up ? 37 : 3 })} order={4} />,
    )}
  </>
);

/** His name, on a folded card. */
export const Card: React.FC<{ wide?: number; rot?: number; at?: [number, number] }> = ({ wide = 1000, rot = 3, at = CARD_AT }) => {
  const map = usePic(img("card.jpg"));
  const bk = usePic(img("back.jpg"));
  const own = { map: { value: map }, back: { value: bk } };
  const mat = useRoomMat({ fs: PAPER_FS, own });
  const rear = useRoomMat({ fs: PAPER_FS, own: { ...own, map: { value: bk } } });
  const geo = useMemo(() => {
    const [h, d, w] = [(wide * 330) / 1180, 95, wide / 2]; // how tall it stands, how far its feet are apart
    const quad = (y: number) => {
      const g = new THREE.PlaneGeometry(1, 1, 1, 1);
      const s = Math.sqrt(Math.max(1, h * h - d * d));
      g.setAttribute("position", new THREE.Float32BufferAttribute([-w, 0, s, w, 0, s, -w, y, 0, w, y, 0], 3));
      g.computeVertexNormals();
      return g;
    };
    return [quad(-d), quad(d)];
  }, [wide]);
  useEffect(() => () => geo.forEach((g) => g.dispose()), [geo]);
  return (
    <group position={[at[0], at[1], 1]} rotation={[0, 0, (-rot * Math.PI) / 180]}>
      <mesh geometry={geo[1]} material={rear} renderOrder={9} frustumCulled={false} />
      <mesh geometry={geo[0]} material={mat} renderOrder={9.1} frustumCulled={false} />
    </group>
  );
};
