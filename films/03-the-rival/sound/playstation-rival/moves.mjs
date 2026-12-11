// Every moment the sound has to hit, read out of the scene code, in the film's seconds. Move something in a scene and its sound goes with it.
// Usage: node sound/playstation-rival/moves.mjs     (from the workspace root) writes playstation-rival/data/moves.json
//   on33, on100, off33, off100: when each of the town's windows goes on and off
//   at: every other moment
import { writeFileSync, readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve } from "node:path";
const need = createRequire(resolve("package.json"));
const { random } = need("remotion/no-react");
const ts = need("typescript");
const VIDEOS = "scenes";
const scene = Object.fromEntries(JSON.parse(readFileSync(`${VIDEOS}/playstation-rival/timeline.json`, "utf-8")).scenes.map((s) => [s.id, s.from]));

/** these top-level constants of a scene file, worked out in the order the file has them */
const read = (file, names) => {
  const text = readFileSync(`${VIDEOS}/${file}`, "utf-8");
  const tree = ts.createSourceFile(file, text, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
  const got = { random, f: (frame) => frame }; // some scenes write the film's own frames through an f()
  for (const st of tree.statements.filter(ts.isVariableStatement))
    for (const d of st.declarationList.declarations) {
      const bound = ts.isIdentifier(d.name) ? [d.name.text] : d.name.elements.map((e) => e.name.getText(tree));
      if (!bound.some((n) => names.includes(n))) continue;
      const js = ts.transpileModule(`const ${d.getText(tree)};`, { compilerOptions: { target: ts.ScriptTarget.ES2022 } }).outputText;
      Object.assign(got, new Function(...Object.keys(got), `${js}\nreturn { ${bound.join(", ")} };`)(...Object.values(got)));
    }
  const gone = names.filter((n) => !(n in got));
  if (gone.length) throw new Error(`${file} has no ${gone.join(", ")} any more, and the sound reads it`);
  return { ...got, text };
};
/** a number written straight into the scene's code */
const inline = (text, pattern, what) => {
  const found = [...text.matchAll(pattern)].map((m) => +m[1]);
  if (!found.length) throw new Error(`can't find ${what} in the scene code any more`);
  return found;
};

const machine = read("playstation-proof/machine.tsx", ["CLICK"]);
const booth = read("playstation-proof/booth.tsx", ["CUT", "HITS"]);
const man = read("playstation-proof/man.tsx", ["NEXT", "MORNING", "STRIKE", "STEP"]);
const table = read("playstation-proof/table.tsx", ["TEAR", "ITS", "PHILIPS", "OUT_AT", "OUT", "DRAG"]);
const toys = read("playstation-toys/second.tsx", ["NOT"]);
const back = read("playstation-toys/third.tsx", ["ALONE", "KEPT", "LAST", "STATION"]);
const makers = read("playstation-rival/makers.tsx", ["O", "XA", "XB", "OPEN", "OUT", "LAND", "SNATCH", "FALL", "SHELL", "ROWS", "SAT", "MAKERS", "LAST"]);
const town = read("playstation-rival/town.tsx", ["OUT_N", "OUT_T", "FIRST_T", "order", "ON_N", "ON_T", "OFF", "OFF_B", "OFF_T", "OFF_N", "CUT_TO", "TODAY", "LAST", "BEGIN", "DONE", "STEPS"]);

const lit = (a, on) => a.map((t, i) => ({ t: +t.toFixed(4), floor: Math.floor(i / 5), bay: i % 5, i })).filter((w) => Number.isFinite(on[w.i])).sort((p, q) => p.t - q.t);
const s = (id, frame) => (scene[id] + frame) / 60; // a scene's own frame, as the film's second
const [sign33, sign100] = inline(town.text, /strike\(S\(t\) - (\d+\.\d+)\)/g, "the two signs striking on");
const walkers = [...makers.MAKERS.map(([, w]) => w), makers.LAST];
const at = {
  cartridge_in: s("machine", machine.CLICK),
  lamp_cut: s("booth", booth.CUT),
  flashes: booth.HITS.map((f) => s("booth", f)),
  morning: s("man", man.MORNING),
  man_lit: s("man", man.STRIKE),
  steps: [1, 2, 3].map((k) => s("man", man.STRIKE + k * man.STEP)),
  tear: s("table", table.TEAR),
  partner: s("table", table.ITS),
  philips: s("table", table.PHILIPS),
  discs: s("table", table.OUT_AT),
  discs_done: s("table", table.OUT),
  drag: s("table", table.DRAG),
  slats: toys.NOT / 60,
  tears: [back.ALONE / 60, back.KEPT / 60, back.LAST / 60],
  name: back.STATION / 60,
  lid: makers.OPEN[0],
  disc_out: makers.OUT,
  disc_land: makers.LAND,
  falls: makers.FALL,
  shell: makers.SHELL[0],
  snatch: makers.SNATCH,
  cards_up: walkers.map((w) => w.up).sort((a, b) => a - b),
  cards_down: walkers.map((w) => w.at).sort((a, b) => a - b),
  sign33,
  sign100,
  whip: town.CUT_TO,
  key_tooth: inline(town.text, /const tooth = part\(s, (\d+\.\d+)/g, "the key giving a tooth")[0],
  today: town.TODAY,
  walk_from: town.BEGIN,
  walk_to: town.DONE,
  // the toy's own gait: its q-th foot comes down when it has come this far
  footfalls: Array.from({ length: town.STEPS }, (_, q) => town.BEGIN + (1 - (1 - (q + 0.98) / town.STEPS) ** (1 / 1.35)) * (town.DONE - town.BEGIN)),
  town_off: town.OFF,
  last: town.LAST,
};
const out = { on33: lit(town.ON_N, town.ON_N), on100: lit(town.ON_T, town.ON_T), off100: lit(town.ON_T.map((_, i) => town.OFF_T(i)), town.ON_T), off33: lit(town.ON_N.map((_, i) => town.OFF_N(i)), town.ON_N), at };
writeFileSync("playstation-rival/data/moves.json", JSON.stringify(out));
for (const [k, v] of Object.entries(out)) if (k !== "at") console.log(k, v.length, v[0].t, v[v.length - 1].t);
console.log(Object.entries(at).map(([k, v]) => `${k} ${[v].flat().map((x) => x.toFixed(2)).join("/")}`).join(" | "));
