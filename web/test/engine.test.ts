// The TypeScript engine against the C++ binary (PARALLAXINE) and against known truths.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { cost, jacobian, residual, startBundle, stepBundle, type Obs } from '../src/bundle.ts';
import { MaxFlow, segment } from '../src/cut.ts';
import { expSO3, mulV, add, Rng, symEig, skew, mul, type Vec } from '../src/linalg.ts';
import { codes, decode, popcount, rotateCode } from '../src/marker.ts';
import { lookAt, relative, renderPrint, toCam, type Pose } from '../src/scene.ts';
import { aggregate, costVolume, disparity, type Gray } from '../src/stereo.ts';
import { fundamental7, fundamental8, sampson, startRansac, stepRansac, trialsNeeded, type Match } from '../src/twoview.ts';

const here = dirname(fileURLToPath(import.meta.url));
const bin = process.env['PARALLAXINE'] ?? join(here, '../../build/parallaxine');
const cpp = (args: string[], input = ''): string[] => execFileSync(bin, args, { input, encoding: 'utf8', maxBuffer: 1 << 27 }).trim().split('\n');
assert.ok(existsSync(bin), `C++ binary not found at ${bin}; build it first or set PARALLAXINE`);

const twoView = (g: Rng, n: number): { m: Match[]; p: Pose } => {
  const p: Pose = { R: expSO3([g.uniform(-0.2, 0.2), g.uniform(-0.2, 0.2), g.uniform(-0.2, 0.2)]), t: [1, g.uniform(-0.3, 0.3), g.uniform(-0.3, 0.3)] };
  const m: Match[] = [];
  while (m.length < n) {
    const X = [g.uniform(-2, 2), g.uniform(-2, 2), g.uniform(3, 8)];
    const q = toCam(p, X);
    if (q[2] > 0.5) m.push({ a: [X[0] / X[2], X[1] / X[2]], b: [q[0] / q[2], q[1] / q[2]] });
  }
  return { m, p };
};
const dirDiff = (a: number[], b: number[]): number => {
  const n = (v: number[]): number => Math.sqrt(v.reduce((s, x) => s + x * x, 0));
  const [x, y] = [n(a), n(b)];
  return Math.min(Math.max(...a.map((v, i) => Math.abs(v / x - b[i] / y))), Math.max(...a.map((v, i) => Math.abs(v / x + b[i] / y))));
};

test('marker dictionary is identical to the C++ one', () => {
  assert.deepEqual(codes().map((c, i) => `${i} ${c.toString(16).padStart(9, '0')}`), cpp(['marker', 'list']));
  const g = new Rng(5);
  for (let k = 0; k < 300; k++) {
    const id = g.below(64);
    const rot = g.below(4);
    let c = codes()[id];
    for (let i = 0; i < rot; i++) c = rotateCode(c);
    let flips = 0n;
    while (popcount(flips) < k % 6) flips |= 1n << BigInt(g.below(36));
    const d = decode(c ^ flips);
    assert.equal(d.id, id);
    assert.equal(d.errors, k % 6);
    assert.equal((d.rotation + rot) % 4, 0);
  }
});
test('seven-point roots equal the C++ solver', () => {
  const g = new Rng(6);
  const cases = Array.from({ length: 100 }, () => twoView(g, 7));
  const lines = cpp(['solve', 'fundamental'], `${cases.length}\n` + cases.map((c) => c.m.map((x) => [...x.a, ...x.b].join(' ')).join('\n')).join('\n'));
  let at = 0;
  let same = 0;
  for (const c of cases) {
    const n = Number(lines[at++]);
    const ref = lines.slice(at, at + n).map((l) => l.split(' ').map(Number));
    at += n;
    const mine = fundamental7(c.m);
    const E = mul(skew(c.p.t), c.p.R);
    assert.ok(Math.min(...mine.map((F) => dirDiff(F, E))) < 1e-4, 'truth is among the roots');
    if (mine.length === n && ref.every((r) => mine.some((F) => dirDiff(F, r) < 1e-5))) same++;
  }
  assert.ok(same >= 98, `${same} of 100 identical root sets`);
});
test('eight-point and RANSAC recover planted geometry', () => {
  const g = new Rng(7);
  for (let k = 0; k < 20; k++) {
    const { m, p } = twoView(g, 20);
    assert.ok(dirDiff(fundamental8(m), mul(skew(p.t), p.R)) < 1e-5);
  }
  const { m } = twoView(g, 120);
  for (let i = 0; i < 40; i++) m[i].b = [g.uniform(-0.7, 0.7), g.uniform(-0.7, 0.7)];
  const s = startRansac(120);
  while (s.iteration < s.needed && s.iteration < 2000) stepRansac(s, m, 0.004, g);
  assert.ok(s.iteration < 2000);
  for (let i = 40; i < 120; i++) assert.ok(s.inliers[i] && sampson(s.best as number[], m[i]) < 0.004);
  assert.equal(trialsNeeded(50, 100, 4, 0.95), 50);
});
test('max-flow equals the C++ engine and a brute-force cut', () => {
  const g = new Rng(8);
  const cases: { n: number; arcs: number[][] }[] = [];
  for (let k = 0; k < 100; k++) {
    const n = 3 + g.below(7);
    const arcs: number[][] = [];
    for (let i = 0; i < 3 * n; i++) {
      const a = g.below(n);
      const b = g.below(n);
      if (a !== b) arcs.push([a, b, g.below(9)]);
    }
    cases.push({ n, arcs });
  }
  const ref = cpp(['solve', 'maxflow'], `${cases.length}\n` + cases.map((c) => `${c.n} ${c.arcs.length} ${c.arcs.flat().join(' ')}`).join('\n')).map(Number);
  cases.forEach((c, k) => {
    const f = new MaxFlow(c.n);
    for (const [a, b, w] of c.arcs) f.arc(a, b, w);
    const v = f.run(0, c.n - 1);
    let best = Infinity;
    for (let m = 1; m < 1 << (c.n - 1); m += 2) best = Math.min(best, c.arcs.reduce((s, [a, b, w]) => s + ((m >> a) & 1 && !((m >> b) & 1) ? w : 0), 0));
    assert.equal(v, best);
    assert.equal(v, ref[k]);
  });
});
test('semi-global disparities are bit-identical to the C++ engine', () => {
  const g = new Rng(9);
  for (const [w, h, n] of [[40, 30, 16], [64, 48, 24]]) {
    const L = Array.from({ length: w * h }, () => g.below(256));
    const R = L.map((_, i) => (i % w < w - 5 ? Math.min(255, L[i + 5] + g.below(12)) : g.below(256)));
    const toGray = (v: number[]): Gray => ({ w, h, d: Float32Array.from(v, (x) => Math.fround(x / Math.fround(255))) });
    const ref = cpp(['solve', 'sgm'], `1\n${w} ${h} ${n} 7 60\n${L.join(' ')}\n${R.join(' ')}`)[0].split(' ').map(Number);
    const l = toGray(L);
    const v = costVolume(l, toGray(R), n);
    const d = disparity(v, aggregate(v, l, 7, 60));
    let worst = 0;
    for (let i = 0; i < w * h; i++) worst = Math.max(worst, Math.abs(d[i] - ref[i]));
    assert.ok(worst < 1e-6, `largest difference ${worst}`);
  }
});
test('bundle adjustment reaches the cost the C++ engine reaches', () => {
  const g = new Rng(10);
  const f = 300;
  const poses: Pose[] = [];
  for (let i = 0; i < 5; i++) poses.push(lookAt([-1 + 0.5 * i, 0.1 * i, 0], [0, 0, 5]));
  const points: Vec[] = Array.from({ length: 40 }, () => [g.uniform(-1, 1), g.uniform(-1, 1), g.uniform(4, 6)]);
  const obs: Obs[] = [];
  poses.forEach((p, view) => points.forEach((X, point) => {
    const [x, y] = residual(f, p, X, { view, point, x: 0, y: 0 });
    obs.push({ view, point, x: x + 0.5 * g.normal(), y: y + 0.5 * g.normal() });
  }));
  const start = {
    f, obs,
    poses: poses.map((p, i) => (i ? { R: mul(expSO3([0.01 * g.normal(), 0.01 * g.normal(), 0.01 * g.normal()]), p.R), t: add(p.t, [0.03 * g.normal(), 0.03 * g.normal(), 0.03 * g.normal()]) } : p)),
    points: points.map((X) => X.map((v) => v + 0.05 * g.normal())),
  };
  const s = startBundle(start);
  for (let k = 0; k < 60 && !s.done; k++) stepBundle(s);
  const text = [f, 5, 40, obs.length, ...start.poses.flatMap((p) => [...p.R, ...p.t]), ...start.points.flat(), ...obs.flatMap((o) => [o.view, o.point, o.x, o.y])].join(' ');
  const [c0, c1] = cpp(['solve', 'bundle'], `1\n${text}`)[0].split(' ').map(Number);
  assert.ok(Math.abs(c0 - cost(start)) < 1e-6 * c0);
  assert.ok(Math.abs(c1 - s.cost) < 1e-6 * c1, `${c1} against ${s.cost}`);
  // the analytic Jacobian against central differences
  const J = jacobian(f, poses[2], points[3]);
  const o = obs[0];
  const h = 1e-6;
  for (let k = 0; k < 9; k++) {
    const at = (e: number): [number, number] => {
      const w = [0, 0, 0];
      const t = poses[2].t.slice();
      const X = points[3].slice();
      if (k < 3) w[k] = e; else if (k < 6) t[k - 3] += e; else X[k - 6] += e;
      return residual(f, { R: mul(expSO3(w), poses[2].R), t }, X, o);
    };
    const [a, b] = [at(h), at(-h)];
    for (let r = 0; r < 2; r++) assert.ok(Math.abs((a[r] - b[r]) / (2 * h) - (k < 6 ? J.c[r][k] : J.x[r][k - 6])) < 1e-3);
  }
});
test('projection, relative pose and epipolar geometry agree with the rendered depth', () => {
  const c = { f: 150, w: 80, h: 60 };
  const a = lookAt([0, -0.2, 0], [0, 0.2, 4]);
  const b = lookAt([0.5, -0.3, 0.1], [0, 0.2, 4]);
  const print = renderPrint(c, a);
  const rel = relative(a, b);
  const K = [c.f, 0, 39.5, 0, c.f, 29.5, 0, 0, 1];
  const Ki = [1 / c.f, 0, -39.5 / c.f, 0, 1 / c.f, -29.5 / c.f, 0, 0, 1];
  const KiT = [Ki[0], Ki[3], Ki[6], Ki[1], Ki[4], Ki[7], Ki[2], Ki[5], Ki[8]];
  const F = mul(mul(KiT, mul(skew(rel.t), rel.R)), Ki);
  let n = 0;
  for (let y = 5; y < 60; y += 10)
    for (let x = 5; x < 80; x += 10) {
      const z = print.depth[y * 80 + x];
      if (!z) continue;
      const q = add(mulV(rel.R, [((x - 39.5) / c.f) * z, ((y - 29.5) / c.f) * z, z]), rel.t);
      const u: [number, number] = [(K[0] * q[0]) / q[2] + 39.5, (c.f * q[1]) / q[2] + 29.5];
      assert.ok(sampson(F, { a: [x, y], b: u }) < 1e-4);
      n++;
    }
  assert.ok(n > 20);
});
test('stroke segmentation separates two tones and obeys the strokes', () => {
  const g = new Rng(11);
  const [w, h] = [50, 40];
  const tone = new Float32Array(w * h);
  const marks = new Uint8Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const inside = Math.hypot(x - 25, y - 20) < 12;
      tone[y * w + x] = (inside ? 0.7 : 0.4) + 0.08 * g.normal();
      if (Math.hypot(x - 25, y - 20) < 3) marks[y * w + x] = 2;
      if (y < 2) marks[y * w + x] = 1;
    }
  const { label } = segment(tone, w, h, marks, 6);
  let wrong = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if ((label[y * w + x] === 1) !== Math.hypot(x - 25, y - 20) < 12) wrong++;
  assert.ok(wrong < 40, `${wrong} wrong pixels`);
});
test('eigenvectors satisfy their equation', () => {
  const g = new Rng(12);
  for (let k = 0; k < 20; k++) {
    const n = 6;
    const a = new Array<number>(36).fill(0);
    for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) a[i * n + j] = a[j * n + i] = g.normal();
    const e = symEig(a, n);
    for (let q = 0; q < n; q++) for (let i = 0; i < n; i++) assert.ok(Math.abs(e.vectors[q].reduce((s, v, j) => s + a[i * n + j] * v, 0) - e.values[q] * e.vectors[q][i]) < 1e-9);
  }
});
