import { mulV, Rng, scale, sub, transpose } from './linalg.ts';
import { lookAt, project, renderPrint, type Cam } from './scene.ts';
import { sampson, startRansac, stepRansac, type Match, type RansacState } from './twoview.ts';
import { fundamentalOf } from './card_epipolar.ts';
import { type Card, GOLD, Plate, calm, chart, dotAt, drawPrint, seg, slider, button, row, ticker } from './ui.ts';

const W = 320;
const H = 240;
const cam: Cam = { f: 0.9 * W, w: W, h: H };
const A = lookAt([-0.3, -0.25, 0], [0, 0.2, 4.1]);
const B = lookAt([0.45, -0.05, 0.2], [0, 0.2, 4.1]);

export const ransacCard: Card = {
  title: 'Seven matches at a time, until the liars show',
  tab: 'RANSAC',
  number: 'TWO',
  verso: [
    'Each stroke joins a point in the left print to where its match was claimed to be in the right one. Some claims are invented. An iteration draws seven matches, solves the cubic det(tF₁ + F₂) = 0 for up to three fundamental matrices, and scores each by the truncated squared Sampson distance to all matches.',
    'After a better model appears with k inliers out of n, the number of draws still needed is log(1 − 0.99) / log(1 − p), where p = k(k−1)…(k−6) / n(n−1)…(n−6) is the chance that a draw without replacement is clean. The red line in the chart is that stopping point. It moves left as better models arrive.',
  ],
  mount: (ctx) => {
    let outliers = 35;
    let noise = 0.5;
    let thr = 1.5;
    let seed = 1;
    let matches: Match[] = [];
    let truth: boolean[] = [];
    let s: RansacState = startRansac(1);
    let rng = new Rng(1);
    let stop = (): void => {};
    let running = false;
    const F0 = fundamentalOf(cam, A, B);
    const print = renderPrint(cam, A, 1);
    const left = new Plate(ctx.prints, W, H, { label: 'Left print with all matches drawn as strokes.', caption: '<b>Matches.</b> Cyan agrees with the best model, red does not', kind: 'arch' });
    const graph = new Plate(ctx.prints, W, H, { label: 'Chart of the best inlier count against iterations.', caption: '<b>Best inlier count</b> by iteration', kind: 'chart' });
    const draw = (): void => {
      const g = drawPrint(left, print, (_i, v) => [40 + 120 * v, 38 + 118 * v, 38 + 108 * v]);
      matches.forEach((m, i) => {
        const on = s.best !== null && s.inliers[i];
        seg(g, m.a[0], m.a[1], m.b[0], m.b[1], s.best === null ? 'rgba(255,255,255,0.65)' : on ? '#3fd0ee' : 'rgba(255,90,77,0.75)', on ? 1.6 : 1);
        dotAt(g, m.a[0], m.a[1], 1.8, on ? '#3fd0ee' : s.best === null ? '#fff' : '#ff5a4d', 'transparent');
      });
      for (const i of s.sample) {
        seg(g, ...matches[i].a, ...matches[i].b, GOLD, 2.4);
        dotAt(g, matches[i].a[0], matches[i].a[1], 4.5, GOLD);
      }
      const n = matches.length;
      chart(graph, s.history.length ? [0, ...s.history] : [0], { max: n, x: 'iterations', y: 'inliers', limit: s.needed, limitText: 'enough', xMax: Math.max(20, Math.min(Number.isFinite(s.needed) ? s.needed * 1.1 : 60, 600)) });
      const k = s.inliers.filter(Boolean).length;
      const right = s.inliers.filter((v, i) => v && truth[i]).length;
      const good = truth.filter(Boolean).length;
      ctx.readout({
        'Iterations': String(s.iteration),
        'Needed for 99%': Number.isFinite(s.needed) ? String(s.needed) : 'unknown',
        'Inliers found': `${k} of ${n}`,
        'True matches kept': `${right} of ${good}`,
        'Liars accepted': String(k - right),
        'Clean draw': s.sample.length ? (s.sample.every((i) => truth[i]) ? 'yes' : 'no') : 'none yet',
      });
    };
    const reset = (): void => {
      stop();
      running = false;
      go.textContent = 'Run';
      const g = new Rng(seed * 977);
      matches = [];
      truth = [];
      const n = 110;
      for (let tries = 0; matches.length < n && tries < 5000; tries++) {
        const x = g.uniform(8, W - 8);
        const y = g.uniform(8, H - 8);
        const z = print.depth[Math.round(y) * W + Math.round(x)];
        if (!z) continue;
        const X = mulV(transpose(A.R), sub(scale([(Math.round(x) - (W - 1) / 2) / cam.f, (Math.round(y) - (H - 1) / 2) / cam.f, 1], z), A.t));
        const u = project(cam, B, X);
        if (u[0] < 0 || u[1] < 0 || u[0] > W || u[1] > H) continue;
        const bad = matches.length < (outliers / 100) * n;
        const b: [number, number] = bad ? [g.uniform(0, W), g.uniform(0, H)] : [u[0] + noise * g.normal(), u[1] + noise * g.normal()];
        const m: Match = { a: [Math.round(x), Math.round(y)], b };
        matches.push(m);
        truth.push(bad ? sampson(F0, m) < thr : true); // an invented match can be consistent by chance
      }
      s = startRansac(matches.length);
      rng = new Rng(seed * 31 + 7);
      draw();
    };
    const finished = (): boolean => s.iteration >= s.needed || s.iteration >= 3000;
    const step = (): void => {
      if (finished()) return;
      stepRansac(s, matches, thr, rng);
      draw();
    };
    const run = (): void => {
      if (running) {
        stop();
        running = false;
        go.textContent = 'Run';
        return;
      }
      if (finished()) {
        seed++;
        reset();
      }
      if (calm()) {
        while (!finished()) stepRansac(s, matches, thr, rng);
        draw();
        return;
      }
      running = true;
      go.textContent = 'Pause';
      stop = ticker(90, () => {
        for (let k = s.iteration > 60 ? 6 : 1; k > 0 && !finished(); k--) stepRansac(s, matches, thr, rng);
        draw();
        if (!finished()) return true;
        running = false;
        go.textContent = 'Run again';
        ctx.say(`Finished after ${s.iteration} iterations with ${s.inliers.filter(Boolean).length} inliers.`);
        return false;
      });
    };
    const r = row(ctx.controls);
    const go = button(r, 'Run', run);
    button(r, 'One draw', step, true);
    button(r, 'Start over', () => {
      seed++;
      reset();
    }, true);
    slider(ctx.controls, 'Invented matches', 0, 70, 5, outliers, (v) => `${v}%`, (v) => {
      outliers = v;
      reset();
    });
    slider(ctx.controls, 'Position noise', 0, 2, 0.1, noise, (v) => `${v.toFixed(1)} px`, (v) => {
      noise = v;
      reset();
    });
    slider(ctx.controls, 'Inlier threshold', 0.5, 5, 0.1, thr, (v) => `${v.toFixed(1)} px`, (v) => {
      thr = v;
      reset();
    });
    left.onDraw(draw);
    graph.onDraw(draw);
    reset();
    for (let k = 0; k < 3; k++) step();
    return () => {
      stop();
      left.dispose();
      graph.dispose();
    };
  },
};
