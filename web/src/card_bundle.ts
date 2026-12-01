import { add, expSO3, mul, Rng, type Vec } from './linalg.ts';
import { centre, lookAt, trace, type Pose } from './scene.ts';
import { residual, startBundle, stepBundle, type BaState, type Obs } from './bundle.ts';
import { type Card, MONO, PAPER_LEFT, PAPER_RIGHT, Plate, calm, chart, choice, dotAt, seg, slider, button, row, ticker, GOLD } from './ui.ts';

const W = 320;
const H = 240;
const f = 288;

export const bundleCard: Card = {
  title: 'Cameras and points settle together',
  tab: 'Bundle adjustment',
  number: 'THREE',
  verso: [
    'Six cameras look at points on the toy scene. Their poses and all points are shaken, and Levenberg-Marquardt minimises the sum of squared reprojection errors over everything at once.',
    'Each step eliminates the points first. Their 3 × 3 blocks invert one at a time, and the Schur complement S = U − W V⁻¹ Wᵀ leaves a small system for the cameras. Rotations are updated on the manifold, R ← exp(ω)R, with analytic Jacobians.',
    'The first camera is held still. Nothing in the pictures fixes the overall scale, so the settled map may be a slightly larger or smaller copy of the truth. The residuals do not change under that freedom.',
  ],
  mount: (ctx) => {
    ctx.three();
    let shake = 1;
    let noise = 0.5;
    let view = 2;
    let seed = 1;
    let gt: { poses: Pose[]; points: Vec[] } = { poses: [], points: [] };
    let s: BaState;
    let trail: Vec[][] = [];
    let stop = (): void => {};
    let running = false;
    const plan = new Plate(ctx.prints, W, H, { label: 'Plan of cameras and points. Hollow marks are the truth.', caption: '<b>Plan.</b> Hollow: truth. Solid: estimate', kind: 'chart' });
    const pic = new Plate(ctx.prints, W, H, { label: 'Residuals in one camera, magnified three times.', caption: '<b>Residuals</b> in the chosen camera, three times enlarged', kind: 'arch' });
    const graph = new Plate(ctx.prints, W, H, { label: 'Cost against iterations on a logarithmic scale.', caption: '<b>Sum of squared errors</b> by iteration', kind: 'chart', wide: true });
    const draw = (): void => {
      const p = plan.begin('#f6efdc');
      const X = (x: number): number => W / 2 + x * 36;
      const Y = (z: number): number => H - 34 - z * 28;
      gt.points.forEach((q, i) => {
        const e = s.problem.points[i];
        seg(p, X(q[0]), Y(q[2]), X(e[0]), Y(e[2]), 'rgba(179,38,30,0.35)', 1);
        p.beginPath();
        p.arc(X(q[0]), Y(q[2]), 2.6, 0, 7);
        p.strokeStyle = 'rgba(34,26,16,0.6)';
        p.lineWidth = 1;
        p.stroke();
        dotAt(p, X(e[0]), Y(e[2]), 1.9, PAPER_RIGHT, 'transparent');
      });
      p.font = `11px ${MONO}`;
      p.textAlign = 'center';
      gt.poses.forEach((q, i) => {
        const c = centre(q);
        const e = centre(s.problem.poses[i]);
        const path = trail[i];
        for (let k = 1; k < path.length; k++) seg(p, X(path[k - 1][0]), Y(path[k - 1][2]), X(path[k][0]), Y(path[k][2]), 'rgba(11,111,136,0.6)', 1.2);
        p.strokeStyle = 'rgba(34,26,16,0.7)';
        p.lineWidth = 1.2;
        p.strokeRect(X(c[0]) - 5, Y(c[2]) - 5, 10, 10);
        dotAt(p, X(e[0]), Y(e[2]), i === view ? 5 : 3.6, i === view ? GOLD : PAPER_LEFT);
        p.fillStyle = '#221a10';
        p.fillText(String(i + 1), X(c[0]), Y(c[2]) + 18);
      });
      const g = pic.begin('#26221f');
      let worst = 0;
      for (const o of s.problem.obs) {
        if (o.view !== view) continue;
        const r = residual(f, s.problem.poses[view], s.problem.points[o.point], o);
        const x = o.x + W / 2;
        const y = o.y + H / 2;
        worst = Math.max(worst, Math.hypot(...r));
        seg(g, x, y, x + 3 * r[0], y + 3 * r[1], '#ff7d70', 1.5);
        dotAt(g, x, y, 2, '#7fe0f5', 'transparent');
      }
      chart(graph, s.history, { log: true, x: 'iterations', y: 'cost', xMax: 8 });
      const n = s.problem.obs.length;
      ctx.readout({
        'Iterations': String(s.history.length - 1),
        'Mean error': `${Math.sqrt(s.cost / n).toFixed(3)} px`,
        'Largest here': `${worst.toFixed(2)} px`,
        'Damping': s.lambda.toExponential(0),
        'Unknowns': `${6 * (gt.poses.length - 1) + 3 * gt.points.length}`,
        'State': s.done ? 'settled' : 'moving',
      });
    };
    const reset = (): void => {
      stop();
      running = false;
      go.textContent = 'Run';
      const g = new Rng(seed * 101);
      gt = { poses: [], points: [] };
      for (let i = 0; i < 6; i++) {
        const a = -0.5 + 0.2 * i;
        gt.poses.push(lookAt([4.1 * Math.sin(a), -0.35 + 0.12 * (i % 3), 4.1 - 4.1 * Math.cos(a)], [0, 0.25, 4.1]));
      }
      while (gt.points.length < 70) {
        const o = [g.uniform(-0.4, 0.4), -0.2, 0];
        const d = [g.uniform(-0.45, 0.45), g.uniform(-0.28, 0.4), 1];
        const h = trace(o, d);
        if (Number.isFinite(h.s)) gt.points.push(add(o, d.map((v) => v * h.s)));
      }
      const obs: Obs[] = [];
      gt.poses.forEach((p, v) => gt.points.forEach((q, k) => {
        const [x, y] = residual(f, p, q, { view: v, point: k, x: 0, y: 0 });
        if (Math.abs(x) < W / 2 - 4 && Math.abs(y) < H / 2 - 4) obs.push({ view: v, point: k, x: x + noise * g.normal(), y: y + noise * g.normal() });
      }));
      const r3 = (k: number): Vec => [g.normal() * k, g.normal() * k, g.normal() * k];
      s = startBundle({
        f, obs,
        poses: gt.poses.map((p, i) => (i ? { R: mul(expSO3(r3(0.012 * shake)), p.R), t: add(p.t, r3(0.07 * shake)) } : p)),
        points: gt.points.map((q) => add(q, r3(0.07 * shake))),
      });
      trail = s.problem.poses.map((p) => [centre(p)]);
      draw();
    };
    const step = (): void => {
      if (s.done) return;
      stepBundle(s);
      s.problem.poses.forEach((p, i) => trail[i].push(centre(p)));
      draw();
    };
    const run = (): void => {
      if (running) {
        stop();
        running = false;
        go.textContent = 'Run';
        return;
      }
      if (s.done) {
        seed++;
        reset();
      }
      if (calm()) {
        for (let k = 0; k < 60 && !s.done; k++) step();
        return;
      }
      running = true;
      go.textContent = 'Pause';
      stop = ticker(350, () => {
        step();
        if (!s.done && s.history.length < 80) return true;
        running = false;
        go.textContent = 'Run again';
        ctx.say(`Settled after ${s.history.length - 1} iterations.`);
        return false;
      });
    };
    const r = row(ctx.controls);
    const go = button(r, 'Run', run);
    button(r, 'One step', step, true);
    button(r, 'Shake again', () => {
      seed++;
      reset();
    }, true);
    slider(ctx.controls, 'Shake', 0.2, 2.4, 0.1, shake, (v) => `×${v.toFixed(1)}`, (v) => {
      shake = v;
      reset();
    });
    slider(ctx.controls, 'Image noise', 0, 2, 0.1, noise, (v) => `${v.toFixed(1)} px`, (v) => {
      noise = v;
      reset();
    });
    choice(ctx.controls, 'Camera shown', ['1', '2', '3', '4', '5', '6'], view, (i) => {
      view = i;
      draw();
    });
    for (const p of [plan, pic, graph]) p.onDraw(draw);
    reset();
    return () => {
      stop();
      for (const p of [plan, pic, graph]) p.dispose();
    };
  },
};
