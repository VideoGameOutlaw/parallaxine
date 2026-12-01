import { add, cross, mul, mulV, scale, skew, sub, transpose, type Mat3, type Vec } from './linalg.ts';
import { boxes, centre, lookAt, project, relative, renderPrint, type Cam, type Pose, type Print } from './scene.ts';
import { type Card, GOLD, LEFT, MONO, Plate, RIGHT, PAPER_LEFT, PAPER_RIGHT, clipLine, dotAt, drawPrint, seg, slider, button, row } from './ui.ts';

const W = 320;
const H = 240;
const target: Vec = [0, 0.25, 4.1];
const poseA = lookAt([-0.35, -0.2, 0.1], target);
const cam = (s: number): Cam => ({ f: 0.9 * W * s, w: Math.round(W * s), h: Math.round(H * s) });
const full = cam(1);

/** Fundamental matrix between two pinhole prints of the same size. */
export function fundamentalOf(c: Cam, a: Pose, b: Pose): Mat3 {
  const r = relative(a, b);
  const u = (c.w - 1) / 2;
  const v = (c.h - 1) / 2;
  const Ki = [1 / c.f, 0, -u / c.f, 0, 1 / c.f, -v / c.f, 0, 0, 1];
  return mul(mul(transpose(Ki), mul(skew(r.t), r.R)), Ki);
}

export const epipolar: Card = {
  title: 'A point in one print is a line in the other',
  tab: 'Epipolar lines',
  number: 'ONE',
  verso: [
    'The left print fixes a ray through the chosen point. Every position along that ray lands on one straight line in the right print: the epipolar line l = F x, where F is built from the relative rotation R and translation t of the two cameras, F = K⁻ᵀ [t]× R K⁻¹.',
    'All epipolar lines pass through the epipole, the picture of the left camera seen from the right one. Move the right camera forward and the epipole enters the frame.',
    'The gold dot is the true match, found from the depth of the ray tracer. The search for a match never has to leave the line, and that is the whole saving of stereo.',
  ],
  mount: (ctx) => {
    ctx.three();
    let az = 16;
    let lift = 0;
    let dolly = 0;
    let pt: [number, number] = [142, 150];
    let pencil = false;
    let busy = 0;
    const left = new Plate(ctx.prints, W, H, { label: 'Left print. Drag or use the arrow keys to move the chosen point.', caption: '<b>Left eye.</b> Drag to choose a point', kind: 'arch', interactive: true });
    const right = new Plate(ctx.prints, W, H, { label: 'Right print. Drag or use the arrow keys to move the right camera.', caption: '<b>Right eye.</b> Drag to move this camera', kind: 'arch', interactive: true });
    const plan = new Plate(ctx.prints, W, H, { label: 'Plan of the scene from above with both cameras and the ray.', caption: '<b>Plan.</b> The two cameras from above', kind: 'chart', wide: true });
    const prA = renderPrint(cam(1), poseA, 1);
    let prB: Print;
    const poseB = (): Pose => {
      const a = (az * Math.PI) / 180;
      const d = 4.1 - dolly;
      return lookAt([d * Math.sin(a), -0.2 - lift, 4.1 - d * Math.cos(a)], target);
    };
    const render = (s: number): void => {
      prB = renderPrint(cam(s), poseB(), 1);
    };
    const draw = (): void => {
      const B = poseB();
      const F = fundamentalOf(full, poseA, B);
      const g = drawPrint(left, prA);
      const h = drawPrint(right, prB);
      if (pencil)
        for (let k = 0; k < 9; k++) {
          const l = mulV(F, [20 + 35 * k, 20 + 25 * k, 1]);
          const q = clipLine(l, W, H);
          if (q) seg(h, ...q, 'rgba(22,163,196,0.55)', 1);
        }
      const l = mulV(F, [pt[0], pt[1], 1]);
      const q = clipLine(l, W, H);
      if (q) {
        seg(h, ...q, '#10262b', 4);
        seg(h, ...q, LEFT, 2.2);
      }
      const z = prA.depth[Math.round(pt[1]) * W + Math.round(pt[0])];
      const ray = [(pt[0] - (W - 1) / 2) / full.f, (pt[1] - (H - 1) / 2) / full.f, 1];
      let state = 'outside the frame';
      let X: Vec | null = null;
      if (z > 0) {
        X = mulV(transpose(poseA.R), sub(scale(ray, z), poseA.t));
        const u = project(full, B, X);
        if (u[2] > 0 && u[0] >= 0 && u[1] >= 0 && u[0] < W && u[1] < H) {
          const px = Math.min(prB.w - 1, Math.round((u[0] / W) * prB.w));
          const py = Math.min(prB.h - 1, Math.round((u[1] / H) * prB.h));
          const seen = Math.abs(prB.depth[py * prB.w + px] - u[2]) < 0.06 * u[2];
          state = seen ? 'visible' : 'hidden behind something';
          dotAt(h, u[0], u[1], 5, seen ? GOLD : 'rgba(255,211,77,0.25)');
        }
      }
      dotAt(g, pt[0], pt[1], 5, GOLD);
      const e = project(full, B, centre(poseA));
      const eIn = e[2] !== 0 && e[0] > 0 && e[1] > 0 && e[0] < W && e[1] < H;
      if (eIn) dotAt(h, e[0], e[1], 4, RIGHT);
      // plan view: x to the right, z upward
      const p = plan.begin('#f6efdc');
      const sx = (x: number): number => W / 2 + x * 34;
      const sy = (zz: number): number => H - 26 - zz * 29;
      p.strokeStyle = 'rgba(34,26,16,0.75)';
      p.lineWidth = 1.5;
      for (const b of boxes) p.strokeRect(sx(b.lo[0]), sy(b.hi[2]), (b.hi[0] - b.lo[0]) * 34, (b.hi[2] - b.lo[2]) * 29);
      p.beginPath();
      p.ellipse(sx(-0.2), sy(3.0), 0.55 * 34, 0.55 * 29, 0, 0, 7);
      p.stroke();
      seg(p, 0, sy(6.5), W, sy(6.5), 'rgba(34,26,16,0.75)', 2);
      const cams: [Pose, string, string][] = [[poseA, PAPER_LEFT, 'left'], [B, PAPER_RIGHT, 'right']];
      const [ca, cb] = cams.map((c) => centre(c[0]));
      seg(p, sx(ca[0]), sy(ca[2]), sx(cb[0]), sy(cb[2]), 'rgba(34,26,16,0.5)', 1);
      if (X) {
        const far = add(ca, scale(sub(X, ca), 1.6));
        seg(p, sx(ca[0]), sy(ca[2]), sx(far[0]), sy(far[2]), PAPER_LEFT, 1.5);
        seg(p, sx(cb[0]), sy(cb[2]), sx(X[0]), sy(X[2]), PAPER_RIGHT, 1.5);
        dotAt(p, sx(X[0]), sy(X[2]), 4.5, GOLD);
      }
      p.font = `12px ${MONO}`;
      p.textAlign = 'center';
      for (const [c, colour, name] of cams) {
        const o = centre(c);
        dotAt(p, sx(o[0]), sy(o[2]), 6, colour);
        p.fillStyle = colour;
        p.fillText(name, sx(o[0]), sy(o[2]) + 20);
      }
      const base = Math.hypot(...sub(cb, ca));
      const ang = X ? (Math.acos(Math.min(1, Math.max(-1, dotUnit(sub(X, ca), sub(X, cb))))) * 180) / Math.PI : NaN;
      ctx.readout({ 'True match': state, 'Baseline': base.toFixed(2), 'Angle at the point': Number.isFinite(ang) ? `${ang.toFixed(1)}°` : 'no depth', 'Epipole in frame': eIn ? 'yes' : 'no' });
    };
    const refresh = (): void => {
      render(0.4);
      draw();
      window.clearTimeout(busy);
      busy = window.setTimeout(() => {
        render(1);
        draw();
      }, 160);
    };
    const place = (x: number, y: number): void => {
      pt = [Math.min(W - 2, Math.max(1, x)), Math.min(H - 2, Math.max(1, y))];
      draw();
    };
    left.drag((x, y) => place(x, y));
    left.keys((dx, dy) => {
      if (!dx && !dy) return false;
      place(pt[0] + 3 * dx, pt[1] + 3 * dy);
      return true;
    });
    const orbit = (dx: number, dy: number): void => {
      az = Math.min(50, Math.max(-50, az - dx * 0.3));
      lift = Math.min(1.6, Math.max(-0.8, lift + dy * 0.012));
      refresh();
    };
    right.drag((_x, _y, dx, dy) => {
      if (dx || dy) orbit(dx, dy);
    });
    right.keys((dx, dy) => {
      if (!dx && !dy) return false;
      orbit(dx * 6, dy * 6);
      return true;
    });
    slider(ctx.controls, 'Move right camera forward', -1, 2.4, 0.05, 0, (v) => v.toFixed(2), (v) => {
      dolly = v;
      refresh();
    });
    const r = row(ctx.controls);
    const b = button(r, 'Show the pencil of lines', () => {
      pencil = !pencil;
      b.setAttribute('aria-pressed', String(pencil));
      draw();
    }, true);
    b.setAttribute('aria-pressed', 'false');
    render(1);
    for (const p of [left, right, plan]) p.onDraw(draw);
    draw();
    return () => {
      window.clearTimeout(busy);
      for (const p of [left, right, plan]) p.dispose();
    };
  },
};
function dotUnit(a: Vec, b: Vec): number {
  const n = Math.hypot(...a) * Math.hypot(...b);
  // the cross product keeps small angles exact
  const c = Math.hypot(...cross(a, b)) / n;
  const d = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / n;
  return Math.cos(Math.atan2(c, d));
}
