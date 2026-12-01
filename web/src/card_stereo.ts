import { renderPrint, type Cam, type Pose, type Print } from './scene.ts';
import { identity } from './linalg.ts';
import { aggregate, costVolume, disparity, type Gray, type Volume } from './stereo.ts';
import { type Card, GOLD, LEFT, MONO, Plate, RIGHT, choice, dotAt, drawPrint, seg, slider } from './ui.ts';

const W = 160;
const H = 120;
const N = 32;
const baseline = 0.35;
const cam: Cam = { f: 0.9 * W, w: W, h: H };
const A: Pose = { R: identity(), t: [0.1, 0.2, 0] };
const B: Pose = { R: identity(), t: [0.1 - baseline, 0.2, 0] };

export const stereoCard: Card = {
  title: 'One scanline through the cost volume',
  tab: 'Stereo matching',
  number: 'FOUR',
  verso: [
    'Every pixel of the left print is compared with each pixel up to thirty-one columns to the left of the same row in the right print. The comparison is the Hamming distance between two 62-bit census strings, which record only whether a neighbour is darker than the centre.',
    'The middle plate cuts that volume along one row: column across, disparity upward, dark where the match is good. The raw slice is full of false valleys. Semi-global matching sums the cost along eight directions, with a small penalty P1 for a step of one and a larger P2 for a jump, so the true surface stands out as one connected valley.',
    'The disparity print takes the lowest cost in each column of the volume and adds a subpixel fit. The true value comes from the ray tracer: focal length times baseline over depth.',
  ],
  mount: (ctx) => {
    ctx.three();
    let rowY = 74;
    let colX = 70;
    let mode = 1;
    let p1 = 7;
    let p2 = 60;
    let timer = 0;
    const left = new Plate(ctx.prints, W * 2, H * 2, { label: 'Left print. Drag or use the arrow keys to move the scanline.', caption: '<b>Left eye.</b> Drag the scanline', kind: 'arch', interactive: true });
    const slice = new Plate(ctx.prints, W * 2, H * 2, { label: 'Slice of the cost volume along the scanline.', caption: '<b>Cost slice.</b> Cyan: chosen, red: true', kind: 'flat' });
    const disp = new Plate(ctx.prints, W * 2, H * 2, { label: 'Disparity print: near is light, far is dark.', caption: '<b>Disparity.</b> Near is light', kind: 'arch', wide: true });
    const pa = renderPrint(cam, A, 2);
    const pb = renderPrint(cam, B, 2);
    const q8 = (p: Print): Gray => ({ w: W, h: H, d: Float32Array.from(p.tone, (v) => Math.fround(Math.round(Math.min(1, Math.max(0, v)) * 255) / 255)) });
    const ga = q8(pa);
    const gb = q8(pb);
    const vol: Volume = costVolume(ga, gb, N);
    const raw = disparity(vol, vol.raw);
    let sum: Uint16Array = new Uint16Array(0);
    let agg: Float32Array = raw;
    const truth = (i: number): number => (pa.depth[i] > 0 ? (cam.f * baseline) / pa.depth[i] : 0);
    const visible = (x: number, y: number): boolean => {
      const z = pa.depth[y * W + x];
      const xr = Math.round(x - truth(y * W + x));
      return z > 0 && xr >= 0 && Math.abs(pb.depth[y * W + xr] - z) < 0.03 * z;
    };
    const error = (d: Float32Array): { epe: number; bad: number } => {
      let e = 0;
      let b = 0;
      let n = 0;
      for (let y = 0; y < H; y++)
        for (let x = N; x < W; x++)
          if (visible(x, y)) {
            const v = Math.abs(d[y * W + x] - truth(y * W + x));
            e += v;
            if (v > 1) b++;
            n++;
          }
      return { epe: e / n, bad: b / n };
    };
    const draw = (): void => {
      const d = mode ? agg : raw;
      const g = drawPrint(left, pa);
      seg(g, 0, 2 * rowY + 1, W * 2, 2 * rowY + 1, '#10262b', 4);
      seg(g, 0, 2 * rowY + 1, W * 2, 2 * rowY + 1, LEFT, 2);
      dotAt(g, 2 * colX + 1, 2 * rowY + 1, 5, GOLD);
      const s: Print = { w: W, h: N, tone: new Float32Array(W * N), depth: new Float32Array(0) };
      for (let x = 0; x < W; x++) {
        let lo = Infinity;
        let hi = -Infinity;
        const at = (k: number): number => (mode ? sum[(rowY * W + x) * N + k] : vol.raw[(rowY * W + x) * N + k]);
        for (let k = 0; k < N && k <= x; k++) {
          lo = Math.min(lo, at(k));
          hi = Math.max(hi, at(k));
        }
        for (let k = 0; k < N; k++) s.tone[(N - 1 - k) * W + x] = k > x ? 0.45 : Math.sqrt((at(k) - lo) / Math.max(1, hi - lo));
      }
      const c = drawPrint(slice, s);
      const Y = (v: number): number => (N - 0.5 - v) * ((H * 2) / N);
      const line = (f: (x: number) => number | null, style: string, w: number): void => {
        c.beginPath();
        let pen = false;
        for (let x = 0; x < W; x++) {
          const v = f(x);
          if (v === null) {
            pen = false;
            continue;
          }
          if (pen) c.lineTo(2 * x + 1, Y(v));
          else c.moveTo(2 * x + 1, Y(v));
          pen = true;
        }
        c.strokeStyle = style;
        c.lineWidth = w;
        c.stroke();
      };
      line((x) => (visible(x, rowY) ? truth(rowY * W + x) : null), RIGHT, 5);
      line((x) => d[rowY * W + x], '#17b6da', 2);
      seg(c, 2 * colX + 1, 0, 2 * colX + 1, H * 2, GOLD, 1);
      c.font = `12px ${MONO}`;
      c.fillStyle = '#221a10';
      c.fillRect(4, 4, 148, 18);
      c.fillStyle = '#f6efdc';
      c.textBaseline = 'middle';
      c.fillText(`disparity 0 to ${N - 1} up`, 8, 13);
      const dp: Print = { w: W, h: H, tone: Float32Array.from(d, (v) => v / 22), depth: new Float32Array(0) };
      const e = drawPrint(disp, dp, (_i, v) => [30 + 225 * v, 26 + 190 * v ** 1.1, 34 + 60 * v]);
      seg(e, 0, 2 * rowY + 1, W * 2, 2 * rowY + 1, LEFT, 1.2);
      const er = error(d);
      const i = rowY * W + colX;
      ctx.readout({
        'Row and column': `${rowY}, ${colX}`,
        'Chosen disparity': d[i].toFixed(2),
        'True disparity': visible(colX, rowY) ? truth(i).toFixed(2) : 'not seen',
        'Mean error': `${er.epe.toFixed(3)} px`,
        'Over one pixel': `${(100 * er.bad).toFixed(1)}%`,
        'Without summing': `${(100 * error(raw).bad).toFixed(1)}%`,
      });
    };
    const compute = (): void => {
      sum = aggregate(vol, ga, p1, p2);
      agg = disparity(vol, sum);
      draw();
    };
    const move = (x: number, y: number): void => {
      colX = Math.min(W - 1, Math.max(0, Math.round(x)));
      rowY = Math.min(H - 1, Math.max(0, Math.round(y)));
      draw();
    };
    left.drag((x, y) => move(x / 2, y / 2));
    left.keys((dx, dy) => {
      if (!dx && !dy) return false;
      move(colX + dx, rowY + dy);
      return true;
    });
    choice(ctx.controls, 'Cost shown', ['Raw census cost', 'Summed along eight paths'], mode, (i) => {
      mode = i;
      draw();
    });
    const later = (): void => {
      window.clearTimeout(timer);
      timer = window.setTimeout(compute, 120);
    };
    slider(ctx.controls, 'Penalty P1', 0, 30, 1, p1, String, (v) => {
      p1 = v;
      later();
    });
    slider(ctx.controls, 'Penalty P2', 4, 200, 4, p2, String, (v) => {
      p2 = v;
      later();
    });
    for (const p of [left, slice, disp]) p.onDraw(draw);
    compute();
    return () => {
      window.clearTimeout(timer);
      for (const p of [left, slice, disp]) p.dispose();
    };
  },
};
