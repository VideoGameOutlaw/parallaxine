import { lookAt, renderPrint, type Cam } from './scene.ts';
import { segment } from './cut.ts';
import { type Card, Plate, GOLD, drawPrint, silver, slider, button, row } from './ui.ts';

const W = 160;
const H = 120;
const cam: Cam = { f: 0.9 * W, w: W, h: H };

export const cutCard: Card = {
  title: 'The cheapest scissors cut',
  tab: 'Graph-cut masks',
  number: 'FIVE',
  verso: [
    'Every pixel is a node joined to its eight neighbours. A join is strong between similar tones and weak across an edge. Strokes tie pixels to the source (object) or the sink (background), and tone histograms learnt from the strokes tie all the others more loosely.',
    'The smallest total weight that separates source from sink is found exactly as a maximum flow, by Dinic’s method with an explicit stack. Three rounds relearn the histograms from the last cut.',
    'λ trades the two terms. At zero every pixel decides alone. Large values prefer a short outline and swallow thin parts.',
  ],
  mount: (ctx) => {
    let brush = 2;
    let size = 4;
    let lambda = 10;
    let cursor: [number, number] = [76, 80];
    let label: Uint8Array = new Uint8Array(W * H);
    let flow = 0;
    let ms = 0;
    let timer = 0;
    const marks = new Uint8Array(W * H);
    const print = renderPrint(cam, lookAt([0, -0.15, 0.4], [0, 0.35, 4]), 2);
    const left = new Plate(ctx.prints, W * 2, H * 2, { label: 'Print to mark. Drag to paint; arrow keys move the brush and space paints.', caption: '<b>Strokes.</b> Cyan keeps, red discards', kind: 'arch', interactive: true });
    const right = new Plate(ctx.prints, W * 2, H * 2, { label: 'The object that was cut out.', caption: '<b>Cut out</b> along the least-cost outline', kind: 'arch' });
    const paint = (x: number, y: number, v = brush, r = size): void => {
      for (let j = Math.max(0, Math.floor(y - r)); j <= Math.min(H - 1, y + r); j++)
        for (let i = Math.max(0, Math.floor(x - r)); i <= Math.min(W - 1, x + r); i++) if ((i - x) ** 2 + (j - y) ** 2 <= r * r) marks[j * W + i] = v;
    };
    const preset = (): void => {
      marks.fill(0);
      const [cx, cy] = [69, 83];
      for (let k = -20; k <= 20; k++) {
        paint(cx + k, cy, 2, 2);
        paint(cx, cy + k, 2, 2);
      }
      for (let k = 0; k < 40; k++) paint(cx + 19 * Math.cos((k * Math.PI) / 20), cy + 19 * Math.sin((k * Math.PI) / 20), 2, 2);
      for (let k = 4; k <= 156; k += 2) {
        paint(k, 8, 1, 2);
        paint(k, 36, 1, 2);
      }
      for (let k = 44; k < 114; k += 2) {
        paint(20, k, 1, 2);
        paint(126, k, 1, 2);
      }
    };
    const draw = (): void => {
      const g = drawPrint(left, print, (i, v) => {
        const c = silver(v);
        if (marks[i] === 2) return [c[0] * 0.25 + 10, c[1] * 0.25 + 135, c[2] * 0.25 + 170];
        if (marks[i] === 1) return [c[0] * 0.25 + 185, c[1] * 0.25 + 40, c[2] * 0.25 + 30];
        return c;
      });
      g.beginPath();
      g.arc(2 * cursor[0] + 1, 2 * cursor[1] + 1, 2 * size, 0, 7);
      g.strokeStyle = GOLD;
      g.lineWidth = 1.5;
      g.stroke();
      drawPrint(right, print, (i, v) => {
        const x = i % W;
        const y = Math.floor(i / W);
        const edge = label[i] && ((x && !label[i - 1]) || (x + 1 < W && !label[i + 1]) || (y && !label[i - W]) || (y + 1 < H && !label[i + W]));
        if (edge) return [255, 211, 77];
        if (label[i]) return silver(v);
        return [226 - 34 * (1 - v), 214 - 34 * (1 - v), 182 - 30 * (1 - v)];
      });
      let n = 0;
      for (const l of label) n += l;
      ctx.readout({ 'Object pixels': String(n), 'Flow (energy)': flow > 0 ? flow.toFixed(1) : '0', 'Solve time': `${ms.toFixed(0)} ms`, 'Brush': brush === 2 ? 'keep' : brush === 1 ? 'discard' : 'erase' });
    };
    const solve = (): void => {
      const has = (v: number): boolean => marks.includes(v);
      if (!has(1) || !has(2)) {
        label = new Uint8Array(W * H);
        flow = 0;
        ctx.say('Both kinds of stroke are needed.');
        draw();
        return;
      }
      const t = performance.now();
      const r = segment(print.tone, W, H, marks, lambda);
      ms = performance.now() - t;
      label = r.label;
      flow = r.flow;
      draw();
    };
    const later = (): void => {
      window.clearTimeout(timer);
      timer = window.setTimeout(solve, 60);
    };
    const put = (x: number, y: number): void => {
      cursor = [Math.min(W - 1, Math.max(0, Math.round(x))), Math.min(H - 1, Math.max(0, Math.round(y)))];
    };
    left.drag((x, y, dx, dy) => {
      put(x / 2, y / 2);
      const n = Math.max(1, Math.ceil(Math.hypot(dx, dy) / 4));
      for (let k = 0; k <= n; k++) paint((x - (dx * k) / n) / 2, (y - (dy * k) / n) / 2);
      draw();
    }, solve);
    left.keys((dx, dy, key) => {
      if (key === ' ') {
        paint(cursor[0], cursor[1]);
        later();
        draw();
        return true;
      }
      if (!dx && !dy) return false;
      put(cursor[0] + 2 * dx, cursor[1] + 2 * dy);
      draw();
      return true;
    });
    const r = row(ctx.controls);
    const tools: [string, number][] = [['Keep', 2], ['Discard', 1], ['Erase', 0]];
    const bs = tools.map(([name, v]) =>
      button(r, name, () => {
        brush = v;
        bs.forEach((b, k) => b.setAttribute('aria-pressed', String(tools[k][1] === v)));
        draw();
      }, true),
    );
    bs.forEach((b, k) => b.setAttribute('aria-pressed', String(tools[k][1] === brush)));
    button(r, 'Clear', () => {
      marks.fill(0);
      solve();
    }, true);
    button(r, 'Example strokes', () => {
      preset();
      solve();
    }, true);
    slider(ctx.controls, 'Outline weight λ', 0, 30, 0.5, lambda, (v) => v.toFixed(1), (v) => {
      lambda = v;
      later();
    });
    slider(ctx.controls, 'Brush radius', 1, 10, 1, size, (v) => `${v} px`, (v) => {
      size = v;
      draw();
    });
    left.onDraw(draw);
    right.onDraw(draw);
    preset();
    solve();
    return () => {
      window.clearTimeout(timer);
      left.dispose();
      right.dispose();
    };
  },
};
