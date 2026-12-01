// Plates (canvases with fixed logical units), controls and small drawing helpers shared by the cards.
import type { Print } from './scene.ts';

export const INK = '#221a10';
export const LEFT = '#16a3c4';
export const RIGHT = '#ff5a4d';
export const GOLD = '#ffd34d';
export const PAPER_LEFT = '#0b6f88';
export const PAPER_RIGHT = '#b3261e';
export const MONO = 'ui-monospace, "SF Mono", "Cascadia Mono", "DejaVu Sans Mono", monospace';

export interface Card { title: string; tab: string; number: string; verso: string[]; mount: (c: Context) => () => void }
export interface Context {
  prints: HTMLElement;
  controls: HTMLElement;
  readout: (items: Record<string, string>) => void;
  say: (text: string) => void;
  three: () => void;
}

/** A canvas drawn in logical units, so it shows the same picture at every width. */
export class Plate {
  readonly canvas: HTMLCanvasElement;
  readonly g: CanvasRenderingContext2D;
  readonly W: number;
  readonly H: number;
  private redraw: () => void = () => {};
  private obs: ResizeObserver;
  constructor(parent: HTMLElement, W: number, H: number, opt: { label: string; caption: string; kind: 'arch' | 'chart' | 'flat'; interactive?: boolean; wide?: boolean }) {
    this.W = W;
    this.H = H;
    const fig = document.createElement('figure');
    fig.className = `print ${opt.kind}${opt.wide ? ' wide' : ''}`;
    this.canvas = document.createElement('canvas');
    this.canvas.width = W * 2;
    this.canvas.height = H * 2;
    this.canvas.style.aspectRatio = `${W} / ${H}`;
    this.canvas.setAttribute('role', opt.interactive ? 'application' : 'img');
    this.canvas.setAttribute('aria-label', opt.label);
    if (opt.interactive) this.canvas.tabIndex = 0;
    const cap = document.createElement('figcaption');
    cap.innerHTML = opt.caption;
    fig.append(this.canvas, cap);
    parent.append(fig);
    const g = this.canvas.getContext('2d');
    if (!g) throw new Error('Canvas 2D is not available');
    this.g = g;
    this.obs = new ResizeObserver(() => this.fit());
    this.obs.observe(this.canvas);
  }
  onDraw(f: () => void): void {
    this.redraw = f;
  }
  private fit(): void {
    const css = this.canvas.clientWidth;
    if (css < 1) return; // not laid out: keep the default backing store
    const w = Math.round(Math.min(css * Math.min(window.devicePixelRatio || 1, 2), 1600));
    const h = Math.round((w * this.H) / this.W);
    if (Math.abs(w - this.canvas.width) < 2) return;
    this.canvas.width = w;
    this.canvas.height = h;
    this.redraw();
  }
  begin(fill: string): CanvasRenderingContext2D {
    this.g.setTransform(1, 0, 0, 1, 0, 0);
    this.g.fillStyle = fill;
    this.g.fillRect(0, 0, this.canvas.width, this.canvas.height);
    this.g.setTransform(this.canvas.width / this.W, 0, 0, this.canvas.height / this.H, 0, 0);
    this.g.lineCap = 'round';
    this.g.lineJoin = 'round';
    return this.g;
  }
  at(e: PointerEvent): [number, number] {
    const r = this.canvas.getBoundingClientRect();
    return [((e.clientX - r.left) / Math.max(1, r.width)) * this.W, ((e.clientY - r.top) / Math.max(1, r.height)) * this.H];
  }
  /** Pointer drags and arrow keys. `drag` gets the logical position and the step since the last event. */
  drag(move: (x: number, y: number, dx: number, dy: number) => void, end?: () => void): void {
    let last: [number, number] | null = null;
    this.canvas.addEventListener('pointerdown', (e) => {
      this.canvas.setPointerCapture(e.pointerId);
      last = this.at(e);
      move(last[0], last[1], 0, 0);
    });
    this.canvas.addEventListener('pointermove', (e) => {
      if (!last) return;
      const p = this.at(e);
      move(p[0], p[1], p[0] - last[0], p[1] - last[1]);
      last = p;
    });
    const stop = (): void => {
      if (last && end) end();
      last = null;
    };
    this.canvas.addEventListener('pointerup', stop);
    this.canvas.addEventListener('pointercancel', stop);
  }
  keys(f: (dx: number, dy: number, key: string) => boolean): void {
    this.canvas.addEventListener('keydown', (e) => {
      const d: Record<string, [number, number]> = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
      const k = d[e.key] ?? [0, 0];
      const m = e.shiftKey ? 4 : 1;
      if (f(k[0] * m, k[1] * m, e.key)) e.preventDefault();
    });
  }
  dispose(): void {
    this.obs.disconnect();
  }
}

const toneCache = document.createElement('canvas');
/** Draws a print in a silver-albumen tone scale over the whole plate. */
export function drawPrint(p: Plate, pr: Print, map?: (i: number, tone: number) => [number, number, number]): CanvasRenderingContext2D {
  const g = p.begin('#2a2724');
  toneCache.width = pr.w;
  toneCache.height = pr.h;
  const t = toneCache.getContext('2d') as CanvasRenderingContext2D;
  const im = t.createImageData(pr.w, pr.h);
  for (let i = 0; i < pr.w * pr.h; i++) {
    const v = Math.min(1, Math.max(0, pr.tone[i]));
    const c = map ? map(i, v) : silver(v);
    im.data[4 * i] = c[0];
    im.data[4 * i + 1] = c[1];
    im.data[4 * i + 2] = c[2];
    im.data[4 * i + 3] = 255;
  }
  t.putImageData(im, 0, 0);
  g.imageSmoothingEnabled = true;
  g.drawImage(toneCache, 0, 0, p.W, p.H);
  return g;
}
export function silver(v: number): [number, number, number] {
  return [24 + 216 * v, 22 + 211 * v, 24 + 192 * v];
}

export function slider(parent: HTMLElement, name: string, min: number, max: number, step: number, value: number, show: (v: number) => string, change: (v: number) => void): HTMLInputElement {
  const l = document.createElement('label');
  const o = document.createElement('output');
  const i = document.createElement('input');
  i.type = 'range';
  i.min = String(min);
  i.max = String(max);
  i.step = String(step);
  i.value = String(value);
  const head = document.createElement('span');
  head.append(`${name} `, o);
  o.textContent = show(value);
  i.addEventListener('input', () => {
    o.textContent = show(Number(i.value));
    change(Number(i.value));
  });
  l.append(head, i);
  parent.append(l);
  return i;
}
export function button(parent: HTMLElement, text: string, click: () => void, quiet = false): HTMLButtonElement {
  const b = document.createElement('button');
  b.type = 'button';
  b.textContent = text;
  if (quiet) b.className = 'quiet';
  b.addEventListener('click', click);
  parent.append(b);
  return b;
}
export function row(parent: HTMLElement): HTMLElement {
  const d = document.createElement('div');
  d.className = 'row';
  parent.append(d);
  return d;
}
export function choice(parent: HTMLElement, name: string, options: string[], value: number, change: (i: number) => void): HTMLSelectElement {
  const l = document.createElement('label');
  const s = document.createElement('select');
  options.forEach((t, i) => s.add(new Option(t, String(i))));
  s.value = String(value);
  s.addEventListener('change', () => change(Number(s.value)));
  l.append(name, s);
  parent.append(l);
  return s;
}
export function dotAt(g: CanvasRenderingContext2D, x: number, y: number, r: number, fill: string, ring = '#1a1612'): void {
  g.beginPath();
  g.arc(x, y, r, 0, 2 * Math.PI);
  g.fillStyle = fill;
  g.fill();
  g.lineWidth = 1.2;
  g.strokeStyle = ring;
  g.stroke();
}
export function seg(g: CanvasRenderingContext2D, x0: number, y0: number, x1: number, y1: number, style: string, width = 1.5): void {
  g.beginPath();
  g.moveTo(x0, y0);
  g.lineTo(x1, y1);
  g.strokeStyle = style;
  g.lineWidth = width;
  g.stroke();
}
/** The part of the line a x + b y + c = 0 that crosses a W x H plate. */
export function clipLine(l: number[], W: number, H: number): [number, number, number, number] | null {
  const pts: [number, number][] = [];
  const [a, b, c] = l;
  const put = (x: number, y: number): void => {
    if (x >= -1e-6 && y >= -1e-6 && x <= W + 1e-6 && y <= H + 1e-6 && !pts.some((p) => Math.hypot(p[0] - x, p[1] - y) < 1e-6)) pts.push([x, y]);
  };
  if (Math.abs(b) > 1e-12) {
    put(0, -c / b);
    put(W, (-c - a * W) / b);
  }
  if (Math.abs(a) > 1e-12) {
    put(-c / a, 0);
    put((-c - b * H) / a, H);
  }
  return pts.length >= 2 ? [pts[0][0], pts[0][1], pts[1][0], pts[1][1]] : null;
}
/** A line chart on paper, linear or logarithmic in y. */
export function chart(p: Plate, data: number[], opt: { log?: boolean; max?: number; x: string; y: string; limit?: number; limitText?: string; xMax?: number }): void {
  const g = p.begin('#f6efdc');
  const L = 44;
  const B = 34;
  const w = p.W - L - 12;
  const h = p.H - B - 16;
  const f = (v: number): number => (opt.log ? Math.log10(Math.max(v, 1e-12)) : v);
  let lo = opt.log ? Infinity : 0;
  let hi = opt.max ?? -Infinity;
  for (const v of data) {
    if (opt.log) lo = Math.min(lo, f(v));
    if (opt.max === undefined) hi = Math.max(hi, f(v));
  }
  if (!Number.isFinite(lo)) lo = 0;
  if (!Number.isFinite(hi) || hi <= lo) hi = lo + 1;
  const xm = Math.max(opt.xMax ?? 0, data.length - 1, 1);
  const X = (i: number): number => L + (i / xm) * w;
  const Y = (v: number): number => 16 + (1 - (f(v) - lo) / (hi - lo)) * h;
  g.font = `11px ${MONO}`;
  g.fillStyle = INK;
  g.textAlign = 'right';
  g.textBaseline = 'middle';
  for (let k = 0; k <= 4; k++) {
    const v = lo + ((hi - lo) * k) / 4;
    const y = 16 + (1 - k / 4) * h;
    seg(g, L, y, L + w, y, 'rgba(34,26,16,0.16)', 1);
    g.fillText(opt.log ? (10 ** v).toExponential(0) : String(Math.round(v)), L - 5, y);
  }
  g.textAlign = 'left';
  g.fillText(opt.y, L + 4, 8);
  g.textAlign = 'center';
  g.fillText('0', L, p.H - B + 12);
  g.fillText(String(Math.round(xm)), L + w - 6, p.H - B + 12);
  g.fillText(opt.x, L + w / 2, p.H - 10);
  if (opt.limit !== undefined && Number.isFinite(opt.limit) && opt.limit <= xm) {
    seg(g, X(opt.limit), 16, X(opt.limit), 16 + h, PAPER_RIGHT, 1.5);
    g.fillStyle = PAPER_RIGHT;
    const right = X(opt.limit) < L + w * 0.6;
    g.textAlign = right ? 'left' : 'right';
    g.fillText(opt.limitText ?? '', X(opt.limit) + (right ? 5 : -5), 16 + h - 10);
  }
  g.beginPath();
  data.forEach((v, i) => (i ? g.lineTo(X(i), Y(v)) : g.moveTo(X(i), Y(v))));
  g.strokeStyle = PAPER_LEFT;
  g.lineWidth = 2.2;
  g.stroke();
  if (data.length) dotAt(g, X(data.length - 1), Y(data[data.length - 1]), 3.2, PAPER_LEFT, '#f6efdc');
}
export const calm = (): boolean => window.matchMedia('(prefers-reduced-motion: reduce)').matches;
/** Calls f on an interval until it returns false; returns a stop function. */
export function ticker(ms: number, f: () => boolean): () => void {
  const id = window.setInterval(() => {
    if (!f()) window.clearInterval(id);
  }, ms);
  return () => window.clearInterval(id);
}
