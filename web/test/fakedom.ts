// A DOM and Canvas 2D stand-in for Node: enough to mount every card, drive it with events, and rasterise what it
// draws so the tests can count painted pixels. It is not a browser; layout is checked by the Playwright script.
import { deflateSync } from 'node:zlib';

type Handler = (e: Record<string, unknown>) => void;
export let clientWidth = 0;
export const setClientWidth = (w: number): void => {
  clientWidth = w;
};

export class FakeEl {
  children: FakeEl[] = [];
  attrs: Record<string, string> = {};
  style: Record<string, string> = {};
  handlers: Record<string, Handler[]> = {};
  classList = { add: (c: string): void => void (this.className += ` ${c}`) };
  className = '';
  text = '';
  innerHTML = '';
  hidden = false;
  tabIndex = -1;
  id = '';
  type = '';
  value = '';
  min = '';
  max = '';
  step = '';
  parent: FakeEl | null = null;
  readonly tag: string;
  constructor(tag: string) {
    this.tag = tag;
  }
  get textContent(): string {
    return this.text + this.children.map((c) => c.textContent).join('');
  }
  set textContent(t: string) {
    this.text = t;
    this.children = [];
  }
  get lastElementChild(): FakeEl | null {
    return this.children[this.children.length - 1] ?? null;
  }
  append(...c: (FakeEl | string)[]): void {
    for (const x of c) {
      if (typeof x === 'string') this.text += x;
      else {
        x.parent = this;
        this.children.push(x);
      }
    }
  }
  replaceChildren(): void {
    this.children = [];
  }
  add(o: FakeEl): void {
    this.append(o);
  }
  setAttribute(k: string, v: string): void {
    this.attrs[k] = v;
  }
  getAttribute(k: string): string | null {
    return this.attrs[k] ?? null;
  }
  addEventListener(k: string, f: Handler): void {
    (this.handlers[k] ??= []).push(f);
  }
  fire(k: string, e: Record<string, unknown> = {}): void {
    for (const f of this.handlers[k] ?? []) f({ preventDefault() {}, pointerId: 1, shiftKey: false, ...e });
  }
  setPointerCapture(): void {}
  focus(): void {}
  getBoundingClientRect(): { left: number; top: number; width: number; height: number } {
    return { left: 0, top: 0, width: 300, height: 300 };
  }
  get clientWidth(): number {
    return clientWidth;
  }
  all(tag: string): FakeEl[] {
    return this.children.flatMap((c) => [...(c.tag === tag ? [c] : []), ...c.all(tag)]);
  }
}

const NAMED: Record<string, number[]> = { transparent: [0, 0, 0, 0] };
function colour(s: string): number[] {
  if (NAMED[s]) return NAMED[s];
  if (s.startsWith('#')) {
    const h = s.length === 4 ? [...s.slice(1)].map((c) => c + c).join('') : s.slice(1);
    return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)).concat(1);
  }
  const m = /rgba?\(([^)]*)\)/.exec(s);
  if (!m) throw new Error(`colour ${s}`);
  const v = m[1].split(',').map(Number);
  return v.length === 3 ? [...v, 1] : v;
}
const fin = (...v: number[]): void => {
  if (!v.every(Number.isFinite)) throw new Error(`non-finite coordinate ${v}`);
};

export class FakeCanvas extends FakeEl {
  private w0 = 300;
  private h0 = 150;
  px = new Uint8ClampedArray(300 * 150 * 4);
  calls = 0;
  ctx: FakeCtx | null = null;
  get width(): number { return this.w0; }
  set width(v: number) { this.w0 = v; this.px = new Uint8ClampedArray(this.w0 * this.h0 * 4); }
  get height(): number { return this.h0; }
  set height(v: number) { this.h0 = v; this.px = new Uint8ClampedArray(this.w0 * this.h0 * 4); }
  getContext(): FakeCtx { return (this.ctx ??= new FakeCtx(this)); }
  /** Number of distinct colours painted, a crude measure that something is there. */
  colours(): number {
    const s = new Set<number>();
    for (let i = 0; i < this.px.length; i += 4) s.add((this.px[i] << 16) | (this.px[i + 1] << 8) | this.px[i + 2]);
    return s.size;
  }
  png(): Buffer {
    const raw = Buffer.alloc((this.w0 * 3 + 1) * this.h0);
    for (let y = 0; y < this.h0; y++) for (let x = 0; x < this.w0; x++) for (let c = 0; c < 3; c++) raw[y * (this.w0 * 3 + 1) + 1 + 3 * x + c] = this.px[4 * (y * this.w0 + x) + c];
    const crc = (b: Buffer): number => {
      let c = ~0;
      for (const v of b) { c ^= v; for (let k = 0; k < 8; k++) c = c & 1 ? (c >>> 1) ^ 0xedb88320 : c >>> 1; }
      return ~c >>> 0;
    };
    const chunk = (t: string, d: Buffer): Buffer => {
      const body = Buffer.concat([Buffer.from(t), d]);
      const o = Buffer.alloc(8 + body.length);
      o.writeUInt32BE(d.length, 0);
      body.copy(o, 4);
      o.writeUInt32BE(crc(body), 4 + body.length);
      return o;
    };
    const hd = Buffer.alloc(13);
    hd.writeUInt32BE(this.w0, 0);
    hd.writeUInt32BE(this.h0, 4);
    hd.set([8, 2, 0, 0, 0], 8);
    return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk('IHDR', hd), chunk('IDAT', deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]);
  }
}
class FakeCtx {
  private sx = 1;
  private sy = 1;
  private path: number[][][] = [];
  fillStyle = '#000000';
  strokeStyle = '#000000';
  lineWidth = 1;
  lineCap = '';
  lineJoin = '';
  font = '';
  textAlign = '';
  textBaseline = '';
  imageSmoothingEnabled = true;
  readonly cv: FakeCanvas;
  constructor(cv: FakeCanvas) { this.cv = cv; }
  private dab(x: number, y: number, c: number[]): void {
    const { width: w, height: h, px } = this.cv;
    if (x < 0 || y < 0 || x >= w || y >= h || c[3] === 0) return;
    const i = 4 * (Math.floor(y) * w + Math.floor(x));
    for (let k = 0; k < 3; k++) px[i + k] = px[i + k] * (1 - c[3]) + c[k] * c[3];
    px[i + 3] = 255;
  }
  setTransform(a: number, _b: number, _c: number, d: number, _e: number, _f: number): void { this.sx = a; this.sy = d; }
  fillRect(x: number, y: number, w: number, h: number): void {
    fin(x, y, w, h);
    this.cv.calls++;
    const c = colour(this.fillStyle);
    for (let j = Math.round(y * this.sy); j < Math.round((y + h) * this.sy); j++) for (let i = Math.round(x * this.sx); i < Math.round((x + w) * this.sx); i++) this.dab(i, j, c);
  }
  strokeRect(x: number, y: number, w: number, h: number): void {
    this.beginPath();
    this.moveTo(x, y); this.lineTo(x + w, y); this.lineTo(x + w, y + h); this.lineTo(x, y + h); this.lineTo(x, y);
    this.stroke();
  }
  beginPath(): void { this.path = []; }
  moveTo(x: number, y: number): void { fin(x, y); this.path.push([[x, y]]); }
  lineTo(x: number, y: number): void { fin(x, y); if (!this.path.length) this.path.push([]); this.path[this.path.length - 1].push([x, y]); }
  closePath(): void { const p = this.path[this.path.length - 1]; p.push(p[0]); }
  ellipse(x: number, y: number, a: number, b: number): void { fin(x, y, a, b); this.path.push(Array.from({ length: 33 }, (_, k) => [x + a * Math.cos((k * Math.PI) / 16), y + b * Math.sin((k * Math.PI) / 16)])); }
  arc(x: number, y: number, r: number): void { this.ellipse(x, y, r, r); }
  stroke(): void {
    this.cv.calls++;
    const c = colour(this.strokeStyle);
    const r = Math.max(0.5, (this.lineWidth * this.sx) / 2);
    const seen = new Set<number>();
    for (const p of this.path)
      for (let k = 1; k < p.length; k++) {
        const [x0, y0, x1, y1] = [p[k - 1][0] * this.sx, p[k - 1][1] * this.sy, p[k][0] * this.sx, p[k][1] * this.sy];
        const n = Math.min(4000, Math.ceil(Math.hypot(x1 - x0, y1 - y0) * 1.5) + 1);
        for (let i = 0; i <= n; i++)
          for (let dy = -Math.ceil(r); dy <= r; dy++)
            for (let dx = -Math.ceil(r); dx <= r; dx++) {
              if (dx * dx + dy * dy > r * r) continue;
              const X = Math.floor(x0 + ((x1 - x0) * i) / n + dx);
              const Y = Math.floor(y0 + ((y1 - y0) * i) / n + dy);
              const id = Y * 8192 + X;
              if (seen.has(id)) continue;
              seen.add(id);
              this.dab(X, Y, c);
            }
      }
  }
  fill(): void {
    this.cv.calls++;
    const c = colour(this.fillStyle);
    for (const p of this.path) {
      const q = p.map(([x, y]) => [x * this.sx, y * this.sy]);
      const ys = q.map((v) => v[1]);
      for (let y = Math.floor(Math.min(...ys)); y <= Math.max(...ys); y++) {
        const xs: number[] = [];
        for (let k = 0; k < q.length; k++) {
          const [a, b] = [q[k], q[(k + 1) % q.length]];
          if (a[1] <= y !== b[1] <= y) xs.push(a[0] + ((y - a[1]) / (b[1] - a[1])) * (b[0] - a[0]));
        }
        xs.sort((u, v) => u - v);
        for (let k = 0; k + 1 < xs.length; k += 2) for (let x = Math.ceil(xs[k]); x <= xs[k + 1]; x++) this.dab(x, y, c);
      }
    }
  }
  fillText(t: string, x: number, y: number): void { // a bar where the text would be
    fin(x, y);
    if (!t) return;
    const w = t.length * 6;
    const x0 = this.textAlign === 'right' ? x - w : this.textAlign === 'center' ? x - w / 2 : x;
    const keep = this.fillStyle;
    for (let k = 0; k < t.length; k++) if (t[k] !== ' ') this.fillRect(x0 + k * 6, y - 2, 4, 4);
    this.fillStyle = keep;
  }
  createImageData(w: number, h: number): { width: number; height: number; data: Uint8ClampedArray } { return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }; }
  putImageData(im: { data: Uint8ClampedArray }): void { this.cv.px = im.data.slice(); }
  drawImage(src: FakeCanvas, x: number, y: number, w: number, h: number): void {
    fin(x, y, w, h);
    this.cv.calls++;
    for (let j = 0; j < Math.round(h * this.sy); j++)
      for (let i = 0; i < Math.round(w * this.sx); i++) {
        const X = Math.min(src.width - 1, Math.floor((i / (w * this.sx)) * src.width));
        const Y = Math.min(src.height - 1, Math.floor((j / (h * this.sy)) * src.height));
        const k = 4 * (Y * src.width + X);
        this.dab(i, j, [src.px[k], src.px[k + 1], src.px[k + 2], 1]);
      }
  }
}

export const byId: Record<string, FakeEl> = { tabs: new FakeEl('div'), stage: new FakeEl('main') };
export const observers: (() => void)[] = [];
export function install(hash = ''): void {
  const g = globalThis as Record<string, unknown>;
  g['document'] = { createElement: (t: string) => (t === 'canvas' ? new FakeCanvas(t) : new FakeEl(t)), getElementById: (i: string) => byId[i], activeElement: null };
  g['window'] = { devicePixelRatio: 1, matchMedia: () => ({ matches: true }), setTimeout: (f: () => void) => setTimeout(f, 0), clearTimeout, setInterval, clearInterval };
  g['location'] = { hash };
  g['history'] = { replaceState() {} };
  g['ResizeObserver'] = class {
    readonly f: () => void;
    constructor(f: () => void) { this.f = f; observers.push(f); }
    observe(): void {}
    disconnect(): void {}
  };
  g['Option'] = class extends FakeEl {
    constructor(t: string, v: string) { super('option'); this.text = t; this.value = v; }
  };
}
