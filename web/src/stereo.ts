// Census matching cost and semi-global aggregation, the same definitions as the C++ engine.
export interface Gray { w: number; h: number; d: Float32Array }
export interface Volume { w: number; h: number; n: number; raw: Uint8Array; sum: Uint16Array | null }

function census(g: Gray): Uint32Array {
  const out = new Uint32Array(g.w * g.h * 2);
  const at = (x: number, y: number): number => g.d[Math.min(g.h - 1, Math.max(0, y)) * g.w + Math.min(g.w - 1, Math.max(0, x))];
  for (let y = 0; y < g.h; y++)
    for (let x = 0; x < g.w; x++) {
      const c = at(x, y);
      let k = 0;
      for (let j = -3; j <= 3; j++)
        for (let i = -4; i <= 4; i++) {
          if (!i && !j) continue;
          if (at(x + i, y + j) < c) out[2 * (y * g.w + x) + (k >> 5)] |= 1 << (k & 31);
          k++;
        }
    }
  return out;
}
function bits(v: number): number {
  v -= (v >>> 1) & 0x55555555;
  v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
  return Math.imul((v + (v >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
}
export function costVolume(l: Gray, r: Gray, n: number): Volume {
  const { w, h } = l;
  const a = census(l);
  const b = census(r);
  const raw = new Uint8Array(w * h * n).fill(64);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      for (let d = 0; d < n && d <= x; d++) {
        const i = 2 * (y * w + x);
        const j = 2 * (y * w + x - d);
        raw[(y * w + x) * n + d] = bits(a[i] ^ b[j]) + bits(a[i + 1] ^ b[j + 1]);
      }
  return { w, h, n, raw, sum: null };
}
/** Eight-path aggregation with penalties p1 and an edge-adaptive p2. */
export function aggregate(v: Volume, l: Gray, p1: number, p2: number): Uint16Array {
  const { w, h, n, raw } = v;
  const S = new Uint16Array(w * h * n);
  const f = Math.fround;
  for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [1, 1], [-1, 1], [0, -1], [1, -1], [-1, -1]]) {
    const L = new Uint16Array(w * h * n);
    const ys = dy < 0 ? -1 : 1;
    const xs = dx < 0 ? -1 : 1;
    for (let y = ys > 0 ? 0 : h - 1; y >= 0 && y < h; y += ys)
      for (let x = xs > 0 ? 0 : w - 1; x >= 0 && x < w; x += xs) {
        const o = (y * w + x) * n;
        const px = x - dx;
        const py = y - dy;
        if (px < 0 || py < 0 || px >= w || py >= h) {
          for (let d = 0; d < n; d++) L[o + d] = raw[o + d];
        } else {
          const q = (py * w + px) * n;
          const di = f(Math.abs(f(l.d[y * w + x] - l.d[py * w + px])));
          const pen = Math.max(p1 + 1, Math.trunc(f(p2 / f(1 + f(12 * di)))));
          let m = L[q];
          for (let d = 1; d < n; d++) if (L[q + d] < m) m = L[q + d];
          for (let d = 0; d < n; d++) {
            let b = Math.min(L[q + d], m + pen);
            if (d && L[q + d - 1] + p1 < b) b = L[q + d - 1] + p1;
            if (d + 1 < n && L[q + d + 1] + p1 < b) b = L[q + d + 1] + p1;
            L[o + d] = raw[o + d] + b - m;
          }
        }
        for (let d = 0; d < n; d++) S[o + d] += L[o + d];
      }
  }
  return S;
}
/** Winner takes all with the V-shaped subpixel fit. */
export function disparity(v: Volume, cost: Uint16Array | Uint8Array): Float32Array {
  const { w, h, n } = v;
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const o = (y * w + x) * n;
      let b = 0;
      for (let d = 1; d < n && d <= x; d++) if (cost[o + d] < cost[o + b]) b = d;
      let s = b;
      if (b > 0 && b + 1 < n && b + 1 <= x) {
        const den = Math.max(cost[o + b - 1], cost[o + b + 1]) - cost[o + b];
        if (den > 0) s += (0.5 * (cost[o + b - 1] - cost[o + b + 1])) / den;
      }
      out[y * w + x] = s;
    }
  return out;
}
