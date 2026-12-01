// Max-flow (Dinic, iterative) and stroke segmentation on the pixel grid.
export class MaxFlow {
  private head: Int32Array;
  private next: number[] = [];
  private to: number[] = [];
  private cap: number[] = [];
  level: Int32Array;
  constructor(n: number) {
    this.head = new Int32Array(n).fill(-1);
    this.level = new Int32Array(n);
  }
  arc(a: number, b: number, cap: number, rev = 0): void {
    this.to.push(b, a);
    this.cap.push(cap, rev);
    this.next.push(this.head[a], this.head[b]);
    this.head[a] = this.to.length - 2;
    this.head[b] = this.to.length - 1;
  }
  private bfs(s: number, t: number): boolean {
    this.level.fill(-1);
    this.level[s] = 0;
    const q = [s];
    for (let i = 0; i < q.length; i++)
      for (let e = this.head[q[i]]; e >= 0; e = this.next[e])
        if (this.cap[e] > 1e-12 && this.level[this.to[e]] < 0) {
          this.level[this.to[e]] = this.level[q[i]] + 1;
          q.push(this.to[e]);
        }
    return this.level[t] >= 0;
  }
  run(s: number, t: number): number {
    let total = 0;
    const path: number[] = [];
    while (this.bfs(s, t)) {
      const cur = this.head.slice();
      path.length = 0;
      let v = s;
      for (;;) {
        if (v === t) {
          let f = Infinity;
          for (const e of path) f = Math.min(f, this.cap[e]);
          total += f;
          let cut = 0;
          for (let i = path.length - 1; i >= 0; i--) {
            this.cap[path[i]] -= f;
            this.cap[path[i] ^ 1] += f;
            if (this.cap[path[i]] <= 1e-12) cut = i;
          }
          v = this.to[path[cut] ^ 1];
          path.length = cut;
          continue;
        }
        let e = cur[v];
        while (e >= 0 && !(this.cap[e] > 1e-12 && this.level[this.to[e]] === this.level[v] + 1)) e = this.next[e];
        cur[v] = e;
        if (e >= 0) {
          path.push(e);
          v = this.to[e];
          continue;
        }
        if (v === s) break;
        this.level[v] = -2;
        v = this.to[(path.pop() as number) ^ 1];
      }
    }
    return total;
  }
  sourceSide(v: number): boolean {
    return this.level[v] >= 0;
  }
}

/** marks: 0 unknown, 1 background, 2 object. Tone histograms give the region term, contrast gives the edge term. */
export function segment(tone: Float32Array, w: number, h: number, marks: Uint8Array, lambda: number, rounds = 3): { label: Uint8Array; flow: number } {
  const n = w * h;
  const bins = 32;
  const bin = (i: number): number => Math.min(bins - 1, Math.max(0, Math.floor(tone[i] * bins)));
  const nb = [[1, 0], [0, 1], [1, 1], [-1, 1]];
  let beta = 0;
  let cnt = 0;
  const each = (f: (a: number, b: number, diag: boolean) => void): void => {
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++)
        for (const [dx, dy] of nb) {
          const X = x + dx;
          const Y = y + dy;
          if (X >= 0 && X < w && Y < h) f(y * w + x, Y * w + X, dx !== 0 && dy !== 0);
        }
  };
  each((a, b) => {
    beta += (tone[a] - tone[b]) ** 2;
    cnt++;
  });
  beta = beta > 0 ? cnt / (2 * beta) : 0;
  let label = new Uint8Array(n);
  let flow = 0;
  for (let round = 0; round < rounds; round++) {
    const H = [new Float64Array(bins).fill(0.2), new Float64Array(bins).fill(0.2)];
    for (let i = 0; i < n; i++) {
      const m = marks[i];
      if (!m && round === 0) continue;
      const k = m === 2 ? 1 : m === 1 ? 0 : label[i];
      for (let d = -2; d <= 2; d++) {
        const q = bin(i) + d;
        if (q >= 0 && q < bins) H[k][q] += (m ? 1 : 0.1) / (1 + Math.abs(d));
      }
    }
    const tot = H.map((v) => v.reduce((s, x) => s + x, 0));
    const g = new MaxFlow(n + 2);
    for (let i = 0; i < n; i++) {
      const p0 = H[0][bin(i)] / tot[0];
      const p1 = H[1][bin(i)] / tot[1];
      let c0 = -Math.log(p0 / (p0 + p1));
      let c1 = -Math.log(p1 / (p0 + p1));
      if (marks[i] === 1) c1 = 1e6;
      if (marks[i] === 2) c0 = 1e6;
      const m = Math.min(c0, c1);
      g.arc(n, i, c0 - m);
      g.arc(i, n + 1, c1 - m);
    }
    each((a, b, diag) => {
      const c = (lambda * Math.exp(-beta * (tone[a] - tone[b]) ** 2)) / (diag ? Math.SQRT2 : 1);
      if (c > 0) g.arc(a, b, c, c);
    });
    flow = g.run(n, n + 1);
    label = new Uint8Array(n);
    for (let i = 0; i < n; i++) label[i] = g.sourceSide(i) ? 1 : 0;
  }
  return { label, flow };
}
