import { expSO3, inverse3, mul, mulV, Rng, type Mat3 } from './linalg.ts';
import { BITS, codes, decode, popcount, rotateCode } from './marker.ts';
import { type Card, GOLD, MONO, PAPER_RIGHT, Plate, dotAt, drawPrint, slider, button, row, choice } from './ui.ts';
import type { Print } from './scene.ts';

const S = 240;
const V = 180;

export const markerCard: Card = {
  title: 'A square that survives five wrong bits',
  tab: 'Marker decoding',
  number: 'SIX',
  verso: [
    'The dictionary holds sixty-four 36-bit codes drawn from a fixed seed and kept only when they differ from every other code, in every quarter turn, by at least eleven bits. Any five flipped bits still leave the right code nearest.',
    'The print on the right is drawn through a perspective map with noise. Each cell is read by averaging nine samples at the mapped cell centre and compared with the midpoint between the black frame and the white margin. The four corners are taken as known here; the detector of the C++ engine finds them by fitting lines to the edge of the frame.',
    'The decoder turns the reading by quarter turns and takes the nearest code. With six flips it may still guess, and it is then allowed to refuse.',
  ],
  mount: (ctx) => {
    let id = 7;
    let flips = 0n;
    let tiltX = 32;
    let tiltY = -24;
    let spin = 15;
    let noise = 0.06;
    let cell: [number, number] = [0, 0];
    const grid = new Plate(ctx.prints, S, S, { label: 'Marker grid. Click a cell, or use the arrow keys and space, to flip a bit.', caption: '<b>Flip bits.</b> Red cells differ from the code', kind: 'flat', interactive: true });
    const view = new Plate(ctx.prints, V, V, { label: 'The marker seen in perspective with noise.', caption: '<b>Seen at an angle.</b> Blue corner: top left as decoded', kind: 'flat' });
    const C = S / 12;
    const bit = (c: bigint, x: number, y: number): boolean => ((c >> BigInt(y * BITS + x)) & 1n) === 1n;
    const homography = (): Mat3 => {
      const d = Math.PI / 180;
      const R = mul(expSO3([tiltX * d, 0, 0]), mul(expSO3([0, tiltY * d, 0]), expSO3([0, 0, spin * d])));
      // plane units: the marker frame spans -4..4 cells
      const k = 34;
      const z = 2.6;
      const row0 = [R[0], R[1], 0];
      const row1 = [R[3], R[4], 0];
      const row2 = [R[6] / 8, R[7] / 8, 1];
      const f = z * 5.6;
      const c = V / 2;
      const H = [row0.map((v) => (v * f) / z * 2.0), row1.map((v) => (v * f) / z * 2.0), row2];
      return [0, 1, 2].map((j) => H[0][j] * (k / 34) + c * H[2][j]).concat([0, 1, 2].map((j) => H[1][j] + c * H[2][j]), H[2]);
    };
    const draw = (): void => {
      const code = codes()[id] ^ flips;
      const g = grid.begin('#f6efdc');
      g.fillStyle = '#15120f';
      g.fillRect(2 * C, 2 * C, 8 * C, 8 * C);
      for (let y = 0; y < BITS; y++)
        for (let x = 0; x < BITS; x++) {
          const bad = bit(flips, x, y);
          g.fillStyle = bit(code, x, y) ? (bad ? '#ffb3a8' : '#f6efdc') : bad ? PAPER_RIGHT : '#15120f';
          g.fillRect((3 + x) * C + 0.5, (3 + y) * C + 0.5, C - 1, C - 1);
        }
      g.strokeStyle = GOLD;
      g.lineWidth = 2.5;
      g.strokeRect((3 + cell[0]) * C + 1, (3 + cell[1]) * C + 1, C - 2, C - 2);
      // perspective print
      const H = homography();
      const Hi = inverse3(H);
      const rng = new Rng(id * 64 + 5);
      const pr: Print = { w: V, h: V, tone: new Float32Array(V * V), depth: new Float32Array(0) };
      const shade = (x: number, y: number): number => {
        const cx = Math.floor(x + 4);
        const cy = Math.floor(y + 4);
        if (cx < -2 || cy < -2 || cx > 9 || cy > 9) return 0.55;
        if (cx < 0 || cy < 0 || cx > 7 || cy > 7) return 0.92;
        return cx > 0 && cy > 0 && cx < 7 && cy < 7 && bit(code, cx - 1, cy - 1) ? 0.92 : 0.1;
      };
      for (let y = 0; y < V; y++)
        for (let x = 0; x < V; x++) {
          let s = 0;
          for (let k = 0; k < 4; k++) {
            const q = mulV(Hi, [x + (k & 1 ? 0.25 : -0.25), y + (k & 2 ? 0.25 : -0.25), 1]);
            s += shade(q[0] / q[2], q[1] / q[2]) / 4;
          }
          pr.tone[y * V + x] = s + noise * rng.normal();
        }
      const p = drawPrint(view, pr);
      const map = (x: number, y: number): [number, number] => {
        const q = mulV(H, [x, y, 1]);
        return [q[0] / q[2], q[1] / q[2]];
      };
      const read = (cx: number, cy: number): number => {
        let s = 0;
        for (let j = -1; j <= 1; j++)
          for (let i = -1; i <= 1; i++) {
            const [u, v] = map(cx - 3.5 + 0.22 * i, cy - 3.5 + 0.22 * j);
            const X = Math.min(V - 1, Math.max(0, Math.round(u)));
            const Y = Math.min(V - 1, Math.max(0, Math.round(v)));
            s += pr.tone[Y * V + X] / 9;
          }
        return s;
      };
      let dark = 0;
      let white = 0;
      for (let k = 0; k < 8; k++) {
        dark += (read(k, 0) + read(k, 7) + read(0, k) + read(7, k)) / 32;
        white += (read(k, -1) + read(k, 8) + read(-1, k) + read(8, k)) / 32;
      }
      const mid = (dark + white) / 2;
      let seen = 0n;
      let wrongReads = 0;
      for (let y = 0; y < BITS; y++)
        for (let x = 0; x < BITS; x++) {
          const on = read(x + 1, y + 1) > mid;
          if (on) seen |= 1n << BigInt(y * BITS + x);
          if (on !== bit(code, x, y)) wrongReads++;
        }
      const d = decode(seen);
      const corners: [number, number][] = [map(-4, -4), map(4, -4), map(4, 4), map(-4, 4)];
      p.beginPath();
      corners.forEach((c, k) => (k ? p.lineTo(...c) : p.moveTo(...c)));
      p.closePath();
      p.strokeStyle = d.id === id ? '#17b6da' : '#ff5a4d';
      p.lineWidth = 2.2;
      p.stroke();
      if (d.id >= 0) dotAt(p, ...corners[(4 - d.rotation) % 4], 4.5, '#17b6da');
      p.font = `12px ${MONO}`;
      p.textAlign = 'center';
      let nearest = 99;
      let r = seen;
      for (let k = 0; k < 4; k++) {
        for (let i = 0; i < 64; i++) if (i !== id) nearest = Math.min(nearest, popcount(r ^ codes()[i]));
        r = rotateCode(r);
      }
      ctx.readout({
        'Decoded': d.id < 0 ? 'refused' : `marker ${d.id}`,
        'Correct': d.id === id ? 'yes' : d.id < 0 ? 'no answer' : 'no',
        'Bits corrected': d.id < 0 ? 'none' : String(d.errors),
        'Flipped by hand': String(popcount(flips)),
        'Misread from noise': String(wrongReads),
        'Next nearest code': `${nearest} bits away`,
      });
    };
    const flip = (x: number, y: number): void => {
      if (x < 0 || y < 0 || x >= BITS || y >= BITS) return;
      cell = [x, y];
      flips ^= 1n << BigInt(y * BITS + x);
      draw();
      ctx.say(`${popcount(flips)} bits flipped`);
    };
    grid.canvas.addEventListener('pointerdown', (e) => {
      const [x, y] = grid.at(e);
      flip(Math.floor(x / C) - 3, Math.floor(y / C) - 3);
    });
    grid.keys((dx, dy, key) => {
      if (key === ' ' || key === 'Enter') {
        flip(...cell);
        return true;
      }
      if (!dx && !dy) return false;
      cell = [Math.min(5, Math.max(0, cell[0] + Math.sign(dx))), Math.min(5, Math.max(0, cell[1] + Math.sign(dy)))];
      draw();
      return true;
    });
    const r = row(ctx.controls);
    button(r, 'Flip a random bit', () => {
      const n = Math.floor(Math.random() * 36);
      flip(n % 6, Math.floor(n / 6));
    });
    button(r, 'Restore', () => {
      flips = 0n;
      draw();
    }, true);
    choice(ctx.controls, 'Marker', codes().map((_, i) => String(i)), id, (i) => {
      id = i;
      flips = 0n;
      draw();
    });
    slider(ctx.controls, 'Tilt up and down', -60, 60, 1, tiltX, (v) => `${v}°`, (v) => {
      tiltX = v;
      draw();
    });
    slider(ctx.controls, 'Tilt left and right', -60, 60, 1, tiltY, (v) => `${v}°`, (v) => {
      tiltY = v;
      draw();
    });
    slider(ctx.controls, 'Spin', -180, 180, 1, spin, (v) => `${v}°`, (v) => {
      spin = v;
      draw();
    });
    slider(ctx.controls, 'Noise', 0, 1, 0.02, noise, (v) => v.toFixed(2), (v) => {
      noise = v;
      draw();
    });
    grid.onDraw(draw);
    view.onDraw(draw);
    draw();
    return () => {
      grid.dispose();
      view.dispose();
    };
  },
};
