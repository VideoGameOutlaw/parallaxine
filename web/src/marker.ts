// The marker dictionary of the C++ engine, regenerated from the same seed, and its error-correcting decoder.
import { Rng } from './linalg.ts';

export const BITS = 6;
export const DISTANCE = 11;
export const popcount = (v: bigint): number => {
  let n = 0;
  for (; v; v &= v - 1n) n++;
  return n;
};
export function rotateCode(c: bigint): bigint {
  let r = 0n;
  for (let y = 0; y < BITS; y++)
    for (let x = 0; x < BITS; x++) if ((c >> BigInt(y * BITS + x)) & 1n) r |= 1n << BigInt(x * BITS + (BITS - 1 - y));
  return r;
}
function build(): bigint[] {
  const out: bigint[] = [];
  const g = new Rng(360077);
  while (out.length < 64) {
    const c = g.next() & ((1n << 36n) - 1n);
    let r = c;
    const p = popcount(c);
    let ok = p >= 12 && p <= 24;
    for (let k = 0; k < 4 && ok; k++) {
      if (k) ok = popcount(r ^ c) >= DISTANCE;
      for (let i = 0; i < out.length && ok; i++) ok = popcount(r ^ out[i]) >= DISTANCE;
      r = rotateCode(r);
    }
    if (ok) out.push(c);
  }
  return out;
}
let cache: bigint[] | null = null;
export const codes = (): bigint[] => (cache ??= build());

export interface Decoded { id: number; rotation: number; errors: number }
export function decode(bits: bigint, maxErrors = (DISTANCE - 1) / 2): Decoded {
  let best: Decoded = { id: -1, rotation: 0, errors: maxErrors + 1 };
  let r = bits;
  for (let k = 0; k < 4; k++) {
    codes().forEach((c, i) => {
      const e = popcount(r ^ c);
      if (e < best.errors) best = { id: i, rotation: k, errors: e };
    });
    r = rotateCode(r);
  }
  return best;
}
