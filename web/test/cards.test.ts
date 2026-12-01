// Every card mounts, paints at the default size, at a phone's width and at zero width, and answers its controls.
import assert from 'node:assert/strict';
import { writeFileSync, mkdirSync } from 'node:fs';
import { test } from 'node:test';
import { byId, FakeCanvas, install, observers, setClientWidth, type FakeEl } from './fakedom.ts';

install();
await import('../src/main.ts');
const names = ['epipolar', 'ransac', 'bundle', 'stereo', 'cut', 'marker'];
const tick = (): Promise<void> => new Promise((r) => setTimeout(r, 30));
const stage = byId['stage'];
const canvases = (): FakeCanvas[] => stage.all('canvas') as FakeCanvas[];
const readout = (): Record<string, string> => Object.fromEntries(stage.all('dl')[0].children.map((d) => [d.children[0].textContent, d.children[1].textContent]));
const press = (text: string): void => {
  const b = stage.all('button').find((x) => x.textContent === text);
  assert.ok(b, `button ${text}`);
  b.fire('click');
};
const slide = (label: string, v: number): void => {
  const l = stage.all('label').find((x) => x.textContent.startsWith(label)) as FakeEl;
  assert.ok(l, `slider ${label}`);
  const i = l.all('input')[0];
  i.value = String(v);
  i.fire('input');
};
const open = (i: number): void => byId['tabs'].children[i].fire('click');

for (let i = 0; i < 6; i++)
  test(`card ${names[i]} paints at every width`, async () => {
    for (const w of [0, 311, 640]) {
      setClientWidth(w);
      observers.length = 0;
      open(i);
      for (const f of observers) f();
      await tick();
      const cs = canvases();
      assert.ok(cs.length >= 2);
      cs.forEach((c, k) => {
        assert.ok(c.calls > 1, `plate ${k} drew nothing`);
        assert.ok(c.colours() >= 3, `plate ${k} has ${c.colours()} colours at width ${w}`);
        assert.ok(c.getAttribute('aria-label'));
        if (w) assert.ok(Math.abs(c.width - w) <= 1);
        if (process.env['SHOTS']) {
          mkdirSync(process.env['SHOTS'], { recursive: true });
          if (w === 640) writeFileSync(`${process.env['SHOTS']}/${names[i]}${k}.png`, c.png());
        }
      });
      for (const [k, v] of Object.entries(readout())) assert.ok(v.length > 0 && !/NaN|undefined|Infinity/.test(v), `${k}: ${v}`);
    }
    const turn = stage.all('button').find((b) => b.textContent.startsWith('Turn')) as FakeEl;
    turn.fire('click');
    assert.equal(stage.all('section')[0].hidden, false);
    assert.ok(stage.all('section')[0].textContent.length > 300);
  });

test('epipolar card: responds to dragging, keys and the dolly with finite readouts', async () => {
  open(0);
  const [left, right] = canvases();
  left.fire('keydown', { key: 'ArrowRight', shiftKey: true });
  for (let k = 0; k < 6; k++) right.fire('keydown', { key: k % 2 ? 'ArrowUp' : 'ArrowLeft', shiftKey: true });
  slide('Move right camera forward', 2.2);
  await tick();
  assert.match(readout()['Angle at the point'], /°|no depth/);
  left.fire('pointerdown', { clientX: 150, clientY: 290 });
  left.fire('pointermove', { clientX: 160, clientY: 250 });
  left.fire('pointerup');
  press('Show the pencil of lines');
});
test('RANSAC card: finishes by its own rule and keeps the true matches', () => {
  open(1);
  slide('Invented matches', 40);
  press('Run');
  const r = readout();
  assert.ok(Number(r['Iterations']) >= Number(r['Needed for 99%']), JSON.stringify(r));
  const [kept, all] = r['True matches kept'].split(' of ').map(Number);
  assert.ok(kept > 0.9 * all, JSON.stringify(r));
  slide('Invented matches', 0);
  press('Run');
  assert.ok(Number(readout()['Iterations']) < 60);
});
test('bundle card: settles to the image noise', () => {
  open(2);
  press('Run');
  const r = readout();
  assert.equal(r['State'], 'settled');
  const e = parseFloat(r['Mean error']);
  assert.ok(e > 0.3 && e < 0.8, r['Mean error']);
  slide('Image noise', 0);
  press('Run');
  assert.ok(parseFloat(readout()['Mean error']) < 0.01);
});
test('stereo card: summed cost beats the raw one against the ray-traced truth', async () => {
  open(3);
  const r = readout();
  assert.ok(parseFloat(r['Over one pixel']) * 2 < parseFloat(r['Without summing']), JSON.stringify(r));
  assert.ok(parseFloat(r['Over one pixel']) < 8, JSON.stringify(r));
  canvases()[0].fire('keydown', { key: 'ArrowDown', shiftKey: true });
  assert.notEqual(readout()['Row and column'], r['Row and column']);
  slide('Penalty P2', 200);
  await tick();
});
test('cut card: example strokes select the sphere, clearing removes it', async () => {
  open(4);
  const n = Number(readout()['Object pixels']);
  assert.ok(n > 2300 && n < 3100, String(n)); // the sphere covers about 2700 pixels
  press('Clear');
  assert.equal(readout()['Object pixels'], '0');
  press('Example strokes');
  assert.equal(Number(readout()['Object pixels']), n);
  const c = canvases()[0];
  press('Discard');
  c.fire('pointerdown', { clientX: 10, clientY: 10 });
  c.fire('pointermove', { clientX: 20, clientY: 10 });
  c.fire('pointerup');
  c.fire('keydown', { key: ' ' });
  await tick();
});
test('marker card: corrects five flips, never misreads a clean view', () => {
  open(5);
  assert.equal(readout()['Correct'], 'yes');
  assert.equal(readout()['Bits corrected'], '0');
  const c = canvases()[0];
  for (let k = 0; k < 5; k++) {
    c.fire('keydown', { key: ' ' });
    c.fire('keydown', { key: 'ArrowRight' });
  }
  assert.equal(readout()['Flipped by hand'], '5');
  assert.equal(readout()['Correct'], 'yes');
  assert.equal(readout()['Bits corrected'], '5');
  press('Restore');
  for (const [x, y, s] of [[45, 30, 100], [-45, 10, -170], [0, 50, 60]]) {
    slide('Tilt up and down', x);
    slide('Tilt left and right', y);
    slide('Spin', s);
    assert.equal(readout()['Correct'], 'yes', `${x} ${y} ${s}`);
  }
});
