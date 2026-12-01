import { type Card, type Context, button } from './ui.ts';
import { epipolar } from './card_epipolar.ts';
import { ransacCard } from './card_ransac.ts';
import { bundleCard } from './card_bundle.ts';
import { stereoCard } from './card_stereo.ts';
import { cutCard } from './card_cut.ts';
import { markerCard } from './card_marker.ts';

const cards: Card[] = [epipolar, ransacCard, bundleCard, stereoCard, cutCard, markerCard];
const tabs = document.getElementById('tabs') as HTMLElement;
const stage = document.getElementById('stage') as HTMLElement;
let dispose: () => void = () => {};

function el(tag: string, cls: string, parent: HTMLElement): HTMLElement {
  const e = document.createElement(tag);
  e.className = cls;
  parent.append(e);
  return e;
}
function show(i: number): void {
  dispose();
  stage.replaceChildren();
  const c = cards[i];
  [...tabs.children].forEach((t, k) => {
    t.setAttribute('aria-selected', String(k === i));
    (t as HTMLElement).tabIndex = k === i ? 0 : -1;
  });
  const card = el('article', 'card', stage);
  card.setAttribute('role', 'tabpanel');
  card.setAttribute('aria-labelledby', `tab-${i}`);
  el('div', 'imprint l', card).textContent = 'PARALLAXINE OPTICAL CABINET';
  const face = el('div', 'face', card);
  el('div', 'imprint', card).textContent = `CARD ${c.number} OF SIX`;
  const prints = el('div', 'prints', face);
  const title = el('div', 'title', face);
  el('h2', '', title).textContent = c.title;
  const controls = el('div', 'controls', face);
  const readout = el('dl', 'readout', face);
  const live = el('p', 'sr', face);
  live.setAttribute('aria-live', 'polite');
  const verso = el('section', 'verso', face);
  verso.hidden = true;
  el('h3', '', verso).textContent = 'How it is done';
  for (const p of c.verso) el('p', '', verso).textContent = p;
  const turn = button(title, 'Turn the card over', () => {
    verso.hidden = !verso.hidden;
    turn.textContent = verso.hidden ? 'Turn the card over' : 'Hide the back';
    turn.setAttribute('aria-expanded', String(!verso.hidden));
  }, true);
  turn.setAttribute('aria-expanded', 'false');
  const ctx: Context = {
    prints,
    controls,
    readout: (items) => {
      const keys = Object.keys(items);
      if (readout.children.length !== keys.length) {
        readout.replaceChildren();
        for (const k of keys) {
          const d = el('div', '', readout);
          el('dt', '', d).textContent = k;
          el('dd', '', d);
        }
      }
      keys.forEach((k, n) => ((readout.children[n].lastElementChild as HTMLElement).textContent = items[k]));
    },
    say: (t) => (live.textContent = t),
    three: () => prints.classList.add('three'),
  };
  dispose = c.mount(ctx);
  history.replaceState(null, '', `#${i + 1}`);
}
cards.forEach((c, i) => {
  const b = document.createElement('button');
  b.type = 'button';
  b.id = `tab-${i}`;
  b.setAttribute('role', 'tab');
  const n = document.createElement('span');
  n.textContent = `No. ${i + 1}`;
  b.append(n, c.tab);
  b.addEventListener('click', () => show(i));
  tabs.append(b);
});
tabs.addEventListener('keydown', (e) => {
  const at = [...tabs.children].indexOf(document.activeElement as HTMLElement);
  const step = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? -1 : 0;
  if (at < 0 || !step) return;
  e.preventDefault();
  const n = (at + step + cards.length) % cards.length;
  show(n);
  (tabs.children[n] as HTMLElement).focus();
});
const start = Number(location.hash.slice(1));
show(start >= 1 && start <= cards.length ? start - 1 : 0);
