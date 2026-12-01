// Opens the built page in Chromium: every card at phone and tablet widths paints, fits, and answers the keyboard.
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { dirname, extname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const dist = join(dirname(fileURLToPath(import.meta.url)), '../dist');
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css' };
const server = createServer(async (q, r) => {
  const path = normalize(new URL(q.url, 'http://x').pathname);
  try {
    const body = await readFile(join(dist, path === '/' ? 'index.html' : path));
    r.writeHead(200, { 'content-type': types[extname(path)] ?? 'text/html' }).end(body);
  } catch {
    r.writeHead(404).end();
  }
}).listen(0, '127.0.0.1');
await new Promise((ok) => server.once('listening', ok));
const url = `http://127.0.0.1:${server.address().port}/`;
const browser = await chromium.launch();
let failed = 0;
const check = (ok, what) => {
  if (!ok) {
    failed++;
    console.error('FAIL', what);
  }
};
for (const [width, height] of [[375, 812], [1024, 768], [1440, 900]]) {
  const page = await browser.newPage({ viewport: { width, height } });
  page.on('pageerror', (e) => check(false, `page error ${e}`));
  page.on('console', (m) => m.type() === 'error' && check(false, `console ${m.text()}`));
  for (let i = 0; i < 6; i++) {
    await page.goto(`${url}#${i + 1}`);
    await page.reload();
    await page.waitForTimeout(500);
    const r = await page.evaluate(() => ({
      overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
      plates: [...document.querySelectorAll('canvas')].map((c) => {
        const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
        const s = new Set();
        for (let k = 0; k < d.length; k += 4) s.add((d[k] << 16) | (d[k + 1] << 8) | d[k + 2]);
        return { colours: s.size, w: c.clientWidth, h: c.clientHeight };
      }),
      wide: [...document.querySelectorAll('body *')].filter((e) => e.scrollWidth > e.clientWidth + 1 && !['IMG', 'CANVAS'].includes(e.tagName) && !e.closest('.sr, .imprint, .skip') && getComputedStyle(e).display !== 'inline').map((e) => e.className || e.tagName),
    }));
    check(r.overflow <= 0, `card ${i + 1} overflows by ${r.overflow} at ${width}`);
    check(r.wide.length === 0, `card ${i + 1} at ${width}: text wider than its box in ${r.wide}`);
    check(r.plates.length >= 2, 'plates');
    for (const p of r.plates) check(p.colours >= 3 && p.w > 100 && p.h > 100, `card ${i + 1} plate ${JSON.stringify(p)} at ${width}`);
  }
  await page.focus('#tab-0');
  await page.keyboard.press('ArrowRight');
  check((await page.getAttribute('#tab-1', 'aria-selected')) === 'true', 'arrow keys move between cards');
  await page.keyboard.press('Tab');
  check(await page.evaluate(() => document.activeElement !== document.body), 'focus moves into the card');
  await page.close();
}
await browser.close();
server.close();
console.log(failed ? `${failed} failures` : 'all cards painted and fitted at 375, 1024 and 1440 px');
process.exit(failed ? 1 : 0);
