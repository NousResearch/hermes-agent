// Renders the docs card still, the per-page background and the 120 video frames from $DIR/card.html at 2x.
// usage: node render.mjs DIR   (needs playwright-core and a Chromium; see README.md)
import { chromium } from 'playwright-core';
import { mkdirSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const dir = process.argv[2];
const card = pathToFileURL(`${dir}/card.html`).href;
const N = 120;
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM, args: ['--allow-file-access-from-files'] });
const page = await browser.newPage({ viewport: { width: 1200, height: 630 }, deviceScaleFactor: 2 });
const load = async (q) => { await page.goto(card + q); await page.evaluate(() => window.prepDone); };

for (const [name, q] of [['docs', ''], ['page-bg', '?bg=1']]) {
  await load(q);
  await page.screenshot({ path: `${dir}/${name}@2x.png` });
}

mkdirSync(`${dir}/frames`, { recursive: true });
await load('');
for (let i = 0; i < N; i++) {
  await page.evaluate((t) => render(t), i / N);
  await page.screenshot({ path: `${dir}/frames/f${String(i).padStart(4, '0')}.png` });
}
await browser.close();
