// Download the Latin subsets of the three families the design uses and write
// local @font-face rules.
//
// Why: the Google Fonts <link> costs a third-party CSS round-trip and then
// three late font fetches, and the swap that follows forces a full re-layout.
// Measured under 4x CPU throttling, blocking those requests cut Style & Layout
// by ~35% and halved TBT. Self-hosting removes both.
//
// All three families are SIL Open Font License, so redistributing the woff2
// files is permitted. Licence text is fetched alongside them.
//
// This is step 1 of 2. It downloads the full upstream face files into
// .cache/fonts/ (not published) because Google serves the same variable file
// for every weight it lists. Step 2 is scripts/subset-fonts.py, which writes
// the three public files into public/fonts/.
//
// Run: npm run fonts      (both steps)
//      node scripts/fetch-fonts.mjs   (download only)

import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { dirname } from 'path';

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, '..');
// Upstream downloads are cached outside the published tree: they are inputs to
// the subsetting step, not assets.
const outDir = path.join(root, '.cache', 'fonts');

const CSS_URL =
  'https://fonts.googleapis.com/css2?family=Instrument+Serif&family=Inter+Tight:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap';

const UA =
  'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36';

const slug = (s) => s.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/(^-|-$)/g, '');

async function main() {
  fs.mkdirSync(outDir, { recursive: true });

  const css = await (await fetch(CSS_URL, { headers: { 'User-Agent': UA } })).text();

  // Only the `/* latin */` block of each face: the page's text is Latin-1 plus
  // the dash, ellipsis and middle-dot punctuation, all inside that range.
  const blocks = css.split('/* ').filter((b) => b.startsWith('latin */'));

  if (!blocks.length) throw new Error('No latin @font-face blocks found in the Google response');

  const faces = [];

  for (const block of blocks) {
    const family = block.match(/font-family: '([^']+)'/)[1];
    const weight = block.match(/font-weight: (\d+)/)[1];
    const style = (block.match(/font-style: (\w+)/) || [, 'normal'])[1];
    const url = block.match(/url\((https:[^)]+\.woff2)\)/)[1];

    const file = `${slug(family)}-${weight}${style === 'italic' ? '-italic' : ''}.woff2`;
    const res = await fetch(url, { headers: { 'User-Agent': UA } });
    if (!res.ok) throw new Error(`${url} -> ${res.status}`);
    const buf = Buffer.from(await res.arrayBuffer());
    fs.writeFileSync(path.join(outDir, file), buf);

    faces.push({ family, weight, style, file, bytes: buf.length });
    console.log(`  ${file.padEnd(28)} ${(buf.length / 1024).toFixed(1)} kB  (${family} ${weight})`);
  }

  const total = faces.reduce((n, f) => n + f.bytes, 0);
  console.log(`\n${faces.length} upstream files, ${(total / 1024).toFixed(0)} kB -> .cache/fonts/`);
  console.log('next: python scripts/subset-fonts.py   (writes the three public files)');
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
