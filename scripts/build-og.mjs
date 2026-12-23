// Render every project cover (SVG) to a 1200x630 JPEG for social previews.
// Social platforms do not show SVG images in link cards, so the project pages
// point og:image / twitter:image at these PNG files instead.
//
// Run: node scripts/build-og.mjs   (outputs projects/images/og/<id>.jpg)
// Run this after `node generate-covers.js`, which writes the SVG sources.

import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { dirname } from 'path';
import puppeteer from 'puppeteer';

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, '..');
const coversDir = path.join(root, 'projects', 'images', 'covers');
const outDir = path.join(root, 'projects', 'images', 'og');
const fontsDir = path.join(root, 'public', 'fonts');

fs.mkdirSync(outDir, { recursive: true });

const fontFace = (family, file) => {
  const fontPath = path.join(fontsDir, file);
  if (!fs.existsSync(fontPath)) return '';
  const url = `file:///${fontPath.replace(/\\/g, '/')}`;
  return `@font-face{font-family:'${family}';src:url('${url}') format('woff2');font-display:block}`;
};

const fontCss = [
  fontFace('Instrument Serif', 'instrument-serif.woff2'),
  fontFace('Inter Tight', 'inter-tight.woff2'),
  fontFace('JetBrains Mono', 'jetbrains-mono.woff2'),
].join('\n');

// Same Chrome lookup as scripts/build-docs.mjs: use an installed browser, else
// let puppeteer resolve its own download (as on the CI runner).
function resolveChrome() {
  const candidates = [
    process.env.PUPPETEER_EXECUTABLE_PATH,
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/usr/bin/google-chrome',
  ].filter(Boolean);
  const found = candidates.find((p) => fs.existsSync(p));
  return found ? { executablePath: found } : {};
}

const ids = fs.readdirSync(coversDir).filter((f) => f.endsWith('.svg')).map((f) => f.replace(/\.svg$/, ''));
if (!ids.length) {
  console.error('No cover SVGs found. Run node generate-covers.js first.');
  process.exit(1);
}

const browser = await puppeteer.launch({
  headless: true,
  args: ['--no-sandbox'],
  ...resolveChrome(),
});
const page = await browser.newPage();
await page.setViewport({ width: 1200, height: 750, deviceScaleFactor: 1 });

for (const id of ids) {
  const svg = fs.readFileSync(path.join(coversDir, `${id}.svg`), 'utf8');
  await page.setContent(
    `<!DOCTYPE html><html><head><style>${fontCss}html,body{margin:0;background:#0a0b0c}svg{display:block}</style></head><body>${svg}</body></html>`,
    { waitUntil: 'load' },
  );
  await page.evaluate(() => document.fonts.ready);
  await page.screenshot({
    type: 'jpeg',
    quality: 80,
    path: path.join(outDir, `${id}.jpg`),
    clip: { x: 0, y: 0, width: 1200, height: 630 },
  });
  console.log(`✓ og/${id}.jpg`);
}

await browser.close();
console.log(`\n✅ Rendered ${ids.length} social preview images in projects/images/og/`);
