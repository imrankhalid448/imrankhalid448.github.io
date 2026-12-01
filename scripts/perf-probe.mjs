// Mobile performance probe.
//
// Lighthouse reports a single number. This measures the underlying main-thread
// costs directly through the Chrome DevTools Protocol, under the same 4x CPU
// throttling Lighthouse applies, and repeats each variant so noise is visible.
//
// Each variant isolates one hypothesis about where Style & Layout time goes:
//
//   baseline     — the shipped page
//   noFonts      — Google Fonts requests blocked (font-swap relayout)
//   noBalance    — `text-wrap: balance` neutralised
//   noIndex      — main.js blocked (48-row index never rendered)
//   noIndexCss   — index rows hidden (DOM present, layout skipped)
//   minimal      — project index section removed from the DOM
//
// Usage: node scripts/perf-probe.mjs [url]

import fs from 'fs';
import puppeteer from 'puppeteer';

const URL_ARG = process.argv[2] || 'http://127.0.0.1:4173/';
const RUNS = 3;

const CANDIDATES = [
  process.env.PUPPETEER_EXECUTABLE_PATH,
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
].filter(Boolean);

const executablePath = CANDIDATES.find((p) => fs.existsSync(p));

const variants = {
  baseline: {},
  noBlur: { css: '.site-head{-webkit-backdrop-filter:none!important;backdrop-filter:none!important;position:static!important}' },
  noImgFilter: { css: '.portrait img{filter:none!important}' },
  noBlurNoImg: { css: '.site-head{-webkit-backdrop-filter:none!important;backdrop-filter:none!important;position:static!important} .portrait img{filter:none!important}' },
  noReveal: { css: '*{transition:none!important;animation:none!important}' },
  noFonts: { blockFonts: true },
  noIndexCss: { css: '#index{display:none!important}' },
};

async function measure(browser, name, variant) {
  const page = await browser.newPage();
  const client = await page.createCDPSession();

  await client.send('Performance.enable');
  await client.send('Emulation.setCPUThrottlingRate', { rate: 4 });
  await page.setCacheEnabled(false);

  if (variant.css) {
    await page.evaluateOnNewDocument((css) => {
      const apply = () => {
        const style = document.createElement('style');
        style.textContent = css;
        document.head.appendChild(style);
      };
      if (document.head) apply();
      else document.addEventListener('DOMContentLoaded', apply);
    }, variant.css);
  }

  if (variant.removeIndex) {
    await page.evaluateOnNewDocument(() => {
      document.addEventListener('DOMContentLoaded', () => {
        document.getElementById('index')?.remove();
      });
    });
  }

  if (variant.blockFonts || variant.blockJs) {
    await page.setRequestInterception(true);
    page.on('request', (req) => {
      const url = req.url();
      if (variant.blockFonts && /fonts\.(googleapis|gstatic)\.com/.test(url)) return req.abort();
      if (variant.blockJs && /assets\/main-.*\.js$/.test(url)) return req.abort();
      return req.continue();
    });
  }

  // Long tasks: closest page-side proxy for Total Blocking Time.
  await page.evaluateOnNewDocument(() => {
    window.__long = [];
    new PerformanceObserver((list) => {
      for (const e of list.getEntries()) window.__long.push(e.duration);
    }).observe({ entryTypes: ['longtask'] });
  });

  await page.goto(URL_ARG, { waitUntil: 'load', timeout: 60000 });
  // Let idle callbacks, font swaps and reveal observers finish.
  await new Promise((r) => setTimeout(r, 5000));

  const { metrics } = await client.send('Performance.getMetrics');
  const get = (n) => (metrics.find((m) => m.name === n) || { value: 0 }).value;

  const longTasks = await page.evaluate(() => window.__long || []);
  const tbt = longTasks.reduce((sum, d) => sum + Math.max(0, d - 50), 0);

  const dom = await page.evaluate(() => ({
    nodes: document.getElementsByTagName('*').length,
    sheets: [...document.styleSheets].reduce((n, s) => {
      try { return n + s.cssRules.length; } catch { return n; }
    }, 0),
  }));

  await page.close();

  return {
    variant: name,
    layoutMs: Math.round(get('LayoutDuration') * 1000),
    styleMs: Math.round(get('RecalcStyleDuration') * 1000),
    scriptMs: Math.round(get('ScriptDuration') * 1000),
    taskMs: Math.round(get('TaskDuration') * 1000),
    longTasks: longTasks.length,
    tbtMs: Math.round(tbt),
    nodes: dom.nodes,
    cssRules: dom.sheets,
  };
}

async function main() {
  const browser = await puppeteer.launch({
    headless: true,
    args: ['--no-sandbox'],
    ...(executablePath ? { executablePath } : {}),
  });

  console.log(`probing ${URL_ARG} (4x CPU throttle, ${RUNS} runs each)\n`);
  const results = {};

  for (const [name, variant] of Object.entries(variants)) {
    results[name] = [];
    for (let i = 0; i < RUNS; i++) {
      results[name].push(await measure(browser, name, variant));
    }
  }

  await browser.close();

  const median = (xs) => {
    const s = [...xs].sort((a, b) => a - b);
    return s[Math.floor(s.length / 2)];
  };

  console.log('variant      layout  style  script   task   TBT  longTasks  nodes  cssRules');
  console.log('---------------------------------------------------------------------------');
  for (const [name, runs] of Object.entries(results)) {
    const v = (k) => median(runs.map((r) => r[k]));
    console.log(
      `${name.padEnd(12)} ${String(v('layoutMs')).padStart(6)} ${String(v('styleMs')).padStart(6)}`
      + ` ${String(v('scriptMs')).padStart(7)} ${String(v('taskMs')).padStart(6)}`
      + ` ${String(v('tbtMs')).padStart(5)} ${String(v('longTasks')).padStart(10)}`
      + ` ${String(v('nodes')).padStart(6)} ${String(v('cssRules')).padStart(9)}`,
    );
  }

  const base = results.baseline;
  const bl = median(base.map((r) => r.layoutMs + r.styleMs));
  console.log(`\nbaseline style+layout median: ${bl} ms`);
  console.log('Runs per variant (layout ms):');
  for (const [name, runs] of Object.entries(results)) {
    console.log(`  ${name.padEnd(12)} ${runs.map((r) => r.layoutMs).join(', ')}`);
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
