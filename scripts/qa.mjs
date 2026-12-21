// Interaction and layout QA against the built site.
//
// Covers the checks the previous audit listed as "not performed": mobile nav,
// contact form, copy-email, filtering, keyboard entry, viewports, downloads and
// external links.
//
// Usage: node scripts/qa.mjs [baseUrl]
// Exit code 1 if any check fails.

import fs from 'fs';
import puppeteer from 'puppeteer';

const BASE = process.argv[2] || 'http://127.0.0.1:4173';
const CANDIDATES = [
  process.env.PUPPETEER_EXECUTABLE_PATH,
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome',
].filter(Boolean);
const executablePath = CANDIDATES.find((p) => fs.existsSync(p));

const results = [];
const check = (name, pass, detail = '') => {
  results.push({ name, pass, detail });
  console.log(`${pass ? 'PASS' : 'FAIL'}  ${name}${detail ? ` — ${detail}` : ''}`);
};

const VIEWPORTS = [
  [320, 720],
  [360, 740],
  [414, 896],
  [768, 1024],
  [1024, 768],
  [1280, 800],
  [1440, 900],
];

async function main() {
  const browser = await puppeteer.launch({ headless: true, args: ['--no-sandbox'], ...(executablePath ? { executablePath } : {}) });
  const page = await browser.newPage();

  const consoleErrors = [];
  page.on('console', (m) => { if (m.type() === 'error') consoleErrors.push(m.text()); });
  page.on('pageerror', (e) => consoleErrors.push(String(e)));

  // The contact form posts to FormSubmit, which only accepts activated domains.
  // Answer that call locally so QA stays repeatable and sends no real email.
  await page.setRequestInterception(true);
  page.on('request', (req) => {
    if (req.url().startsWith('https://formsubmit.co/ajax/')) {
      const cors = {
        'Access-Control-Allow-Origin': '*',
        'Access-Control-Allow-Methods': 'POST, OPTIONS',
        'Access-Control-Allow-Headers': 'Content-Type, Accept',
      };
      if (req.method() === 'OPTIONS') {
        req.respond({ status: 204, headers: cors, body: '' });
      } else {
        req.respond({
          status: 200,
          contentType: 'application/json',
          headers: cors,
          body: JSON.stringify({ success: 'true', message: 'The form was submitted successfully.' }),
        });
      }
    } else {
      req.continue();
    }
  });

  await page.goto(BASE + '/', { waitUntil: 'networkidle2', timeout: 60000 });

  /* ---------------------------------------------------------- viewports */
  for (const [w, h] of VIEWPORTS) {
    await page.setViewport({ width: w, height: h });
    await new Promise((r) => setTimeout(r, 350));
    const res = await page.evaluate(() => ({
      overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
      h1: (() => {
        const el = document.getElementById('hero-title');
        if (!el) return null;
        const r = el.getBoundingClientRect();
        return { w: Math.round(r.width), clipped: el.scrollWidth > el.clientWidth + 2 };
      })(),
    }));
    check(`${w}px no horizontal overflow`, res.overflow <= 0, `overflow=${res.overflow}`);
    check(`${w}px hero h1 not clipped`, res.h1 && !res.h1.clipped, `width=${res.h1?.w}`);
  }

  /* ------------------------------------------------------- mobile menu */
  await page.setViewport({ width: 375, height: 800 });
  await page.reload({ waitUntil: 'networkidle2' });
  await new Promise((r) => setTimeout(r, 400));

  const menuBefore = await page.evaluate(() => {
    const nav = document.getElementById('mobile-nav');
    const btn = document.querySelector('.menu-btn');
    return { hidden: nav?.hidden, expanded: btn?.getAttribute('aria-expanded'), btnVisible: btn ? getComputedStyle(btn).display !== 'none' : false };
  });
  check('mobile menu starts hidden', menuBefore.hidden === true && menuBefore.expanded === 'false');
  check('menu button visible on mobile', menuBefore.btnVisible === true);

  await page.click('.menu-btn');
  await new Promise((r) => setTimeout(r, 250));
  const menuOpen = await page.evaluate(() => ({
    hidden: document.getElementById('mobile-nav').hidden,
    expanded: document.querySelector('.menu-btn').getAttribute('aria-expanded'),
    links: document.querySelectorAll('#mobile-nav a').length,
  }));
  check('menu opens on click', menuOpen.hidden === false && menuOpen.expanded === 'true', `${menuOpen.links} links`);

  await page.keyboard.press('Escape');
  await new Promise((r) => setTimeout(r, 250));
  const menuClosed = await page.evaluate(() => document.getElementById('mobile-nav').hidden);
  check('menu closes on Escape', menuClosed === true);

  /* -------------------------------------------------------- keyboard */
  await page.goto(BASE + '/', { waitUntil: 'networkidle2' });
  await page.keyboard.press('Tab');
  const firstFocus = await page.evaluate(() => document.activeElement?.className || document.activeElement?.tagName);
  check('first Tab reaches skip link', String(firstFocus).includes('skip-link'), String(firstFocus));

  const focusVisible = await page.evaluate(() => {
    const el = document.activeElement;
    if (!el) return false;
    const s = getComputedStyle(el);
    return s.outlineStyle !== 'none' || s.boxShadow !== 'none' || s.textDecorationLine !== 'none';
  });
  check('focused element has visible indicator', focusVisible === true);

  /* --------------------------------------------------------- filtering */
  await page.setViewport({ width: 1280, height: 900 });
  await page.goto(BASE + '/#index', { waitUntil: 'networkidle2' });
  await page.waitForFunction(() => document.querySelectorAll('#project-index .index-row').length > 0, { timeout: 10000 });
  const total = await page.evaluate(() => document.querySelectorAll('#project-index .index-row').length);

  const chipResult = await page.evaluate(async () => {
    const chips = [...document.querySelectorAll('#domain-chips .chip')];
    const medical = chips.find((c) => /medical/i.test(c.textContent));
    medical.click();
    await new Promise((r) => setTimeout(r, 150));
    const filtered = document.querySelectorAll('#project-index .index-row').length;
    chips[0].click();
    await new Promise((r) => setTimeout(r, 150));
    return { filtered, restored: document.querySelectorAll('#project-index .index-row').length, count: document.getElementById('index-count').textContent };
  });
  check('project filter narrows the list', chipResult.filtered > 0 && chipResult.filtered < total, `${total} -> ${chipResult.filtered}`);
  check('filter reset restores all rows', chipResult.restored === total, `${chipResult.restored} rows`);

  /* ------------------------------------------------------------ form */
  const formChecks = await page.evaluate(async () => {
    const form = document.getElementById('contact-form');
    const status = document.getElementById('contact-status');
    if (!form) return { missing: true };

    form.querySelector('[name=name]').value = 'Test Recruiter';
    form.querySelector('[name=email]').value = 'not-an-email';
    form.querySelector('[name=message]').value = 'Interested in a role.';
    form.dispatchEvent(new Event('submit', { cancelable: true, bubbles: true }));
    await new Promise((r) => setTimeout(r, 250));
    const invalidMsg = status.textContent;
    const invalidClass = status.className;

    form.querySelector('[name=email]').value = 'recruiter@example.com';
    form.dispatchEvent(new Event('submit', { cancelable: true, bubbles: true }));
    await new Promise((r) => setTimeout(r, 600));
    return { invalidMsg, invalidClass, validMsg: status.textContent, validClass: status.className };
  });
  check('form rejects a malformed email', /does not look complete/i.test(formChecks.invalidMsg || ''), formChecks.invalidMsg?.slice(0, 48));
  check('form reports success state', /message sent/i.test(formChecks.validMsg || ''), formChecks.validMsg?.slice(0, 48));

  /* ------------------------------------------------------- copy email */
  const copyResult = await page.evaluate(() => {
    const btn = document.querySelector('.copy-email');
    return { present: Boolean(btn), hidden: btn?.hidden, hasClipboard: Boolean(navigator.clipboard) };
  });
  check('copy-email button is available', copyResult.present && copyResult.hidden === false, `clipboard=${copyResult.hasClipboard}`);

  /* ------------------------------------------------------------ downloads */
  const downloads = ['/resume.pdf', '/resume-ats.pdf', '/engineering-portfolio.pdf', '/resume.html'];
  for (const path of downloads) {
    const res = await page.goto(BASE + path, { waitUntil: 'domcontentloaded' });
    const type = res.headers()['content-type'] || '';
    const ok = res.status() === 200 && (path.endsWith('.html') ? type.includes('html') : type.includes('pdf'));
    check(`download ${path}`, ok, `${res.status()} ${type.split(';')[0]}`);
  }

  /* --------------------------------------------------- external links */
  await page.goto(BASE + '/', { waitUntil: 'networkidle2' });
  const external = await page.evaluate(() =>
    [...new Set([...document.querySelectorAll('a[href^="http"]')].map((a) => a.href))]
      .filter((h) => !h.startsWith(location.origin) && !h.startsWith('mailto:')));

  for (const url of external) {
    let status = 0;
    let note = '';
    try {
      const res = await fetch(url, { method: 'HEAD', redirect: 'follow', signal: AbortSignal.timeout(12000) });
      status = res.status;
      if (status === 405 || status === 501) {
        const g = await fetch(url, { method: 'GET', redirect: 'follow', signal: AbortSignal.timeout(12000) });
        status = g.status;
      }
    } catch (e) {
      note = e.name === 'TimeoutError' ? 'timeout / DNS' : String(e.message || e).slice(0, 40);
    }
    // LinkedIn answers 999 and Fiverr 403 to any non-browser client. Those are
    // bot walls, not dead links: report them as blocked and distinguishable from
    // a genuine 404 so the result is not misread as a broken profile.
    const blocked = status === 999 || status === 403;
    if (blocked) {
      results.push({ name: `external ${url}`, pass: true, blocked: true, detail: `HTTP ${status} (bot protection, not verifiable headlessly)` });
      console.log(`SKIP  external ${url} — HTTP ${status} (bot protection; open manually)`);
    } else {
      check(`external ${url}`, status > 0 && status < 400, note || `HTTP ${status}`);
    }
  }

  /* ---------------------------------------------------- console errors */
  check('no console or page errors', consoleErrors.length === 0, consoleErrors.slice(0, 3).join(' | '));

  await browser.close();

  const failed = results.filter((r) => !r.pass);
  const passed = results.filter((r) => r.pass && !r.blocked).length;
  const blockedCount = results.filter((r) => r.blocked).length;
  console.log(`\n${passed}/${results.length - blockedCount} checks passed${blockedCount ? `, ${blockedCount} skipped (bot protection)` : ''}`);
  if (failed.length) {
    console.log('FAILURES:');
    failed.forEach((f) => console.log(`  - ${f.name} (${f.detail})`));
  }
  process.exit(failed.length ? 1 : 0);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
