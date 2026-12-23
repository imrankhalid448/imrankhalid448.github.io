// Generate project detail pages.
// Every project here is a completed build; the page states what kind of build
// it is, where it runs, whether source is public, and how it was validated.

import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { dirname } from 'path';
import { projects, domains } from './src/project-data.js';
import { COMPLETION, metaOf, deploymentOf, codeAccessOf, evidenceNote } from './src/project-meta.js';
import { filterImpact, filterMetrics, filterProse } from './src/claims-audit.js';
import { detailsOf } from './src/project-details.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

const template = fs.readFileSync(path.join(__dirname, 'projects', 'template.html'), 'utf8');
const architectureDir = path.join(__dirname, 'projects', 'images', 'architecture');
fs.mkdirSync(architectureDir, { recursive: true });

console.log(`Found ${projects.length} projects to generate...`);

/* ------------------------------------------------------------- diagrams */

const escapeXml = (value) => String(value ?? '')
  .replace(/&/g, '&amp;')
  .replace(/</g, '&lt;')
  .replace(/>/g, '&gt;')
  .replace(/"/g, '&quot;');

const truncate = (text, max) => (text.length > max ? `${text.slice(0, max - 1)}…` : text);

const escapeAttr = (value) => String(value ?? '')
  .replace(/&/g, '&amp;')
  .replace(/"/g, '&quot;')
  .replace(/</g, '&lt;')
  .replace(/>/g, '&gt;');

// Cut at a word boundary and add the ellipsis only when text is removed.
const clipText = (text, max = 155) => {
  const clean = String(text ?? '').replace(/\s+/g, ' ').trim();
  if (clean.length <= max) return clean;
  const cut = clean.slice(0, max - 1);
  const lastSpace = cut.lastIndexOf(' ');
  // Drop a dangling connector word ("using the…") so the clip reads cleanly.
  const clipped = cut.slice(0, lastSpace > 60 ? lastSpace : cut.length)
    .replace(/\s+(?:the|a|an|and|or|but|with|for|to|of|in|on|at|by|from|that|which|this|its|their|can|is|are|as|into|while|so|using)$/i, '')
    .replace(/[\s,;:–—-]+$/, '');
  return `${clipped}…`;
};

// Plain-text summary of a project that never asserts a withheld claim.
// The claims audit can drop every sentence of an overview; this fills the gap
// with facts already on the page (title, domain, technology list).
const safeSummary = (project, domainLabel, isRecord) => {
  const prose = filterProse(project.overview);
  if (prose) return prose;
  const kind = isRecord ? 'summary record' : 'case study';
  const tech = (project.tech || []).join(', ');
  return `${project.title} — ${domainLabel} ${kind} by Imran Khalid.${tech ? ` Built with ${tech}.` : ''}`;
};

function architectureDiagram(project, components) {
  const parts = components.slice(0, 5);
  const boxHeight = 78;
  const gap = 46;
  const top = 132;
  const height = top + parts.length * (boxHeight + gap) + 24;
  const width = 1000;

  const boxes = parts.map((component, index) => {
    const y = top + index * (boxHeight + gap);
    const label = escapeXml(truncate(component.name, 46));
    const arrow = index < parts.length - 1
      ? `<path d="M500 ${y + boxHeight + 6} v${gap - 12}" stroke="#d9a561" stroke-opacity=".55" stroke-width="1.5" marker-end="url(#arrow)"/>`
      : '';
    return `
    <g>
      <rect x="150" y="${y}" width="700" height="${boxHeight}" fill="#111417" stroke="#2a2f34"/>
      <rect x="150" y="${y}" width="3" height="${boxHeight}" fill="#d9a561"/>
      <text x="178" y="${y + 32}" font-family="JetBrains Mono, monospace" font-size="13" letter-spacing="2" fill="#949089">0${index + 1}</text>
      <text x="178" y="${y + 58}" font-family="Inter Tight, Arial, sans-serif" font-size="19" fill="#f2efe9">${label}</text>
    </g>${arrow}`;
  }).join('');

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="img" aria-labelledby="dtitle ddesc">
  <title id="dtitle">${escapeXml(project.title)} system map</title>
  <desc id="ddesc">Architecture components documented for ${escapeXml(project.title)}.</desc>
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
      <path d="M0 0 L10 5 L0 10 z" fill="#d9a561" fill-opacity=".7"/>
    </marker>
  </defs>
  <rect width="${width}" height="${height}" fill="#0a0b0c"/>
  <text x="60" y="64" font-family="JetBrains Mono, monospace" font-size="12" letter-spacing="3" fill="#d9a561">SYSTEM MAP</text>
  <text x="60" y="98" font-family="Inter Tight, Arial, sans-serif" font-size="22" fill="#d7d2c8">${escapeXml(project.title)}</text>
  <text x="${width - 60}" y="64" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="12" letter-spacing="2" fill="#949089">${escapeXml(COMPLETION.toUpperCase())}</text>
  ${boxes}
</svg>`;
}

/* -------------------------------------------------------------- content */

projects.forEach((project, index) => {
  const domainInfo = domains[project.domain];
  const meta = metaOf(project);
  const extra = detailsOf(project);

  // Detail blocks fall back to the supplemental engineering write-ups for the
  // projects whose catalogue entry was summary-only.
  const architecture = project.architecture?.components?.length
    ? project.architecture
    : extra?.architecture;
  const methodology = project.methodology?.length ? project.methodology : extra?.methodology;
  const challenges = project.challenges?.length ? project.challenges : extra?.challenges;

  const metrics = filterMetrics(project);
  const impact = filterImpact(project);
  const code = codeAccessOf(project);

  // Summary records carry the CV description and nothing else. Sections that
  // would require unsupplied material (problem statement, solution design,
  // architecture, methodology, results, gallery) are omitted rather than
  // filled with plausible-sounding prose.
  const isRecord = Boolean(project.record);

  const overview = escapeXml(safeSummary(project, domainInfo.label, isRecord));

  const narrativeHTML = isRecord
    ? `
      <section class="content-section">
        <h2>Project overview</h2>
        <p>${overview}</p>
        <p class="evidence-note">Summary record — this project is named in the professional CV, but no source code,
          architecture, screenshots or evaluation report was available when this page was published. The description
          above is the CV's own wording; no architecture, results or deployment claim is made beyond it.</p>
      </section>
    `
    : `
      <section class="content-section">
        <h2>Overview</h2>
        <p>${overview}</p>
      </section>

      <section class="content-section">
        <h2>The problem</h2>
        <p>${filterProse(project.problem)}</p>
      </section>

      <section class="content-section">
        <h2>The solution</h2>
        <p>${filterProse(project.solution)}</p>
      </section>
    `;

  /* links ---------------------------------------------------------------- */
  const links = project.links || {};
  const linkParts = [];
  if (links.github && links.github !== '#') {
    linkParts.push(`<a href="${links.github}" target="_blank" rel="noopener" class="btn btn-primary">Source repository</a>`);
  }
  if (links.demo && links.demo !== '#') {
    linkParts.push(`<a href="${links.demo}" target="_blank" rel="noopener" class="btn btn-secondary">Product website</a>`);
  }
  if (links.paper && links.paper !== '#') {
    linkParts.push(`<a href="${links.paper}" target="_blank" rel="noopener" class="btn btn-secondary">Paper</a>`);
  }
  const linksHTML = linkParts.join('');

  /* facts ---------------------------------------------------------------- */
  const facts = [
    ['Type', meta.type],
    ['Completion', COMPLETION],
    ['Deployment', deploymentOf(project)],
    ['Code', code.href ? `<a href="${code.href}" target="_blank" rel="noopener">${code.label}</a>` : code.label],
    ['Validation', meta.validation],
  ];
  const factsHTML = facts.map(([label, value]) => `
        <div class="fact">
          <dt>${escapeXml(label)}</dt>
          <dd>${escapeXml(label) === 'Code' ? value : escapeXml(value)}</dd>
        </div>`).join('');

  /* architecture --------------------------------------------------------- */
  let architectureHTML = '';
  if (!isRecord && architecture?.components?.length) {
    const diagram = architectureDiagram(project, architecture.components);
    fs.writeFileSync(path.join(architectureDir, `${project.id}.svg`), diagram, 'utf8');

    architectureHTML = `
      <section class="content-section">
        <h2>System architecture</h2>
        <p>${architecture.description || ''}</p>
        <figure class="arch-figure">
          <img src="/projects/images/architecture/${project.id}.svg"
            alt="Component map for ${escapeXml(project.title)}: ${escapeXml(architecture.components.map((c) => c.name).join(', '))}"
            width="1000" height="${132 + Math.min(architecture.components.length, 5) * 124 + 24}" loading="lazy" decoding="async">
          <figcaption>Component map derived from the documented architecture.</figcaption>
        </figure>
        <div class="architecture-grid">
          ${architecture.components.map((component) => `
            <div class="arch-component">
              <h3>${component.name}</h3>
              <p>${component.description}</p>
            </div>`).join('')}
        </div>
      </section>
    `;
  }

  /* contribution --------------------------------------------------------- */
  // Projects built with other engineers carry an explicit scope statement so
  // the page never implies sole authorship of a shared product.
  let contributionHTML = '';
  if (meta.contribution) {
    contributionHTML = `
      <section class="content-section">
        <h2>My contribution</h2>
        <p>${meta.contribution}</p>
      </section>
    `;
  }

  /* methodology ---------------------------------------------------------- */
  let methodologyHTML = '';
  if (!isRecord && methodology?.length) {
    methodologyHTML = `
      <section class="content-section">
        <h2>Implementation methodology</h2>
        <ol class="methodology-steps">
          ${methodology.map((step) => `<li>${step}</li>`).join('')}
        </ol>
      </section>
    `;
  }

  /* delivered functionality --------------------------------------------- */
  let deliveredHTML = '';
  if (!isRecord && impact.length) {
    deliveredHTML = `
      <section class="content-section">
        <h2>Delivered functionality</h2>
        <ul class="impact-list">
          ${impact.map((item) => `<li>${item}</li>`).join('')}
        </ul>
      </section>
    `;
  }

  /* results -------------------------------------------------------------- */
  let metricsHTML = '';
  if (metrics.length) {
    metricsHTML = `
        <div class="metrics-grid">
          ${metrics.map((metric) => `
            <div class="metric-card">
              <span class="metric-value">${metric.value}</span>
              <span class="metric-label">${metric.label}</span>
              ${metric.description ? `<span class="metric-description">${metric.description}</span>` : ''}
            </div>`).join('')}
        </div>`;
  }

  const resultsHTML = isRecord ? '' : `
      <section class="content-section">
        <h2>Results and validation</h2>
        <p class="evidence-note">${escapeXml(evidenceNote(project))}</p>
        ${metricsHTML}
      </section>
  `;

  /* challenges ----------------------------------------------------------- */
  let challengesHTML = '';
  if (!isRecord && challenges?.length) {
    challengesHTML = `
      <section class="content-section">
        <h2>Engineering challenges</h2>
        <div class="challenges-grid">
          ${challenges.map((item) => `
            <div class="challenge-item">
              <h3>${item.challenge}</h3>
              <p class="solution">${item.solution}</p>
            </div>`).join('')}
        </div>
      </section>
    `;
  }

  /* code ----------------------------------------------------------------- */
  let codeHTML = '';
  if (project.codeSnippets?.length) {
    codeHTML = `
      <section class="content-section">
        <h2>Key implementation</h2>
        ${project.codeSnippets.map((snippet) => `
          <div class="code-section">
            <h3>${snippet.title}</h3>
            <pre><code>${escapeHtml(snippet.code)}</code></pre>
          </div>`).join('')}
      </section>
    `;
  }

  /* gallery -------------------------------------------------------------- */
  const coverImage = `/projects/images/covers/${project.id}.svg`;
  const galleryImages = [
    coverImage,
    ...(project.images || [])
      .map(normalizeImagePath)
      .filter((img) => img !== coverImage && imageFileExists(img)),
  ];

  const imageGalleryHTML = isRecord ? '' : `
      <section class="content-section">
        <h2>Project gallery</h2>
        <div class="image-gallery">
          ${galleryImages.map((img, idx) => `
            <div class="gallery-item">
              <img src="${img}" alt="${escapeXml(project.title)} — image ${idx + 1}" width="1200" height="750" loading="lazy" decoding="async">
            </div>`).join('')}
        </div>
      </section>
    `;

  const techStackHTML = (project.tech || []).map((tech) => `<span class="tech-badge">${tech}</span>`).join('');

  /* SEO ------------------------------------------------------------------ */
  const seoTitle = `${project.title} — ${domainInfo.label} case study | Imran Khalid`;
  // Same claim filtering as the visible page: metadata must not assert a
  // business outcome the page itself withholds.
  // Never empty (the claims audit can withhold every sentence of an overview)
  // and never cut mid-word. Kept under 155 characters for search snippets.
  const seoDescRaw = clipText(safeSummary(project, domainInfo.label, isRecord));
  const seoDesc = escapeAttr(seoDescRaw);
  const socialImage = `/projects/images/og/${project.id}.jpg`;
  const pageUrl = `https://imrankhalid.me/projects/${project.id}/`;
  const projectLd = {
    '@context': 'https://schema.org',
    '@graph': [
      {
        '@type': 'CreativeWork',
        name: project.title,
        description: seoDescRaw,
        url: pageUrl,
        image: `https://imrankhalid.me${socialImage}`,
        author: { '@type': 'Person', name: 'Imran Khalid', url: 'https://imrankhalid.me/' },
        keywords: [domainInfo.label, ...(project.tech || [])].join(', '),
        isPartOf: { '@type': 'WebSite', name: 'Imran Khalid — Portfolio', url: 'https://imrankhalid.me/' },
      },
      {
        '@type': 'BreadcrumbList',
        itemListElement: [
          { '@type': 'ListItem', position: 1, name: 'Home', item: 'https://imrankhalid.me/' },
          { '@type': 'ListItem', position: 2, name: 'Project index', item: 'https://imrankhalid.me/#index' },
          { '@type': 'ListItem', position: 3, name: project.title, item: pageUrl },
        ],
      },
    ],
  };
  const projectLdHTML = `<script type="application/ld+json">${JSON.stringify(projectLd).replace(/</g, '\\u003c')}<\/script>`;
  let seoKeywords = `${project.title}, ${domainInfo.label}, AI, Machine Learning, Imran Khalid`;
  if (project.tech) seoKeywords += `, ${project.tech.join(', ')}`;

  const seoHead = `
    <title>${seoTitle}</title>
    <meta name="description" content="${seoDesc}">
    <meta name="keywords" content="${seoKeywords}">

    <meta property="og:type" content="article">
    <meta property="og:url" content="https://imrankhalid.me/projects/${project.id}/">
    <meta property="og:title" content="${seoTitle}">
    <meta property="og:description" content="${seoDesc}">
    <meta property="og:image" content="https://imrankhalid.me${socialImage}">
    <meta property="og:image:type" content="image/jpeg">
    <meta property="og:image:width" content="1200">
    <meta property="og:image:height" content="630">
    <meta property="og:image:alt" content="${escapeAttr(project.title)} — ${escapeAttr(domainInfo.label)} case study">

    <meta name="twitter:card" content="summary_large_image">
    <meta name="twitter:url" content="${pageUrl}">
    <meta name="twitter:title" content="${seoTitle}">
    <meta name="twitter:description" content="${seoDesc}">
    <meta name="twitter:image" content="https://imrankhalid.me${socialImage}">
    <meta name="twitter:image:alt" content="${escapeAttr(project.title)} — ${escapeAttr(domainInfo.label)} case study">
    <link rel="canonical" href="${pageUrl}">

    ${projectLdHTML}
  `;

  let html = template
    .replace('{{SEO_HEAD}}', seoHead)
    .replace(/\{\{PROJECT_TITLE\}\}/g, project.title)
    .replace(/\{\{DOMAIN_LABEL\}\}/g, domainInfo.label)
    .replace(/\{\{PROJECT_TAGLINE\}\}/g, project.tagline || project.overview)
    .replace(/\{\{TIMELINE\}\}/g, project.timeline || 'Completed')
    .replace(/\{\{TEAM\}\}/g, project.team || 'Solo Project')
    .replace(/\{\{STATUS\}\}/g, COMPLETION)
    .replace('{{PROJECT_LINKS}}', linksHTML)
    .replace('{{PROJECT_FACTS}}', factsHTML)
    .replace(/\{\{PROJECT_COVER\}\}/g, coverImage)
    .replace('{{NARRATIVE_SECTION}}', narrativeHTML)
    .replace('{{IMAGE_GALLERY_SECTION}}', imageGalleryHTML)
    .replace('{{CONTRIBUTION_SECTION}}', contributionHTML)
    .replace('{{ARCHITECTURE_SECTION}}', architectureHTML)
    .replace('{{METHODOLOGY_SECTION}}', methodologyHTML)
    .replace('{{DELIVERED_SECTION}}', deliveredHTML)
    .replace('{{RESULTS_SECTION}}', resultsHTML)
    .replace('{{CHALLENGES_SECTION}}', challengesHTML)
    .replace('{{CODE_SECTION}}', codeHTML)
    .replace('{{TECH_STACK}}', techStackHTML);

  const projectDir = path.join(__dirname, 'projects', project.id);
  fs.mkdirSync(projectDir, { recursive: true });
  fs.writeFileSync(path.join(projectDir, 'index.html'), html, 'utf8');
  console.log(`✓ ${index + 1}/${projects.length}: ${project.title}`);
});

console.log(`\n✅ Successfully generated ${projects.length} project pages!`);

/* ----------------------------------------------------------- side outputs */

const indexEntries = projects.map(({ id, title, domain, status }) => {
  const project = projects.find((p) => p.id === id);
  return { id, title, domain, status, type: metaOf(project).type, deployment: deploymentOf(project) };
});

const indexSource = [
  '// Generated by generate-projects.js — do not edit by hand.',
  `export const domains = ${JSON.stringify(domains, null, 2)};`,
  '',
  `export const projects = ${JSON.stringify(indexEntries, null, 2)};`,
  ''
].join('\n');

fs.writeFileSync(path.join(__dirname, 'src', 'project-index.js'), indexSource, 'utf8');
console.log(`✅ Wrote src/project-index.js (${indexEntries.length} entries)`);

// Build date, ISO format. Search engines use lastmod to decide what to crawl.
const buildDate = new Date().toISOString().slice(0, 10);

const sitemapEntry = (loc, priority, changefreq) => [
  '  <url>',
  `    <loc>https://imrankhalid.me${loc}</loc>`,
  `    <lastmod>${buildDate}</lastmod>`,
  `    <changefreq>${changefreq}</changefreq>`,
  `    <priority>${priority}</priority>`,
  '  </url>'
].join('\n');

const sitemap = [
  '<?xml version="1.0" encoding="UTF-8"?>',
  '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
  sitemapEntry('/', '1.0', 'weekly'),
  sitemapEntry('/resume.html', '0.7', 'monthly'),
  ...projects.map((project) => sitemapEntry(`/projects/${project.id}/`, '0.8', 'monthly')),
  '</urlset>',
  ''
].join('\n');

fs.writeFileSync(path.join(__dirname, 'sitemap.xml'), sitemap, 'utf8');
console.log(`✅ Wrote sitemap.xml (${projects.length + 2} urls)`);

/* --------------------------------------------------------------- helpers */

function normalizeImagePath(img) {
  if (!img) return '';
  if (img.startsWith('/')) return img;
  if (img.startsWith('../')) return `/projects/${img.slice(3)}`;
  if (img.startsWith('projects/')) return `/${img}`;
  return `/projects/images/${img}`;
}

function imageFileExists(url) {
  if (!url.startsWith('/')) return false;
  return fs.existsSync(path.join(__dirname, url.slice(1)));
}

function escapeHtml(text) {
  const map = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#039;' };
  return String(text).replace(/[&<>"']/g, (m) => map[m]);
}
