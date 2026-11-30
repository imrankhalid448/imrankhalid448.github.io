// Generate Project Detail Pages
// This script creates individual HTML pages for each project

import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { dirname } from 'path';
import { projects, domains } from './src/project-data.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

// Load the shared page template
const templatePath = path.join(__dirname, 'projects', 'template.html');
const template = fs.readFileSync(templatePath, 'utf8');

console.log(`Found ${projects.length} projects to generate...`);

// Generate HTML for each project
projects.forEach((project, index) => {
  console.log(`Generating ${index + 1}/${projects.length}: ${project.title}...`);

  const domainInfo = domains[project.domain];

  // Build project links HTML
  let linksHTML = '';
  if (project.links) {
    if (project.links.github && project.links.github !== '#') {
      linksHTML += `<a href="${project.links.github}" target="_blank" rel="noopener" class="btn btn-primary">View on GitHub</a>`;
    }
    if (project.links.demo && project.links.demo !== '#') {
      linksHTML += `<a href="${project.links.demo}" target="_blank" rel="noopener" class="btn btn-secondary">Live demo</a>`;
    }
    if (project.links.paper && project.links.paper !== '#') {
      linksHTML += `<a href="${project.links.paper}" target="_blank" rel="noopener" class="btn btn-secondary">Read paper</a>`;
    }
  }

  if (!linksHTML) {
    linksHTML = '<span class="btn btn-secondary is-disabled">Source not public</span>';
  }

  // Build architecture section
  let architectureHTML = '';
  if (project.architecture && project.architecture.components) {
    architectureHTML = `
      <section class="content-section">
        <h2>Technical architecture</h2>
        <p>${project.architecture.description || ''}</p>
        <div class="architecture-grid">
          ${project.architecture.components.map(comp => `
            <div class="arch-component">
              <h3>${comp.name}</h3>
              <p>${comp.description}</p>
            </div>
          `).join('')}
        </div>
      </section>
    `;
  }

  // Build methodology section
  let methodologyHTML = '';
  if (project.methodology && project.methodology.length > 0) {
    methodologyHTML = `
      <section class="content-section">
        <h2>Methodology</h2>
        <ol class="methodology-steps">
          ${project.methodology.map(step => `<li>${step}</li>`).join('')}
        </ol>
      </section>
    `;
  }

  // Build metrics section
  let metricsHTML = '';
  if (project.results && project.results.metrics) {
    metricsHTML = `
      <div class="metrics-grid">
        ${project.results.metrics.map(metric => `
          <div class="metric-card">
            <span class="metric-value">${metric.value}</span>
            <span class="metric-label">${metric.label}</span>
            ${metric.description ? `<span class="metric-description">${metric.description}</span>` : ''}
          </div>
        `).join('')}
      </div>
    `;
  }

  // Build impact list
  let impactHTML = '';
  if (project.results && project.results.impact) {
    impactHTML = project.results.impact.map(item => `<li>${item}</li>`).join('');
  }

  // Build challenges section
  let challengesHTML = '';
  if (project.challenges && project.challenges.length > 0) {
    challengesHTML = `
      <section class="content-section">
        <h2>Challenges &amp; solutions</h2>
        <div class="challenges-grid">
          ${project.challenges.map(ch => `
            <div class="challenge-item">
              <h3>${ch.challenge}</h3>
              <p class="solution">${ch.solution}</p>
            </div>
          `).join('')}
        </div>
      </section>
    `;
  }

  // Build code section
  let codeHTML = '';
  if (project.codeSnippets && project.codeSnippets.length > 0) {
    codeHTML = `
      <section class="content-section">
        <h2>Key implementation</h2>
        ${project.codeSnippets.map(snippet => `
          <div class="code-section">
            <h3>${snippet.title}</h3>
            <pre><code>${escapeHtml(snippet.code)}</code></pre>
          </div>
        `).join('')}
      </section>
    `;
  }

  // Build image gallery section. The generated cover is always first, and
  // only repository images that actually exist are included.
  const coverImage = `/projects/images/covers/${project.id}.svg`;
  const galleryImages = [
    coverImage,
    ...(project.images || [])
      .map(normalizeImagePath)
      .filter((img) => img !== coverImage && imageFileExists(img))
  ];

  const imageGalleryHTML = `
      <section class="content-section">
        <h2>Project gallery</h2>
        <div class="image-gallery">
          ${galleryImages.map((img, idx) => `
            <div class="gallery-item">
              <img src="${img}" alt="${project.title} - Image ${idx + 1}" loading="lazy">
            </div>
          `).join('')}
        </div>
      </section>
    `;

  // Build tech stack
  const techStackHTML = project.tech.map(tech => `<span class="tech-badge">${tech}</span>`).join('');

  // Build Custom SEO Head
  const seoTitle = `${project.title} — ${domainInfo.label} case study | Imran Khalid`;
  const seoDesc = project.overview.replace(/"/g, '&quot;').substring(0, 160) + '...';
  let seoKeywords = `${project.title}, ${domainInfo.label}, AI, Machine Learning, Imran Khalid`;
  if (project.tech) seoKeywords += `, ${project.tech.join(', ')}`;

  const seoHead = `
    <title>${seoTitle}</title>
    <meta name="title" content="${seoTitle}">
    <meta name="description" content="${seoDesc}">
    <meta name="keywords" content="${seoKeywords}">
    
    <!-- Open Graph / Facebook -->
    <meta property="og:type" content="article">
    <meta property="og:url" content="https://imrankhalid.me/projects/${project.id}/">
    <meta property="og:title" content="${seoTitle}">
    <meta property="og:description" content="${seoDesc}">
    <meta property="og:image" content="https://imrankhalid.me${coverImage}">

    <!-- Twitter -->
    <meta property="twitter:card" content="summary_large_image">
    <meta property="twitter:url" content="https://imrankhalid.me/projects/${project.id}/">
    <meta property="twitter:title" content="${seoTitle}">
    <meta property="twitter:description" content="${seoDesc}">
    <meta property="twitter:image" content="https://imrankhalid.me${coverImage}">
    <link rel="canonical" href="https://imrankhalid.me/projects/${project.id}/">
  `;

  // Replace placeholders in template
  let html = template
    .replace('{{SEO_HEAD}}', seoHead)
    .replace(/\{\{PROJECT_TITLE\}\}/g, project.title)
    .replace(/\{\{DOMAIN_ICON\}\}/g, domainInfo.icon)
    .replace(/\{\{DOMAIN_LABEL\}\}/g, domainInfo.label)
    .replace(/\{\{PROJECT_TAGLINE\}\}/g, project.tagline || project.overview)
    .replace(/\{\{TIMELINE\}\}/g, project.timeline || 'N/A')
    .replace(/\{\{TEAM\}\}/g, project.team || 'Solo Project')
    .replace(/\{\{STATUS\}\}/g, project.status || 'Completed')
    .replace(/\{\{PROJECT_LINKS\}\}/g, linksHTML)
    .replace(/\{\{PROJECT_COVER\}\}/g, coverImage)
    .replace(/\{\{OVERVIEW\}\}/g, project.overview)
    .replace(/\{\{PROBLEM\}\}/g, project.problem)
    .replace(/\{\{SOLUTION\}\}/g, project.solution)
    .replace(/\{\{IMAGE_GALLERY_SECTION\}\}/g, imageGalleryHTML)
    .replace(/\{\{ARCHITECTURE_SECTION\}\}/g, architectureHTML)
    .replace(/\{\{METHODOLOGY_SECTION\}\}/g, methodologyHTML)
    .replace(/\{\{METRICS_SECTION\}\}/g, metricsHTML)
    .replace(/\{\{IMPACT_LIST\}\}/g, impactHTML)
    .replace(/\{\{CHALLENGES_SECTION\}\}/g, challengesHTML)
    .replace(/\{\{CODE_SECTION\}\}/g, codeHTML)
    .replace(/\{\{TECH_STACK\}\}/g, techStackHTML);

  // Create project directory
  const projectDir = path.join(__dirname, 'projects', project.id);
  if (!fs.existsSync(projectDir)) {
    fs.mkdirSync(projectDir, { recursive: true });
  }

  // Write HTML file
  const htmlPath = path.join(projectDir, 'index.html');
  fs.writeFileSync(htmlPath, html, 'utf8');

  console.log(`✓ Generated: projects/${project.id}/index.html`);
});

console.log(`\n✅ Successfully generated ${projects.length} project pages!`);

// Emit a lightweight index for the home page. The full catalogue carries
// architecture notes and code samples; shipping all of it to every visitor
// would cost ~40 kB gzipped for a list of titles.
const indexEntries = projects.map(({ id, title, domain, status }) => ({ id, title, domain, status }));
const indexSource = [
  '// Generated by generate-projects.js — do not edit by hand.',
  `export const domains = ${JSON.stringify(domains, null, 2)};`,
  '',
  `export const projects = ${JSON.stringify(indexEntries, null, 2)};`,
  ''
].join('\n');

fs.writeFileSync(path.join(__dirname, 'src', 'project-index.js'), indexSource, 'utf8');
console.log(`✅ Wrote src/project-index.js (${indexEntries.length} entries)`);

// Regenerate the sitemap from the catalogue so it can never drift out of
// sync with the pages that actually exist.
const sitemapEntry = (loc, priority, changefreq) => [
  '  <url>',
  `    <loc>https://imrankhalid.me${loc}</loc>`,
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

// Normalize project image paths to root-relative URLs so they work from
// both the home page and nested project detail pages.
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

// Helper function to escape HTML
function escapeHtml(text) {
  const map = {
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#039;'
  };
  return text.replace(/[&<>"']/g, m => map[m]);
}
