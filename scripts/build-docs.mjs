// Build the three professional documents and the online résumé.
//
// Every fact comes from src/profile-data.js (professional record) and
// src/project-data.js + src/project-meta.js (project inventory and honest
// classification). Nothing is typed twice, so the CV, the ATS résumé, the
// engineering portfolio and resume.html cannot drift apart.
//
// Run: npm run docs   (also runs automatically in `npm run build`)

import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { dirname } from 'path';
import puppeteer from 'puppeteer';

import { PROFILE, documents } from '../src/profile-data.js';
import { projects, domains } from '../src/project-data.js';
import { metaOf, deploymentOf, codeAccessOf, COMPLETION } from '../src/project-meta.js';
import { filterProse } from '../src/claims-audit.js';

const __dirname = dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, '..');
const publicDir = path.join(root, 'public');

/* ------------------------------------------------------------------ utils */

const esc = (value) =>
  String(value ?? '').replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  }[c]));

const bullets = (items = []) =>
  items.length ? `<ul class="bullets">${items.map((i) => `<li>${esc(i)}</li>`).join('')}</ul>` : '';

const shortName = (project) => project.title;

// Projects named in the CV, resolved against the catalogue where a case study
// exists so the CV can carry the documented stack instead of a guess.
const catalogueById = new Map(projects.map((p) => [p.id, p]));

const cvProjectEntries = PROFILE.cvProjects.map((entry) => {
  const id = entry.siteUrl ? entry.siteUrl.replace(/^\/projects\//, '').replace(/\/$/, '') : null;
  const catalogue = id ? catalogueById.get(id) : null;
  return {
    ...entry,
    stack: catalogue?.tech?.length ? catalogue.tech.slice(0, 6).join(' · ') : entry.stack,
    status: catalogue ? metaOf(catalogue).type : 'Completed',
    caseStudy: entry.siteUrl,
  };
});

const highlightEntries = PROFILE.catalogueHighlights
  .map((id) => catalogueById.get(id))
  .filter(Boolean)
  .map((project) => ({
    title: shortName(project),
    subtitle: domains[project.domain]?.label || project.domain,
    description: filterProse(project.overview),
    stack: (project.tech || []).slice(0, 6).join(' · '),
    status: metaOf(project).type,
    caseStudy: `/projects/${project.id}/`,
  }));

// Domain order for the engineering portfolio: AI-first, then platform, then
// foundations — the reading order a hiring manager expects.
const DOMAIN_ORDER = [
  'nlp',
  'speech',
  'cv',
  'medical',
  'predictive',
  'agents',
  'autonomous',
  'enterprise',
  'product',
  'foundations',
];

const DOMAIN_TITLES = {
  nlp: 'Generative AI, LLM & Knowledge Retrieval',
  speech: 'Speech & Audio Processing',
  cv: 'Computer Vision',
  medical: 'Healthcare & Biomedical AI',
  predictive: 'Predictive Analytics',
  agents: 'AI Agents & Intelligent Automation',
  autonomous: 'Autonomous & Spatial Systems',
  enterprise: 'Enterprise Software & EDI Integration',
  product: 'Full-Stack Product Engineering',
  foundations: 'Engineering Foundations & Research Practice',
};

const groupedProjects = DOMAIN_ORDER
  .map((domainId) => ({
    id: domainId,
    title: DOMAIN_TITLES[domainId] || domains[domainId]?.label || domainId,
    label: domains[domainId]?.label || domainId,
    projects: projects.filter((p) => p.domain === domainId),
  }))
  .filter((group) => group.projects.length);

/* -------------------------------------------------------------- documents */

const contactLine = () =>
  [
    PROFILE.contact.location,
    PROFILE.contact.displayPhone,
    PROFILE.contact.email,
    PROFILE.contact.websiteLabel,
    PROFILE.contact.githubLabel,
    PROFILE.contact.linkedinLabel,
  ].join('  |  ');

const baseStyles = `
  :root { --ink:#14161a; --muted:#5b6068; --line:#d7d2c8; --accent:#8a5a1c; }
  * { box-sizing: border-box; }
  html, body { margin:0; padding:0; }
  body {
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    font-size: 9.6pt; line-height: 1.42; color: var(--ink);
    -webkit-print-color-adjust: exact; print-color-adjust: exact;
  }
  a { color: var(--ink); text-decoration: none; }
  h1 { font-size: 22pt; line-height: 1.05; margin: 0 0 3pt; letter-spacing: -0.02em; }
  h2 {
    font-size: 9.2pt; text-transform: uppercase; letter-spacing: 0.02em;
    color: var(--accent); margin: 13pt 0 5pt; padding-bottom: 2.5pt;
    border-bottom: 1px solid var(--line); break-after: avoid;
  }
  h3 { font-size: 10.2pt; margin: 0; }
  p { margin: 0 0 4pt; }
  ul { margin: 0; padding-left: 12pt; }
  li { margin-bottom: 1.5pt; }
  .headline { font-size: 10.6pt; font-weight: 600; margin: 0 0 4pt; }
  .contact { font-size: 8.4pt; color: var(--muted); margin: 0; }
  .contact a { color: var(--muted); }
  .rule { border-bottom: 1.6pt solid var(--ink); padding-bottom: 6pt; margin-bottom: 4pt; }
  .entry { margin-bottom: 8pt; break-inside: avoid; }
  .entry-head { display: flex; justify-content: space-between; gap: 10pt; align-items: baseline; }
  .entry-org { color: var(--muted); font-size: 9pt; }
  .entry-period { font-size: 8.4pt; color: var(--muted); white-space: nowrap; }
  .tag { font-size: 7.6pt; letter-spacing: 0.06em; text-transform: uppercase; color: var(--muted); }
  .stack { font-size: 8.4pt; color: var(--muted); }
  .skip { break-inside: avoid; }
  .mono { font-family: "Consolas", "Courier New", monospace; }
`;

const docShell = (title, styles, body) => `<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>${esc(title)}</title>
<style>${baseStyles}${styles}</style></head>
<body>${body}</body></html>`;

/* ------------------------------------------------ A. three-page CV */

function buildCv() {
  const e = PROFILE.education;

  // Condensed skill view: six scannable rows instead of the nine-group
  // taxonomy the site and portfolio use. Same skills, shorter column.
  const skills = PROFILE.cvSkills.map((group) => `
    <div class="skill-row skip">
      <p class="skill-cat">${esc(group.category)}</p>
      <p class="skill-items">${esc(group.items.join(', '))}</p>
    </div>`).join('');

  const experience = PROFILE.employment.map((job) => {
    const shown = job.cvBullets || job.responsibilities;
    return `
    <div class="entry">
      <div class="entry-head">
        <div>
          <h3>${esc(job.position)} · <span class="org">${esc(job.employer)}</span></h3>
          <p class="entry-org">${esc(job.location)}${job.employmentType ? ` · ${esc(job.employmentType)}` : ''}</p>
        </div>
        <span class="entry-period">${esc(job.period)}${job.duration ? ` · ${esc(job.duration)}` : ''}</span>
      </div>
      ${bullets(shown)}
    </div>`;
  }).join('');

  // Every CV project, grouped by the domain the author filed it under, rendered
  // as a real entry: title, one-line scope, stack and the supplied description.
  const projectGroups = [];
  for (const entry of cvProjectEntries) {
    let group = projectGroups.find((g) => g.title === entry.group);
    if (!group) {
      group = { title: entry.group, items: [] };
      projectGroups.push(group);
    }
    group.items.push(entry);
  }

  const featured = projectGroups.map((group) => `
    <p class="proj-group">${esc(group.title)}</p>
    ${group.items.map((project) => `
      <div class="proj-item skip">
        <p class="proj-title">${esc(project.title)}${project.subtitle ? ` <span class="proj-sub">— ${esc(project.subtitle)}</span>` : ''}</p>
        <p class="proj-desc">${esc(project.description)}</p>
        <p class="proj-stack">${esc(project.stack)}</p>
      </div>`).join('')}`).join('');

  const alsoDelivered = highlightEntries.map((p) => esc(p.title)).join(' · ');

  const research = PROFILE.research
    .map((item) => `<p class="compact"><strong>${esc(item.title)}</strong> — ${esc(item.subtitle)} · ${esc(item.status)}. Focus: ${esc(item.explored.join(', '))}.</p>`)
    .join('');

  const certs = PROFILE.certifications
    .map((c) => `${esc(c.name)} (${esc(c.issuer)})`)
    .join(' · ');

  return docShell('Imran Khalid - Curriculum Vitae', `
    @page { size: A4; margin: 11mm 14mm; }
    body { font-size: 9.5pt; line-height: 1.4; }
    h1 { font-size: 19pt; }
    h2 { margin: 8pt 0 4pt; font-size: 8.7pt; }
    h3 { font-size: 9.9pt; }
    .org { font-weight: 500; color: var(--muted); }
    .entry { margin-bottom: 5.5pt; }
    .entry-org { margin: 0; font-size: 8.4pt; }
    .bullets li { margin-bottom: 1pt; }
    .skills-block { break-inside: avoid; }
    .skill-row { display: grid; grid-template-columns: 40mm 1fr; gap: 4pt; margin-bottom: 1.5pt; break-inside: avoid; }
    .skill-cat { font-size: 8.2pt; font-weight: 600; margin: 0; }
    .skill-items { font-size: 8.2pt; margin: 0; color: #2a2e34; }
    .proj-group { font-size: 8.3pt; font-weight: 600; letter-spacing: 0.05em; text-transform: uppercase; color: var(--accent); margin: 7pt 0 2.5pt; break-after: avoid; }
    .proj-item { margin-bottom: 5.5pt; }
    .proj-title { font-size: 9.7pt; font-weight: 600; margin: 0; }
    .proj-sub { font-weight: 400; color: var(--muted); }
    .proj-desc { margin: 1pt 0 1pt; }
    .proj-stack { font-size: 8.2pt; color: var(--muted); margin: 0; }
    .also { font-size: 8.3pt; margin: 6pt 0 0; color: #2a2e34; break-inside: avoid; }
    .compact { font-size: 8.4pt; margin: 0 0 2pt; }
    .footnote-note { font-size: 7.3pt; color: var(--muted); margin: 4pt 0 0; border-top: 1px solid var(--line); padding-top: 2.5pt; break-inside: avoid; }
  `, `
    <header class="rule">
      <h1>${esc(PROFILE.name)}</h1>
      <p class="headline">${esc(PROFILE.professionalHeadline)}</p>
      <p class="contact">${esc(PROFILE.contact.location)}  |  ${esc(PROFILE.contact.displayPhone)}  |  <a href="mailto:${PROFILE.contact.email}">${esc(PROFILE.contact.email)}</a></p>
      <p class="contact"><a href="${PROFILE.contact.website}">${esc(PROFILE.contact.websiteLabel)}</a>  |  <a href="${PROFILE.contact.github}">${esc(PROFILE.contact.githubLabel)}</a>  |  <a href="${PROFILE.contact.linkedin}">${esc(PROFILE.contact.linkedinLabel)}</a>  |  ${esc(PROFILE.contact.relocationNote)}</p>
    </header>

    <h2>Profile</h2>
    <p>${esc(PROFILE.cvSummary)}</p>

    <h2>Experience</h2>
    ${experience}

    <h2>Selected projects</h2>
    ${featured}
    <p class="also"><strong>Also delivered:</strong> ${alsoDelivered}</p>

    <h2>Technical skills</h2>
    <div class="skills-block">${skills}</div>

    <h2>Education</h2>
    <p class="compact"><strong>${esc(e.degree)}</strong> — ${esc(e.university)}, ${esc(e.campus)} · ${esc(e.period)} · ${esc(e.status)}, CGPA ${esc(e.cgpa)} · ${esc(e.achievement)}</p>
    <p class="compact">${esc(PROFILE.fsc.degree)} — ${esc(PROFILE.fsc.institution)} · ${esc(PROFILE.fsc.period)}</p>

    <h2>Certifications</h2>
    <p class="compact">${certs}</p>

    <h2>Research</h2>
    ${research}
    <p class="also">No publication, peer review or clinical validation is claimed for any research entry.</p>

    <p class="footnote-note">Performance and scale figures in this CV (latency, uptime, deployment-failure and model-count numbers) are self-reported by the author. Every claim, its status and the evidence that would settle it are recorded in docs/CLAIM_VERIFICATION_MATRIX.md. Full case studies: <a href="https://imrankhalid.me/#work">imrankhalid.me/#work</a>.</p>
  `);
}

/* --------------------------------------------------- B. ATS résumé */

function buildAts() {
  const e = PROFILE.education;

  // ATS parsers read plain text: single column, no tables, no icons,
  // standard section names, one bullet per line.
  const skills = PROFILE.technicalSkills
    .map((group) => `${group.category}: ${group.items.join(', ')}`)
    .map((line) => `<p class="skill">${esc(line)}</p>`)
    .join('');

  const experience = PROFILE.employment.map((job) => `
    <div class="entry">
      <p class="job">${esc(job.position)} | ${esc(job.employer)} | ${esc(job.location)} | ${esc(job.period)}${job.duration ? ` (${esc(job.duration)})` : ''}</p>
      ${bullets(job.responsibilities)}
    </div>`).join('');

  const keyProjects = cvProjectEntries.slice(0, 10).map((project) => `
    <p class="proj"><strong>${esc(project.title)}</strong> — ${esc(project.description)} <em>${esc(project.stack)}</em></p>`).join('');

  const otherProjects = cvProjectEntries.slice(10)
    .map((p) => esc(p.title))
    .concat(highlightEntries.slice(0, 6).map((p) => esc(p.title)))
    .join(' · ');

  const certs = PROFILE.certifications.map((c) => `<li>${esc(c.name)} — ${esc(c.issuer)}</li>`).join('');

  return docShell('Imran Khalid - Resume (ATS)', `
    @page { size: A4; margin: 12mm 13mm; }
    .skill { font-size: 8.6pt; margin: 0 0 2pt; }
    .job { font-weight: 600; font-size: 9.4pt; margin: 0 0 2pt; }
    .proj { font-size: 8.9pt; margin: 0 0 3pt; }
    .proj em { color: #5b6068; font-style: normal; }
  `, `
    <header class="rule">
      <h1>${esc(PROFILE.name)}</h1>
      <p class="headline">${esc(PROFILE.title)} — Generative AI · LLMs · RAG · Computer Vision · MLOps</p>
      <p class="contact">${esc(PROFILE.contact.location)} | ${esc(PROFILE.contact.displayPhone)} | <a href="mailto:${PROFILE.contact.email}">${esc(PROFILE.contact.email)}</a></p>
      <p class="contact"><a href="${PROFILE.contact.linkedin}">${esc(PROFILE.contact.linkedinLabel)}</a> | <a href="${PROFILE.contact.github}">${esc(PROFILE.contact.githubLabel)}</a> | <a href="${PROFILE.contact.website}">${esc(PROFILE.contact.websiteLabel)}</a> | ${esc(PROFILE.contact.relocationNote)}</p>
    </header>

    <h2>Professional Summary</h2>
    <p>${esc(PROFILE.cvSummary)}</p>

    <h2>Core Skills</h2>
    ${skills}

    <h2>Professional Experience</h2>
    ${experience}

    <p class="skill">Performance figures under Professional Experience are self-reported by the author; no
      monitoring export or benchmark record was supplied.</p>

    <h2>Selected Projects</h2>
    ${keyProjects}

    <h2>Additional Projects</h2>
    <p class="skill">${otherProjects}</p>

    <h2>Education</h2>
    <p class="job">${esc(e.degree)} | ${esc(e.university)}, ${esc(e.campus)} | ${esc(e.period)}</p>
    <p class="skill">${esc(e.status)} · CGPA ${esc(e.cgpa)} · ${esc(e.achievement)}</p>
    <p class="skill">${esc(PROFILE.fsc.degree)} | ${esc(PROFILE.fsc.institution)} | ${esc(PROFILE.fsc.period)}</p>

    <h2>Certifications</h2>
    <ul class="bullets">${certs}</ul>

    <h2>Research</h2>
    <ul class="bullets">
      ${PROFILE.research.map((r) => `<li><strong>${esc(r.title)}</strong> — ${esc(r.subtitle)} (${esc(r.status)})</li>`).join('')}
    </ul>
  `);
}

/* -------------------------------------- C. engineering portfolio dossier */

function buildPortfolio() {
  const cover = `
    <section class="cover">
      <p class="cover-kicker">Engineering dossier</p>
      <h1 class="cover-name">${esc(PROFILE.name)}</h1>
      <p class="cover-title">${esc(PROFILE.professionalHeadline)}</p>
      <p class="cover-lead">${esc(PROFILE.currentPosition)} at ${esc(PROFILE.currentEmployer)}</p>
      <p class="cover-summary">${esc(PROFILE.professionalSummary).replace(/\n\n/g, '</p><p class="cover-summary">')}</p>
      <dl class="cover-facts">
        <div><dt>Case studies</dt><dd>${projects.filter((p) => !p.record).length} documented builds</dd></div>
        <div><dt>Summary records</dt><dd>${projects.filter((p) => p.record).length} CV-only projects</dd></div>
        <div><dt>Technical domains</dt><dd>${groupedProjects.length}</dd></div>
        <div><dt>Education</dt><dd>${esc(PROFILE.education.degree)} · ${esc(PROFILE.education.cgpa)}</dd></div>
        <div><dt>Contact</dt><dd>${esc(PROFILE.contact.email)}</dd></div>
        <div><dt>Portfolio</dt><dd>${esc(PROFILE.contact.websiteLabel)}</dd></div>
      </dl>
      <p class="cover-note">Every entry states its completion status, project type, deployment scope and code availability separately. Completion never implies commercial deployment, and no measurement appears here without a stated validation basis.</p>
    </section>`;

  const toc = `
    <section class="toc">
      <h2>Contents</h2>
      <ol>
        ${groupedProjects.map((group) => `
          <li><a href="#${esc(group.id)}">${esc(group.title)}</a> <span class="toc-count">${group.projects.length} projects</span></li>`).join('')}
        <li><a href="#research">Research &amp; innovation</a> <span class="toc-count">3 programmes</span></li>
        <li><a href="#record">Education, certifications &amp; contact</a></li>
      </ol>
    </section>`;

  const sections = groupedProjects.map((group) => `
    <section class="domain" id="${esc(group.id)}">
      <h2>${esc(group.title)}</h2>
      <p class="domain-note">${group.projects.length} documented ${group.projects.length === 1 ? 'project' : 'projects'} · ${esc(group.label)}</p>
      ${group.projects.map((project) => {
        const meta = metaOf(project);
        const code = codeAccessOf(project);
        return `
        <article class="proj">
          <div class="proj-head">
            <h3>${esc(project.title)}</h3>
            <span class="tag">${esc(meta.type.replace(/^Completed — /, ''))}</span>
          </div>
          <p>${esc(filterProse(project.overview))}</p>
          ${project.record ? '<p class="contrib"><strong>Summary record.</strong> Named in the professional CV; no source, architecture or evaluation report was available, so none is asserted.</p>' : ''}
          ${meta.contribution ? `<p class="contrib"><strong>Contribution.</strong> ${esc(meta.contribution)}</p>` : ''}
          <p class="stack"><strong>Stack.</strong> ${esc((project.tech || []).join(' · '))}</p>
          ${project.architecture?.components?.length ? `<p class="stack"><strong>Architecture.</strong> ${esc(project.architecture.components.slice(0, 5).map((c) => c.name).join(' → '))}</p>` : ''}
          <p class="facts">
            <span>Completion: ${esc(COMPLETION)}</span>
            <span>Deployment: ${esc(deploymentOf(project))}</span>
            <span>Code: ${esc(code.label)}</span>
          </p>
          <p class="stack validation"><strong>Validation.</strong> ${esc(meta.validation)}</p>
        </article>`;
      }).join('')}
    </section>`).join('');

  const research = `
    <section class="domain" id="research">
      <h2>Research &amp; innovation</h2>
      ${PROFILE.research.map((item) => `
        <article class="proj">
          <div class="proj-head">
            <h3>${esc(item.title)} — ${esc(item.subtitle)}</h3>
            <span class="tag">${esc(item.status)}</span>
          </div>
          <p>${esc(item.description)}</p>
          <p class="stack"><strong>Focus.</strong> ${esc(item.explored.join(' · '))}</p>
          <p class="stack validation"><strong>Limitations.</strong> ${esc(item.limitations)}</p>
        </article>`).join('')}
      <p class="stack validation">No publication, peer review or clinical validation is claimed for any research entry.</p>
    </section>`;

  // Every CV project now has a page in the catalogue, so there is no separate
  // appendix: summary records are rendered in their domain like any other entry
  // and labelled on the page itself.
  const record = `
    <section class="domain" id="record">
      <h2>Education, certifications &amp; contact</h2>
      <div class="record-grid">
      <article class="proj">
        <h3>${esc(PROFILE.education.degree)}</h3>
        <p>${esc(PROFILE.education.university)}, ${esc(PROFILE.education.campus)} · ${esc(PROFILE.education.period)} · ${esc(PROFILE.education.status)} · CGPA ${esc(PROFILE.education.cgpa)} · ${esc(PROFILE.education.achievement)}</p>
        <p class="stack">${esc(PROFILE.fsc.degree)} — ${esc(PROFILE.fsc.institution)} · ${esc(PROFILE.fsc.period)}</p>
      </article>
      <article class="proj">
        <h3>Certifications</h3>
        <ul class="bullets">${PROFILE.certifications.map((c) => `<li>${esc(c.name)} — ${esc(c.issuer)}</li>`).join('')}</ul>
      </article>
      <article class="proj">
        <h3>Contact</h3>
        <p>${esc(PROFILE.contact.email)} · ${esc(PROFILE.contact.displayPhone)} · ${esc(PROFILE.contact.location)}</p>
        <p class="stack">Portfolio <a href="${PROFILE.contact.website}">${esc(PROFILE.contact.websiteLabel)}</a> · GitHub <a href="${PROFILE.contact.github}">${esc(PROFILE.contact.githubLabel)}</a> · LinkedIn <a href="${PROFILE.contact.linkedin}">${esc(PROFILE.contact.linkedinLabel)}</a></p>
      </article>
      </div>
    </section>`;

  return docShell('Imran Khalid - Engineering Portfolio', `
    @page { size: A4; margin: 14mm 15mm; }
    .cover { break-after: page; }
    .cover-kicker { font-size: 8pt; letter-spacing: .22em; text-transform: uppercase; color: var(--accent); margin-bottom: 10pt; }
    .cover-name { font-size: 34pt; margin: 0 0 4pt; }
    .cover-title { font-size: 12pt; font-weight: 600; margin: 0 0 3pt; }
    .cover-lead { font-size: 10pt; color: var(--muted); margin: 0 0 16pt; }
    .cover-summary { font-size: 10pt; line-height: 1.5; max-width: 150mm; }
    .cover-facts { margin: 16pt 0 0; display: grid; grid-template-columns: 1fr 1fr; gap: 6pt 18pt; }
    .cover-facts dt { font-size: 7.6pt; letter-spacing: .12em; text-transform: uppercase; color: var(--muted); }
    .cover-facts dd { margin: 0 0 4pt; font-size: 9.4pt; font-weight: 600; }
    .cover-note { margin-top: 18pt; font-size: 8.4pt; color: var(--muted); border-top: 1px solid var(--line); padding-top: 6pt; max-width: 150mm; }
    .toc { break-after: page; }
    .toc ol { padding-left: 16pt; }
    .toc li { margin-bottom: 4pt; font-size: 10.4pt; }
    .toc-count { font-size: 8.4pt; color: var(--muted); }
    /* Domains flow instead of each forcing a new page: a domain with a single
       project used to leave a page 85% empty. Headings still avoid orphan
       placement at the foot of a page. */
    .domain { margin-top: 12pt; }
    .domain h2 { break-after: avoid; }
    .domain-note { font-size: 8.4pt; color: var(--muted); margin-bottom: 8pt; break-after: avoid; }
    .proj { break-inside: avoid; margin-bottom: 9pt; padding-bottom: 8pt; border-bottom: 1px solid #e8e3d9; }
    .proj-head { display: flex; justify-content: space-between; gap: 10pt; align-items: baseline; }
    .proj h3 { font-size: 10pt; }
    .contrib, .validation { font-size: 8.6pt; color: #3b4048; }
    .facts { display: flex; flex-wrap: wrap; gap: 4pt 14pt; font-size: 8pt; color: var(--muted); margin: 3pt 0; }
    .tag { font-size: 7.4pt; letter-spacing: .06em; text-transform: uppercase; color: var(--accent); white-space: nowrap; }
    /* Closing appendix: two columns so education, certifications and contact
       do not spill into a near-empty final page. */
    #record .record-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0 10mm; }
    #record .record-grid .proj { margin-bottom: 6pt; padding-bottom: 5pt; }
    #record .record-grid .proj:last-child { break-inside: avoid; }
  `, cover + toc + sections + research + record);
}

/* -------------------------------------------------- D. online résumé page */

function buildResumePage() {
  const e = PROFILE.education;

  const skills = PROFILE.technicalSkills.map((group) => `
    <div class="skill-row">
      <p class="skill-cat">${esc(group.category)}</p>
      <p class="skill-items">${esc(group.items.join(' · '))}</p>
    </div>`).join('');

  const experience = PROFILE.employment.map((job) => `
    <div class="job">
      <div class="job-head">
        <span class="job-title">${esc(job.position)} <span class="job-org">— ${esc(job.employer)}, ${esc(job.location)}${job.previous ? ' (Previous employer)' : ''}</span></span>
        <span class="job-period">${esc(job.period)}${job.duration ? ` · ${esc(job.duration)}` : ''}</span>
      </div>
      ${bullets(job.responsibilities)}
    </div>`).join('');

  const cvProjects = cvProjectEntries.map((project) => `
    <div class="project-row">
      <span class="project-name">${esc(project.title)}</span>
      <span>${esc(project.description)}<span class="project-stack">${esc(project.stack)}</span></span>
    </div>`).join('');

  const highlights = highlightEntries.map((project) => `
    <div class="project-row">
      <span class="project-name">${esc(project.title)}</span>
      <span>${esc(project.description)}<span class="project-stack">${esc(project.stack)}</span></span>
    </div>`).join('');

  const downloads = documents.map((doc) => `
    <a class="dl" href="${doc.file}" download>
      <span class="dl-name">${esc(doc.name)}</span>
      <span class="dl-meta">${esc(doc.meta)}</span>
    </a>`).join('');

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>${esc(PROFILE.name)} — Résumé | ${esc(PROFILE.professionalHeadline)}</title>
  <meta name="description" content="${esc(`Résumé of ${PROFILE.name}, ${PROFILE.professionalHeadline}. ${PROFILE.currentPosition} at ${PROFILE.currentEmployer}: production machine learning, LLM and RAG systems, computer vision, speech diarization and enterprise integration.`)}" />
  <meta name="robots" content="index, follow" />
  <link rel="canonical" href="https://imrankhalid.me/resume.html" />
  <link rel="icon" href="/favicon.svg" type="image/svg+xml" />

  <style>
    :root { --ink:#0a0b0c; --paper:#f2efe9; --muted:#6f6a61; --line:#d8d2c6; --amber:#85551a;
      --sans:"Inter Tight",-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
      --serif:"Instrument Serif",Georgia,serif;
      --mono:"JetBrains Mono",ui-monospace,Menlo,Consolas,monospace; }
    *,*::before,*::after { box-sizing:border-box; }
    body { margin:0; padding:2rem 1rem 3rem; background:var(--ink); color:#14161a; font-family:var(--sans); font-size:15px; line-height:1.55; -webkit-font-smoothing:antialiased; }
    .toolbar { max-width:860px; margin:0 auto 1.25rem; display:flex; flex-wrap:wrap; gap:.75rem 1rem; align-items:center; justify-content:space-between; color:var(--paper); font-family:var(--mono); font-size:.7rem; letter-spacing:.08em; text-transform:uppercase; }
    .toolbar a { color:var(--paper); text-decoration:none; border-bottom:1px solid rgba(242,239,233,.25); }
    .toolbar a:hover { color:#d9a561; border-bottom-color:#d9a561; }
    .toolbar-actions { display:flex; flex-wrap:wrap; gap:.75rem; }
    .sheet { max-width:860px; margin:0 auto; background:#fff; padding:clamp(1.5rem,4vw,3rem); box-shadow:0 24px 60px rgba(0,0,0,.35); }
    header.resume-head { border-bottom:2px solid #14161a; padding-bottom:1rem; margin-bottom:1.25rem; }
    h1 { font-family:var(--serif); font-weight:400; font-size:2.6rem; line-height:1; letter-spacing:-.03em; margin:0 0 .35rem; }
    .role { font-size:1rem; font-weight:600; margin:0 0 .5rem; }
    .contact { display:flex; flex-wrap:wrap; gap:.3rem .9rem; font-family:var(--mono); font-size:.72rem; color:var(--muted); }
    .contact a { color:inherit; text-decoration:none; border-bottom:1px solid var(--line); display:inline-block; padding:3px 2px; }
    h2 { font-family:var(--mono); font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; color:var(--amber); margin:1.6rem 0 .7rem; padding-bottom:.35rem; border-bottom:1px solid var(--line); }
    p { margin:0 0 .55rem; }
    .summary { font-size:.95rem; white-space:pre-line; }
    .summary-note { font-size:.8rem; line-height:1.5; color:var(--muted); border-left:2px solid var(--line); padding-left:.7rem; margin:.2rem 0 .9rem; }
    .job { margin-bottom:1rem; break-inside:avoid; }
    .job-head { display:flex; flex-wrap:wrap; justify-content:space-between; gap:.25rem 1rem; align-items:baseline; }
    .job-title { font-weight:600; font-size:.97rem; }
    .job-org { color:var(--muted); font-size:.9rem; }
    .job-period { font-family:var(--mono); font-size:.7rem; color:var(--muted); white-space:nowrap; }
    ul { margin:.35rem 0 0; padding-left:1.1rem; }
    li { margin-bottom:.25rem; font-size:.92rem; }
    .project-row { display:grid; grid-template-columns:12rem 1fr; gap:.35rem 1rem; padding:.45rem 0; border-bottom:1px solid #eee9e0; font-size:.9rem; break-inside:avoid; }
    .project-name { font-weight:600; }
    .project-stack { display:block; font-family:var(--mono); font-size:.7rem; color:var(--muted); margin-top:.15rem; }
    .skills { display:grid; gap:.4rem; font-size:.9rem; }
    .skill-row { display:grid; grid-template-columns:9.5rem 1fr; gap:.5rem; }
    .skill-cat { font-family:var(--mono); font-size:.68rem; letter-spacing:.06em; text-transform:uppercase; color:var(--muted); padding-top:.15rem; margin:0; }
    .skill-items { margin:0; }
    .downloads { display:grid; gap:.5rem; margin-top:.4rem; }
    .dl { display:flex; flex-wrap:wrap; justify-content:space-between; gap:.25rem 1rem; padding:.55rem .7rem; border:1px solid var(--line); text-decoration:none; color:inherit; }
    .dl:hover { border-color:var(--amber); }
    .dl-name { font-weight:600; font-size:.9rem; }
    .dl-meta { font-family:var(--mono); font-size:.68rem; color:var(--muted); }
    .footnote { margin-top:1.5rem; padding-top:.75rem; border-top:1px solid var(--line); font-family:var(--mono); font-size:.66rem; color:var(--muted); }
    .footnote a { color:inherit; }
    @media (max-width:620px) {
      .project-row, .skill-row { grid-template-columns:1fr; gap:.1rem; }
      .skill-cat { padding-top:.4rem; }
    }
    @media print {
      @page { size:A4; margin:11mm; }
      body { padding:0; background:#fff; font-size:9.6pt; line-height:1.38; }
      h2 { margin-top:.7rem; margin-bottom:.28rem; }
      .job { margin-bottom:.55rem; }
      .footnote { margin-top:.7rem; }
      .toolbar, .downloads { display:none; }
      .sheet { max-width:none; padding:0; box-shadow:none; }
      h1 { font-size:24pt; }
    }
  </style>
</head>
<body>
  <div class="toolbar">
    <a href="/">← Back to portfolio</a>
    <span class="toolbar-actions">
      <a href="/resume.pdf" download>Professional CV</a>
      <a href="/resume-ats.pdf" download>ATS résumé</a>
    </span>
  </div>

  <main class="sheet">
    <header class="resume-head">
      <h1>${esc(PROFILE.name)}</h1>
      <p class="role">${esc(PROFILE.professionalHeadline)}</p>
      <p class="contact">
        <span>${esc(PROFILE.currentPosition)}, ${esc(PROFILE.currentEmployer)}</span>
        <span>${esc(PROFILE.contact.location)} (${esc(PROFILE.contact.timezone)}) · ${esc(PROFILE.contact.relocationNote)}</span>
        <a href="mailto:${PROFILE.contact.email}">${esc(PROFILE.contact.email)}</a>
        <a href="tel:+923006782867">${esc(PROFILE.contact.displayPhone)}</a>
        <a href="${PROFILE.contact.github}">${esc(PROFILE.contact.githubLabel)}</a>
        <a href="${PROFILE.contact.linkedin}">${esc(PROFILE.contact.linkedinLabel)}</a>
        <a href="${PROFILE.contact.website}">${esc(PROFILE.contact.websiteLabel)}</a>
      </p>
    </header>

    <h2>Profile</h2>
    <p class="summary">${esc(PROFILE.cvSummary)}</p>

    <h2>Experience</h2>
    ${experience}

    <p class="summary-note">Performance figures in the experience section are self-reported by the author. The status
      and required evidence for each claim are recorded in the claim verification matrix in the repository docs.</p>

    <h2>Projects — Generative AI &amp; Computer Vision</h2>
    ${cvProjects}

    <h2>Additional documented projects</h2>
    ${highlights}

    <h2>Technical skills</h2>
    <div class="skills">${skills}</div>

    <h2>Research &amp; innovation</h2>
    ${PROFILE.research.map((r) => `<p><strong>${esc(r.title)}</strong> — ${esc(r.subtitle)}. <em>${esc(r.status)}.</em> ${esc(r.description)}</p>`).join('')}

    <h2>Education</h2>
    <div class="job">
      <div class="job-head">
        <span class="job-title">${esc(e.degree)} <span class="job-org">— ${esc(e.university)}, ${esc(e.campus)}</span></span>
        <span class="job-period">${esc(e.period)}</span>
      </div>
      <ul>
        <li>${esc(e.status)} · CGPA ${esc(e.cgpa)}</li>
        <li>${esc(e.achievement)}</li>
      </ul>
    </div>
    <div class="job">
      <div class="job-head">
        <span class="job-title">${esc(PROFILE.fsc.degree)} <span class="job-org">— ${esc(PROFILE.fsc.institution)}</span></span>
        <span class="job-period">${esc(PROFILE.fsc.period)}</span>
      </div>
    </div>

    <h2>Certifications</h2>
    <ul>${PROFILE.certifications.map((c) => `<li>${esc(c.name)} — ${esc(c.issuer)}</li>`).join('')}</ul>

    <h2>Professional documents</h2>
    <div class="downloads">${downloads}</div>

    <p class="footnote">Full case studies, architecture notes and project classifications: <a href="https://imrankhalid.me/#work">imrankhalid.me/#work</a>. Figures requiring supporting evidence are recorded in the verification report rather than asserted here.</p>
  </main>
</body>
</html>`;
}

/* --------------------------------------------------------------- pipeline */

// Puppeteer's bundled download is not always present on a developer machine.
// Fall back to an installed Chrome, then Edge, so `npm run docs` works on a
// normal Windows/macOS/Linux desktop without a 150 MB download.
function resolveChrome() {
  const candidates = [
    process.env.PUPPETEER_EXECUTABLE_PATH,
    process.env.CHROME_PATH,
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    'C:/Program Files/Microsoft/Edge/Application/msedge.exe',
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
  ].filter(Boolean);

  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      console.log(`  using browser: ${candidate}`);
      return { executablePath: candidate };
    }
  }
  return {}; // let puppeteer resolve its own download
}

async function renderPdf(browser, html, outFile, label) {
  const page = await browser.newPage();
  await page.setContent(html, { waitUntil: 'load' });
  // Give layout a beat to settle so measured page boxes are final.
  await page.evaluate(() => document.fonts?.ready);

  // `npm run docs -- --preview` also screenshots the document body so the
  // layout can be inspected without a PDF rasteriser.
  if (process.argv.includes('--preview')) {
    const shotDir = path.join(root, '.audit', 'docs');
    fs.mkdirSync(shotDir, { recursive: true });
    await page.setViewport({ width: 794, height: 1123 });
    await page.screenshot({
      path: path.join(shotDir, `${path.basename(outFile, '.pdf')}.png`),
      fullPage: true,
    });
    console.log(`  preview: .audit/docs/${path.basename(outFile, '.pdf')}.png`);
  }

  await page.pdf({
    path: outFile,
    format: 'A4',
    printBackground: true,
    displayHeaderFooter: true,
    headerTemplate: '<div></div>',
    footerTemplate:
      '<div style="width:100%;font-size:7pt;color:#7a7570;padding:0 14mm;font-family:Arial,sans-serif;display:flex;justify-content:space-between;">'
      + `<span>${esc(PROFILE.name)} — ${esc(label)}</span>`
      + '<span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>',
    margin: { top: '13mm', bottom: '15mm', left: '0mm', right: '0mm' },
  });
  const pages = await page.evaluate(() => document.querySelectorAll('section, article').length);
  await page.close();
  return pages;
}

async function main() {
  fs.mkdirSync(publicDir, { recursive: true });

  // The online résumé is generated, not hand-maintained.
  const resumeHtml = buildResumePage();
  fs.writeFileSync(path.join(root, 'resume.html'), resumeHtml, 'utf8');
  console.log('✓ resume.html written from profile data');

  const browser = await puppeteer.launch({ headless: true, args: ['--no-sandbox'], ...resolveChrome() });

  const jobs = [
    { html: buildCv(), file: 'resume.pdf', label: 'Curriculum Vitae' },
    { html: buildAts(), file: 'resume-ats.pdf', label: 'ATS Résumé' },
    { html: buildPortfolio(), file: 'engineering-portfolio.pdf', label: 'Engineering Portfolio' },
  ];

  for (const job of jobs) {
    const outFile = path.join(publicDir, job.file);
    await renderPdf(browser, job.html, outFile, job.label);
    const { size } = fs.statSync(outFile);
    console.log(`✓ ${job.file} — ${(size / 1024).toFixed(0)} kB`);
  }

  await browser.close();
  console.log('\n✅ Documents built from src/profile-data.js');
}

main().catch((error) => {
  console.error('Document build failed:', error);
  process.exit(1);
});
