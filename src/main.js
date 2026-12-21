import './style.css';
import { projects, domains } from './project-index.js';

/* ---------------------------------------------------------------- helpers */

const escapeHtml = (value) =>
  String(value ?? '').replace(/[&<>"']/g, (char) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[char]
  ));

// Every project in this portfolio is completed. The original delivery status
// is kept as deployment context and is shown on the case-study page.

// Strongest six first, matching the selected-work section, then the rest of
// the catalogue in its authored order.
const PINNED = ['quante', 'transcription', 'as2-gateway', 'gemini-coder', 'brats', 'genfedrepkg'];

const orderedProjects = [
  ...PINNED.map((id) => projects.find((project) => project.id === id)).filter(Boolean),
  ...projects.filter((project) => !PINNED.includes(project.id)),
];

/* -------------------------------------------------------- project index */

const indexList = document.getElementById('project-index');
const countEl = document.getElementById('index-count');
const chipsEl = document.getElementById('domain-chips');

const rowTemplate = (project, position) => {
  const domain = domains[project.domain];
  const label = domain ? domain.label : project.domain;
  const type = (project.type || 'Completed').replace(/^Completed — /, '');

  return `
    <li class="index-row">
      <a href="/projects/${escapeHtml(project.id)}/">
        <span class="index-idx" aria-hidden="true">${String(position + 1).padStart(2, '0')}</span>
        <span class="index-main">
          <span class="index-title">${escapeHtml(project.title)}</span>
          <span class="index-domain">${escapeHtml(label)} · ${escapeHtml(type)}</span>
        </span>
        <span class="index-status" data-state="done">Completed</span>
      </a>
    </li>
  `;
};

function renderIndex(domainId = 'all') {
  if (!indexList) return;

  const filtered = domainId === 'all'
    ? orderedProjects
    : orderedProjects.filter((project) => project.domain === domainId);

  indexList.innerHTML = filtered.length
    ? filtered.map(rowTemplate).join('')
    : '<li class="empty-note">No projects in this discipline yet.</li>';

  if (countEl) {
    countEl.textContent = `${filtered.length} of ${projects.length} completed projects`;
  }
}

function buildChips() {
  if (!chipsEl) return;

  const counts = projects.reduce((acc, project) => {
    acc[project.domain] = (acc[project.domain] || 0) + 1;
    return acc;
  }, {});

  const options = [
    { id: 'all', label: 'All', count: projects.length },
    ...Object.entries(domains)
      .filter(([id]) => counts[id])
      .map(([id, domain]) => ({ id, label: domain.label, count: counts[id] })),
  ];

  chipsEl.innerHTML = options.map((option) => `
    <button type="button" class="chip" data-domain="${escapeHtml(option.id)}"
      aria-pressed="${option.id === 'all'}">
      ${escapeHtml(option.label)}
      <span class="chip-count">${option.count}</span>
    </button>
  `).join('');

  chipsEl.addEventListener('click', (event) => {
    const button = event.target.closest('.chip');
    if (!button) return;

    chipsEl.querySelectorAll('.chip').forEach((chip) => chip.setAttribute('aria-pressed', 'false'));
    button.setAttribute('aria-pressed', 'true');
    renderIndex(button.dataset.domain);
  });
}

// The index is below the fold. Building 48 rows synchronously competes with
// first paint on a throttled phone, so it runs once the browser is idle.
const whenIdle = (fn) => (
  typeof requestIdleCallback === 'function'
    ? requestIdleCallback(fn, { timeout: 400 })
    : setTimeout(fn, 1)
);

if (indexList) {
  whenIdle(() => {
    buildChips();
    renderIndex();
  });
}

/* --------------------------------------------------------------- mobile nav */

const menuButton = document.querySelector('.menu-btn');
const mobileNav = document.getElementById('mobile-nav');

function setMenu(open) {
  if (!menuButton || !mobileNav) return;
  menuButton.setAttribute('aria-expanded', String(open));
  mobileNav.hidden = !open;
}

if (menuButton && mobileNav) {
  menuButton.addEventListener('click', () => {
    setMenu(menuButton.getAttribute('aria-expanded') !== 'true');
  });

  mobileNav.addEventListener('click', (event) => {
    if (event.target.closest('a')) setMenu(false);
  });

  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') setMenu(false);
  });

  window.addEventListener('resize', () => {
    if (window.innerWidth > 900) setMenu(false);
  });
}

/* ------------------------------------------------------------- contact form */

const contactForm = document.getElementById('contact-form');

if (contactForm) {
  const CONTACT_EMAIL = 'mimrankhalid448@gmail.com';
  const CONTACT_ENDPOINT = 'https://formsubmit.co/ajax/mimrankhalid448@gmail.com';
  const statusEl = document.getElementById('contact-status');
  const submitBtn = contactForm.querySelector('button[type="submit"]');

  const showStatus = (message, type) => {
    if (!statusEl) return;
    statusEl.textContent = message;
    statusEl.classList.remove('is-error', 'is-success');
    if (type) statusEl.classList.add(`is-${type}`);
  };

  contactForm.addEventListener('submit', async (event) => {
    event.preventDefault();

    const data = new FormData(contactForm);
    const name = String(data.get('name') || '').trim();
    const email = String(data.get('email') || '').trim();
    const message = String(data.get('message') || '').trim();

    if (!name || !email || !message) {
      showStatus('Please add your name, email and a short description.', 'error');
      const missing = [['name', name], ['email', email], ['message', message]].find(([, value]) => !value);
      const field = missing && contactForm.querySelector(`[name="${missing[0]}"]`);
      if (field) field.focus();
      return;
    }

    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) {
      showStatus('That email address does not look complete — please check it.', 'error');
      contactForm.querySelector('[name="email"]').focus();
      return;
    }

    const originalLabel = submitBtn ? submitBtn.textContent : '';
    if (submitBtn) {
      submitBtn.disabled = true;
      submitBtn.textContent = 'Sending…';
    }
    showStatus('Sending your message…');

    try {
      const response = await fetch(CONTACT_ENDPOINT, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify({
          name,
          email,
          _replyto: email,
          message,
          _subject: `Role inquiry from ${name}`,
          _template: 'table',
          _captcha: 'false',
          _honey: String(data.get('_honey') || ''),
        }),
      });
      const result = await response.json().catch(() => ({}));
      if (!response.ok || String(result.success) !== 'true') {
        throw new Error(result.message || `Send failed (${response.status})`);
      }
      contactForm.reset();
      showStatus('Message sent. I will reply to your email within one working day.', 'success');
    } catch (error) {
      showStatus(`The message could not be sent. Please email me directly at ${CONTACT_EMAIL}.`, 'error');
    } finally {
      if (submitBtn) {
        submitBtn.disabled = false;
        submitBtn.textContent = originalLabel;
      }
    }
  });
}

// Copy-to-clipboard is the fallback for visitors whose device has no mail client.
function initCopyEmail() {
  document.querySelectorAll('.copy-email[data-copy]').forEach((button) => {
    if (!navigator.clipboard) return;
    button.hidden = false;
    button.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(button.dataset.copy);
        button.textContent = 'Copied';
      } catch {
        button.textContent = 'Select above';
      }
      window.setTimeout(() => { button.textContent = 'Copy'; }, 1600);
    });
  });
}

initCopyEmail();
