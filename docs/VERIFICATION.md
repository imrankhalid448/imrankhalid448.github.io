# Verification record — Imran Khalid portfolio

This file is the audit trail behind the professional claims on the site and in the
three generated documents. It exists because `src/profile-data.js` marks self-reported
figures instead of presenting them as measured evidence.

Regenerate everything with `npm run build`. Documents are built by
`scripts/build-docs.mjs` from `src/profile-data.js` (professional record) and
`src/project-data.js` + `src/project-meta.js` (project inventory and classification).

## 1. Professional facts — verified as supplied

| Fact | Value | Source |
| --- | --- | --- |
| Full name | Imran Khalid | Supplied |
| Professional headline | AI/ML Engineer \| Generative AI, LLMs, RAG, Computer Vision & MLOps | Supplied |
| Current employer | QIntellect Technologies | Supplied |
| Current position | AI & Machine Learning Team Lead | Supplied |
| Employment tenure | QIntellect Technologies, Full-time, Feb 2025 – Present (1 yr 11 mos) | Supplied (LinkedIn profile) |
| Previous employer | iAXON, Rahim Yar Khan District, Punjab, Pakistan, Full-time · On-site (Dec 2022 – Feb 2025, 2 yrs 3 mos) | Supplied (LinkedIn profile) |
| Previous employer | Alasrah Tech, Rahim Yar Khan District, Punjab, Pakistan, Part-time, Web Developer (Jan 2022 – Nov 2022, 11 mos) | Supplied (LinkedIn profile) |
| Location | Rahim Yar Khan, Punjab, Pakistan | Supplied |
| Phone | +92-300-6782867 | Supplied |
| Email | mimrankhalid448@gmail.com | Supplied |
| Degree | Bachelor of Computer Science | Supplied |
| University | The Islamia University of Bahawalpur (IUB), Rahim Yar Khan Campus | Supplied |
| Degree period | 2022 – 2026 | Supplied |
| Status | Graduated | Supplied |
| CGPA | 3.63 / 4.00 | Supplied (corrected from 3.55) |
| Academic achievement | A+ in Artificial Intelligence and Data Science courses | Supplied |
| Relocation | Open to Iselin, New Jersey | Supplied |

The employment dates and titles are the ones on the author's LinkedIn profile. The roles
do not overlap each other. The Alasrah Tech role (part-time) and the early part of
QIntellect fall inside the IUB degree period. No explanation for the overlaps is invented;
the dates are published as supplied.

## 2. Claims requiring supporting evidence

Preserved in the CV because the author supplied them. Not presented anywhere else as
measured evidence, and listed here so a reviewer knows what to ask for.

| Claim | Basis |
| --- | --- |
| 4+ years of software development experience (Jan 2022–present) | Employment history supplied by the author |
| 4 years specialising in AI/ML engineering (Dec 2022–present) | Employment history supplied by the author |
| 40+ ML/DL models deployed at iAXON | Self-reported; no model inventory supplied |
| 40% latency reduction from real-time inference pipelines | Self-reported; no benchmark record supplied |
| 15–20% model performance improvement | Self-reported; no before/after evaluation supplied |
| 99.9% uptime maintained | Self-reported; no monitoring export supplied |
| 15% reduction in deployment failures | Self-reported; no CI/CD metrics supplied |
| 20% website performance improvement at Alasrah Tech | Self-reported; no Lighthouse/WebPageTest record supplied |
| 5+ web applications delivered at Alasrah Tech | Self-reported |
| 88% child voice detection accuracy | Self-reported evaluation on the author's own held-out split |
| 85% handwritten text recognition accuracy | Self-reported character accuracy on annotated samples |
| 93% Alzheimer's detection accuracy | Self-reported on a public MRI dataset |
| 95% AI Daily Planner prediction accuracy | Self-reported; no evaluation record supplied |

## 3. Claims withheld from the site and the documents

`src/claims-audit.js` drops business-outcome assertions that have no artefact behind
them. They remain in the source data; they are not rendered. Examples: "state-of-the-art
performance on the BraTS leaderboard", "1000+ hours of audio with 80% cost reduction",
interview rates, moderation-load and productivity percentages, `$2.6B` cost figures.
`filterProse()` applies the same filter to visible prose, page metadata and generated
PDFs so the site and the documents cannot disagree.

## 4. Scrybix attribution

Scrybix is a multi-person product. Four pages carry an explicit "My contribution"
section stating what the author built (speech pipeline, GPU test harness, AI and
platform layer) and that the front end, brand and commercial operation belong to other
contributors. Pages: `scrybix-architecture`, `scrybix-final`, `scrybix-testing`,
`transcription`.

## 5. Project classification

All 55 catalogue entries are complete builds. Each records, separately:

- **Completion** — always `Completed`.
- **Project type** — one of Production System, Enterprise Solution, AI/ML Application,
  Full-Stack Application, Functional Prototype, Research Project, Proof of Concept,
  Engineering Foundation.
- **Deployment** — derived from the delivered status; completion never implies
  commercial deployment.
- **Code availability** — public repository link where one exists, otherwise
  private/employer-owned.
- **Validation basis** — how correctness was established, in the author's own words.

The catalogue is 55 entries: 48 engineering case studies and 7 **summary records**.
The seven summary records (Biomedical RAG Chatbot, TB Research Chatbot, Restaurant AI
Chatbot, Multilingual Content Automation, Azerbaijani Transcription System, Kidney Disease
Detection, AI Poultry Farm Monitoring) are named in the CV but have no source code,
architecture, screenshots or evaluation report available. Their pages carry the CV
wording and the technologies the CV names, and omit every section that would require
unsupplied material — no architecture diagram, methodology, metrics or deployment claim.
The distinction is structural: `record: true` in `src/project-records.js` makes the
generator skip those sections entirely.

Supply the missing material for any of them and the page becomes a full case study by
removing that flag. See `docs/EVIDENCE_INVENTORY.md`.

## 6. Research

IM-QUANTUM, DPTARA and GenFedRepKG are presented with objectives, focus areas and
stated limitations. No publication, peer review, clinical validation or benchmark
result is claimed. GenFedRepKG is marked ongoing; the other two are marked completed
research.

## 7. Known limitations

- **Scrybix.ai reachability.** The production URL does not resolve from the audit
  machine (DNS timeout). Case studies say "live at scrybix.ai", which matches the
  author's record; it could not be independently confirmed here.
- **Single public repository.** `github.com/QIntellect-Technologies/QuantEye-ForknKnives`
  is the only externally verifiable source artefact. Most project code is client- or
  employer-owned and private, which is stated on each page.
- **No third-party testimonials, client logos, awards or screenshots** were added,
  because none were supplied.
- **No credential IDs or verification URLs** for the five certifications: none were
  supplied, so the fields stay `null` rather than being invented.
- **Generative AI case-study depth.** Two GenAI-adjacent projects have full case studies
  (Gemini Code Assistant, AI Transcription & Diarization) against six generative-AI
  projects on the CV; the remaining five are summary records. Converting them requires
  source material — see `docs/EVIDENCE_INVENTORY.md` for exactly what is missing.
- **No genuine application screenshots.** Every image on the site is an SVG cover or a
  derived component map. No screenshot of any project exists in this workspace, and
  generated artwork is never labelled as one.
