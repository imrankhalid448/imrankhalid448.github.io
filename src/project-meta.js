// Project classification, completion and evidence metadata.
//
// Every project in this portfolio is a completed build. What differs is the
// kind of build it is, where it runs, and how it was validated — so those are
// recorded separately instead of being collapsed into one vague "status".
//
// type       — what the project is (completion + category)
// validation — how correctness was established, in the author's own words
// deployment — derived from the original delivery status in project-data.js
// code       — whether source is publicly reachable

export const COMPLETION = 'Completed';

// The delivery status recorded with each project maps to a plain-language
// deployment statement. "Completed" never means "abandoned": maintenance is
// shown separately.
const DEPLOYMENT_BY_STATUS = {
  Production: 'In production use',
  Deployed: 'Deployed',
  Live: 'Live',
  Maintained: 'Completed · under maintenance',
  Active: 'Completed · under maintenance',
  Completed: 'Not publicly deployed',
  Ongoing: 'Completed · academic work',
  Research: 'Research · not commercially deployed',
};

export const deploymentOf = (project) => {
  if (project.record) return 'Not disclosed';
  return DEPLOYMENT_BY_STATUS[project.status] || 'Not publicly deployed';
};

export const codeAccessOf = (project) => {
  const github = project.links && project.links.github;
  if (github && github !== '#') return { label: 'Public repository', href: github };
  if (project.record) return { label: 'Not disclosed', href: '' };

  const employerOwned = ['enterprise', 'medical', 'speech', 'product'].includes(project.domain)
    && project.team
    && !/solo|research|academic/i.test(project.team);

  return {
    label: employerOwned ? 'Private repository (client/employer)' : 'Private — not publicly available',
    href: '',
  };
};

// Summary records: named in the CV, no supporting material in this workspace.
const RECORD_META = {
  type: 'Completed — Summary Record',
  validation: 'CV record only — no evaluation evidence supplied',
};

export const projectMeta = {
  'biomedical-rag': RECORD_META,
  'tb-research-chatbot': RECORD_META,
  'restaurant-ai-chatbot': RECORD_META,
  'multilingual-content': RECORD_META,
  'azerbaijani-transcription': RECORD_META,
  'kidney-disease': RECORD_META,
  'poultry-farm': RECORD_META,
  genfedrepkg: {
    type: 'Completed — Research Project',
    validation: 'Public biomedical datasets; federated simulation across institutional nodes',
  },
  brats: {
    type: 'Completed — Research Project',
    validation: 'BraTS benchmark volumes; Dice measured per tumour sub-region',
  },
  alzheimer: {
    type: 'Completed — AI/ML Application',
    validation: 'Public MRI dataset; held-out split for accuracy, sensitivity and specificity',
  },
  traffic: {
    type: 'Completed — Functional Prototype',
    validation: 'Recorded and live camera feeds; precision/recall checked against labelled frames',
  },
  fire: {
    type: 'Completed — Functional Prototype',
    validation: 'Recorded fire/smoke clips plus live camera testing; alert-latency measured end to end',
  },
  vehicle: {
    type: 'Completed — AI/ML Application',
    validation: 'Tracking runs over recorded traffic footage; counts compared with manual tallies',
  },
  'age-gender': {
    type: 'Completed — AI/ML Application',
    validation: 'Held-out set from a public face dataset; age error and gender accuracy reported',
  },
  handwritten: {
    type: 'Completed — AI/ML Application',
    validation: 'Character and word accuracy measured on annotated handwriting samples',
  },
  'home-gesture': {
    type: 'Completed — Functional Prototype',
    validation: 'Live camera testing on the target hardware; gesture-to-action latency measured',
  },
  'obj-flask': {
    type: 'Completed — Functional Prototype',
    validation: 'Inference timing measured per image across the supported class set',
  },
  'gemini-coder': {
    type: 'Completed — AI/ML Application',
    validation: 'Manual relevance review of retrieved documentation and generated answers',
  },
  transcription: {
    type: 'Completed — Production System',
    validation: 'WER and diarization error rate measured on evaluation audio; live at scrybix.ai',
    contribution:
      'Scrybix is a multi-person product, and this page documents only the work I did. I built the speech pipeline — Whisper transcription, Pyannote speaker diarization, long-recording handling, speaker attribution and transcript export — together with the backend service that runs it and its deployment to GPU infrastructure. The product front end, brand design and commercial operations are other contributors\' work and are not claimed here.',
  },
  'child-voice': {
    type: 'Completed — Research Project',
    validation: 'Held-out child-speech samples; accuracy reported against an adult-speech baseline',
  },
  'sports-pred': {
    type: 'Completed — AI/ML Application',
    validation: 'Backtested against historical match results; accuracy compared with a baseline model',
  },
  'daily-planner': {
    type: 'Completed — Functional Prototype',
    validation: 'End-to-end scheduling scenarios tested manually; constraint handling reviewed',
  },
  'job-scraper': {
    type: 'Completed — Proof of Concept',
    validation: 'End-to-end run against live listings; relevance scored by manual sampling',
  },
  'discord-bot': {
    type: 'Completed — Proof of Concept',
    validation: 'Exercised on a live community server with moderation rules and rollback',
  },
  'workflow-auto': {
    type: 'Completed — Proof of Concept',
    validation: 'Each script run against real inputs with logging and failure handling',
  },
  'drone-swarm': {
    type: 'Completed — Research Project',
    validation: 'Gazebo/ROS simulation runs; coverage and recovery measured in simulation only',
  },
  quante: {
    type: 'Completed — Production System',
    validation: 'Live camera streams at client sites; recognition and punch timing measured in production',
  },
  swiftsales: {
    type: 'Completed — Enterprise Solution',
    validation: 'Intent classification checked on a labelled message set; end-to-end send tested',
  },
  voicestudio: {
    type: 'Completed — AI/ML Application',
    validation: 'Generated samples auditioned and compared across supported voices and languages',
  },
  scanguard: {
    type: 'Completed — AI/ML Application',
    validation: 'Classification reviewed on annotated scans; dashboard latency measured',
  },
  qileads: {
    type: 'Completed — Full-Stack Application',
    validation: 'Lead capture and pipeline flows tested end to end in the browser',
  },
  'as2-gateway': {
    type: 'Completed — Enterprise Solution',
    validation: 'Partner integration testing with real X12 payloads, MDN receipts and certificate rotation',
  },
  'transport-accounting': {
    type: 'Completed — Enterprise Solution',
    validation: 'Statement reconciliation checked against source trip data before handover',
  },
  'audit-clean': {
    type: 'Completed — Enterprise Solution',
    validation: 'Reproducible runs verified from archived inputs; audit output reviewed line by line',
  },
  careeros: {
    type: 'Completed — Full-Stack Application',
    validation: 'Local-first data flows tested offline; duplicate suppression checked manually',
  },
  'ai-prototyping': {
    type: 'Completed — Research Project',
    validation: 'Each experiment reproduced from a pinned environment; regressions logged',
  },
  codemate: {
    type: 'Completed — Full-Stack Application',
    validation: 'Authentication and per-user isolation tested; editor flows exercised manually',
  },
  'node-template': {
    type: 'Completed — Full-Stack Application',
    validation: 'Template generated and deployed repeatedly; structure checked for drift',
  },
  'audio-finetune': {
    type: 'Completed — Research Project',
    validation: 'Per-class evaluation before and after fine-tuning on the same held-out split',
  },
  'helmet-detection': {
    type: 'Completed — AI/ML Application',
    validation: 'Detection accuracy measured on labelled site footage; false alerts reviewed',
  },
  'portfolio-3d': {
    type: 'Completed — Full-Stack Application',
    validation: 'Rendered and profiled across desktop and mobile browsers',
  },
  'scrybix-architecture': {
    type: 'Completed — Functional Prototype',
    validation: 'Milestones demonstrated end to end before feature build-out',
    contribution:
      'Early Scrybix work was collaborative. My part was the speech and AI foundation — transcription and diarization prototyping, the model and service boundaries those features depend on, and the milestone demonstrations that proved them end to end. Product design, marketing and later commercial work were delivered by other contributors.',
  },
  'yt-downloader': {
    type: 'Completed — Proof of Concept',
    validation: 'Tested against multiple sources including interrupted and resumed transfers',
  },
  'ai-crm': {
    type: 'Completed — Full-Stack Application',
    validation: 'Keyboard and screen-reader passes on core flows; layout verified responsively',
  },
  antigravity: {
    type: 'Completed — Full-Stack Application',
    validation: 'Prototype isolation and promotion flow exercised in repeated runs',
  },
  'erp-sms': {
    type: 'Completed — Enterprise Solution',
    validation: 'Record import reconciled with source registers; message sends reviewed before dispatch',
  },
  'scrybix-final': {
    type: 'Completed — Production System',
    validation: 'Release validated through the GPU test harness; live at scrybix.ai',
    contribution:
      'On the Scrybix production release I owned the AI and platform layer: transcript workflow plumbing, multi-language handling in the speech pipeline, the admin controls that expose job state, and keeping frontend and backend deployments in sync. Scrybix is a shared product — I did not build it alone, and nothing on this page should be read as a claim over other contributors\' work.',
  },
  'qintellect-hub': {
    type: 'Completed — Enterprise Solution',
    validation: 'Repeatable deployments exercised across the product set',
  },
  'scrybix-testing': {
    type: 'Completed — Enterprise Solution',
    validation: 'Harness run before each release; regressions captured in structured logs',
    contribution:
      'I built the GPU test harness and its supporting pieces: the Modal diarization harness, the upload validator, the accuracy comparison against reference transcripts, and the structured logging that made regressions traceable across releases.',
  },
  'swift-sales-healthcare': {
    type: 'Completed — Full-Stack Application',
    validation: 'Semantic search relevance reviewed on healthcare sales content',
  },
  bscs: {
    type: 'Completed — Engineering Foundation',
    validation: 'Graded coursework and projects across six semesters',
  },
  ixone: {
    type: 'Completed — AI/ML Application',
    validation: 'Model residuals analysed; IoT pipeline exercised on physical hardware',
  },
  'ml-notebooks': {
    type: 'Completed — Engineering Foundation',
    validation: 'Notebooks re-run from a pinned environment to confirm reproducibility',
  },
  'self-learning': {
    type: 'Completed — Engineering Foundation',
    validation: 'Implementations checked against reference libraries and textbook results',
  },
  'university-projects': {
    type: 'Completed — Full-Stack Application',
    validation: 'Each application graded and demonstrated end to end',
  },
};

export const metaOf = (project) => projectMeta[project.id] || {
  type: 'Completed — AI/ML Application',
  validation: 'Internal evaluation during development',
};

// A short, honest note shown on every case study.
export const evidenceNote = (project) => {
  const code = codeAccessOf(project);
  const { validation } = metaOf(project);
  const source = code.label === 'Public repository'
    ? 'Source code is public.'
    : 'Source code is private, which does not affect completion status.';
  return `Validation basis — ${validation}. ${source}`;
};
