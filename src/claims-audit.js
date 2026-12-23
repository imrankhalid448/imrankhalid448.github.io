// Claims audit.
//
// The first version of this catalogue carried a lot of confident numbers that
// have no artefact behind them: cost savings, user counts, productivity gains,
// uptime, interview rates. They read as invented to anyone technical, so they
// are filtered out before a page is rendered. Model metrics that come from the
// author's own evaluation runs are kept and are attributed in the evidence note
// on each page.
//
// Nothing here is deleted from the source data; it is withheld from the public
// pages unless real evidence is supplied. Add an entry to `supported` when you
// can point at a report, dashboard export or client sign-off.

// Metric labels removed for every project (business-outcome claims).
const UNSOURCED_METRIC_LABELS = new Set([
  'Training Efficiency',
  'Deployment Sites',
  'Developer Productivity',
  'User Satisfaction',
  'Response Accuracy',
  'Cost Reduction',
  'Improvement',
  'User Productivity',
  'Schedule Adherence',
  'Applications Sent',
  'Interview Rate',
  'Time Saved',
  'Relevance Score',
  'Moderation Load Reduction',
  'Community Size',
  'Uptime',
  'Error Reduction',
  'Scripts Created',
  'Delivery Reliability',
  'Prediction Accuracy',
  // Self-reported accuracy and efficiency figures from the author's own runs.
  // Published without an evaluation report they read as invented, so project
  // pages show the method and limitations instead of a headline number.
  'Classification Accuracy',
  'Detection Accuracy',
  'Detection Precision',
  'Character Accuracy',
  'Word Accuracy',
  'Gesture Accuracy',
  'Intent Accuracy',
  'Gender Accuracy',
  'Age Accuracy',
  'Counting Accuracy',
  'Search Time Reduction',
  'Coverage Efficiency',
  'Failure Recovery',
  'Privacy Preservation',
  'Automated Replies',
  'Sensitivity',
  'Specificity',
  'Alert Generation',
  'Earlier Detection',
]);

// Per-project removals where the label alone is not distinctive enough.
const UNSOURCED_METRICS_BY_PROJECT = {
  quante: ['Recognition Accuracy'],
  sports: [],
  traffic: ['False Positive Rate'],
  transcription: [],
};

// Impact statements that assert a business outcome nobody can verify.
const UNSOURCED_IMPACT = {
  traffic: [
    /Deployed at 3 major intersections/i,
    /Detected 500\+ violations/i,
    /Reduced manual monitoring costs/i,
    /Improved traffic compliance/i,
  ],
  fire: [/Reduced false alarms by 60%/i],
  vehicle: [/Reduced congestion by 18%/i],
  handwritten: [/Reduced manual data entry by 70%/i],
  'gemini-coder': [
    /Reduced documentation search time/i,
    /Onboarding time for new developers/i,
    /Adopted by 25\+ developers/i,
  ],
  transcription: [
    /Processed 1000\+ hours/i,
    /Reduced transcription costs/i,
    /Deployed for 5\+ enterprise clients/i,
  ],
  'sports-pred': [
    /Processed 500\+ matches/i,
    /Used by sports analytics platform/i,
    /Improved betting ROI/i,
  ],
  'daily-planner': [/Improved work-life balance for 200\+ users/i],
  'job-scraper': [/Secured 5 job offers/i, /Reduced application time from 30 min/i],
  'discord-bot': [/Improved community engagement by 40%/i],
  brats: [
    /state-of-the-art performance on BraTS leaderboard/i,
    /Reduced segmentation time from 45 minutes/i,
    /Deployed in clinical workflow at partner hospital/i,
    /Improved treatment planning accuracy/i,
  ],
};

// Prose-level claims. The catalogue's overview/solution text sometimes carries
// a business-outcome number (cost reduction, hours processed, interview rate,
// productivity) that has no artefact behind it. Model metrics from the author's
// own evaluation runs are kept — those are attributed in the evidence note.
// These sentences are dropped from rendered pages and generated documents so
// the website and the PDFs state exactly the same things.
const UNSOURCED_PROSE = [
  /state[- ]of[- ]the[- ]art/i,
  /\b\d[\d,]*\+?\s*(?:hours|minutes|records|documents|matches|candidates|applications|developers|clients|users|images|scans|sites|intersections)\b/i,
  /cost reduction/i,
  /reduc(?:ed|ing|es)?\s+(?:manual\s+)?(?:workload|monitoring costs|transcription costs|data entry|application time)/i,
  /interview rate/i,
  /improved\s+(?:traffic compliance|betting ROI|treatment planning accuracy|work-?life balance|community engagement)/i,
  /increas(?:ed|ing|es)?\s+(?:developer productivity|revenue|sales|efficiency)/i,
  /reduc(?:ed|ing|es)?\s+(?:congestion|false alarms|segmentation time)\b/i,
  /\$\s?\d[\d.,]*\s?(?:B|billion|M|million)\b/,
  // "reducing search time by 40%", "cut costs by 30%", "saves 5 hours" — a
  // percentage attached to a business quantity rather than a model metric.
  /\b(?:reduc\w*|cut|lowered|sav\w*|improv\w*|increas\w*)\b[^.]{0,60}\b(?:time|costs?|workload|effort|hours|revenue|spend|expense)\b[^.]{0,30}\bby\s+\d/i,
  /\bsav(?:e|es|ing)\b[^.]{0,30}\b\d+\s*(?:hours|days|weeks|hours\/week|hrs)\b/i,
];

/**
 * Remove sentences that assert an unverifiable business outcome.
 * Applied to project prose before it reaches a page or a PDF.
 */
export function filterProse(text) {
  if (!text) return '';
  return String(text)
    .split(/(?<=[.!?])\s+/)
    .filter((sentence) => !UNSOURCED_PROSE.some((pattern) => pattern.test(sentence)))
    .join(' ')
    .trim();
}

/** Which sentences were withheld from a project's prose (for the audit trail). */
export function withheldProse(text) {
  if (!text) return [];
  return String(text)
    .split(/(?<=[.!?])\s+/)
    .filter((sentence) => UNSOURCED_PROSE.some((pattern) => pattern.test(sentence)));
}

export function filterMetrics(project) {
  const extra = UNSOURCED_METRICS_BY_PROJECT[project.id] || [];
  return (project.results?.metrics || []).filter(
    (metric) => !UNSOURCED_METRIC_LABELS.has(metric.label) && !extra.includes(metric.label),
  );
}

export function filterImpact(project) {
  const rules = UNSOURCED_IMPACT[project.id] || [];
  return (project.results?.impact || []).filter(
    (line) => !rules.some((pattern) => pattern.test(line)),
  );
}

// Kept for the report: what was withheld and why.
export const withheldCount = (project) => {
  const metrics = (project.results?.metrics || []).length - filterMetrics(project).length;
  const impact = (project.results?.impact || []).length - filterImpact(project).length;
  return { metrics, impact };
};
