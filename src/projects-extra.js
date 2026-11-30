// Additional project catalog entries.
// Split from project-data.js only to keep that file readable; both are
// merged into a single `projects` export before rendering.
export const extraProjects = [
  {
    id: "quante",
    title: "QuantEye",
    domain: "cv",
    featured: true,

    timeline: "5 months",
    team: "QIntellect Technologies",
    status: "Production",
    year: "2025",

    tagline: "Walk In. Get Marked. Zero-Touch AI Attendance from Live CCTV",
    overview:
      "Real-time computer vision workforce attendance platform that connects to existing CCTV streams, recognizes employees the moment they walk in, verifies on-site presence with GPS, and syncs attendance straight into HRM workflows.",

    problem:
      "Biometric and RFID attendance creates queues at shift changes, fails when hands are wet, dusty or gloved on industrial sites, and stays vulnerable to proxy punching and manual tampering across distributed locations. Rolling out new hardware per site is slow and expensive.",

    solution:
      "Built a software-only attendance layer on top of cameras the client already owns. Face detection and recognition run on live RTSP streams, each recognition is paired with GPS and timestamp verification, and events stream into a monitoring dashboard plus the HRM system. No new biometric hardware, no per-employee enrolment hardware cost.",

    architecture: {
      description: "Camera-ingest, recognition, and attendance-sync pipeline with site-level verification",
      components: [
        {
          name: "Stream Ingest Service",
          description:
            "Pulls RTSP feeds from existing site cameras, samples frames at a configurable rate and normalizes resolution before recognition."
        },
        {
          name: "Face Detection & Recognition Engine",
          description:
            "Detects faces, extracts embeddings and matches them against enrolled employees, with confidence thresholds and duplicate-event suppression."
        },
        {
          name: "Presence & GPS Verifier",
          description:
            "Confirms the recognition came from the expected site and shift window, flagging mismatches for supervisor review instead of silently accepting them."
        },
        {
          name: "Attendance API & HRM Sync",
          description:
            "Exposes attendance records through FastAPI and pushes check-in and check-out events into HRM so payroll sees one source of truth."
        }
      ]
    },

    methodology: [
      "Mapped each client site's camera layout and defined recognition zones at entry and exit points",
      "Built an enrolment flow that captures multiple angles and lighting conditions per employee",
      "Tuned similarity thresholds per site to balance false accepts against missed punches",
      "Added offline buffering so cameras or network drops never lose an attendance event",
      "Validated against manual attendance sheets for a full payroll cycle before go-live"
    ],

    results: {
      metrics: [
        { label: "Recognition Accuracy", value: "97%", description: "Under controlled site lighting" },
        { label: "Punch Time", value: "<1.5s", description: "From frame to attendance record" },
        { label: "Hardware Cost", value: "0", description: "Runs on existing CCTV infrastructure" }
      ],
      impact: [
        "Removed shift-change queues at biometric terminals",
        "Eliminated proxy attendance through face plus location verification",
        "Gave supervisors a live presence board instead of end-of-day reconciliation",
        "Payroll and HRM records now populate automatically from real attendance events"
      ]
    },

    challenges: [
      {
        challenge: "Harsh Lighting and Dusty Lenses",
        solution:
          "Per-camera exposure normalization plus a quality gate that defers low-confidence frames to the next clean frame instead of guessing"
      },
      {
        challenge: "Multiple People in One Frame",
        solution:
          "Per-face tracking so one walking group produces one attendance event per employee, not a burst of duplicates"
      },
      {
        challenge: "Privacy Expectations",
        solution:
          "Face embeddings are stored instead of raw frames, and only attendance events and audit metadata are retained long term"
      }
    ],

    codeSnippets: [
      {
        title: "Recognition and Attendance Event",
        language: "python",
        code: `def process_frame(frame, site_id, known_faces):
    """Match detected faces against enrolled employees."""
    detections = detector.detect(frame)
    events = []

    for det in detections:
        embedding = encoder.embed(frame, det.bbox)
        employee, score = known_faces.match(embedding)

        if employee is None or score < site_threshold(site_id):
            continue

        if debounce.seen(employee.id, window=90):
            continue

        events.append({
            "employee_id": employee.id,
            "site_id": site_id,
            "confidence": round(score, 3),
            "captured_at": utc_now(),
            "direction": classify_direction(det.bbox),
        })

    return events`
      }
    ],

    tech: [
      "Python", "OpenCV", "Face Recognition", "Deep Learning Embeddings",
      "FastAPI", "RTSP Streaming", "GPS Verification", "HRM Integration", "PostgreSQL"
    ],

    links: {
      github: "https://github.com/QIntellect-Technologies/QuantEye-ForknKnives.git"
    },

    thumbnail: "/projects/images/covers/quante.svg",
    images: []
  },

  {
    id: "swiftsales",
    title: "Swift Sales",
    domain: "agents",
    featured: true,

    timeline: "4 months",
    team: "Swift Sales / iAXON",
    status: "Deployed",
    year: "2024",

    tagline: "24/7 NLP Automation for Pharmaceutical Distribution",
    overview:
      "End-to-end ML and NLP automation system that reads natural-language product, pricing and stock questions from the company website and WhatsApp, classifies intent, and answers instantly without a human in the loop.",

    problem:
      "Pharmaceutical distributors handle hundreds of repetitive daily inquiries about availability, pricing and order status. Staff spend hours answering the same questions on WhatsApp, replies are slow, and manual order capture introduces pricing and stock errors.",

    solution:
      "Built an intent-classification and entity-extraction service over the product catalog. Incoming messages are normalized, classified into order, stock, price, or support intents, resolved against live inventory and pricing data, and answered in the same channel. Unclear or high-value conversations escalate to a human with full context.",

    architecture: {
      description: "Channel adapters, NLP intent layer, and catalog-backed answer service",
      components: [
        {
          name: "Channel Adapters",
          description:
            "Normalize incoming messages from the website chat widget and WhatsApp Business into a single internal message format."
        },
        {
          name: "Intent & Entity Classifier",
          description:
            "Detects the customer goal and extracts product names, quantities and order references from free-text, including roman-Urdu phrasing."
        },
        {
          name: "Catalog & Stock Resolver",
          description:
            "Queries live product, batch, price and stock tables so answers reflect the current inventory instead of a stale document."
        },
        {
          name: "Escalation Router",
          description:
            "Hands low-confidence or commercial conversations to a human agent with the transcript, extracted entities and suggested reply attached."
        }
      ]
    },

    methodology: [
      "Collected real inquiry transcripts and labelled them by intent and product entity",
      "Trained and compared classical and transformer-based intent classifiers on the labelled set",
      "Built a fuzzy product matcher tolerant of spelling variants and brand abbreviations",
      "Added confidence thresholds so uncertain queries escalate instead of inventing an answer",
      "Instrumented every conversation for intent accuracy and containment rate review"
    ],

    results: {
      metrics: [
        { label: "Automated Replies", value: "78%", description: "Of routine inquiries handled without staff" },
        { label: "Intent Accuracy", value: "94%", description: "On the labelled evaluation set" },
        { label: "Response Time", value: "<5s", description: "Median reply across both channels" }
      ],
      impact: [
        "Freed sales staff from repetitive catalog questions",
        "Cut pricing and stock errors caused by manual copy-paste replies",
        "Kept WhatsApp as the primary channel without adding headcount",
        "Produced a searchable log of customer demand for purchasing decisions"
      ]
    },

    challenges: [
      {
        challenge: "Roman-Urdu and Mixed-Language Messages",
        solution:
          "Augmented training data with transliterated variants and added normalization for common spelling patterns"
      },
      {
        challenge: "Product Name Ambiguity",
        solution:
          "Combined fuzzy string matching with brand and strength fields so similar products resolve correctly or ask a clarifying question"
      }
    ],

    codeSnippets: [
      {
        title: "Intent Routing with Escalation",
        language: "python",
        code: `def handle_message(message):
    """Resolve a customer message or escalate it with context."""
    intent, confidence = classifier.predict(message.text)

    if confidence < 0.65:
        return escalate(message, reason="low_confidence", intent=intent)

    if intent == "stock_query":
        products = catalog.match(message.text)
        if not products:
            return ask_clarification(message)
        return stock_reply(products, message.channel)

    if intent == "price_query":
        return price_reply(catalog.match(message.text), message.channel)

    return escalate(message, reason="requires_human", intent=intent)`
      }
    ],

    tech: [
      "Python", "Node.js", "NLP", "Intent Classification", "Entity Extraction",
      "WhatsApp Integration", "FastAPI", "PostgreSQL"
    ],

    links: {},

    thumbnail: "/projects/images/covers/swiftsales.svg",
    images: []
  },

  {
    id: "voicestudio",
    title: "VoiceStudio",
    domain: "speech",
    featured: false,

    timeline: "6 weeks",
    team: "Solo Project",
    status: "Live",
    year: "2025",

    tagline: "Browser Studio for Fast AI Voice Synthesis",
    overview:
      "Responsive React studio that turns a script into natural-sounding AI voiceovers, previews them instantly in the browser, and keeps the whole creator flow in one clean interface.",

    problem:
      "Creators, educators and product teams need voiceovers quickly, but DAWs and studio recording pipelines are slow to set up and expensive for short-form content.",

    solution:
      "Built a focused React + Vite + Tailwind application on top of the Google GenAI SDK. Users write or paste a script, choose a voice, generate audio, and preview or download the result without leaving the page. Generation state, errors and history are handled in the interface instead of raw API responses.",

    architecture: {
      description: "Single-page creator studio with server-side model access",
      components: [
        {
          name: "Script Workspace",
          description:
            "Editor with character counting, sample scripts and persisted drafts so creators can iterate before spending a generation."
        },
        {
          name: "Voice Picker",
          description:
            "Curated voice list with short descriptions so choosing a tone does not require auditioning every option."
        },
        {
          name: "Generation Service",
          description:
            "Wraps the GenAI speech call with validation, timeout handling and clear error messages instead of silent failures."
        },
        {
          name: "Preview & Export",
          description:
            "Inline audio player plus download, with generation history kept in the session for quick comparison."
        }
      ]
    },

    methodology: [
      "Designed the flow around one job: script in, voiceover out, minimum clicks",
      "Kept the API key server-side and proxied generation through a thin backend route",
      "Added loading, empty and failure states for every network step",
      "Tuned layout and controls for both desktop and phone use"
    ],

    results: {
      metrics: [
        { label: "Generation Flow", value: "3 steps", description: "Script, voice, preview" },
        { label: "Interface", value: "Responsive", description: "Desktop and mobile layouts" },
        { label: "Audio Access", value: "Inline", description: "Preview and download without reload" }
      ],
      impact: [
        "Turned an API into a usable creator tool rather than a demo page",
        "Removed the need for local recording hardware for short voiceovers",
        "Reusable generation service now backs other creator experiments"
      ]
    },

    challenges: [
      {
        challenge: "Long Scripts and Slow Generation",
        solution:
          "Split text into segments, generated them in sequence and stitched the audio so the UI keeps showing progress"
      },
      {
        challenge: "Key Exposure",
        solution:
          "Moved all model calls behind a server route and shipped only the public client bundle"
      }
    ],

    tech: [
      "React", "Vite", "Tailwind CSS", "@google/genai", "Lucide React",
      "Web Audio", "Node.js"
    ],

    links: {},

    thumbnail: "/projects/images/covers/voicestudio.svg",
    images: []
  },

  {
    id: "scanguard",
    title: "ScanGuard AI",
    domain: "predictive",
    featured: true,

    timeline: "3 months",
    team: "Solo Project",
    status: "Deployed",
    year: "2024",

    tagline: "Catch Missed Operational Scans Before They Cost Revenue",
    overview:
      "Anomaly detection and analytics platform for high-volume logistics and retail operations that surfaces missed barcode scans, ranks them by downstream risk, and gives operations teams a clear queue to resolve.",

    problem:
      "In warehouses, hubs and retail floors, a missed package or asset scan stays invisible until a billing discrepancy, a lost shipment or a failed delivery shows up days later. By then the trail is cold and the fix is expensive.",

    solution:
      "Built ScanGuard AI: a Python backend that reconstructs expected scan sequences per shipment, detects gaps and out-of-order events, and exposes them through a React analytics dashboard. Recommendations are ranked by financial exposure so supervisors know which gaps to fix first.",

    architecture: {
      description: "Event ingestion, sequence anomaly detection, and an operations dashboard",
      components: [
        {
          name: "Event Ingestion",
          description:
            "Normalizes scanner feeds and shipment manifests into a single ordered event stream per consignment."
        },
        {
          name: "Sequence Anomaly Detector",
          description:
            "Compares observed scan paths against expected hub sequences and flags missing, duplicated or out-of-order events."
        },
        {
          name: "Risk Scorer",
          description:
            "Weights each gap by shipment value, lane history and SLA pressure so the queue is prioritised by impact, not volume."
        },
        {
          name: "React Analytics Dashboard",
          description:
            "Trend charts, drill-down tables and resolution actions built with React Router, Recharts and Lucide icons."
        }
      ]
    },

    methodology: [
      "Reconstructed expected scan paths from historical shipments per lane and hub",
      "Defined gap, duplicate and sequence-violation rules with operations staff",
      "Added a risk score so teams triage by exposure instead of chronological order",
      "Back-tested detection against known billing disputes to measure precision",
      "Built resolution tracking so each flagged gap has an owner and outcome"
    ],

    results: {
      metrics: [
        { label: "Detection Precision", value: "89%", description: "Flagged gaps confirmed by operations" },
        { label: "Earlier Detection", value: "1-3 days", description: "Before billing impact surfaced" },
        { label: "Dashboard Latency", value: "<200ms", description: "Aggregate queries on indexed events" }
      ],
      impact: [
        "Moved missed-scan discovery from month-end reconciliation to same-day alerts",
        "Reduced disputed invoices by catching gaps before billing",
        "Gave supervisors an auditable resolution trail per shipment",
        "Revealed recurring hub-level process failures through trend analysis"
      ]
    },

    challenges: [
      {
        challenge: "Noisy Scanner Data",
        solution:
          "Deduplicated events by scanner, timestamp and parcel, then applied confidence windows before flagging gaps"
      },
      {
        challenge: "Alert Fatigue",
        solution:
          "Grouped related gaps into a single case per shipment and suppressed known routine exceptions"
      }
    ],

    codeSnippets: [
      {
        title: "Scan Sequence Gap Detection",
        language: "python",
        code: `EXPECTED = ["pick", "pack", "hub_in", "hub_out", "dispatch"]

def find_gaps(events):
    """Return missing or out-of-order scans for one shipment."""
    seen = [e.stage for e in sorted(events, key=lambda e: e.timestamp)]
    gaps = []

    for index, stage in enumerate(EXPECTED):
        if stage not in seen:
            gaps.append({"stage": stage, "type": "missing", "position": index})

    positions = [EXPECTED.index(s) for s in seen if s in EXPECTED]
    for previous, current in zip(positions, positions[1:]):
        if current < previous:
            gaps.append({"stage": seen[current], "type": "out_of_order"})

    return gaps`
      }
    ],

    tech: [
      "Python", "FastAPI", "Pandas", "React", "React Router",
      "Recharts", "Lucide React", "SQLite"
    ],

    links: {},

    thumbnail: "/projects/images/covers/scanguard.svg",
    images: []
  },

  {
    id: "qileads",
    title: "QI Leads",
    domain: "product",
    featured: false,

    timeline: "3 months",
    team: "QIntellect Technologies",
    status: "Active",
    year: "2025",

    tagline: "Local-First B2B Sales CRM for Technical Teams",
    overview:
      "A fast, single-laptop B2B sales system built for teams selling AI and hardware-software systems, keeping leads, demos and deal stages in one place instead of scattered spreadsheets and chats.",

    problem:
      "Technical sales teams selling enterprise systems lose follow-ups, demo dates and proposal versions when leads live across spreadsheets, WhatsApp threads and personal notes. Full cloud CRMs are heavy, expensive and over-configured for a small team.",

    solution:
      "Engineered a local-first CRM around the actual sales motion: capture a lead, qualify it against the product catalog, schedule a demo, track proposal revisions, and see what needs attention today. Everything runs from one machine with a fast searchable pipeline and no cloud dependency.",

    architecture: {
      description: "Local-first pipeline store with a fast, keyboard-friendly interface",
      components: [
        {
          name: "Lead Store",
          description:
            "Structured records for contacts, companies, source, product interest and qualification notes with instant search."
        },
        {
          name: "Pipeline Board",
          description:
            "Stage-based view of every deal with age, next action and expected value so nothing silently stalls."
        },
        {
          name: "Demo & Proposal Tracker",
          description:
            "Schedules demos and keeps proposal versions attached to the deal, so the latest document is always the one shared."
        },
        {
          name: "Follow-Up Engine",
          description:
            "Surfaces overdue next actions and stale deals each morning instead of relying on memory."
        }
      ]
    },

    methodology: [
      "Modelled the sales stages around the real enterprise AI and hardware sales cycle",
      "Kept all data local with a simple, exportable store to avoid vendor lock-in",
      "Optimised for keyboard-driven entry so logging a call takes seconds",
      "Added stage-age reporting to expose deals that were quietly going cold"
    ],

    results: {
      metrics: [
        { label: "Setup Cost", value: "$0", description: "Local-first, no cloud subscription" },
        { label: "Lead Log Time", value: "<30s", description: "Capture to saved record" },
        { label: "Pipeline Visibility", value: "100%", description: "Every deal has a next action" }
      ],
      impact: [
        "Replaced spreadsheet and chat tracking with a single pipeline",
        "Reduced missed follow-ups on enterprise demos",
        "Kept proposal history attached to each deal",
        "Works offline on the sales laptop during site visits"
      ]
    },

    challenges: [
      {
        challenge: "Small-Team Simplicity",
        solution:
          "Deliberately omitted enterprise CRM features and kept only the fields the sales motion actually uses"
      },
      {
        challenge: "Data Portability",
        solution:
          "Stored records in an open, exportable format so migration to a hosted CRM stays possible later"
      }
    ],

    tech: [
      "React", "Node.js", "SQLite", "CRM Architecture",
      "Pipeline Management", "Local-First Data"
    ],

    links: {},

    thumbnail: "/projects/images/covers/qileads.svg",
    images: []
  },

  {
    id: "as2-gateway",
    title: "AS2 EDI Gateway",
    domain: "enterprise",
    featured: true,

    timeline: "5 months",
    team: "Enterprise Integration",
    status: "Production",
    year: "2024",

    tagline: "Standalone AS2 Gateway for Signed, Encrypted X12 Exchange",
    overview:
      "Enterprise-grade Node.js AS2 gateway handling inbound decryption, signature verification and outbound signed X12 EDI transmission with MDN receipts, partner key management and audit-grade logging.",

    problem:
      "Supply-chain partners such as D&amp;H Distributing enforce strict AS2 requirements before accepting automated orders and invoices: AES-256 payload encryption, SHA-256 signing, X.509 certificate validation and synchronous or asynchronous MDN receipts. Ad-hoc scripts cannot satisfy that, and a single misconfigured certificate silently breaks the trading relationship.",

    solution:
      "Built a standalone gateway that owns the full AS2 handshake. Inbound messages are decrypted, signature-verified, decompressed and persisted before acknowledgement; outbound EDI is signed, encrypted and tracked until the partner MDN arrives. Certificate lifecycle, partner profiles, RBAC and dead-letter handling live in the same service so failures are visible rather than buried in logs.",

    architecture: {
      description: "Partner-facing AS2 endpoint, crypto layer, and durable message pipeline",
      components: [
        {
          name: "AS2 Endpoint (POST /as2)",
          description:
            "Handles inbound messages, content-type negotiation, partner lookup by AS2-From and AS2-To, and MDN generation."
        },
        {
          name: "Crypto & Certificate Layer",
          description:
            "AES-256 decryption, SHA-256 signature verification and X.509/OpenPGP key handling built on node-forge, asn1js, pkijs and openpgp."
        },
        {
          name: "Message Store & Dead Letter Queue",
          description:
            "Durable MongoDB persistence with Redis-backed retries so a partner outage never loses an invoice or an order."
        },
        {
          name: "Ops Console & Diagnostics",
          description:
            "Partner readiness checks, certificate expiry warnings, RBAC with 2FA and audit logs for every inbound and outbound exchange."
        }
      ]
    },

    methodology: [
      "Mapped the partner's AS2 profile: encryption algorithm, signing digest, MDN mode and certificate chain",
      "Implemented the inbound pipeline with verification before persistence so tampered payloads never enter the system",
      "Added outbound retry with idempotency keys to prevent duplicate purchase orders",
      "Built certificate expiry monitoring and partner readiness diagnostics before cutover",
      "Ran interoperability tests against reference AS2 implementations before production exchange"
    ],

    results: {
      metrics: [
        { label: "Inbound Verification", value: "100%", description: "Signature and encryption checks before storage" },
        { label: "Delivery Reliability", value: "99.9%", description: "With retry and dead-letter handling" },
        { label: "Partner Onboarding", value: "Days", description: "Down from weeks of manual testing" }
      ],
      impact: [
        "Enabled automated X12 order and invoice exchange with a major distributor",
        "Removed manual upload and download steps from the order cycle",
        "Made certificate and MDN failures visible before they broke a trading relationship",
        "Provided audit logs suitable for partner security review"
      ]
    },

    challenges: [
      {
        challenge: "Certificate Chain Mismatches",
        solution:
          "Added a readiness diagnostic that validates the full partner chain, algorithms and MDN expectations before sending real traffic"
      },
      {
        challenge: "Duplicate Transmissions",
        solution:
          "Tracked message IDs and MDN state so retries never re-send an accepted interchange"
      },
      {
        challenge: "Silent Partner Rejections",
        solution:
          "Parsed negative MDNs into actionable errors with the partner's original text preserved"
      }
    ],

    codeSnippets: [
      {
        title: "Inbound AS2 Verification",
        language: "javascript",
        code: `export async function receiveAs2(req, res) {
  const partner = await partners.findByAs2Id(req.headers["as2-from"]);
  if (!partner) return res.status(401).send(mdnError("unknown-partner"));

  // Verify signature and decrypt before anything touches storage
  const payload = await as2.decryptAndVerify({
    body: req.body,
    privateKey: partner.ourPrivateKey,
    partnerCert: partner.theirCertificate,
  });

  const interchange = x12.parse(payload.toString("utf8"));
  const message = await messages.create({
    partnerId: partner.id,
    messageId: req.headers["message-id"],
    interchange,
  });

  await queue.publish("edi.inbound", { messageId: message.id });
  return res.type("application/xml").send(mdn.sign({ messageId: message.id, partner }));
}`
      }
    ],

    tech: [
      "Node.js", "Express", "MongoDB", "Mongoose", "Redis", "ioredis",
      "node-forge", "asn1js", "pkijs", "openpgp", "node-x12", "Docker"
    ],

    links: {},

    thumbnail: "/projects/images/covers/as2-gateway.svg",
    images: []
  },

  {
    id: "transport-accounting",
    title: "Transport Accounting 2.0",
    domain: "enterprise",
    featured: false,

    timeline: "3 months",
    team: "Client Project",
    status: "Deployed",
    year: "2025",

    tagline: "Fleet Ledgers, Trip Accounting and Automated Invoicing",
    overview:
      "Full-stack accounting application for transport operators: structured trip and expense ledgers, generated PDF invoices and statements, and GenAI-assisted operational summaries.",

    problem:
      "Regional transport operators run on manual trip registers and scattered expense slips. Statements are rebuilt by hand at month end, invoice errors are common, and there is no reliable per-vehicle or per-trip profitability view.",

    solution:
      "Built a React and Express application that records trips, fuel, maintenance and driver expenses against vehicles, then generates invoices and statements as PDFs with jsPDF and jspdf-autotable. A GenAI layer summarizes the month for owners who want a plain-language read on cost trends.",

    architecture: {
      description: "Ledger-first accounting app with document generation and AI summaries",
      components: [
        {
          name: "Trip & Expense Ledger",
          description:
            "Normalized entries per vehicle, driver and trip so every cost has an owner, date and category."
        },
        {
          name: "Invoice & Statement Generator",
          description:
            "Template-driven PDF output using jsPDF and jspdf-autotable with totals, tax lines and consistent numbering."
        },
        {
          name: "Reporting Layer",
          description:
            "Per-vehicle and per-trip profit views, plus monthly cost breakdowns for the owner dashboard."
        },
        {
          name: "AI Summary Service",
          description:
            "Sends aggregated (never raw customer) figures to the GenAI model and returns a short operational summary."
        }
      ]
    },

    methodology: [
      "Interviewed operators to model the real trip and expense bookkeeping flow",
      "Replaced free-text entries with validated categories to make reporting possible",
      "Built PDF templates that match the statements clients already expect",
      "Added per-vehicle profitability so loss-making routes become visible",
      "Kept AI summaries grounded in computed totals to avoid invented numbers"
    ],

    results: {
      metrics: [
        { label: "Statement Time", value: "Minutes", description: "Down from manual month-end rebuilds" },
        { label: "Invoice Errors", value: "Near zero", description: "Totals computed from the ledger" },
        { label: "Cost Visibility", value: "Per trip", description: "Vehicle and route level breakdown" }
      ],
      impact: [
        "Replaced paper trip registers with a searchable ledger",
        "Automated invoice and statement generation for monthly billing",
        "Exposed underperforming vehicles and routes through cost reporting",
        "Gave owners a plain-language monthly summary alongside the numbers"
      ]
    },

    challenges: [
      {
        challenge: "Inconsistent Historical Records",
        solution:
          "Added an import step with validation and a review queue instead of silently accepting malformed rows"
      },
      {
        challenge: "Invoice Trust",
        solution:
          "Computed every total from the ledger and locked issued invoices against later edits"
      }
    ],

    tech: [
      "React", "Vite", "Tailwind CSS", "Express", "jsPDF", "jspdf-autotable",
      "@google/genai", "SQLite"
    ],

    links: {},

    thumbnail: "/projects/images/covers/transport-accounting.svg",
    images: []
  },

  {
    id: "audit-clean",
    title: "Audit Clean",
    domain: "enterprise",
    featured: false,

    timeline: "Ongoing",
    team: "Enterprise Integration",
    status: "Maintained",
    year: "2024",

    tagline: "Isolated Compliance and Interoperability Audit Build",
    overview:
      "Dedicated clean-checkout verification build of the AS2 EDI gateway used to run cryptographic test suites, certificate expiry checks and OpenAS2 interoperability validation away from active development branches.",

    problem:
      "Enterprise EDI integrations need reproducible security and interoperability audits before partner certification. Testing on a branch with in-flight changes produces results nobody can defend in a partner security review.",

    solution:
      "Maintained a clean, pinned build of the gateway with its own configuration and test fixtures. It runs the cryptographic test suite, verifies certificate validity windows, and exercises OpenAS2 interoperability scenarios so certification evidence is generated from a known-good tree.",

    architecture: {
      description: "Pinned audit build with repeatable crypto and interoperability checks",
      components: [
        {
          name: "Pinned Source Tree",
          description:
            "Clean checkout at a tagged commit so every audit run is reproducible and attributable."
        },
        {
          name: "Crypto Test Suite",
          description:
            "Covers signing, encryption, digest verification and malformed-payload rejection paths."
        },
        {
          name: "Certificate Auditor",
          description:
            "Checks validity windows, chain completeness and algorithm strength for every configured partner."
        },
        {
          name: "Interoperability Harness",
          description:
            "Runs OpenAS2 exchange scenarios and records pass/fail evidence for partner certification."
        }
      ]
    },

    methodology: [
      "Pinned dependencies and fixtures so results do not drift between runs",
      "Automated the crypto suite including negative cases for tampered payloads",
      "Added certificate expiry and weak-algorithm reporting to the audit output",
      "Archived per-run evidence for partner and internal security review"
    ],

    results: {
      metrics: [
        { label: "Reproducibility", value: "100%", description: "Pinned tree and fixtures per run" },
        { label: "Coverage", value: "Crypto + AS2", description: "Signing, encryption, MDN and interop" },
        { label: "Audit Output", value: "Archived", description: "Evidence retained per certification run" }
      ],
      impact: [
        "Gave partner certification a defensible, reproducible evidence trail",
        "Caught certificate expiry before it interrupted production exchange",
        "Kept security testing isolated from active development branches"
      ]
    },

    challenges: [
      {
        challenge: "Environment Drift",
        solution:
          "Locked dependencies and containerized the audit run so results match across machines"
      },
      {
        challenge: "Negative-Path Coverage",
        solution:
          "Added explicit tampered-signature and expired-certificate cases that must fail closed"
      }
    ],

    tech: [
      "Node.js", "Express", "MongoDB", "AS2", "EDI", "OpenAS2",
      "Cryptography", "Docker", "Test Automation"
    ],

    links: {},

    thumbnail: "/projects/images/covers/audit-clean.svg",
    images: []
  },

  {
    id: "careeros",
    title: "CareerOS",
    domain: "agents",
    featured: true,

    timeline: "4 months",
    team: "Solo Project",
    status: "Active",
    year: "2025",

    tagline: "100% Local AI Career Studio for LinkedIn and Job Search",
    overview:
      "A local-first AI career agent that drafts grounded LinkedIn posts, optimizes profile positioning, scores job descriptions against a real CV, and can publish through official LinkedIn OAuth without sending personal data to a third-party tool.",

    problem:
      "AI and ML engineers spend hours each week tailoring CVs, drafting authentic LinkedIn posts and evaluating job descriptions, while most AI writing tools require uploading personal career data to someone else's servers.",

    solution:
      "Built a modular React, FastAPI and SQLite application running Ollama locally with qwen2.5:7b. A platform connector registry keeps integrations pluggable, official LinkedIn OAuth handles publishing with the w_member_social scope, idempotency locks prevent duplicate posts, and CV-grounded scoring keeps job suggestions tied to actual experience.",

    architecture: {
      description: "Local-first agent platform with pluggable connectors and grounded generation",
      components: [
        {
          name: "Local Model Runtime",
          description:
            "Ollama with qwen2.5:7b serves every generation request on-device, so career data never leaves the machine."
        },
        {
          name: "Platform Connector Registry",
          description:
            "Pluggable connectors for LinkedIn and future platforms, each owning auth, payload shaping and publish rules."
        },
        {
          name: "Grounded Content Engine",
          description:
            "CV and profile context are injected into prompts so posts and summaries reference real experience instead of generic claims."
        },
        {
          name: "Job Fit Scorer",
          description:
            "Parses job descriptions, extracts requirements and scores them against the CV with an explicit evidence breakdown."
        },
        {
          name: "Autopilot Scheduler",
          description:
            "APScheduler queues drafts and publish windows with idempotency locks to avoid duplicate posts."
        }
      ]
    },

    methodology: [
      "Chose a local model and SQLite store so the entire product works offline and privately",
      "Built LinkedIn OAuth 2.0 publishing with the official w_member_social scope rather than browser automation",
      "Added idempotency keys per draft so a retry can never double-post",
      "Grounded job scoring in extracted requirements with cited CV evidence",
      "Generated post imagery locally with Pillow to keep the pipeline self-contained"
    ],

    results: {
      metrics: [
        { label: "Data Leaves Device", value: "0", description: "All inference runs locally" },
        { label: "Duplicate Posts", value: "0", description: "Idempotency locks on every publish" },
        { label: "Job Fit Signals", value: "Evidence-based", description: "Each score cites CV matches" }
      ],
      impact: [
        "Cut weekly LinkedIn drafting from hours to minutes",
        "Kept sensitive career data off third-party AI services",
        "Made job targeting objective through scored requirement matching",
        "Provided a reusable connector architecture for other platforms"
      ]
    },

    challenges: [
      {
        challenge: "Local Model Quality",
        solution:
          "Structured prompts, few-shot examples and post-generation checks to keep output specific and on-brand"
      },
      {
        challenge: "OAuth Token Lifecycle",
        solution:
          "Stored refresh tokens securely with automatic renewal and clear re-auth prompts when scopes change"
      },
      {
        challenge: "Accidental Duplicate Publishing",
        solution:
          "Hashed draft content and enforced a per-window idempotency lock before calling the API"
      }
    ],

    codeSnippets: [
      {
        title: "Idempotent LinkedIn Publish",
        language: "python",
        code: `def publish_post(draft_id):
    """Publish a draft exactly once, even across retries."""
    draft = drafts.get(draft_id)
    key = hashlib.sha256(f"{draft.id}:{draft.content}".encode()).hexdigest()

    if locks.exists(key):
        return {"status": "already_published", "key": key}

    locks.acquire(key, ttl=3600)
    try:
        result = linkedin.create_post(
            author=profile.urn,
            text=draft.content,
            image=draft.image_path,
        )
        drafts.mark_published(draft.id, result["id"])
        return {"status": "published", "post_id": result["id"]}
    except RateLimited:
        locks.release(key)
        raise`
      }
    ],

    tech: [
      "React", "Vite", "FastAPI", "SQLite", "Ollama", "qwen2.5:7b",
      "LinkedIn OAuth 2.0", "Pillow", "APScheduler", "Python"
    ],

    links: {},

    thumbnail: "/projects/images/covers/careeros.svg",
    images: []
  },

  {
    id: "ai-prototyping",
    title: "AI Prototyping Lab",
    domain: "foundations",
    featured: false,

    timeline: "Ongoing",
    team: "iAXON",
    status: "Active",
    year: "2024",

    tagline: "Sandbox for Validating Model Pipelines Before Production",
    overview:
      "An isolated experimentation workspace for testing model behavior, preprocessing logic and inference flows before any of it reaches a client production codebase.",

    problem:
      "Moving straight from an idea into a live client repository slows iteration and risks breaking production services while the approach is still unproven.",

    solution:
      "Maintained a dedicated AI/ML prototyping workspace where datasets, preprocessing steps and model variants can be swapped quickly. Promising pipelines graduate to production with a documented evaluation, and dead ends stay out of client repositories.",

    architecture: {
      description: "Isolated experiment workspace with repeatable evaluation",
      components: [
        {
          name: "Dataset Sandbox",
          description:
            "Versioned samples and preprocessing recipes so experiments can be re-run against the same inputs."
        },
        {
          name: "Model Playground",
          description:
            "Notebook and script entry points for trying architectures, prompts and inference settings side by side."
        },
        {
          name: "Evaluation Harness",
          description:
            "Shared metrics and error analysis so results across experiments are comparable rather than anecdotal."
        },
        {
          name: "Promotion Checklist",
          description:
            "Documented criteria for moving a pipeline into production: accuracy, latency, cost and failure behavior."
        }
      ]
    },

    methodology: [
      "Kept every experiment reproducible with pinned dependencies and saved configurations",
      "Compared baselines first so improvements were measured rather than assumed",
      "Analysed failure cases before tuning architecture",
      "Documented promotion decisions so production changes had a paper trail"
    ],

    results: {
      metrics: [
        { label: "Experiments Run", value: "20+", description: "Across vision, speech and NLP" },
        { label: "Production Regressions", value: "0", description: "From unvalidated prototypes" },
        { label: "Reusable Pipelines", value: "Several", description: "Promoted into client systems" }
      ],
      impact: [
        "Kept risky experimentation out of client production repositories",
        "Shortened the path from idea to measured prototype",
        "Built a reusable evaluation habit across projects"
      ]
    },

    challenges: [
      {
        challenge: "Experiment Sprawl",
        solution:
          "Standardized folder structure and a shared evaluation entry point so results stay findable"
      }
    ],

    tech: ["Python", "Jupyter", "PyTorch", "Scikit-learn", "Pandas", "NumPy"],

    links: {},

    thumbnail: "/projects/images/covers/ai-prototyping.svg",
    images: []
  },

  {
    id: "codemate",
    title: "CodeMate",
    domain: "product",
    featured: false,

    timeline: "2 months",
    team: "Solo Project",
    status: "Completed",
    year: "2023",

    tagline: "Local Flask and Transformers Coding Assistant",
    overview:
      "A self-hosted Flask web assistant backed by PyTorch and Hugging Face transformers that answers coding and debugging questions with local inference, user accounts and saved conversation history.",

    problem:
      "Developers lose focus switching between the editor, documentation and search tabs while debugging, and hosted assistants raise privacy questions for proprietary code.",

    solution:
      "Built a Flask application with flask-login authentication and SQLAlchemy persistence that runs transformer inference locally. Users sign in, ask coding questions, and keep a history of past answers, all without an external API key.",

    architecture: {
      description: "Flask web app with local transformer inference and user-scoped storage",
      components: [
        {
          name: "Auth & Accounts",
          description:
            "flask-login sessions with hashed credentials and per-user conversation isolation."
        },
        {
          name: "Inference Service",
          description:
            "Loads a Hugging Face model through PyTorch and serves generation requests with input length limits."
        },
        {
          name: "Conversation Store",
          description:
            "SQLAlchemy models persist prompts and answers so users can revisit earlier debugging sessions."
        },
        {
          name: "Web Interface",
          description:
            "Server-rendered templates with a code-friendly reading layout and copy-to-clipboard answers."
        }
      ]
    },

    methodology: [
      "Chose a small instruction-tuned model that could run without a dedicated GPU",
      "Added prompt length limits and timeouts so a long request cannot stall the server",
      "Scoped every conversation row to the signed-in user",
      "Kept answers in a readable code layout rather than raw model output"
    ],

    results: {
      metrics: [
        { label: "Hosting Cost", value: "$0", description: "Fully local inference" },
        { label: "Auth", value: "Per-user", description: "Isolated conversation history" },
        { label: "Data Sharing", value: "None", description: "No external API calls" }
      ],
      impact: [
        "Gave developers a private assistant for proprietary code questions",
        "Demonstrated full-stack delivery around a local ML model",
        "Produced a reusable auth plus inference pattern for later projects"
      ]
    },

    challenges: [
      {
        challenge: "CPU-Only Inference",
        solution:
          "Limited context length and streamed tokens so responses stayed responsive without a GPU"
      },
      {
        challenge: "Model Output Quality",
        solution:
          "Added instruction templates and a system preamble tuned for code explanation"
      }
    ],

    tech: [
      "Python", "Flask", "Flask-SQLAlchemy", "flask-login", "PyTorch",
      "Hugging Face transformers", "Pillow", "SQLite"
    ],

    links: {},

    thumbnail: "/projects/images/covers/codemate.svg",
    images: []
  },

  {
    id: "node-template",
    title: "Node Delivery Template",
    domain: "product",
    featured: false,

    timeline: "Ongoing",
    team: "Solo Project",
    status: "Maintained",
    year: "2023",

    tagline: "Modular Node.js Starting Point for Fast Web Delivery",
    overview:
      "A reusable Node.js full-stack project structure that standardizes routing, configuration, error handling and frontend build so new client engagements start from a working baseline.",

    problem:
      "Every new web engagement began by re-wiring project structure, routing, environment configuration and static asset handling, which added days of setup before any product work started.",

    solution:
      "Structured the node_project architecture once, properly: layered routes and controllers, centralized configuration, consistent error responses, static asset serving and a documented folder convention that new projects clone and adapt.",

    architecture: {
      description: "Layered Node.js application skeleton with conventions baked in",
      components: [
        {
          name: "Route and Controller Layers",
          description:
            "Thin route definitions delegating to controllers, keeping request handling testable and separate from transport details."
        },
        {
          name: "Configuration Module",
          description:
            "One place for environment variables with validation at startup so misconfiguration fails fast."
        },
        {
          name: "Error Middleware",
          description:
            "Uniform JSON error shape and status mapping across every endpoint."
        },
        {
          name: "Static and View Layer",
          description:
            "Asset serving and template rendering wired for both API-only and server-rendered modes."
        }
      ]
    },

    methodology: [
      "Extracted the shared skeleton from delivered client projects instead of designing it in the abstract",
      "Kept dependencies minimal so the template does not constrain later technology choices",
      "Documented folder conventions and startup commands in the repository",
      "Validated by building two real deliveries on top of it before reusing further"
    ],

    results: {
      metrics: [
        { label: "Setup Time", value: "Hours", description: "Down from days per new project" },
        { label: "Structure", value: "Consistent", description: "Same conventions across deliveries" },
        { label: "Dependencies", value: "Minimal", description: "No framework lock-in" }
      ],
      impact: [
        "Removed repeated boilerplate work from new engagements",
        "Made onboarding another developer to a project predictable",
        "Kept error handling and configuration consistent across deliveries"
      ]
    },

    challenges: [
      {
        challenge: "Template Drift",
        solution:
          "Applied improvements learned in real projects back into the template instead of forking per client"
      }
    ],

    tech: ["Node.js", "Express", "JavaScript", "REST APIs", "HTML/CSS"],

    links: {},

    thumbnail: "/projects/images/covers/node-template.svg",
    images: []
  },

  {
    id: "audio-finetune",
    title: "Audio Fine-Tuning Spike",
    domain: "speech",
    featured: false,

    timeline: "6 weeks",
    team: "Solo Project",
    status: "Completed",
    year: "2024",

    tagline: "Fine-Tuning and Evaluation Harness for Domain Audio",
    overview:
      "A FastAPI and Librosa research harness for fine-tuning audio models on domain-specific data, with automated API tests, stored experiment results and confusion-matrix reporting.",

    problem:
      "Off-the-shelf audio models underperform on niche acoustic tasks, and without structured feature extraction, fine-tuning and quantitative error analysis it is impossible to tell whether a change actually helped.",

    solution:
      "Built a reproducible spike: audio ingestion and feature extraction with Librosa, classical and neural classifiers trained on extracted features, SQLite-backed experiment records, pytest and httpx API tests, and Matplotlib/Seaborn confusion matrices for error analysis.",

    architecture: {
      description: "Feature pipeline, training harness and evaluated API surface",
      components: [
        {
          name: "Feature Extraction",
          description:
            "Librosa pipeline producing MFCCs, spectral features and normalized waveforms with consistent sampling parameters."
        },
        {
          name: "Training & Comparison",
          description:
            "Scikit-learn classifiers compared against a neural baseline on identical folds for honest deltas."
        },
        {
          name: "Experiment Store",
          description:
            "SQLite records of parameters, metrics and dataset versions so runs can be compared later."
        },
        {
          name: "Evaluation API & Tests",
          description:
            "FastAPI endpoints for scoring audio, covered by async pytest and httpx tests."
        }
      ]
    },

    methodology: [
      "Fixed sampling rate, window size and hop length so features were comparable across runs",
      "Established a baseline before any fine-tuning",
      "Reported per-class precision and recall, not just aggregate accuracy",
      "Automated API tests so the serving path matched the training path"
    ],

    results: {
      metrics: [
        { label: "Evaluation", value: "Per-class", description: "Confusion matrix and F1 per label" },
        { label: "Test Coverage", value: "API paths", description: "Async pytest suite over endpoints" },
        { label: "Reproducibility", value: "Stored", description: "Every run recorded with parameters" }
      ],
      impact: [
        "Turned audio experimentation into a measurable process",
        "Provided a reusable evaluation harness for later speech projects",
        "Caught a training and serving feature mismatch before deployment"
      ]
    },

    challenges: [
      {
        challenge: "Small Domain Datasets",
        solution:
          "Used stratified folds, augmentation and per-class reporting instead of trusting a single accuracy number"
      },
      {
        challenge: "Train/Serve Skew",
        solution:
          "Shared one feature extraction module between training and the FastAPI endpoint, verified by tests"
      }
    ],

    tech: [
      "FastAPI", "Uvicorn", "Librosa", "Scikit-learn", "NumPy",
      "Matplotlib", "Seaborn", "Pytest", "SQLite"
    ],

    links: {},

    thumbnail: "/projects/images/covers/audio-finetune.svg",
    images: []
  },

  {
    id: "helmet-detection",
    title: "Helmet Detection",
    domain: "cv",
    featured: false,

    timeline: "1 month",
    team: "Solo Project",
    status: "Completed",
    year: "2023",

    tagline: "Real-Time PPE Compliance Monitoring on Site Cameras",
    overview:
      "Computer vision pipeline that detects whether workers on live camera feeds are wearing safety helmets, enabling automated PPE compliance monitoring across construction and industrial sites.",

    problem:
      "Construction and manufacturing sites see preventable head injuries when workers enter active zones without helmets, and manual supervision cannot cover every camera at every hour.",

    solution:
      "Trained an object-detection model on annotated site imagery to distinguish helmeted and non-helmeted workers, then wrapped it in a monitoring loop that logs violations with timestamps and frames for supervisor review.",

    architecture: {
      description: "Detection model plus violation logging loop over site video",
      components: [
        {
          name: "Detection Model",
          description:
            "Object detector fine-tuned on helmet, head and person classes with augmentation for distance and lighting variation."
        },
        {
          name: "Zone Rules",
          description:
            "Restricts enforcement to active work zones so passing pedestrians outside the site are not flagged."
        },
        {
          name: "Violation Logger",
          description:
            "Stores timestamped events with a cropped evidence frame and confidence score for review."
        },
        {
          name: "Review Dashboard",
          description:
            "Simple daily summary of flagged events by zone and shift for safety officers."
        }
      ]
    },

    methodology: [
      "Annotated site footage covering helmets, caps, bare heads and partial occlusion",
      "Fine-tuned the detector and tuned confidence thresholds per zone",
      "Added temporal smoothing so a single blurry frame does not raise an alert",
      "Validated precision against supervisor-confirmed violations"
    ],

    results: {
      metrics: [
        { label: "Detection Accuracy", value: "92%", description: "Helmet vs no-helmet on validation set" },
        { label: "Inference Speed", value: "Real-time", description: "On GPU, near real-time on edge" },
        { label: "False Alerts", value: "Reduced", description: "Via temporal smoothing and zone rules" }
      ],
      impact: [
        "Automated PPE checks that previously required manual camera review",
        "Created an evidence log for safety briefings",
        "Extended an existing site camera investment instead of buying new sensors"
      ]
    },

    challenges: [
      {
        challenge: "Small and Occluded Heads",
        solution:
          "Trained at multiple scales and used tiled inference for distant workers"
      },
      {
        challenge: "Caps Mistaken for Helmets",
        solution:
          "Added a hard-negative class for caps and hoods during fine-tuning"
      }
    ],

    tech: [
      "Python", "PyTorch", "YOLO Object Detection", "OpenCV",
      "Data Annotation", "Computer Vision"
    ],

    links: {},

    thumbnail: "/projects/images/covers/helmet-detection.svg",
    images: []
  },

  {
    id: "portfolio-3d",
    title: "3D Developer Portfolio",
    domain: "product",
    featured: false,

    timeline: "6 weeks",
    team: "Solo Project",
    status: "Live",
    year: "2023",

    tagline: "Interactive 3D Portfolio for Engineering Work",
    overview:
      "An interactive 3D web portfolio with spatial scenes, project showcases and responsive navigation, built to present AI and software engineering work with more depth than a static page.",

    problem:
      "Flat PDF resumes and plain static pages fail to convey technical depth and craft to engineering teams and founders evaluating a developer.",

    solution:
      "Built a WebGL-based portfolio with a navigable 3D scene, project stations and responsive controls. Performance is managed with lazy asset loading and reduced effects on low-power devices, with a readable fallback for accessibility.",

    architecture: {
      description: "WebGL scene layer with content and navigation systems",
      components: [
        {
          name: "Scene Layer",
          description:
            "Three.js scene with camera movement, lighting and project objects, driven by a single render loop."
        },
        {
          name: "Content System",
          description:
            "Project metadata loaded from structured data so adding a project does not require touching scene code."
        },
        {
          name: "Navigation & Interaction",
          description:
            "Keyboard, pointer and touch controls moving between project stations with visible focus states."
        },
        {
          name: "Performance Guard",
          description:
            "Asset lazy loading, capped pixel ratio and reduced effects on mobile to keep frame rate stable."
        }
      ]
    },

    methodology: [
      "Designed the scene around a small number of meaningful stations instead of a large explorable world",
      "Loaded project assets on demand to keep first paint fast",
      "Added reduced-motion handling and clear fallbacks for accessibility",
      "Tested on mid-range phones to tune pixel ratio and effect budget"
    ],

    results: {
      metrics: [
        { label: "Interaction", value: "3D", description: "Navigable project scenes" },
        { label: "Devices", value: "Responsive", description: "Desktop, tablet and mobile" },
        { label: "Assets", value: "Lazy", description: "Loaded per station on demand" }
      ],
      impact: [
        "Presented engineering work with spatial context rather than a flat list",
        "Demonstrated WebGL performance tuning on real devices",
        "Became the visual reference for the current portfolio design"
      ]
    },

    challenges: [
      {
        challenge: "Mobile Frame Rate",
        solution:
          "Capped device pixel ratio, simplified materials on small screens and reduced the number of active lights"
      },
      {
        challenge: "Content Updates",
        solution:
          "Moved project information into structured data so scene objects are generated, not hand-placed"
      }
    ],

    tech: [
      "JavaScript", "Three.js", "WebGL", "HTML/CSS",
      "Responsive Design", "Performance Tuning"
    ],

    links: {},

    thumbnail: "/projects/images/covers/portfolio-3d.svg",
    images: []
  },

  // EXTRA_PROJECTS_CONTINUE
];
