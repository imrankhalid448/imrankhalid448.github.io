// Second half of the extended project catalog (see projects-extra.js).
export const extraProjectsB = [
  {
    id: "scrybix-architecture",
    title: "Scrybix Foundation",
    domain: "speech",
    featured: false,

    timeline: "2 months",
    team: "Scrybix",
    status: "Completed",
    year: "2024",

    tagline: "Requirements, Task Breakdown and First Working Scrybix Build",
    overview:
      "The architecture and requirements phase behind Scrybix: functional specifications, a milestone-based task breakdown, and the foundational transcription codebase that later became the production Scrybix.ai platform.",

    problem:
      "Scaling an AI transcription product needed clear functional requirements, a sequenced delivery plan and a working prototype before investing in the full-stack build.",

    solution:
      "Authored the recalled requirements, decomposed them into technical tasks with dependencies, and shipped a minimal but working transcription codebase covering upload, processing and transcript output. That foundation set the interfaces the production system still follows.",

    architecture: {
      description: "Specification-first delivery with a thin vertical prototype",
      components: [
        {
          name: "Functional Requirements",
          description:
            "Documented upload formats, transcript structure, speaker labelling and output expectations before implementation."
        },
        {
          name: "Task Breakdown",
          description:
            "Sequenced work into ingestion, transcription, diarization, storage and UI milestones with explicit dependencies."
        },
        {
          name: "Prototype Pipeline",
          description:
            "Python transcription flow with a React front end proving the end-to-end path on real audio."
        }
      ]
    },

    methodology: [
      "Wrote requirements before code so scope stayed controlled",
      "Built the riskiest part first: audio ingestion and transcription accuracy",
      "Kept the prototype interfaces stable so later work could replace internals",
      "Reviewed each milestone against the original requirement list"
    ],

    results: {
      metrics: [
        { label: "Milestones", value: "Sequenced", description: "Dependency-aware delivery plan" },
        { label: "Prototype", value: "End-to-end", description: "Upload to formatted transcript" },
        { label: "Reuse", value: "Production", description: "Became the Scrybix.ai foundation" }
      ],
      impact: [
        "Prevented rework by fixing transcript structure early",
        "Gave the production build a tested starting point",
        "Made progress reviewable against written requirements"
      ]
    },

    challenges: [
      {
        challenge: "Unclear Output Format",
        solution:
          "Defined a transcript schema with timestamps and speaker turns before writing UI code"
      }
    ],

    tech: ["Python", "React", "Speech-to-Text", "System Architecture", "Requirements Engineering"],

    links: {},

    thumbnail: "/projects/images/covers/scrybix-architecture.svg",
    images: []
  },

  {
    id: "yt-downloader",
    title: "Media Downloader Utility",
    domain: "foundations",
    featured: false,

    timeline: "2 weeks",
    team: "Solo Project",
    status: "Completed",
    year: "2023",

    tagline: "Lightweight Python Utility for Offline Media and Datasets",
    overview:
      "A clean Python command-line utility for saving lecture videos and audio streams locally, built for offline study and dataset preparation without ad-heavy third-party download sites.",

    problem:
      "Researchers and creators often need offline access to educational lectures and video samples, but browser-based download sites are slow, ad-laden and unreliable for batch work.",

    solution:
      "Wrapped stream selection in a small Python CLI: pick format and quality, download to a target folder, and report progress. Failures are retried and partial files are cleaned up so batch runs leave no broken artifacts.",

    architecture: {
      description: "CLI wrapper around stream extraction with safe file handling",
      components: [
        {
          name: "Stream Selection",
          description:
            "Lists available formats and picks the best audio or video stream for the requested quality."
        },
        {
          name: "Download Manager",
          description:
            "Resumable downloads with retry and progress reporting for batch use."
        },
        {
          name: "File Hygiene",
          description:
            "Sanitized filenames, collision handling and cleanup of partial outputs."
        }
      ]
    },

    methodology: [
      "Kept the interface to a single command with optional flags",
      "Added retry and cleanup so interrupted runs are safe to repeat",
      "Tested against playlists and long single videos"
    ],

    results: {
      metrics: [
        { label: "Interface", value: "CLI", description: "One command with flags" },
        { label: "Resumable", value: "Yes", description: "Interrupted downloads recover" },
        { label: "Cleanup", value: "Automatic", description: "No partial files left behind" }
      ],
      impact: [
        "Supported offline study and dataset collection",
        "Removed dependence on ad-heavy download sites",
        "Became a reusable helper for audio experiment datasets"
      ]
    },

    challenges: [
      {
        challenge: "Unreliable Connections",
        solution: "Retry with backoff and resumable partial downloads"
      }
    ],

    tech: ["Python", "yt-dlp", "FFmpeg", "CLI Design", "File Handling"],

    links: {},

    thumbnail: "/projects/images/covers/yt-downloader.svg",
    images: []
  },

  {
    id: "ai-crm",
    title: "AI CRM Dashboard",
    domain: "product",
    featured: false,

    timeline: "2 months",
    team: "Solo Project",
    status: "Active",
    year: "2024",

    tagline: "AI-Assisted Pipeline Insights with React and Radix UI",
    overview:
      "An accessible React CRM dashboard built with Radix UI primitives and Tailwind CSS that summarizes lead activity and suggests next actions using the Gemini API.",

    problem:
      "Sales and operations teams drown in dense, multi-tab CRM data and struggle to extract a clear next action from activity feeds and deal records.",

    solution:
      "Built a clean, accessible dashboard on Radix UI primitives and Tailwind, then layered a Gemini-powered summary that condenses recent lead activity into a short briefing with suggested follow-ups. Data fetching, empty states and loading skeletons are handled explicitly.",

    architecture: {
      description: "Accessible dashboard shell with an AI summarization layer",
      components: [
        {
          name: "Dashboard Shell",
          description:
            "Radix UI primitives for tabs, dialogs and dropdowns with keyboard and screen-reader support built in."
        },
        {
          name: "Pipeline Views",
          description:
            "Deal and lead tables with filtering, sorting and stage grouping so the pipeline stays readable."
        },
        {
          name: "Activity Summarizer",
          description:
            "Sends only the selected lead's activity log to the Gemini API and returns a concise briefing with suggested next steps."
        }
      ]
    },

    methodology: [
      "Started from accessibility: keyboard navigation and focus management before visual polish",
      "Kept AI summaries scoped to one lead at a time to stay grounded in real activity data",
      "Added skeletons and empty states so the dashboard never looks broken while loading",
      "Tested layout at tablet and phone widths"
    ],

    results: {
      metrics: [
        { label: "Accessibility", value: "Radix", description: "Keyboard and screen-reader primitives" },
        { label: "AI Scope", value: "Per lead", description: "Grounded in that lead's activity only" },
        { label: "Layout", value: "Responsive", description: "Desktop through phone" }
      ],
      impact: [
        "Turned dense activity logs into a short actionable briefing",
        "Set an accessible component baseline for later dashboards",
        "Reduced time spent scanning multiple CRM tabs"
      ]
    },

    challenges: [
      {
        challenge: "Generic AI Output",
        solution:
          "Constrained prompts to the selected lead's recent activity and asked for specific next actions"
      },
      {
        challenge: "Dense Data Layouts",
        solution:
          "Progressive disclosure: summary first, full table behind a tab"
      }
    ],

    tech: [
      "React", "Radix UI", "Tailwind CSS", "@google/generative-ai",
      "TypeScript", "Vite"
    ],

    links: {},

    thumbnail: "/projects/images/covers/ai-crm.svg",
    images: []
  },

  {
    id: "antigravity",
    title: "Antigravity Lab",
    domain: "product",
    featured: false,

    timeline: "Ongoing",
    team: "Solo Project",
    status: "Active",
    year: "2025",

    tagline: "Experimental Incubator for Interfaces and Simulations",
    overview:
      "A sandbox for UI experiments, portfolio concepts and the QuantumNexus simulator, kept separate from client work so novel interface ideas can be tested without production risk.",

    problem:
      "Exploring new UI patterns, portfolio layouts and simulation interfaces needs a dedicated space, otherwise experiments either never happen or leak into client repositories.",

    solution:
      "Maintained a multi-project workspace containing portfolio prototypes, layout experiments and the QuantumNexus simulator, each with its own build and entry point so ideas can be compared side by side.",

    architecture: {
      description: "Multi-project experiment workspace",
      components: [
        {
          name: "Prototype Projects",
          description:
            "Independent React and Node experiments with their own entry points and build commands."
        },
        {
          name: "QuantumNexus Simulator",
          description:
            "Interactive simulation interface exploring state visualization and control patterns."
        },
        {
          name: "Shared Conventions",
          description:
            "Common tooling and folder structure so experiments stay easy to run and compare."
        }
      ]
    },

    methodology: [
      "Kept each experiment isolated so a failed idea costs nothing",
      "Promoted only validated patterns into the main portfolio or client work",
      "Documented the intent of each prototype in its README"
    ],

    results: {
      metrics: [
        { label: "Prototypes", value: "3+", description: "Portfolio, layout tests, simulator" },
        { label: "Isolation", value: "Per project", description: "Own build and dependencies" },
        { label: "Promotions", value: "Selective", description: "Only proven patterns shipped" }
      ],
      impact: [
        "Produced the layout ideas now used in the live portfolio",
        "Gave simulation interface work a home outside client code",
        "Kept experimentation cheap and reversible"
      ]
    },

    challenges: [
      {
        challenge: "Experiment Rot",
        solution:
          "Each prototype documented with intent and status so dead ends could be archived deliberately"
      }
    ],

    tech: ["React", "Node.js", "Vite", "Canvas / Simulation UI", "CSS"],

    links: {},

    thumbnail: "/projects/images/covers/antigravity.svg",
    images: []
  },

  {
    id: "erp-sms",
    title: "School ERP & SMS Platform",
    domain: "enterprise",
    featured: true,

    timeline: "4 months",
    team: "Colony School System",
    status: "Deployed",
    year: "2024",

    tagline: "Unified School Operations with Automated Parent SMS",
    overview:
      "An institutional ERP and SMS communication platform that centralizes student and staff records, visualizes operational metrics, and automates parent notifications with AI-assisted message drafting.",

    problem:
      "Schools manage attendance, fee records and parent communication across disconnected spreadsheets and manual messaging, which produces delays, duplicate work and gaps in fee follow-up.",

    solution:
      "Built a React dashboard with Recharts analytics over a centralized student and staff data layer, plus an SMS pipeline for attendance alerts, fee reminders and announcements. Gemini drafts message variants while staff approve what is actually sent.",

    architecture: {
      description: "Central records, analytics dashboard and approval-based SMS pipeline",
      components: [
        {
          name: "Student & Staff Records",
          description:
            "Single source of truth for classes, enrolment, attendance and fee status per student."
        },
        {
          name: "Analytics Dashboard",
          description:
            "Recharts views for attendance trends, fee collection and class-level performance."
        },
        {
          name: "SMS Campaign Pipeline",
          description:
            "Templated, batched notifications with delivery status and per-campaign reporting."
        },
        {
          name: "AI Message Assistant",
          description:
            "Gemini drafts reminder and announcement variants in English and Urdu; staff review before sending."
        }
      ]
    },

    methodology: [
      "Consolidated spreadsheet data into one validated record set before building dashboards",
      "Kept SMS sending approval-based so no message leaves without staff review",
      "Batched notifications to control gateway cost",
      "Tracked delivery status so failed sends could be retried deliberately"
    ],

    results: {
      metrics: [
        { label: "Records Unified", value: "Students + Staff", description: "Single operational source" },
        { label: "Notifications", value: "Automated", description: "Attendance and fee reminders" },
        { label: "Message Review", value: "100%", description: "Staff approve before sending" }
      ],
      impact: [
        "Replaced manual fee reminder calls with scheduled SMS",
        "Gave administration live attendance and collection visibility",
        "Reduced duplicate data entry across departments",
        "Improved parent response time on fee and attendance issues"
      ]
    },

    challenges: [
      {
        challenge: "Inconsistent Legacy Records",
        solution:
          "Imported with validation and a correction queue instead of trusting raw spreadsheet rows"
      },
      {
        challenge: "SMS Cost Control",
        solution:
          "Batched sending, deduplicated recipients and logged every campaign for cost review"
      },
      {
        challenge: "Bilingual Messaging",
        solution:
          "Maintained approved templates per language and used AI only to draft variants for review"
      }
    ],

    tech: [
      "React", "Recharts", "Lucide React", "@google/genai",
      "Node.js", "SMS Gateway Integration", "SQLite"
    ],

    links: {},

    thumbnail: "/projects/images/covers/erp-sms.svg",
    images: []
  },

  {
    id: "scrybix-final",
    title: "Scrybix Release",
    domain: "speech",
    featured: false,

    timeline: "3 months",
    team: "Scrybix",
    status: "Production",
    year: "2025",

    tagline: "Production Scrybix Build with Admin Controls and Multi-Language Support",
    overview:
      "The production-ready Scrybix release: unified transcript workflows, an admin panel, multi-language handling and synchronized frontend and backend deployments.",

    problem:
      "Early Scrybix prototypes lacked the admin controls, transcript management and language handling required to serve real customers at launch.",

    solution:
      "Delivered the consolidated release with an AllTranscripts view, transcript modals, admin fixes and aligned frontend and backend contracts so uploads, processing status and results stay consistent for every user.",

    architecture: {
      description: "Production web app with admin surface and synchronized API contracts",
      components: [
        {
          name: "Transcript Workspace",
          description:
            "AllTranscripts list plus a modal reader with speaker turns, timestamps and copy/export actions."
        },
        {
          name: "Admin Panel",
          description:
            "User and job oversight with processing status, retry actions and usage visibility."
        },
        {
          name: "Language Handling",
          description:
            "Multi-language context passed through transcription so output formatting matches the source language."
        },
        {
          name: "Backend Synchronization",
          description:
            "Shared request and response contracts between React and FastAPI to eliminate drift."
        }
      ]
    },

    methodology: [
      "Fixed the API contract first, then rebuilt the frontend against it",
      "Added processing-state visibility so long jobs never look stuck",
      "Consolidated transcript views into one workspace instead of scattered pages",
      "Ran regression checks across upload, process and export paths before release"
    ],

    results: {
      metrics: [
        { label: "Transcript Flow", value: "Unified", description: "Single workspace with modal reader" },
        { label: "Admin Control", value: "Full", description: "Users, jobs and retries" },
        { label: "Languages", value: "Multi", description: "Context-aware output formatting" }
      ],
      impact: [
        "Shipped Scrybix as a production product rather than a prototype",
        "Removed the frontend/backend mismatch causing failed jobs",
        "Gave support staff direct visibility into processing failures"
      ]
    },

    challenges: [
      {
        challenge: "Long-Running Jobs",
        solution:
          "Exposed explicit processing states with retry and clear failure reasons"
      },
      {
        challenge: "Language-Specific Formatting",
        solution:
          "Passed language context through the pipeline and formatted transcripts per language rules"
      }
    ],

    tech: [
      "React", "FastAPI", "Python", "Speech-to-Text", "Speaker Diarization",
      "AWS", "Modal"
    ],

    links: { demo: "https://scrybix.ai/" },

    thumbnail: "/projects/images/covers/scrybix-final.svg",
    images: []
  },

  {
    id: "qintellect-hub",
    title: "QIntellect Engineering Hub",
    domain: "enterprise",
    featured: false,

    timeline: "Ongoing",
    team: "QIntellect Technologies",
    status: "Active",
    year: "2025",

    tagline: "Multi-Product Engineering Across AI, CRM and Web Delivery",
    overview:
      "The consolidated engineering workspace behind QIntellect Technologies' active deliverables, spanning a unified AI CRM, distributed website deployments and a legacy AI attendance system.",

    problem:
      "Delivering several client AI systems and web platforms in parallel needs centralized organization, otherwise shared components, deployment steps and environment configuration drift between products.",

    solution:
      "Organized the products under one engineering workspace with shared conventions: AI-Powered Unified CRM, Distributed Website, AI-Attendance legacy system and cPanel production deployments. Shared components and deployment recipes are maintained once and reused.",

    architecture: {
      description: "Shared workspace for multiple client deliverables",
      components: [
        {
          name: "Unified AI CRM",
          description:
            "Consolidated CRM surface with AI-assisted lead handling across client deployments."
        },
        {
          name: "Distributed Website",
          description:
            "Multi-instance website deployment with environment-specific configuration."
        },
        {
          name: "Attendance Legacy Bridge",
          description:
            "Maintained the earlier AI attendance system while newer products superseded parts of it."
        },
        {
          name: "Deployment Recipes",
          description:
            "Documented cPanel deployment steps and environment setup so releases stay repeatable."
        }
      ]
    },

    methodology: [
      "Standardized folder structure and environment handling across products",
      "Documented deployment steps instead of relying on memory during releases",
      "Tracked which products share components to avoid divergent fixes",
      "Kept legacy systems running while new versions were validated"
    ],

    results: {
      metrics: [
        { label: "Products", value: "4", description: "Managed in one workspace" },
        { label: "Deployments", value: "Repeatable", description: "Documented cPanel recipes" },
        { label: "Shared Code", value: "Reused", description: "Common components across products" }
      ],
      impact: [
        "Reduced release mistakes through documented deployment steps",
        "Kept parallel client deliverables organized and reviewable",
        "Allowed incremental replacement of legacy systems without downtime"
      ]
    },

    challenges: [
      {
        challenge: "Parallel Client Deadlines",
        solution:
          "Shared component library and deployment checklists to avoid repeated setup per product"
      },
      {
        challenge: "Legacy Coexistence",
        solution:
          "Ran the legacy attendance system alongside new products until data migration was verified"
      }
    ],

    tech: [
      "React", "Node.js", "Full-Stack Web", "cPanel Deployment",
      "AI CRM", "MySQL"
    ],

    links: {},

    thumbnail: "/projects/images/covers/qintellect-hub.svg",
    images: []
  },

  {
    id: "scrybix-testing",
    title: "Scrybix GPU Test Harness",
    domain: "speech",
    featured: false,

    timeline: "Ongoing",
    team: "Scrybix",
    status: "Maintained",
    year: "2025",

    tagline: "Diarization and Upload Testing on Serverless GPUs",
    overview:
      "Standalone Python harnesses for validating Modal GPU diarization, audio uploads and timestamp accuracy before any change reaches production users.",

    problem:
      "Speaker diarization on serverless GPUs is expensive and sensitive to input variation. Pushing untested changes straight to production risks wasted GPU spend and broken transcripts for customers.",

    solution:
      "Built isolated test scripts (modal_diarize.py, upload.py) with structured logging, storage verification and timestamp comparisons. Each run measures diarization quality and processing time on representative audio before promotion.",

    architecture: {
      description: "Isolated GPU test scripts with structured verification",
      components: [
        {
          name: "Modal Diarization Harness",
          description:
            "Runs diarization on Modal GPU workers with configurable model versions and inputs."
        },
        {
          name: "Upload Validator",
          description:
            "Exercises the upload path with varied formats, sizes and bitrates, verifying storage and retrieval."
        },
        {
          name: "Accuracy Comparison",
          description:
            "Compares returned speaker segments against reference timestamps to measure drift."
        },
        {
          name: "Structured Logging",
          description:
            "JSON logs per run so regressions can be traced to a model, input or configuration change."
        }
      ]
    },

    methodology: [
      "Built a fixed reference set of audio samples covering speakers, overlap and noise",
      "Logged timing and quality metrics for every run to establish a baseline",
      "Verified storage round-trips so uploads are never silently dropped",
      "Compared timestamp output against reference segments before promotion"
    ],

    results: {
      metrics: [
        { label: "Coverage", value: "Upload + GPU", description: "Both pipeline entry points" },
        { label: "Logging", value: "Structured", description: "Per-run JSON records" },
        { label: "Regression Detection", value: "Pre-release", description: "Caught before production" }
      ],
      impact: [
        "Prevented diarization regressions from reaching production users",
        "Reduced wasted GPU spend on broken runs",
        "Made upload failures reproducible and diagnosable"
      ]
    },

    challenges: [
      {
        challenge: "GPU Cost Per Test",
        solution:
          "Kept a small reference set and batched runs instead of testing on every change"
      },
      {
        challenge: "Timestamp Drift",
        solution:
          "Compared segment boundaries against fixed references and reported deltas per speaker"
      }
    ],

    tech: [
      "Python", "Modal", "Speaker Diarization", "PyTorch",
      "Structured Logging", "Test Automation"
    ],

    links: {},

    thumbnail: "/projects/images/covers/scrybix-testing.svg",
    images: []
  },

  {
    id: "swift-sales-healthcare",
    title: "Swift Sales Healthcare",
    domain: "product",
    featured: false,

    timeline: "3 months",
    team: "Swift Sales",
    status: "Active",
    year: "2025",

    tagline: "Semantic Product Search for Pharma Distribution",
    overview:
      "A full-stack healthcare and pharma sales platform with semantic product search: instant, accurate answers across large medical catalogs without waiting on manual back-office lookups.",

    problem:
      "Healthcare sales teams answer catalog questions across thousands of products. Keyword search fails on synonyms, brand variants and clinical phrasing, so staff fall back to manual lookups.",

    solution:
      "Built an Express and Supabase platform with vector search: product text is embedded with Hugging Face models and stored in a FAISS index, so a query matches by meaning rather than exact wording. Framer Motion drives a responsive sales interface.",

    architecture: {
      description: "Express API with embedding pipeline and vector index",
      components: [
        {
          name: "Embedding Service",
          description:
            "Generates product and query embeddings using Hugging Face Inference and @xenova/transformers."
        },
        {
          name: "Vector Index",
          description:
            "faiss-node index over the product catalog for fast semantic nearest-neighbour retrieval."
        },
        {
          name: "API Layer",
          description:
            "Express routes for search, product detail and sales support queries backed by Supabase."
        },
        {
          name: "Sales Interface",
          description:
            "Responsive React front end with Framer Motion transitions and fast result previews."
        }
      ]
    },

    methodology: [
      "Normalized the catalog into searchable product documents with brand, strength and category fields",
      "Benchmarked keyword search against embeddings on real sales queries",
      "Added hybrid ranking so exact product codes still win when typed directly",
      "Cached embeddings to keep query latency stable"
    ],

    results: {
      metrics: [
        { label: "Search Type", value: "Semantic", description: "Meaning-based product matching" },
        { label: "Latency", value: "Sub-second", description: "On cached vector index" },
        { label: "Stack", value: "Full-stack", description: "Express, Supabase, embeddings" }
      ],
      impact: [
        "Replaced manual back-office lookups with instant catalog answers",
        "Handled synonyms and clinical phrasing that keyword search missed",
        "Gave sales staff a single search surface for the full catalog"
      ]
    },

    challenges: [
      {
        challenge: "Catalog-Scale Embedding",
        solution:
          "Batch-embedded products offline and stored vectors so runtime only embeds the query"
      },
      {
        challenge: "Exact Code Matching",
        solution:
          "Hybrid ranking that boosts direct product-code and brand hits above pure similarity"
      }
    ],

    tech: [
      "Node.js", "Express", "Supabase", "Hugging Face Inference",
      "@xenova/transformers", "faiss-node", "React", "Framer Motion"
    ],

    links: {},

    thumbnail: "/projects/images/covers/swift-sales-healthcare.svg",
    images: []
  },

  {
    id: "bscs",
    title: "BSCS Academic Foundation",
    domain: "foundations",
    featured: false,

    timeline: "2022-2026",
    team: "University Coursework",
    status: "Ongoing",
    year: "2022-2026",

    tagline: "Algorithms, Systems, Databases and ML Fundamentals",
    overview:
      "Six-plus semesters of BSCS coursework, labs and certifications covering algorithms, operating systems, databases, software engineering and machine learning foundations.",

    problem:
      "Building reliable production AI requires depth in the fundamentals underneath it: data structures, memory and process behavior, query planning and mathematical foundations.",

    solution:
      "Worked through the core computer science curriculum with an emphasis on implementation rather than theory alone: data structures and algorithms in C++ and Python, database design and SQL, operating systems labs, and machine learning foundations with accompanying Coursera certifications.",

    architecture: {
      description: "Core computer science curriculum with implementation-focused labs",
      components: [
        {
          name: "Algorithms & Data Structures",
          description:
            "Implemented trees, graphs, hashing, sorting and dynamic programming in C++ and Python."
        },
        {
          name: "Systems & Databases",
          description:
            "Operating systems labs plus relational modelling, normalization and SQL query work."
        },
        {
          name: "ML Foundations",
          description:
            "Probability, linear algebra and classical machine learning with scikit-learn implementations."
        }
      ]
    },

    methodology: [
      "Implemented each data structure and algorithm rather than only studying it",
      "Practised SQL against real normalized schemas",
      "Completed certifications alongside coursework to close gaps",
      "Connected course topics back to production AI systems"
    ],

    results: {
      metrics: [
        { label: "Semesters", value: "6+", description: "Core CS coursework completed" },
        { label: "Languages", value: "C++ / Python", description: "Primary implementation languages" },
        { label: "Certifications", value: "Multiple", description: "Coursera ML and CS tracks" }
      ],
      impact: [
        "Provided the foundation for production ML and systems work",
        "Made debugging at the systems level possible, not just at the framework level",
        "Built database modelling habits used in every full-stack project"
      ]
    },

    challenges: [
      {
        challenge: "Theory Without Practice",
        solution:
          "Paired every major topic with an implemented lab or small project"
      }
    ],

    tech: ["Python", "C++", "SQL", "Data Structures", "Algorithms", "Operating Systems", "Machine Learning"],

    links: {},

    thumbnail: "/projects/images/covers/bscs.svg",
    images: []
  },

  {
    id: "ixone",
    title: "IXONE Applied ML & IoT",
    domain: "foundations",
    featured: false,

    timeline: "4 months",
    team: "iAXON / IXONE",
    status: "Completed",
    year: "2023",

    tagline: "Predictive Models Meets Smart Environments",
    overview:
      "Applied engineering track bridging machine learning with physical systems: a home automation final-year project and a linear regression housing price model.",

    problem:
      "Translating ML and IoT concepts into working end-to-end systems requires hardware-software integration and regression modelling that actually holds up on real data.",

    solution:
      "Built Home_Automation_FYP, an IoT home control system with sensor input and device actuation, and House_Prediction_Linear_Regression, a full regression workflow from data cleaning through feature engineering and evaluation.",

    architecture: {
      description: "IoT control system plus a regression modelling pipeline",
      components: [
        {
          name: "Home Automation Controller",
          description:
            "Microcontroller-based device control with sensor readings and remote commands."
        },
        {
          name: "Sensor & Actuator Layer",
          description:
            "Temperature, motion and switching modules connected through a simple message protocol."
        },
        {
          name: "Regression Pipeline",
          description:
            "Data cleaning, feature engineering, model fitting and residual analysis for house price prediction."
        }
      ]
    },

    methodology: [
      "Started with a working single-device prototype before adding more nodes",
      "Kept the automation protocol simple so devices stayed debuggable",
      "Validated the regression model with train/test splits and residual checks",
      "Documented wiring and setup so the system could be rebuilt"
    ],

    results: {
      metrics: [
        { label: "Systems Built", value: "2", description: "Automation plus regression" },
        { label: "Automation", value: "End-to-end", description: "Sensor to actuation" },
        { label: "Model Validation", value: "Residual analysis", description: "Beyond a single R² figure" }
      ],
      impact: [
        "Demonstrated hardware-software integration beyond pure software work",
        "Built practical regression workflow habits",
        "Became the basis for later gesture-controlled automation work"
      ]
    },

    challenges: [
      {
        challenge: "Unreliable Sensor Readings",
        solution:
          "Added smoothing and debounce logic before acting on sensor state"
      },
      {
        challenge: "Overfitting the Price Model",
        solution:
          "Feature selection plus residual analysis instead of optimizing a single score"
      }
    ],

    tech: [
      "Python", "Scikit-learn", "Linear Regression", "Pandas",
      "Arduino / Microcontrollers", "IoT Sensors"
    ],

    links: {},

    thumbnail: "/projects/images/covers/ixone.svg",
    images: []
  },

  {
    id: "ml-notebooks",
    title: "ML Notebooks & Talks",
    domain: "foundations",
    featured: false,

    timeline: "Ongoing",
    team: "Solo Work",
    status: "Active",
    year: "2024",

    tagline: "Reproducible Experiments and a QuantumNexus Conference Deck",
    overview:
      "Jupyter experimentation notebooks alongside technical presentation material, including the QuantumNexus conference presentation, kept reproducible so results can be re-run and explained.",

    problem:
      "Explaining complex ML architectures and simulation concepts to a technical audience requires reproducible notebooks and visual material that survives scrutiny, not hand-waved claims.",

    solution:
      "Maintained notebook-based experiments with fixed seeds and documented data sources, plus a conference deck that walks through the QuantumNexus concept with diagrams, results and limitations stated plainly.",

    architecture: {
      description: "Experiment notebooks paired with presentation material",
      components: [
        {
          name: "Experiment Notebooks",
          description:
            "Self-contained notebooks with pinned dependencies, fixed seeds and inline result plots."
        },
        {
          name: "Conference Deck",
          description:
            "QuantumNexus presentation covering architecture, evaluation approach and open questions."
        }
      ]
    },

    methodology: [
      "Fixed random seeds and recorded library versions in every notebook",
      "Kept plots generated from the notebook itself rather than copied screenshots",
      "Stated limitations explicitly in both notebooks and slides",
      "Re-ran notebooks before presenting to confirm claims still held"
    ],

    results: {
      metrics: [
        { label: "Reproducibility", value: "Seeded", description: "Fixed seeds and pinned versions" },
        { label: "Talks", value: "Conference", description: "QuantumNexus technical deck" },
        { label: "Plots", value: "Generated", description: "From notebook output, not screenshots" }
      ],
      impact: [
        "Made experiment results verifiable by others",
        "Supported technical communication to a research-minded audience",
        "Built a habit of stating limitations alongside results"
      ]
    },

    challenges: [
      {
        challenge: "Notebook Drift",
        solution:
          "Re-ran notebooks end-to-end before sharing and pinned dependency versions"
      }
    ],

    tech: ["Python", "Jupyter", "NumPy", "Pandas", "Matplotlib", "Machine Learning"],

    links: {},

    thumbnail: "/projects/images/covers/ml-notebooks.svg",
    images: []
  },

  {
    id: "self-learning",
    title: "Numerical & Classical ML Practice",
    domain: "foundations",
    featured: false,

    timeline: "Ongoing",
    team: "Solo Work",
    status: "Active",
    year: "2023",

    tagline: "NumPy, Pandas and Scikit-learn Foundation Builders",
    overview:
      "Structured practice projects building fluency in vectorized numerical computing, data wrangling and classical machine learning pipelines before moving into deep learning.",

    problem:
      "Moving from general programming into AI engineering requires fluent vectorized numerical computing, reliable data wrangling and repeatable classical ML pipelines.",

    solution:
      "Worked through focused practice sets: NumPy array and broadcasting exercises, Pandas cleaning and joins on messy data, and scikit-learn pipelines covering preprocessing, model selection and evaluation.",

    architecture: {
      description: "Practice tracks from numerical computing to model pipelines",
      components: [
        {
          name: "NumPy Track",
          description:
            "Array manipulation, broadcasting, indexing and vectorized implementations of common algorithms."
        },
        {
          name: "Pandas Track",
          description:
            "Messy-data cleaning, joins, groupby aggregation and time-series basics."
        },
        {
          name: "Scikit-learn Track",
          description:
            "Pipelines, cross-validation, metric selection and feature preprocessing."
        }
      ]
    },

    methodology: [
      "Reimplemented algorithms with vectorized operations instead of loops",
      "Practised on deliberately messy datasets to build cleaning habits",
      "Used Pipeline objects so preprocessing could not leak across folds",
      "Recorded mistakes and their fixes as a personal reference"
    ],

    results: {
      metrics: [
        { label: "Libraries", value: "3", description: "NumPy, Pandas, Scikit-learn" },
        { label: "Pipelines", value: "Reproducible", description: "No preprocessing leakage" },
        { label: "Focus", value: "Fundamentals", description: "Vectorization and data hygiene" }
      ],
      impact: [
        "Made later deep learning work faster to debug",
        "Built data cleaning habits used in every client project",
        "Established a reliable scikit-learn evaluation workflow"
      ]
    },

    challenges: [
      {
        challenge: "Loop-Based Thinking",
        solution:
          "Rewrote solutions with broadcasting and vectorized operations until it became the default"
      }
    ],

    tech: ["Python", "NumPy", "Pandas", "Scikit-learn", "Matplotlib"],

    links: {},

    thumbnail: "/projects/images/covers/self-learning.svg",
    images: []
  },

  {
    id: "university-projects",
    title: "University Full-Stack Projects",
    domain: "product",
    featured: false,

    timeline: "4 semesters",
    team: "University Coursework",
    status: "Completed",
    year: "2023-2025",

    tagline: "Django, React, PHP and MySQL Applications End to End",
    overview:
      "A set of complete, database-backed academic web applications including Foodies and blushy_petals, spanning Django, React, PHP and MySQL with authentication, CRUD workflows and responsive interfaces.",

    problem:
      "Mastering web engineering required building complete applications across several backend and frontend ecosystems rather than learning one stack in isolation.",

    solution:
      "Delivered multiple full applications: Foodies (food ordering flows), blushy_petals (product catalog and ordering), plus Django, React and PHP/XAMPP projects. Each covered authentication, database modelling, CRUD workflows and responsive layout.",

    architecture: {
      description: "Multiple complete applications across four web stacks",
      components: [
        {
          name: "Foodies",
          description:
            "Food ordering application with catalog browsing, cart flow and order records."
        },
        {
          name: "blushy_petals",
          description:
            "Flower storefront with product listings, detail pages and order handling."
        },
        {
          name: "Django & PHP Apps",
          description:
            "Server-rendered applications with authentication, admin panels and MySQL backing."
        },
        {
          name: "React Interfaces",
          description:
            "Component-based front ends consuming API endpoints with responsive layouts."
        }
      ]
    },

    methodology: [
      "Modelled the database before writing application code",
      "Built authentication and CRUD first, then layered interface polish",
      "Tested at phone widths, not only desktop",
      "Documented setup steps so projects could be graded and re-run"
    ],

    results: {
      metrics: [
        { label: "Applications", value: "5+", description: "Complete database-backed apps" },
        { label: "Stacks", value: "4", description: "Django, React, PHP, Node" },
        { label: "Features", value: "Auth + CRUD", description: "Across every application" }
      ],
      impact: [
        "Built practical full-stack delivery experience across ecosystems",
        "Established database-first design habits",
        "Produced responsive interfaces rather than desktop-only coursework"
      ]
    },

    challenges: [
      {
        challenge: "PHP/XAMPP Environment Issues",
        solution:
          "Documented a reproducible local setup with version pins and clear bootstrap steps"
      },
      {
        challenge: "Scope Creep in Course Projects",
        solution:
          "Fixed the feature list up front and delivered complete flows rather than partial extras"
      }
    ],

    tech: [
      "Django", "React", "PHP", "MySQL", "HTML/CSS", "JavaScript", "XAMPP"
    ],

    links: {},

    thumbnail: "/projects/images/covers/university-projects.svg",
    images: []
  }
];
