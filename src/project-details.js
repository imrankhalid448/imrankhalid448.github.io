// Engineering detail for projects whose catalogue entry only carried a summary.
// Each block is grounded in the documented stack and solution for that project:
// no new capabilities, no invented measurements.

export const extraDetails = {
  alzheimer: {
    architecture: {
      description:
        'Offline 3D convolutional classifier over structural MRI volumes, with preprocessing kept separate from training so scans can be re-run without a GPU.',
      components: [
        {
          name: 'Volume preprocessing',
          description:
            'NIfTI volumes loaded with Nibabel, intensity-normalised, resampled to a fixed voxel grid and split into overlapping patches so full 3D scans fit GPU memory.',
        },
        {
          name: '3D CNN classifier',
          description:
            'Convolutional blocks with batch normalisation and global pooling, trained with class weighting and early stopping against a held-out split.',
        },
        {
          name: 'Evaluation harness',
          description:
            'Sliding-window inference stitched back into a per-scan decision, reporting accuracy, sensitivity, specificity and a confusion matrix.',
        },
      ],
    },
    methodology: [
      'Assemble labelled MRI volumes and audit class balance before any training run',
      'Normalise and resample every volume to a consistent grid, then extract training patches',
      'Train the 3D CNN with augmentation and early stopping on a validation split',
      'Evaluate per-scan with sliding-window inference and report sensitivity alongside accuracy',
    ],
    challenges: [
      {
        challenge: 'Class imbalance between healthy controls and Alzheimer\'s cases',
        solution:
          'Weighted sampling during training plus augmentation of the minority class, and reporting sensitivity and specificity rather than accuracy alone.',
      },
      {
        challenge: 'Full 3D volumes exceed available GPU memory',
        solution:
          'Patch-based training with sliding-window inference at evaluation time, which keeps peak memory fixed regardless of scan size.',
      },
    ],
  },

  traffic: {
    architecture: {
      description:
        'Multi-stream video pipeline: frames in, tracked vehicles out, rule engines deciding violations, and an evidence package attached to every alert.',
      components: [
        {
          name: 'Stream ingest',
          description:
            'FFmpeg pulls RTSP feeds, decodes frames at a controlled rate and reconnects automatically when a camera drops.',
        },
        {
          name: 'Detection and tracking',
          description:
            'YOLOv8 detects vehicles per frame; DeepSORT assigns persistent IDs so a vehicle keeps one identity across the junction.',
        },
        {
          name: 'Violation rules',
          description:
            'Virtual line crossings, direction checks and signal state are evaluated per tracked ID, with debouncing to avoid duplicate events.',
        },
        {
          name: 'Evidence and review',
          description:
            'A ring buffer keeps recent footage so each alert can attach a clip, timestamp and plate crop; Redis queues events and Flask serves the review dashboard.',
        },
      ],
    },
    methodology: [
      'Calibrate virtual lines and signal phases per camera before enabling rules',
      'Run detection and tracking on recorded footage to tune thresholds offline',
      'Attach evidence clips and plate reads to each event, flagging low-confidence reads',
      'Review a sample of generated events against the footage before relying on the output',
    ],
    challenges: [
      {
        challenge: 'Track identity switches when vehicles occlude each other',
        solution:
          'Track buffers with re-identification on appearance features, and a short grace period before treating a lost track as a new vehicle.',
      },
      {
        challenge: 'Plate OCR degrades at night and in motion blur',
        solution:
          'Multi-frame voting across the tracked vehicle\'s best frames, with unreadable plates marked for manual review instead of guessed.',
      },
    ],
  },

  fire: {
    architecture: {
      description:
        'Edge-first detection: inference runs on the device next to the camera, and only events travel over the network.',
      components: [
        {
          name: 'Edge capture',
          description:
            'Raspberry Pi camera capture at a fixed frame rate, with dropped-frame accounting so alert latency stays measurable.',
        },
        {
          name: 'Dual model inference',
          description:
            'A flame CNN and a separate smoke classifier run on the same frame; both must agree over consecutive frames before an alert is raised.',
        },
        {
          name: 'Alert transport',
          description:
            'MQTT publishes alerts and heartbeats to a broker, so a silent device is itself an event rather than an invisible failure.',
        },
        {
          name: 'Threshold configuration',
          description:
            'Per-device confidence and temporal-window settings live in config, so a dusty site can be tuned without retraining.',
        },
      ],
    },
    methodology: [
      'Build a labelled set of fire, smoke and confusable negatives (sunlight, steam, dust)',
      'Train the two classifiers separately, then tune the temporal agreement window',
      'Measure detection-to-alert latency on the target hardware, not on a laptop',
      'Run a field trial at each site and adjust thresholds against recorded false positives',
    ],
    challenges: [
      {
        challenge: 'Sunlight and steam trigger single-frame false positives',
        solution:
          'Require agreement across several consecutive frames and add hard negatives from each site to the training set.',
      },
      {
        challenge: 'Raspberry Pi thermal throttling during continuous inference',
        solution:
          'A quantised model with paced frame processing and watchdog restarts, so sustained throughput stays predictable.',
      },
    ],
  },

  vehicle: {
    architecture: {
      description:
        'Counting pipeline over recorded or live traffic footage, with direction-aware line crossing and density output.',
      components: [
        {
          name: 'Detector and tracker',
          description:
            'YOLOv8 detects vehicles per frame and DeepSORT maintains IDs across frames, including brief occlusions.',
        },
        {
          name: 'Line-crossing counter',
          description:
            'Each track is tested against configured lines with direction, so opposite lanes are counted separately and stationary vehicles are ignored.',
        },
        {
          name: 'Density and heatmap output',
          description:
            'Track positions are accumulated into a heatmap and per-interval counts, exported for traffic analysis.',
        },
      ],
    },
    methodology: [
      'Place counting lines on the footage and label vehicle classes to evaluate against',
      'Tune tracker parameters on recorded sequences before counting live',
      'Compare automated counts with manual tallies over the same interval',
      'Export intervals and heatmaps for downstream analysis',
    ],
    challenges: [
      {
        challenge: 'Double counting when a track is lost and re-created',
        solution:
          'A crossing is committed once per track ID, and re-identification plus a short cooldown prevents a re-created track counting twice.',
      },
      {
        challenge: 'Class confusion between similar vehicle types at distance',
        solution:
          'Classification is only trusted while the vehicle is within a size threshold; otherwise it is counted as an unknown class rather than mislabelled.',
      },
    ],
  },

  'age-gender': {
    architecture: {
      description:
        'Local-only demographic aggregation: frames are processed in memory, statistics are incremented, and nothing visual is written to disk.',
      components: [
        {
          name: 'Face detection',
          description: 'MTCNN locates and aligns faces before any classification happens.',
        },
        {
          name: 'Demographic classifier',
          description:
            'A Keras CNN estimates age band and gender per aligned face, with confidence used to discard weak detections.',
        },
        {
          name: 'Aggregation and discard',
          description:
            'Only counters per time bucket are persisted; frames and crops are dropped immediately after inference.',
        },
      ],
    },
    methodology: [
      'Assemble a balanced evaluation set across age bands before training',
      'Align faces consistently so pose does not dominate the classifier',
      'Evaluate per group, not just overall, and record the gaps',
      'Verify by inspection that no images or crops are written to storage',
    ],
    challenges: [
      {
        challenge: 'Demographic bias in public face datasets',
        solution:
          'Report accuracy per age band and skin-tone group and treat the lowest group as the real performance figure.',
      },
      {
        challenge: 'Privacy requirements in a retail setting',
        solution:
          'Local processing with immediate frame discard and aggregate-only persistence, which is a design constraint rather than a feature.',
      },
    ],
  },

  handwritten: {
    architecture: {
      description: 'CRNN sequence recogniser trained with CTC loss, with preprocessing kept identical between training and inference.',
      components: [
        {
          name: 'Line preprocessing',
          description:
            'Deskew, binarise and height-normalise each text line so the recogniser sees consistent input.',
        },
        {
          name: 'CRNN model',
          description:
            'Convolutional feature extractor feeding a bidirectional LSTM, output decoded with CTC so line length is not fixed in advance.',
        },
        {
          name: 'Decoding and error review',
          description:
            'Greedy CTC decoding with per-line confidence, so low-confidence lines can be reviewed instead of silently accepted.',
        },
      ],
    },
    methodology: [
      'Train on IAM handwriting with augmentation for slant, thickness and elastic distortion',
      'Validate on unseen writers rather than unseen lines from the same writer',
      'Measure character and word error separately to separate segmentation from recognition failures',
      'Review high-confidence errors to find systematic confusions',
    ],
    challenges: [
      {
        challenge: 'Variable-length output for cursive writing',
        solution:
          'CTC loss removes the need for character-level alignment, letting the model learn spacing and ligatures directly.',
      },
      {
        challenge: 'Generalising to writers outside the training set',
        solution:
          'Writer-independent validation splits plus augmentation, reported honestly rather than quoting training-set accuracy.',
      },
    ],
  },

  'home-gesture': {
    architecture: {
      description: 'Camera-to-device control loop with a confirmation step between gesture recognition and any physical action.',
      components: [
        {
          name: 'Hand tracking',
          description: 'MediaPipe extracts hand landmarks per frame, which are classified into a small fixed gesture set.',
        },
        {
          name: 'Confirmation state machine',
          description:
            'A gesture must be held for a short window before it fires, which removes most accidental triggers.',
        },
        {
          name: 'MQTT bridge and devices',
          description:
            'Commands publish to MQTT topics; ESP32/Arduino nodes subscribe and acknowledge, so failures are visible.',
        },
      ],
    },
    methodology: [
      'Define a small gesture vocabulary that is distinguishable from a webcam angle',
      'Tune hold time and confidence against recorded false triggers',
      'Measure gesture-to-device latency on the real hardware',
      'Test failure handling by dropping the broker and a device mid-session',
    ],
    challenges: [
      {
        challenge: 'Accidental triggers from normal hand movement',
        solution:
          'Hold-to-confirm with a confidence floor, plus an explicit off gesture, instead of reacting to any single frame.',
      },
      {
        challenge: 'Latency stacking across camera, inference and MQTT',
        solution:
          'Frame pacing and lightweight landmark classification keep the budget under a fifth of a second end to end.',
      },
    ],
  },

  'obj-flask': {
    architecture: {
      description: 'Single-model web service: upload, validate, infer, annotate, return — with the model loaded once per process.',
      components: [
        {
          name: 'Upload and validation',
          description: 'Size and MIME checks reject oversized or non-image payloads before decoding.',
        },
        {
          name: 'Inference service',
          description:
            'YOLOv5 loads once at start-up and is guarded by a queue so concurrent requests do not race on the model.',
        },
        {
          name: 'Annotation renderer',
          description: 'Boxes, labels and scores are drawn server-side and returned as an image for immediate review.',
        },
      ],
    },
    methodology: [
      'Benchmark inference time per image on the target host',
      'Exercise concurrent uploads to size the worker queue',
      'Check rejection paths for bad MIME types and oversized files',
      'Compare detections against manual inspection on a sample set',
    ],
    challenges: [
      {
        challenge: 'Concurrent requests sharing one loaded model',
        solution: 'A bounded queue around inference, which keeps memory flat and makes latency predictable under load.',
      },
      {
        challenge: 'Large uploads exhausting memory',
        solution: 'A hard byte limit plus streaming decode checks, rejecting before the image is loaded.',
      },
    ],
  },

  'gemini-coder': {
    architecture: {
      description:
        'Retrieval-first assistant: no answer is generated unless relevant documentation was retrieved, and answers carry their sources.',
      components: [
        {
          name: 'Ingestion and AST-aware chunking',
          description:
            'Documentation and source files are parsed so chunks break on functions and sections rather than arbitrary character counts.',
        },
        {
          name: 'Vector index',
          description: 'Sentence-transformer embeddings are stored in ChromaDB with metadata linking each chunk to its source file.',
        },
        {
          name: 'Retrieval and prompt assembly',
          description:
            'Top-k retrieval builds a grounded context window; the prompt requires citation of retrieved sources and permits an explicit "not documented" answer.',
        },
        {
          name: 'Interface',
          description: 'FastAPI serves the pipeline, with a Streamlit front end for interactive use.',
        },
      ],
    },
    methodology: [
      'Index the documentation and codebase, then inspect retrieved chunks for a set of known questions',
      'Tune chunk size and overlap against retrieval quality, not against answer fluency',
      'Require citations in every answer and test refusal when retrieval is weak',
      'Review answers for invented APIs, which is the failure mode that matters here',
    ],
    challenges: [
      {
        challenge: 'Naive chunking splitting functions and losing context',
        solution: 'AST-aware splitting with metadata so a retrieved chunk can be expanded to its parent function.',
      },
      {
        challenge: 'Confident answers that invent APIs',
        solution:
          'Grounding constraints: answers must reference retrieved sources, and the model is instructed to say when the documentation does not cover the question.',
      },
    ],
  },

  'child-voice': {
    architecture: {
      description: 'Audio classifier tuned for paediatric speech characteristics, evaluated per age band.',
      components: [
        {
          name: 'Audio pipeline',
          description: 'Resampling, silence trimming and fixed-length windowing with Librosa.',
        },
        {
          name: 'Feature extraction',
          description: 'MFCCs with deltas and energy statistics, chosen because child speech shifts formants and pitch.',
        },
        {
          name: 'Classifier and evaluation',
          description: 'A CNN over feature windows, evaluated per age band and against an adult-speech baseline.',
        },
      ],
    },
    methodology: [
      'Assemble child speech across ages 3–12 and standardise sample rates',
      'Extract MFCC features with augmentation for pitch and speaking rate',
      'Validate on speakers held out from training',
      'Report accuracy per age band, where the youngest band is the hard case',
    ],
    challenges: [
      {
        challenge: 'Higher pitch and formant frequencies than adult models expect',
        solution: 'Features and augmentation chosen for that range, with the classifier trained on child speech rather than fine-tuned from adult data alone.',
      },
      {
        challenge: 'Limited public child-speech corpora',
        solution: 'Pitch and tempo augmentation during training, and cross-corpus validation to check the model is not overfitting one recording setup.',
      },
    ],
  },

  'sports-pred': {
    architecture: {
      description: 'Prediction service built around strict pre-match feature cut-offs so no post-event information leaks into a forecast.',
      components: [
        {
          name: 'Ingestion and features',
          description:
            'Historical results and live feeds are normalised into rolling form, head-to-head and availability features, each timestamped before match start.',
        },
        {
          name: 'Model ensemble',
          description: 'Gradient boosting (XGBoost, LightGBM) and a time-series model are combined, with confidence intervals rather than single-point claims.',
        },
        {
          name: 'Serving and storage',
          description: 'Flask serves predictions, Redis caches live state and PostgreSQL stores forecasts for later scoring.',
        },
      ],
    },
    methodology: [
      'Build features with strict as-of timestamps, then verify no future rows are reachable',
      'Backtest chronologically, never with a random split',
      'Compare against a naive baseline before trusting the ensemble',
      'Track prediction accuracy over time to detect drift',
    ],
    challenges: [
      {
        challenge: 'Feature leakage making backtests look far better than reality',
        solution: 'Time-ordered splits and as-of joins, with the naive baseline kept in the report as a sanity check.',
      },
      {
        challenge: 'Model drift as team form changes',
        solution: 'Rolling re-training and a stored history of forecasts so accuracy can be re-scored as results arrive.',
      },
    ],
  },

  'daily-planner': {
    architecture: {
      description: 'Small full-stack planner where a lightweight model estimates completion probability and the UI schedules accordingly.',
      components: [
        {
          name: 'Task capture',
          description: 'React front end records tasks with estimated effort, complexity and deadline.',
        },
        {
          name: 'Feature builder and predictor',
          description:
            'Python service derives time-of-day and weekday patterns from history and fits a per-user model, falling back to priors when history is thin.',
        },
        {
          name: 'Scheduling view',
          description: 'Node/Express with MongoDB serves the plan, ordered by predicted completion likelihood and deadline pressure.',
        },
      ],
    },
    methodology: [
      'Model task completion as a probability rather than a fixed schedule',
      'Calibrate per user as history accumulates, with explicit cold-start behaviour',
      'Test scheduling scenarios manually, including overloaded days',
      'Explain each estimate in the interface so it is not a black box',
    ],
    challenges: [
      {
        challenge: 'Almost no history for a new user',
        solution: 'Priors from global patterns with a visible confidence indicator until enough personal data exists.',
      },
      {
        challenge: 'Estimates that feel arbitrary',
        solution: 'Show the factors behind each prediction instead of a single opaque score.',
      },
    ],
  },

  'job-scraper': {
    architecture: {
      description: 'Daily crawl, score, draft and track loop — with human review before anything is sent.',
      components: [
        {
          name: 'Crawl and normalise',
          description: 'Selenium and BeautifulSoup adapters per source, normalising postings into one schema and deduplicating.',
        },
        {
          name: 'Relevance scoring',
          description: 'Keyword and embedding similarity rank postings against a target profile before any drafting happens.',
        },
        {
          name: 'Drafting and dispatch',
          description:
            'GPT-4 drafts short outreach from a constrained template; messages queue through SMTP with rate limits and a review step.',
        },
        {
          name: 'Tracking',
          description: 'PostgreSQL records every application and follow-up state; cron schedules the daily run.',
        },
      ],
    },
    methodology: [
      'Write a source adapter, then run it in dry-run mode against real listings',
      'Score postings and check the top-ranked results manually before acting on them',
      'Constrain generated text to facts from the posting and the profile',
      'Throttle sending and keep a manual review queue rather than auto-sending',
    ],
    challenges: [
      {
        challenge: 'Anti-bot measures and rate limits on job boards',
        solution: 'Per-source throttling, retries and a small concurrency cap, with failures logged rather than silently skipped.',
      },
      {
        challenge: 'Generic AI outreach that reads as spam',
        solution: 'Template constraints tied to the posting, plus human review before sending — quality over volume.',
      },
    ],
  },

  'discord-bot': {
    architecture: {
      description: 'Community operations bot: moderation, onboarding and roles, with an auditable action log.',
      components: [
        {
          name: 'Gateway client',
          description: 'discord.py maintains the connection, handles reconnects and respects rate limits.',
        },
        {
          name: 'Moderation pipeline',
          description: 'Spam heuristics, profanity filtering and rate detection, escalating from warning to timeout to removal.',
        },
        {
          name: 'Onboarding and roles',
          description: 'Welcome flows and activity-based role assignment driven by stored member state.',
        },
        {
          name: 'Audit log',
          description: 'SQLite records every action with reason and actor, so mistakes can be reviewed and reversed.',
        },
      ],
    },
    methodology: [
      'Define escalation rules and test them against historical chat samples',
      'Run in observe-only mode first, logging what it would have actioned',
      'Add reversible actions and an audit trail before enabling automatic enforcement',
      'Monitor reconnects and rate-limit responses',
    ],
    challenges: [
      {
        challenge: 'False positives punishing ordinary conversation',
        solution: 'Warning-first escalation, a confidence threshold on spam detection and a log that makes reversal easy.',
      },
      {
        challenge: 'Connection drops and API rate limits over long uptimes',
        solution: 'Built-in reconnection handling plus request queueing and backoff.',
      },
    ],
  },

  'workflow-auto': {
    architecture: {
      description: 'A set of small, idempotent scripts behind one scheduler, each with structured logging and explicit failure exits.',
      components: [
        {
          name: 'Task scripts',
          description: 'File organiser, backup, report generator, email parser and pipeline orchestrator, each independently runnable.',
        },
        {
          name: 'Scheduler',
          description: 'Cron runs the tasks; every script accepts a dry-run flag for safe testing.',
        },
        {
          name: 'Logging and alerting',
          description: 'Structured logs per run with exit codes surfaced, so silent failure becomes a visible error.',
        },
      ],
    },
    methodology: [
      'Make every task idempotent so a failed run can be repeated safely',
      'Test with dry-run against real data before enabling the schedule',
      'Log counts and exit codes for each run',
      'Alert on failure rather than assuming the schedule ran',
    ],
    challenges: [
      {
        challenge: 'Partial failures leaving data half-processed',
        solution: 'Idempotent steps with checkpointed progress so a rerun resumes instead of duplicating work.',
      },
      {
        challenge: 'Silent breakage in unattended jobs',
        solution: 'Explicit exit codes plus failure notifications, which turn quiet breakage into an alert.',
      },
    ],
  },

  'drone-swarm': {
    architecture: {
      description: 'Simulated multi-drone search: area partition by a lead agent, independent sweep paths, and reassignment when a drone is lost.',
      components: [
        {
          name: 'Mission planner',
          description:
            'Partitions the search area into zones sized by drone count and battery budget, then assigns sweep paths.',
        },
        {
          name: 'Drone agents',
          description:
            'ROS nodes with DroneKit control follow their paths, publish detections and report position and battery over the swarm channel.',
        },
        {
          name: 'Coordination and recovery',
          description:
            'Heartbeat monitoring detects a lost drone, and its remaining zone is redistributed to neighbours instead of being abandoned.',
        },
      ],
    },
    methodology: [
      'Model the search area, drone count and battery limits in Gazebo before flight logic',
      'Run coverage experiments and measure zone coverage per elapsed simulated time',
      'Inject failures mid-run and check reassignment behaviour',
      'Validate in simulation only, so results are stated as simulation results',
    ],
    challenges: [
      {
        challenge: 'Coverage versus redundant overlap between drones',
        solution: 'Zone partitioning with coordinated sweep directions, and boundaries assigned rather than shared.',
      },
      {
        challenge: 'A drone failing mid-mission',
        solution: 'Heartbeat timeouts trigger reallocation of that drone\'s remaining zone to the nearest neighbours.',
      },
    ],
  },
};

export const detailsOf = (project) => extraDetails[project.id] || null;
