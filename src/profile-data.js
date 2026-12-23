// SINGLE SOURCE OF TRUTH for Imran Khalid's professional information.
//
// The website copy (index.html, resume.html), the three generated PDFs
// (resume.pdf, resume-ats.pdf, engineering-portfolio.pdf) and the structured
// data all read from this module. When a fact changes, it changes here once.
//
// Anything in `verificationFlags` is a self-reported figure that is preserved
// in the CV because the author supplied it, but is NOT presented elsewhere as
// measured evidence. See docs/VERIFICATION.md.

export const PROFILE = {
  name: 'Imran Khalid',

  // Primary professional title. Broader than "Generative AI Engineer" on
  // purpose: the record covers classical ML, deep learning, computer vision,
  // speech, research, enterprise engineering and deployment.
  title: 'AI/ML Engineer',

  // The professional headline, used verbatim in metadata, CV and résumé.
  professionalHeadline:
    'AI/ML Engineer | Generative AI, LLMs, RAG, Computer Vision & MLOps',

  // Hero specialisation line on the homepage.
  specialization:
    'Generative AI · LLMs · RAG · Computer Vision · Deep Learning · MLOps',

  // Official employment designation — deliberately distinct from the headline.
  currentPosition: 'AI & Machine Learning Team Lead',
  currentEmployer: 'QIntellect Technologies',
  currentPeriod: 'Feb 2025 – Present',

  // Authoritative CV summary. Kept to four lines so the CV opens with a
  // scannable profile rather than a paragraph.
  cvSummary:
    'AI/ML Engineer and team lead with 4+ years in software development, including 4 years building and deploying AI/ML systems in production. Specialises in Generative AI, LLM applications and RAG pipelines, computer vision and speech processing, working in Python with LangChain, FAISS, PyTorch, Docker, AWS and CI/CD. Currently leads applied AI delivery at QIntellect Technologies. Open to relocation to Iselin, New Jersey.',

  // Website introduction: same substance, broader AI/ML Engineer framing.
  professionalSummary:
    'I am a Computer Science graduate and AI & Machine Learning Team Lead at QIntellect Technologies, developing applied AI solutions and scalable software systems. My work spans Generative AI, Large Language Models, Retrieval-Augmented Generation, Computer Vision, Deep Learning, model training and optimization, production inference, cloud infrastructure, MLOps, and full-stack engineering.\n\nI build end-to-end AI systems, from research and architecture to implementation, evaluation, deployment, and integration into real-world applications.',

  contact: {
    email: 'mimrankhalid448@gmail.com',
    phone: '+92-300-6782867',
    displayPhone: '+92 300 6782867',
    location: 'Rahim Yar Khan, Punjab, Pakistan',
    timezone: 'UTC+5',
    relocationNote: 'Open to relocation to Iselin, New Jersey',
    website: 'https://imrankhalid.me',
    websiteLabel: 'imrankhalid.me',
    linkedin: 'https://www.linkedin.com/in/mimran-khalid/',
    linkedinLabel: 'linkedin.com/in/mimran-khalid',
    github: 'https://github.com/imrankhalid448',
    githubLabel: 'github.com/imrankhalid448',
    fiverr: 'https://www.fiverr.com/s/Q7BkyQ6',
  },

  links: [
    { label: 'Portfolio', href: 'https://imrankhalid.me', display: 'imrankhalid.me' },
    { label: 'GitHub', href: 'https://github.com/imrankhalid448', display: 'github.com/imrankhalid448' },
    { label: 'LinkedIn', href: 'https://www.linkedin.com/in/mimran-khalid/', display: 'linkedin.com/in/mimran-khalid' },
    { label: 'Email', href: 'mailto:mimrankhalid448@gmail.com', display: 'mimrankhalid448@gmail.com' },
  ],

  education: {
    degree: 'Bachelor of Computer Science',
    university: 'The Islamia University of Bahawalpur (IUB)',
    campus: 'Rahim Yar Khan Campus',
    period: '2022 – 2026',
    status: 'Graduated',
    cgpa: '3.63 / 4.00',
    achievement: 'A+ grade in Artificial Intelligence and Data Science courses',
  },

  fsc: {
    degree: 'FSc (Intermediate), Pre-Engineering',
    institution: 'Oxbridge, Rahim Yar Khan',
    period: 'February 2020 – February 2022',
  },

  // All certifications supplied by the author. No credential IDs or
  // verification URLs are invented: `verification` stays null until a real
  // credential URL exists.
  certifications: [
    {
      name: 'Microsoft Azure AI-900',
      issuer: 'TEVTA',
      detail: 'Microsoft Certified: Azure AI Fundamentals',
      verification: null,
    },
    {
      name: 'Machine Learning with Python',
      issuer: 'IBM (Coursera)',
      detail: 'Foundational machine learning with Python',
      verification: null,
    },
    {
      name: 'AWS Cloud Technical Essentials',
      issuer: 'Amazon Web Services (Coursera)',
      detail: 'AWS core services, security and cost model',
      verification: null,
    },
    {
      name: 'Generative AI: Prompt Engineering Basics',
      issuer: 'IBM (Coursera)',
      detail: 'Prompt design patterns for generative models',
      verification: null,
    },
    {
      name: 'Generative AI: Introduction and Applications',
      issuer: 'IBM (Coursera)',
      detail: 'Generative AI concepts, use cases and limitations',
      verification: null,
    },
  ],

  // Condensed CV view of technicalSkills: six scannable rows.
  // The full taxonomy above stays authoritative for the site and portfolio.
  cvSkills: [
    {
      category: 'Generative AI & LLMs',
      items: ['large language models (LLMs)', 'RAG', 'prompt engineering', 'LLM fine-tuning', 'LangChain', 'AI agents', 'LLM API integration'],
    },
    {
      category: 'Retrieval & Vector Search',
      items: ['FAISS', 'embeddings', 'semantic search', 'vector databases', 'chunking', 'document processing'],
    },
    {
      category: 'ML & Computer Vision',
      items: ['PyTorch', 'TensorFlow', 'scikit-learn', 'feature engineering', 'object detection', 'segmentation', 'face recognition', 'medical imaging', 'time-series forecasting'],
    },
    {
      category: 'NLP & Speech',
      items: ['speech recognition', 'speaker diarization', 'multilingual NLP', 'conversational AI', 'audio processing'],
    },
    {
      category: 'Engineering & MLOps',
      items: ['Python', 'FastAPI', 'Flask', 'Django', 'REST APIs', 'React', 'Node.js', 'SQL', 'Git', 'Docker', 'AWS', 'Azure AI Fundamentals', 'CI/CD', 'data pipelines', 'model deployment', 'GPU inference', 'model optimization'],
    },
    {
      category: 'Leadership',
      items: ['AI systems architecture', 'team leadership', 'technical documentation', 'QA'],
    },
  ],

  // Every skill named in the updated CV, grouped for a recruiter's scan.
  // No percentage ratings: capability is evidenced by the project that used it.
  technicalSkills: [
    {
      category: 'Generative AI & LLM Engineering',
      items: [
        'Large Language Models',
        'Generative AI Application Development',
        'Prompt Engineering',
        'Retrieval-Augmented Generation',
        'LLM Fine-Tuning',
        'LangChain',
        'LLM API Integration',
        'Context Optimization',
        'AI Agents',
        'Agentic AI',
        'Intelligent Automation',
      ],
    },
    {
      category: 'RAG & Vector Search',
      items: [
        'RAG Pipeline Architecture',
        'Semantic Search',
        'Embeddings',
        'FAISS',
        'Vector Databases',
        'Document Processing',
        'Chunking Strategies',
        'Similarity Search',
        'Knowledge Retrieval Systems',
      ],
    },
    {
      category: 'Machine Learning & Deep Learning',
      items: [
        'Machine Learning',
        'Deep Learning',
        'PyTorch',
        'TensorFlow',
        'Scikit-learn',
        'Model Training',
        'Model Evaluation',
        'Hyperparameter Optimization',
        'Predictive Analytics',
        'Time-Series Forecasting',
        'Feature Engineering',
        'Data Preprocessing',
      ],
    },
    {
      category: 'Computer Vision',
      items: [
        'Object Detection',
        'Image Classification',
        'Image Segmentation',
        'Face Recognition',
        'Object Tracking',
        'Real-Time Video Analytics',
        'Medical Image Analysis',
        'Spatial Intelligence',
        '3D Reconstruction',
      ],
    },
    {
      category: 'NLP & Speech Processing',
      items: [
        'Natural Language Processing',
        'Speech Recognition',
        'Speaker Diarization',
        'Multilingual AI',
        'Conversational AI',
        'Text Classification',
        'Audio Processing',
      ],
    },
    {
      category: 'Programming & Software Engineering',
      items: [
        'Python',
        'JavaScript',
        'TypeScript',
        'SQL',
        'React.js',
        'Next.js',
        'Node.js',
        'FastAPI',
        'Flask',
        'Django',
        'REST APIs',
        'Backend Development',
        'API Integration',
        'Full-Stack Development',
        'Database Architecture',
      ],
    },
    {
      category: 'MLOps & Cloud Infrastructure',
      items: [
        'AI Model Deployment',
        'Docker',
        'AWS',
        'CI/CD Pipelines',
        'GPU Computing',
        'GPU Acceleration',
        'Model Optimization',
        'Production Monitoring',
        'Model Versioning',
        'Cloud Computing',
        'Inference Optimization',
        'Scalable AI Infrastructure',
      ],
    },
    {
      category: 'Advanced Research',
      items: [
        'Federated Learning',
        'Knowledge Graphs',
        'Graph Neural Networks',
        'Explainable AI',
        'Biomedical AI',
        'Quantum-Classical Computing',
        'Privacy-Preserving Machine Learning',
      ],
    },
    {
      category: 'Architecture & Leadership',
      items: [
        'AI Systems Architecture',
        'Technical Leadership',
        'Engineering Team Management',
        'Product Development',
        'Software Architecture',
        'Distributed Systems',
        'System Integration',
        'Testing and Quality Assurance',
        'Technical Documentation',
      ],
    },
  ],

  // Employment history. Titles and responsibilities are the author's supplied
  // record; only the headline/position wording was corrected. `cvBullets` is
  // the CV view of the same responsibilities — nothing is added or upgraded,
  // the weaker duplicates are merged so the CV reads tightly.
  employment: [
    {
      position: 'AI & Machine Learning Team Lead',
      employer: 'QIntellect Technologies',
      employmentType: 'Full-time',
      location: 'Rahim Yar Khan, Pakistan',
      period: 'Feb 2025 – Present',
      duration: '1 yr 11 mos',
      current: true,
      cvBullets: [
        'Lead end-to-end delivery of production AI systems for international clients — architecture, implementation and release.',
        'Design Python-based AI applications and intelligent automation solutions, and take each from requirements to deployment and client handover.',
        'Build LLM applications and RAG pipelines using prompt engineering, embeddings, FAISS vector search and external AI APIs, with multilingual automation for Korean, Japanese and English.',
        'Architect and own QuantEye, a production face-recognition attendance platform with centralised management, organisation dashboards and distributed client nodes.',
        'Deliver computer-vision monitoring for a UK poultry client and speech and conversational AI systems for international business use.',
      ],
      summary:
        'Leads applied AI delivery — architecture, implementation and release of production AI systems for international clients.',
      responsibilities: [
        'Design and develop Python-based AI applications and intelligent automation solutions for international clients.',
        'Build LLM-powered applications integrating prompt engineering, RAG workflows, vector search, and external AI APIs.',
        'Develop multilingual AI automation pipelines supporting Korean, Japanese, English, and other languages.',
        'Architect and maintain QuantEye, a production AI face-recognition attendance platform with centralized management, organization-specific dashboards, and distributed client nodes.',
        'Develop computer vision and AI monitoring solutions, including an intelligent poultry farm monitoring system for a UK client.',
        'Deliver speech-processing and conversational AI solutions for international business applications.',
      ],
    },
    {
      position: 'AI Engineer',
      employer: 'iAXON',
      employmentType: 'Full-time · On-site',
      location: 'Rahim Yar Khan District, Punjab, Pakistan',
      period: 'Dec 2022 – Feb 2025',
      duration: '2 yrs 3 mos',
      previous: true,
      cvBullets: [
        'Engineered, fine-tuned and deployed 40+ ML/DL models across computer vision, speech and predictive analytics, balancing accuracy against inference cost.',
        'Built real-time inference pipelines with 40% lower latency and 15–20% performance gains, productionised with AWS CI/CD at 99.9% uptime and 15% fewer deployment failures.',
      ],
      responsibilities: [
        'Designed, fine-tuned, and deployed 40+ ML/DL models, selecting architectures, tuning hyperparameters, and balancing accuracy against inference cost across computer vision, speech, and predictive analytics.',
        'Built real-time AI inference pipelines that reduced latency by 40% and improved model performance by 15–20% through feature engineering and optimization.',
        'Productionized AI systems with AWS DevOps CI/CD pipelines, maintaining 99.9% uptime and reducing deployment failures by 15%.',
      ],
    },
    {
      position: 'Web Developer',
      employer: 'Alasrah Tech',
      employmentType: 'Part-time',
      location: 'Rahim Yar Khan District, Punjab, Pakistan',
      period: 'Jan 2022 – Nov 2022',
      duration: '11 mos',
      previous: true,
      cvBullets: [
        'Built and delivered 5+ database-driven web applications with the MERN stack, improving page performance by 20% and search visibility through SEO.',
      ],
      responsibilities: [
        'Developed and deployed 5+ responsive, database-driven web applications using MERN stack and modern frontend and backend technologies.',
        'Improved website performance by 20% and achieved Google search rankings through SEO optimization.',
      ],
    },
  ],

  // Projects named explicitly in the updated CV. These are the authoritative
  // CV entries; seven of them predate the website catalogue and have no case
  // study page, which is recorded rather than hidden.
  cvProjects: [
    {
      group: 'Generative AI & LLM',
      title: 'Biomedical RAG Chatbot',
      subtitle: 'Domain-Specific Knowledge Retrieval',
      description:
        'Built a retrieval-augmented generation (RAG) system with Python, FAISS, SentenceTransformers and Ollama. Implemented PDF-to-JSON document processing, text chunking, vector embeddings, semantic similarity search and context-aware response generation.',
      stack: 'Python · FAISS · SentenceTransformers · Ollama',
      siteUrl: '/projects/biomedical-rag/',
    },
    {
      group: 'Generative AI & LLM',
      title: 'TB Research Chatbot',
      subtitle: 'PubMedBERT-Based RAG System',
      description:
        'Built a biomedical question-answering research system that combines PubMedBERT, FAISS and RAG architecture, with domain-specific retrieval and Urdu-language support for tuberculosis research.',
      stack: 'PubMedBERT · FAISS · RAG · Urdu NLP',
      siteUrl: '/projects/tb-research-chatbot/',
    },
    {
      group: 'Generative AI & LLM',
      title: 'Restaurant AI Chatbot',
      subtitle: 'Conversational assistant for restaurants',
      description: 'Built a conversational AI assistant for restaurants with an LLM API and Python.',
      stack: 'LLM API · Python',
      siteUrl: '/projects/restaurant-ai-chatbot/',
    },
    {
      group: 'Generative AI & LLM',
      title: 'Multilingual Content Automation',
      subtitle: 'Korean, Japanese and English pipelines',
      description: 'Built automated AI pipelines that generate content for Korean, Japanese and English audiences.',
      stack: 'LLM API · Python · multilingual pipelines',
      siteUrl: '/projects/multilingual-content/',
    },
    {
      group: 'Generative AI & LLM',
      title: 'Azerbaijani Transcription System',
      subtitle: 'Client delivery, Baku',
      description: 'Delivered an audio transcription system for a client in Baku, Azerbaijan.',
      stack: 'Speech-to-text · Python',
      siteUrl: '/projects/azerbaijani-transcription/',
    },
    {
      group: 'Generative AI & LLM',
      title: 'AI Transcription & Speaker Diarization System',
      subtitle: 'Speech-to-text with speaker separation',
      description: 'Built a speech-to-text system with speaker diarization that separates and attributes speakers.',
      stack: 'Whisper · Pyannote · Python · FastAPI',
      siteUrl: '/projects/transcription/',
    },
    {
      group: 'AI & Computer Vision',
      title: "Alzheimer's Disease Detection System",
      subtitle: 'Medical AI',
      description:
        'Built a deep learning model that analyses brain MRI scans to detect early signs of Alzheimer’s disease.',
      stack: 'PyTorch · 3D CNN · MRI preprocessing',
      siteUrl: '/projects/alzheimer/',
    },
    {
      group: 'AI & Computer Vision',
      title: 'Kidney Disease Detection System',
      subtitle: 'Medical AI',
      description: 'Built a deep learning model that detects kidney disease from medical imaging data.',
      stack: 'PyTorch · medical imaging',
      siteUrl: '/projects/kidney-disease/',
    },
    {
      group: 'AI & Computer Vision',
      title: 'Vehicle Detection & Tracking',
      subtitle: 'Computer vision',
      description:
        'Built a real-time detection and tracking system that distinguishes cars, buses, motorcycles and trucks.',
      stack: 'YOLO · DeepSORT · OpenCV',
      siteUrl: '/projects/vehicle/',
    },
    {
      group: 'AI & Computer Vision',
      title: 'Traffic Violation Detection',
      subtitle: 'Computer vision',
      description:
        'Built a computer vision system that detects traffic violations including red-light running, speeding and helmet violations.',
      stack: 'YOLOv8 · OpenCV · rule engines',
      siteUrl: '/projects/traffic/',
    },
    {
      group: 'AI & Computer Vision',
      title: 'QuantEye AI Attendance Platform',
      subtitle: 'Production face recognition',
      description:
        'Production face-recognition attendance platform with centralized management, organization-specific dashboards, and distributed client nodes.',
      stack: 'Python · face embeddings · RTSP · GPS verification',
      siteUrl: '/projects/quante/',
    },
    {
      group: 'AI & Computer Vision',
      title: 'AI Poultry Farm Monitoring System',
      subtitle: 'Client delivery, United Kingdom',
      description: 'Built a computer vision system that monitors poultry health and behaviour for a UK client.',
      stack: 'Object detection · OpenCV · Python',
      siteUrl: '/projects/poultry-farm/',
    },
    {
      group: 'AI & Computer Vision',
      title: 'Age & Gender Recognition',
      subtitle: 'Computer vision',
      description: 'Built a facial analysis pipeline that estimates age groups and gender from security feed snapshots.',
      stack: 'OpenCV · CNN classifiers',
      siteUrl: '/projects/age-gender/',
    },
    {
      group: 'AI & Computer Vision',
      title: 'Child Voice Detection',
      subtitle: 'Speech & audio AI',
      description: "Built an audio classifier that detects children's voices with 88% accuracy.",
      stack: 'Audio features · classifier ensemble',
      siteUrl: '/projects/child-voice/',
    },
    {
      group: 'AI & Computer Vision',
      title: 'Handwritten Text Recognition',
      subtitle: 'Computer vision / OCR',
      description: 'Built an OCR system for cursive and block handwriting with 85% accuracy.',
      stack: 'CRNN · OpenCV · sequence decoding',
      siteUrl: '/projects/handwritten/',
    },
    {
      group: 'AI & Computer Vision',
      title: 'Gesture-Based Home Automation',
      subtitle: 'Computer vision / IoT',
      description:
        'Built a vision-based interface that uses MediaPipe hand tracking to recognise gestures and control IoT devices.',
      stack: 'MediaPipe · OpenCV · MQTT',
      siteUrl: '/projects/home-gesture/',
    },
    {
      group: 'AI & Computer Vision',
      title: 'Real-Time Fire Detection',
      subtitle: 'Computer vision',
      description: 'Built an edge-first fire detection system with sub-2-second alert generation.',
      stack: 'YOLO · OpenCV · alerting pipeline',
      siteUrl: '/projects/fire/',
    },
  ],

  // Significant projects documented on the website (with architecture and
  // validation notes) that belong in the comprehensive CV beyond the CV list.
  catalogueHighlights: [
    'as2-gateway',
    'scrybix-final',
    'scrybix-testing',
    'qintellect-hub',
    'erp-sms',
    'brats',
    'genfedrepkg',
    'gemini-coder',
    'ixone',
    'swiftsales',
    'voicestudio',
    'scanguard',
  ],

  research: [
    {
      id: 'imquantum',
      title: 'IM-QUANTUM',
      subtitle: 'Integrated Multi-domain Quantum-Classical Infrastructure Simulator',
      status: 'Completed research',
      description:
        'Research on a hybrid quantum-classical infrastructure simulation platform integrating quantum protocols, classical computing, networking, orchestration, and hardware behaviour.',
      explored: [
        'Quantum communication protocols',
        'Quantum machine learning',
        'Error correction',
        'Intelligent resource allocation',
      ],
      limitations:
        'Simulation-based work. No physical quantum hardware was available, so all results are model-level rather than measured on a device.',
    },
    {
      id: 'dptara',
      title: 'DPTARA',
      subtitle: 'Dynamic Priority Thermal-Aware Resource Allocation Algorithm',
      status: 'Completed research',
      description:
        'Proposed an algorithm for energy-efficient computing resource management within the IM-QUANTUM research context.',
      explored: [
        'Thermal-aware scheduling',
        'Dynamic priority assignment',
        'Energy efficiency under compute load',
      ],
      limitations: 'Evaluated inside the IM-QUANTUM simulator, not on production data-centre hardware.',
    },
    {
      id: 'genfedrepkg',
      title: 'GenFedRepKG',
      subtitle:
        'A Generative Federated Learning Framework for Knowledge-Graph-Based Drug Repurposing',
      status: 'Ongoing research',
      description:
        'Ongoing research on privacy-preserving AI for biomedical knowledge graphs, integrating generative AI and federated learning approaches to support collaborative, privacy-aware drug repurposing research.',
      explored: [
        'Federated training across institutional nodes',
        'R-GCN knowledge-graph encoding',
        'VAE-based link prediction',
        'Differential privacy',
      ],
      limitations:
        'Ongoing. No publication, peer review or clinical validation is claimed. Public biomedical datasets only; no patient records were used.',
    },
  ],

  // Self-reported figures. Kept in the CV because the author supplied them;
  // never upgraded into "measured" evidence anywhere else.
  verificationFlags: [
    { claim: '4+ years of software development experience (Jan 2022–present)', basis: 'Employment history supplied by the author' },
    { claim: '4 years specialising in AI/ML engineering (Dec 2022–present)', basis: 'Employment history supplied by the author' },
    { claim: '40+ ML/DL models deployed at iAXON', basis: 'Self-reported; no model inventory supplied' },
    { claim: '40% latency reduction from real-time inference pipelines', basis: 'Self-reported; no benchmark record supplied' },
    { claim: '15–20% model performance improvement', basis: 'Self-reported; no before/after evaluation supplied' },
    { claim: '99.9% uptime maintained', basis: 'Self-reported; no monitoring export supplied' },
    { claim: '15% reduction in deployment failures', basis: 'Self-reported; no CI/CD metrics supplied' },
    { claim: '20% website performance improvement at Alasrah Tech', basis: 'Self-reported; no Lighthouse/WebPageTest record supplied' },
    { claim: '5+ web applications delivered at Alasrah Tech', basis: 'Self-reported' },
    { claim: "88% child voice detection accuracy", basis: 'Self-reported evaluation on the author’s own held-out split' },
    { claim: '85% handwritten text recognition accuracy', basis: 'Self-reported character accuracy on annotated samples' },
    { claim: "93% Alzheimer's detection accuracy", basis: 'Self-reported on a public MRI dataset' },
    { claim: '95% AI Daily Planner prediction accuracy', basis: 'Self-reported; no evaluation record supplied' },
  ],
};

// Derived: the CDN-friendly headline used in <title> tags.
export const PAGE_TITLE_SUFFIX = PROFILE.professionalHeadline;

export const metaDescriptions = {
  index:
    'Imran Khalid — AI/ML Engineer and AI & Machine Learning Team Lead at QIntellect Technologies. Generative AI, LLM and RAG systems, computer vision, speech processing, healthcare AI and MLOps, documented as engineering case studies.',
  resume:
    'Résumé of Imran Khalid, AI/ML Engineer and AI & Machine Learning Team Lead at QIntellect Technologies: production machine learning, LLM and RAG systems, computer vision, speech diarization and enterprise integration.',
};

export const documents = [
  {
    id: 'cv',
    file: '/resume.pdf',
    name: 'Professional CV',
    purpose:
      'The primary CV: profile, employment history, every listed project with its stack and scope in a table layout, technical skills, education, certifications and research across two pages.',
    meta: 'A4 · 2 pages · selectable text and links',
  },
  {
    id: 'ats',
    file: '/resume-ats.pdf',
    name: 'International ATS Résumé',
    purpose:
      'Single-column, parser-friendly résumé targeted at AI/ML, AI, Generative AI, LLM, RAG, Computer Vision and MLOps roles. Keyword-dense and short by design.',
    meta: 'A4 · 2 pages · applicant tracking systems',
  },
];
