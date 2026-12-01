// Summary-level project records.
//
// These seven projects are named in Imran's official CV but predate the case-
// study catalogue: no source code, architecture, screenshots, evaluation
// reports or repositories for them exist in this workspace, and none were
// supplied. They are therefore published as *summary records* — the CV's own
// description, the technologies the CV names, and nothing else.
//
// A summary record never carries an architecture diagram, a methodology, a
// challenge/solution pair, a metric or a deployment claim, because none of
// those can be sourced. The generator renders record pages without those
// sections at all, so the distinction is structural rather than cosmetic.
//
// If evidence arrives later, delete `record: true` and fill in the usual
// fields; the page becomes a full case study with no other change.

export const recordProjects = [
  {
    id: 'biomedical-rag',
    title: 'Biomedical RAG Chatbot',
    domain: 'nlp',
    record: true,
    featured: true,
    status: 'Completed',
    year: '2024',
    timeline: 'Summary record',
    team: 'Not disclosed',
    tagline: 'Domain-specific knowledge retrieval',
    overview:
      'Developed a retrieval-augmented generation system using Python, FAISS, SentenceTransformers, and Ollama. Implemented PDF-to-JSON document processing, text chunking, vector embeddings, semantic similarity search, and context-aware response generation.',
    tech: ['Python', 'FAISS', 'SentenceTransformers', 'Ollama', 'RAG'],
    links: { github: '#', demo: '#', documentation: '#' },
  },
  {
    id: 'tb-research-chatbot',
    title: 'TB Research Chatbot',
    domain: 'nlp',
    record: true,
    featured: true,
    status: 'Completed',
    year: '2024',
    timeline: 'Summary record',
    team: 'Not disclosed',
    tagline: 'PubMedBERT-based RAG system',
    overview:
      'Developed a biomedical question-answering research system integrating PubMedBERT, FAISS, and RAG architecture. Implemented domain-specific document retrieval and Urdu-language support for tuberculosis-related research information.',
    tech: ['PubMedBERT', 'FAISS', 'RAG', 'Urdu NLP'],
    links: { github: '#', demo: '#', documentation: '#' },
  },
  {
    id: 'restaurant-ai-chatbot',
    title: 'Restaurant AI Chatbot',
    domain: 'nlp',
    record: true,
    status: 'Completed',
    year: '2024',
    timeline: 'Summary record',
    team: 'Not disclosed',
    tagline: 'Conversational assistant for restaurants',
    overview: 'Conversational assistant for restaurants.',
    tech: ['Python', 'LLM API', 'Conversational AI'],
    links: { github: '#', demo: '#', documentation: '#' },
  },
  {
    id: 'multilingual-content',
    title: 'Multilingual Content Automation',
    domain: 'nlp',
    record: true,
    status: 'Completed',
    year: '2024',
    timeline: 'Summary record',
    team: 'QIntellect Technologies',
    tagline: 'Korean, Japanese and English content pipelines',
    overview: 'AI pipelines producing content for Korean, Japanese, and English audiences.',
    tech: ['Python', 'LLM API', 'Multilingual AI'],
    links: { github: '#', demo: '#', documentation: '#' },
  },
  {
    id: 'azerbaijani-transcription',
    title: 'Azerbaijani Transcription System',
    domain: 'speech',
    record: true,
    status: 'Completed',
    year: '2023',
    timeline: 'Summary record',
    team: 'Client delivery, Baku',
    tagline: 'Audio transcription for a client in Baku, Azerbaijan',
    overview: 'Audio transcription for a client in Baku, Azerbaijan.',
    tech: ['Python', 'Speech-to-text'],
    links: { github: '#', demo: '#', documentation: '#' },
  },
  {
    id: 'kidney-disease',
    title: 'Kidney Disease Detection System',
    domain: 'medical',
    record: true,
    status: 'Completed',
    year: '2024',
    timeline: 'Summary record',
    team: 'Not disclosed',
    tagline: 'Deep learning model for kidney disease detection',
    overview: 'Deep learning model for kidney disease detection.',
    tech: ['Deep Learning', 'Medical Imaging'],
    links: { github: '#', demo: '#', documentation: '#' },
  },
  {
    id: 'poultry-farm',
    title: 'AI Poultry Farm Monitoring',
    domain: 'cv',
    record: true,
    status: 'Completed',
    year: '2024',
    timeline: 'Summary record',
    team: 'Client delivery, United Kingdom',
    tagline: 'Computer vision monitoring for poultry health and behaviour',
    overview:
      'Computer vision system for monitoring poultry health and behaviour, developed for a UK client as part of QIntellect Technologies’ AI monitoring work.',
    tech: ['Python', 'OpenCV', 'Object Detection'],
    links: { github: '#', demo: '#', documentation: '#' },
  },
];
