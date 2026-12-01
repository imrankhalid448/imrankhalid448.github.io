# Public demonstration readiness

**Status: nothing has been published, no repository has been created, and no client or
employer code has been copied.** This file records which projects *could* be opened up
safely, what each would need, and what is blocking.

The single highest-value change available to this portfolio is a public, reproducible
Generative AI artefact. The site currently claims a GenAI specialisation with two full case
studies, both of which are private. That is the gap.

## Ranking: safest to most sensitive

| Rank | Project | Public-demo suitability | Why |
| --- | --- | --- | --- |
| 1 | **Biomedical RAG Chatbot** | High | Built on public biomedical literature and a local model via Ollama; no client, no employer ownership, no personal data |
| 2 | **TB Research Chatbot** | High | Public tuberculosis literature; PubMedBERT is a public model; Urdu support is a differentiator |
| 3 | **Gemini Code Assistant** | Medium | Code is the author's own, but "indexed documentation" may include client repositories — needs a clean corpus |
| 4 | Azerbaijani Transcription System | Low | Client delivery in Baku; audio is client content |
| 5 | Multilingual Content Automation | Low | Employer work product |
| 6 | Restaurant AI Chatbot | Low | Client work; no documentation supplied |
| 7 | AI Transcription / Scrybix | None | Shared product, other contributors, commercial operation |

## Recommended demonstration: Biomedical RAG Chatbot

**Why this one.** It is the cleanest fit for the headline. It exercises retrieval, chunking,
embeddings, vector search and grounded generation — the exact stack a GenAI interviewer
tests — and it can be rebuilt entirely from public material.

**What would have to be published**

A new, self-contained repository built for demonstration. Not the original client code, and
not presented as production work. The page would say plainly: *reference implementation
rebuilt to demonstrate the retrieval architecture; the original system was delivered
privately.*

**What I need from you before this can start**

1. **Authorization** — written confirmation that you own the work and want it public.
2. **The corpus decision** — pick one: (a) a set of open-access PubMed Central articles on a
   single topic, (b) the open *PubMedQA* dataset, or (c) a public clinical guideline PDF set.
   I will not use any document that has not been cleared.
3. **The model** — local Ollama (Qwen/Llama) for a fully offline demo, or an API key you own.
   Local keeps it free and reproducible; API is simpler for a hosted demo.
4. **Original code or your notes** — anything you still have from the first build. Without
   it, the public repo is a fresh implementation and must be labelled as one.
5. **Hosting decision** — GitHub Pages cannot run it (Python). Options: Hugging Face Spaces
   (free, GPU-friendly, no cost), Render/Railway free tier, or a local-only repo with a
   Colab notebook. Your call; no paid service is assumed.

**Deliverables once unblocked** — professional README (problem, architecture, quickstart,
evaluation, limitations), architecture diagram (Mermaid, rendered in-repo), install
instructions with a pinned `requirements.txt`, three example question→answer pairs with
retrieved sources, evaluation methodology plus a small retrieval-quality script, `pytest`
suite covering chunking/embedding/retrieval, `.env.example`, and a security note covering
prompt-injection surface and document sanitisation.

**Honest framing.** The demo would appear on the site as *"Reference implementation —
rebuilt for demonstration"*, never as the original delivered system. That distinction is
non-negotiable; presenting a fresh build as client production work would be fabrication.

## Second candidate: TB Research Chatbot

Same readiness, one extra requirement: the Urdu-language path needs either a bilingual
evaluation set or an explicit statement that Urdu support is retrieval-side only. Without
that, the claim stays at summary-record level.

## What cannot be demonstrated, and why

Everything else in the catalogue is client- or employer-owned, contains confidential data,
or belongs to a multi-person product. Those pages say so. The right move for them is not a
demo but a **redacted technical write-up** — which the case studies already are, where
material exists.

## Blocker summary

| Need | Owner | Status |
| --- | --- | --- |
| Authorization to publish a rebuild | You | Blocked |
| Corpus selection | You | Blocked |
| Model choice (local vs API) | You | Blocked |
| Original code or notes | You | Blocked |
| Hosting choice | You | Blocked |

No repository, package, deployment or public artefact has been created in anticipation of
these decisions.
