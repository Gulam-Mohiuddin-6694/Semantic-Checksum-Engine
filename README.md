<div align="center">

# Semantic Checksum Engine

**An integrity-first RAG verification engine built in Rust (`Axum` / `Tokio` / `SQLite`) with deterministic semantic checks, knowledge graph triples, and local ONNX NLI auditing.**

<p>
  <img src="https://img.shields.io/badge/Rust-1.80%2B-000000?style=flat-square&logo=rust&logoColor=white" alt="Rust" />
  <img src="https://img.shields.io/badge/Axum-0.8-2563eb?style=flat-square" alt="Axum" />
  <img src="https://img.shields.io/badge/SQLite-Embedded-003b57?style=flat-square&logo=sqlite&logoColor=white" alt="SQLite" />
  <img src="https://img.shields.io/badge/ONNX-HHEM--2.1--Open-5a67d8?style=flat-square&logo=onnx&logoColor=white" alt="ONNX HHEM-2.1-Open" />
  <img src="https://img.shields.io/badge/Gemini-REST%20API-4285F4?style=flat-square&logo=googlegemini&logoColor=white" alt="Gemini API" />
  <img src="https://img.shields.io/badge/Tests-38%20Passing-22c55e?style=flat-square" alt="Tests: 38 Passing" />
</p>

<p>
  <a href="#system-architecture">Architecture</a> •
  <a href="#core-engineering-highlights">Features</a> •
  <a href="#tech-stack">Tech Stack</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#known-limitations">Limitations</a>
</p>

</div>

---

## Why This Project Exists

Standard RAG pipelines often produce fluent, confident-sounding answers while silently dropping mandatory conditions, flipping negations, altering numbers, cutting off mid-sentence, or blending unrelated documents that happen to share generic keywords.

**Semantic Checksum Engine** gates every generated answer through layered deterministic checks and local atomic-claim NLI (`HHEM-2.1-Open`) before computing a transparent confidence score and surfacing exact violations in real time.

---

## System Architecture

```mermaid
flowchart LR
    A["Document Upload (.pdf, .docx, .txt, .md, .csv, .json)"] --> B["PDF Noise Filter (De-hyphenation, ORCID & Bib Strip)"]
    B --> C["Chunking & Cluster Separation (compute_doc_relations)"]
    C --> D[("SQLite Storage: Docs, Chunks, KG Triples, History, Auth")]

    Q["User Query"] --> R["Hybrid Retrieval (Chunks + Scoped KG Triples)"]
    D --> R
    R --> G["Gemini Generation (finishReason & maxOutputTokens Guard)"]
    G --> V1["Tier 1: Deterministic Checksum (Conditions, Negations, Numbers)"]
    G --> V2["Tier 2: Local ONNX NLI (HHEM-2.1-Open Atomic Claims)"]
    V1 --> S["Confidence Score & Violation Audit"]
    V2 --> S
    S --> UI["Real-Time SSE Dashboard (static/index.html, no-cache)"]
```

---

## Core Engineering Highlights

| Layer | What It Does | Where It Lives |
| :--- | :--- | :--- |
| **PDF Cleaning & Extraction** | De-hyphenates line-wrap splits (`incorpo- rates` → `incorporates`) and strips `ORCID`, `arXiv` stamps, `Corresponding Author` emails, and bibliography dumps before chunking. | [`src/ingest.rs`](src/ingest.rs), [`src/rag.rs`](src/rag.rs) |
| **Cross-Document Cluster Separation** | Computes pairwise TF-IDF cosine similarity and filters out generic domain terms (`Generative AI`, `LLMs`, `RAG`) so unrelated documents stay in separate `DocCluster`s. | [`src/rag.rs`](src/rag.rs), [`src/api.rs`](src/api.rs) |
| **Deterministic Integrity & Comparator** | Extracts conditional clauses, explicit/implicit negations, and quantities to detect `MissingCondition`, `NegationFlip`, and `NumericalMismatch` without LLM calls. | [`src/comparator.rs`](src/comparator.rs), [`src/extractor.rs`](src/extractor.rs) |
| **Knowledge Graph & Metadata Filtering** | Extracts `(subject, predicate, object)` triples via Gemini or heuristic rules, rejects noisy `ORCID`/URL/email entities, and runs 1-hop entity retrieval. | [`src/kg.rs`](src/kg.rs), [`src/llm.rs`](src/llm.rs) |
| **Local ONNX NLI Auditing** | Splits answers into clean atomic claims (stripping markdown, citations, and `Based on <doc>,` prefixes, protecting abbreviations) and scores each claim with `HHEM-2.1-Open`. | [`src/nli.rs`](src/nli.rs) |
| **Answer Truncation Guard** | Logs Gemini `finishReason` and `chars`, joins multi-part responses, and flags mid-sentence cutoffs (`finishReason != "STOP"` without terminal punctuation) as integrity failures. | [`src/llm.rs`](src/llm.rs), [`src/api.rs`](src/api.rs) |
| **Positive-Grounding History Cleanup** | Rejects stale `query_history` starting suggestions referencing deleted documents or absent entities, and purges matching history rows on document deletion. | [`src/db.rs`](src/db.rs), [`src/api.rs`](src/api.rs) |
| **Live SSE Dashboard & Auth** | Serves `static/index.html` dynamically with `Cache-Control: no-cache, no-store, must-revalidate`, live SSE feeds (`/api/v1/stream`, `/api/v1/events`), and SQLite-backed user/admin sessions. | [`src/api.rs`](src/api.rs), [`src/auth.rs`](src/auth.rs), [`static/index.html`](static/index.html) |

---

## Tech Stack

| Component | Technology |
| :--- | :--- |
| **Web & Async Runtime** | Rust, `axum` 0.8 (multipart + SSE), `tokio`, `tower-http`, `reqwest` |
| **Database** | Embedded SQLite via `rusqlite` (`bundled`) |
| **Document Parsing** | `pdf-extract`, `zip`, `quick-xml`, `regex` |
| **Local NLI Inference** | `ort` (ONNX Runtime), `tokenizers`, `ndarray` (`HHEM-2.1-Open`) |
| **LLM Generation** | Google Gemini REST API (`gemini-3.5-flash-lite` default, `gemini-3.8-flash` option) |
| **Frontend** | Vanilla HTML/CSS/JS (`static/index.html`) with `<canvas>` force-directed KG clusters |

---

## Project Structure

```text
semantic-checksum-engine/
├── Cargo.toml            # Crate manifest and dependencies
├── Cargo.lock            # Locked Rust dependency tree
├── .env.example          # Template environment variables (no secrets)
├── .gitignore            # Excludes target/, .env, *.db, models/, and temp clutter
├── README.md             # Project documentation
├── src/
│   ├── main.rs           # Server bootstrap, SQLite/NLI initialization, and router setup
│   ├── api.rs            # Axum routes, SSE streams, RAG pipeline, and suggestion grounding
│   ├── auth.rs           # Bearer-token session extraction and SessionUser state
│   ├── comparator.rs     # Tier 1 deterministic semantic & RAG faithfulness comparator
│   ├── db.rs             # SQLite schema, user seeding, preferences, and query/activity logs
│   ├── extractor.rs      # Deterministic condition, negation, and quantity fingerprint extractor
│   ├── ingest.rs         # PDF/DOCX/text extraction, de-hyphenation, and metadata stripping
│   ├── kg.rs             # Knowledge Graph triple extraction, noise filtering, and 1-hop lookup
│   ├── llm.rs            # Async Gemini REST client, KG JSON extraction, and finishReason parsing
│   ├── models.rs         # Shared domain structs (Claim, SemanticFingerprint, IntegrityReport)
│   ├── nli.rs            # Optional local ONNX HHEM-2.1-Open claim-level verifier
│   └── rag.rs            # Document chunking, TF-IDF retrieval, neighbor expansion, and clustering
└── static/
    └── index.html        # Single-file dark-slate engineering console (UI v2)
```

---

## Quick Start

### Prerequisites

- **Rust toolchain** (`cargo` / `rustc`)
- **Google Gemini API key** (required for live RAG synthesis and LLM KG extraction)
- **Optional Tier 2 ONNX weights**: `model.onnx` and `tokenizer.json` from `HHEM-2.1-Open` (`vectara/hallucination_evaluation_model`), placed under `models/hhem-2.1-open/`

> **Note:** Model weights are excluded from Git via `.gitignore` because `model.onnx` exceeds GitHub's 100 MB file limit. If `models/hhem-2.1-open/` is not present, the engine starts cleanly in **Tier 1 Only** mode and all deterministic integrity checks still run.

### Setup & Run

```bash
git clone https://github.com/Gulam-Mohiuddin-6694/semantic-checksum-engine.git
cd semantic-checksum-engine
```

```powershell
# 1. Configure environment variables
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY=your_gemini_api_key_here

# 2. Run unit tests
cargo test

# 3. Start the server
cargo run
```

Open **[http://127.0.0.1:3000](http://127.0.0.1:3000)** in your browser. Demo user and admin credentials are displayed on the login screen under **Quick Login / Demo Credentials**.

---

## Verification & Tests

```powershell
cargo test
cargo check
```

- **`cargo test`** runs **38 unit tests** covering PDF de-hyphenation and metadata stripping, cross-document cluster separation, KG metadata filtering, atomic NLI claim splitting, Gemini `finishReason` / multi-part response parsing, truncation handling, and positive-grounding history cleanup.
- **`cargo check`** compiles cleanly with zero warnings.

---

## Known Limitations

- **`HHEM-2.1-Open` scope**: As a lightweight local classifier (`512`-token window), it can score conservatively on complex cross-chunk synthesis where an LLM-as-judge fallback would be stronger.
- **Complex PDF layouts**: Heavily formatted tables and multi-column academic/financial layouts depend on `pdf-extract` text ordering and would benefit from a dedicated layout-aware parser.
- **Reference prototype**: Designed as a self-contained verification engine and engineering console rather than a hardened multi-tenant production deployment.
