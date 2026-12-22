# Semantic Checksum Engine

An integrity-first RAG verification engine built in Rust (`Axum`, `Tokio`, `SQLite`) that pairs deterministic semantic checks, Knowledge Graph (KG) triples, and local ONNX NLI auditing (`HHEM-2.1-Open`) to catch hallucinations, dropped conditions, negation flips, and numerical mismatches in LLM answers.

## Architecture & Verification Pipeline

1. **Document Ingestion (`src/ingest.rs`, `src/rag.rs`)**: Extracts text from `.pdf`, `.docx`, `.txt`, `.md`, `.csv`, and `.json`. PDF text is de-hyphenated across line wraps and stripped of `ORCID`, `arXiv`, `Corresponding Author`, and reference-list dump noise before chunking (`~600` chars per chunk, keeping headings attached to their content).
2. **Cluster-Aware Retrieval & KG Linking (`src/rag.rs`, `src/kg.rs`)**: Computes pairwise TF-IDF cosine similarity and verified specific entity overlap to group related documents into `DocCluster`s. Broad technology terms (e.g., `Generative AI`, `Large Language Models (LLMs)`, `Retrieval-Augmented Generation`) are filtered out so unrelated documents stay in separate clusters.
3. **LLM Synthesis with Finish-Reason Guard (`src/llm.rs`, `src/api.rs`)**: Sends retrieved chunks and scoped KG facts to Google Gemini (`generate_rag_answer_detailed`) and logs `finishReason`. Truncated responses (`finishReason != "STOP"` without terminal punctuation) are flagged as integrity failures rather than passing silently.
4. **Multi-Layer Verification (`src/extractor.rs`, `src/comparator.rs`, `src/nli.rs`)**:
   - **Tier 1 (Deterministic Checksum)**: Extracts conditions, negations, and quantities from ground truth and answer, checking numeric faithfulness, paraphrased negations, and mandatory clauses.
   - **Tier 2 (Optional Local ONNX NLI)**: Splits the answer into clean atomic claims (stripping markdown, citations, and attribution prefixes) and scores each claim against individual chunks, KG facts, and a compact combined premise using `HHEM-2.1-Open`.
5. **Real-Time Console (`static/index.html`)**: Served dynamically from `static/index.html` with `Cache-Control: no-cache, no-store, must-revalidate` and live SSE streams (`/api/v1/stream`, `/api/v1/events`) for audit reports, KG cluster graphs, and admin telemetry.

## Tech Stack

- **Backend**: Rust, `axum` 0.8 (multipart + SSE), `tokio`, `reqwest`, `tower-http`, `regex`, `tracing`
- **Persistence**: Embedded SQLite via `rusqlite` (`bundled`) for documents, chunks, KG triples, users, query history, preferences, and activity logs
- **Document Parsing**: `pdf-extract`, `zip`, `quick-xml`
- **Local NLI (Optional Tier 2)**: `ort` (ONNX Runtime), `tokenizers`, `ndarray` running `HHEM-2.1-Open`
- **LLM Generation**: Google Gemini REST API (`gemini-3.5-flash-lite` default, `gemini-3.8-flash` option)
- **Frontend**: Single-file vanilla HTML/CSS/JS (`static/index.html`) with HTML5 `<canvas>` force-directed KG clusters

## Project Structure

```text
semantic-checksum-engine/
├── Cargo.toml            # Crate dependencies and build configuration
├── Cargo.lock            # Locked dependency tree
├── .env.example          # Example environment variables (no secrets)
├── .gitignore            # Excludes target/, .env, *.db, models/, and temp files
├── README.md             # Project documentation
├── src/
│   ├── main.rs           # Server bootstrap, SQLite/NLI init, and router wiring
│   ├── api.rs            # Axum HTTP handlers, SSE streams, RAG pipeline, and suggestion builder
│   ├── auth.rs           # Bearer-token session extraction and SessionUser model
│   ├── comparator.rs     # Tier 1 deterministic semantic & RAG faithfulness comparator
│   ├── db.rs             # SQLite schema, migrations, user seeding, and persistence helpers
│   ├── extractor.rs      # Deterministic condition, negation, and quantity fingerprint extractor
│   ├── ingest.rs         # PDF/DOCX/text extraction, de-hyphenation, and metadata stripping
│   ├── kg.rs             # Knowledge Graph triple extraction, filtering, and 1-hop retrieval
│   ├── llm.rs            # Async Gemini REST client, KG JSON extraction, and finishReason parsing
│   ├── models.rs         # Shared domain structs (Claim, SemanticFingerprint, IntegrityReport)
│   ├── nli.rs            # Optional local ONNX HHEM-2.1-Open claim-level verifier
│   └── rag.rs            # Document chunking, TF-IDF retrieval, neighbor expansion, and clustering
└── static/
    └── index.html        # Matte dark-slate engineering console (UI v2)
```

## Local Setup & Quick Start

### Prerequisites
- Rust toolchain (`cargo` / `rustc`)
- A Google Gemini API key (optional at startup; required for live RAG queries and LLM KG extraction)

### 1. Configure Environment
```powershell
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY=...
```

### 2. Optional: Enable Tier 2 Local ONNX NLI (`HHEM-2.1-Open`)
Model weights are excluded from Git due to GitHub's 100 MB file limit. To enable Tier 2 claim-level NLI locally, place `model.onnx` and `tokenizer.json` from `vectara/hallucination_evaluation_model` (`HHEM-2.1-Open`) in:
```text
models/hhem-2.1-open/
├── model.onnx
└── tokenizer.json
```
If the `models/hhem-2.1-open/` directory is absent, the server logs a startup notice and runs cleanly in **Tier 1 Only** mode.

### 3. Build, Test, and Run
```powershell
cargo test
cargo run
```
Open `http://127.0.0.1:3000` (or `http://localhost:3000`). Demo accounts are listed directly on the login screen (`Quick Login / Demo Credentials`).

## Key Engineering Features

- **PDF De-Hyphenation & Noise Filtering**: Joins line-wrap hyphenations (`incorpo- rates` -> `incorporates`) and strips `ORCID`, `arXiv` stamps, `Corresponding Author` emails, and standalone bibliography dumps before chunking.
- **Cross-Document Cluster Separation**: Prevents false cross-document KG bridges when unrelated files share broad domain phrases (`Generative AI`, `Large Language Models (LLMs)`, `Retrieval-Augmented Generation`), rendering disconnected clusters as separate graphs and tables.
- **Positive-Grounding History Cleanup**: Rejects stale `query_history` starting suggestions referencing deleted documents or absent entities, and purges scoped/matching history rows on document deletion.
- **Atomic Claim Splitting**: Strips markdown, citations, and attribution prefixes (`Based on <doc>, ...`) and splits compound clauses before `HHEM-2.1-Open` scoring.
- **Answer-Truncation Guard**: Inspects Gemini `finishReason` and terminal punctuation so mid-sentence cutoffs cannot pass with an inflated confidence score.

## Known Limitations

- `HHEM-2.1-Open` is a compact NLI classifier (`512`-token window); complex multi-hop synthesis across several chunks can still score conservatively compared to a larger cross-encoder or LLM judge.
- Multi-column or layout-heavy PDF tables rely on `pdf-extract` text ordering and may require a dedicated table parser for dense financial/scientific layouts.
- Authentication uses an in-memory bearer token map backed by SQLite demo users and is intended for local/prototype evaluation rather than production multi-tenant deployment.

## Running Tests

```powershell
cargo test
cargo check
```
All 38 unit tests cover extraction, comparison, PDF cleaning, chunking, clustering, KG filtering, NLI claim splitting, Gemini response parsing, DB persistence, and suggestion grounding.
