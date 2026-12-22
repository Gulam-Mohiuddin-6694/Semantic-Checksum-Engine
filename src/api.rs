use std::collections::HashMap;
use std::convert::Infallible;
use std::path::Path;
use std::sync::{Arc, Mutex};

use axum::extract::{Multipart, Path as AxumPath, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use chrono::Utc;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use tokio::sync::{broadcast, RwLock};
use tokio_stream::wrappers::BroadcastStream;
use tokio_stream::{Stream, StreamExt as _};
use uuid::Uuid;

use crate::auth::{extract_bearer_token, extract_session_user, SessionUser};
use crate::comparator::{
    compare_fingerprints, compare_rag_answer_with_question, is_honest_abstention_sentence,
};
use crate::db::{self, ActivityLog, QueryHistoryRecord, UserPreferences};
use crate::extractor::extract_fingerprint;
use crate::ingest;
use crate::kg::{self, Triple};
use crate::llm;
use crate::models::{IntegrityReport, IntegrityStatus, ViolationType};
use crate::nli::{ClaimVerification, LocalNliVerifier};
use crate::rag::{
    chunk_document, compute_doc_relations, expand_with_neighbors, retrieve_multi_doc_balanced,
    retrieve_top_k, DocCluster, Document, RetrievedChunk,
};

const MAX_HISTORY: usize = 100;
const DEFAULT_INSTRUCTION: &str = "Summarize the following text concisely in one sentence.";
const RAG_INSTRUCTION: &str = "Answer the user's question concisely using ONLY the provided context. If multiple documents contain relevant information, synthesize the answer across all of them and cite which document each fact comes from.";

pub struct AppState {
    pub tx: broadcast::Sender<IntegrityReport>,
    pub events_tx: broadcast::Sender<String>,
    pub history: RwLock<Vec<IntegrityReport>>,
    pub documents: RwLock<Vec<Document>>,
    pub triples: RwLock<Vec<Triple>>,
    pub db: Arc<Mutex<Connection>>,
    pub sessions: Arc<RwLock<HashMap<String, SessionUser>>>,
    pub nli: Option<Arc<Mutex<LocalNliVerifier>>>,
    pub http_client: reqwest::Client,
    pub default_api_key: Option<String>,
    pub default_model: String,
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    model: String,
    has_env_key: bool,
    tier2_active: bool,
}

#[derive(Serialize)]
struct ErrorResponse {
    error: String,
}

#[derive(Deserialize)]
pub struct VerifyRequest {
    pub source_id: Option<String>,
    pub original_text: String,
    pub transformed_text: String,
}

#[derive(Deserialize)]
pub struct RunLlmRequest {
    pub source_id: Option<String>,
    pub original_text: String,
    pub instruction: Option<String>,
    pub api_key: Option<String>,
    pub model: Option<String>,
}

#[derive(Deserialize)]
pub struct CreateDocumentRequest {
    pub title: String,
    pub content: String,
}

#[derive(Deserialize)]
pub struct RagQueryRequest {
    pub question: String,
    pub doc_id: Option<Uuid>,
    pub top_k: Option<usize>,
    pub api_key: Option<String>,
    pub model: Option<String>,
    #[serde(default)]
    pub strict_mode: bool,
    #[serde(default)]
    pub clicked_suggestion: bool,
}

#[derive(Deserialize)]
pub struct UpdatePreferencesRequest {
    pub default_scope: Option<String>,
    pub default_top_k: Option<usize>,
    pub default_model: Option<String>,
    pub strict_mode_default: Option<bool>,
    pub recent_topics: Option<Vec<String>>,
}

#[derive(Deserialize)]
pub struct CreateUserRequest {
    pub username: String,
    pub display_name: String,
    pub password: String,
    pub role: Option<String>,
}

#[derive(Deserialize)]
pub struct SuggestionsQueryParams {
    pub doc_id: Option<Uuid>,
}

#[derive(Deserialize)]
pub struct KgQueryParams {
    pub doc_id: Option<Uuid>,
}

#[derive(Deserialize)]
pub struct LoginRequest {
    pub username: String,
    pub password: String,
}

#[derive(Serialize)]
struct LoginResponse {
    token: String,
    username: String,
    display_name: String,
    role: String,
}

#[derive(Serialize)]
struct AdminUserSummary {
    username: String,
    display_name: String,
    role: String,
    last_login: Option<String>,
    upload_count: usize,
    query_count: usize,
}

#[derive(Serialize)]
struct AdminActivityResponse {
    users: Vec<AdminUserSummary>,
    logs: Vec<ActivityLog>,
}

#[derive(Serialize)]
struct ConfidenceBreakdown {
    integrity_score: u8,
    retrieval_score: u8,
    kg_support_count: usize,
    nli_score: Option<u8>,
    tier2_active: bool,
}

#[derive(Debug, Clone, Serialize)]
struct SuggestionAction {
    label: String,
    query: String,
    target_doc_id: Option<Uuid>,
}

#[derive(Serialize)]
struct RagQueryResponse {
    question: String,
    retrieved_chunks: Vec<RetrievedChunk>,
    retrieved_triples: Vec<Triple>,
    answer: String,
    confidence_score: u8,
    confidence_breakdown: ConfidenceBreakdown,
    claim_verifications: Vec<ClaimVerification>,
    is_abstention: bool,
    low_confidence_warning: bool,
    disconnected_query_warning: Option<String>,
    suggested_prompts: Vec<String>,
    suggestion_actions: Vec<SuggestionAction>,
    report: IntegrityReport,
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/api/v1/config", get(config_handler))
        .route("/api/v1/events", get(events_stream_handler))
        .route("/api/v1/auth/login", post(login_handler))
        .route("/api/v1/auth/logout", post(logout_handler))
        .route("/api/v1/auth/me", get(me_handler))
        .route("/api/v1/auth/demo-accounts", get(demo_accounts_handler))
        .route(
            "/api/v1/user/preferences",
            get(get_preferences_handler).put(put_preferences_handler),
        )
        .route("/api/v1/user/suggestions", get(user_suggestions_handler))
        .route("/api/v1/admin/activity", get(admin_activity_handler))
        .route("/api/v1/admin/users", post(admin_create_user_handler))
        .route(
            "/api/v1/admin/users/{username}",
            delete(admin_delete_user_handler),
        )
        .route("/api/v1/verify", post(verify))
        .route("/api/v1/run-llm", post(run_llm))
        .route("/api/v1/history", get(history))
        .route("/api/v1/stream", get(stream_reports))
        .route("/api/v1/documents", get(list_documents).post(create_document))
        .route("/api/v1/documents/upload", post(upload_document))
        .route("/api/v1/documents/{id}", delete(delete_document_handler))
        .route("/api/v1/kg", get(list_kg_triples))
        .route("/api/v1/kg/relations", get(kg_relations_handler))
        .route("/api/v1/kg/rebuild", post(rebuild_kg_handler))
        .route("/api/v1/rag-query", post(rag_query))
        .with_state(state)
}

pub async fn index_handler() -> impl IntoResponse {
    let html = tokio::fs::read_to_string("static/index.html")
        .await
        .unwrap_or_else(|_| include_str!("../static/index.html").to_string());

    (
        [
            (
                axum::http::header::CACHE_CONTROL,
                "no-cache, no-store, must-revalidate",
            ),
            (axum::http::header::PRAGMA, "no-cache"),
            (axum::http::header::EXPIRES, "0"),
        ],
        Html(html),
    )
}

async fn health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "ok",
        model: state.default_model.clone(),
        has_env_key: state.default_api_key.is_some(),
        tier2_active: state.nli.is_some(),
    })
}

async fn config_handler(State(state): State<Arc<AppState>>) -> Response {
    let mut models: Vec<String> = std::env::var("GEMINI_MODELS")
        .ok()
        .map(|raw| {
            raw.split(',')
                .map(|m| m.trim().to_string())
                .filter(|m| !m.is_empty())
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    if models.is_empty() {
        models = vec![
            "gemini-3.5-flash-lite".to_string(),
            "gemini-3.8-flash".to_string(),
        ];
    }
    if !models.iter().any(|m| m == &state.default_model) {
        models.insert(0, state.default_model.clone());
    }

    let total_documents = state.documents.read().await.len();
    let total_triples = state.triples.read().await.len();
    let active_sessions = state.sessions.read().await.len();
    let tier2_active = state.nli.is_some();

    Json(serde_json::json!({
        "available_models": models,
        "default_model": state.default_model,
        "verifier_label": if tier2_active { "Tier 1 + ONNX" } else { "Tier 1 Only" },
        "tier2_active": tier2_active,
        "has_env_key": state.default_api_key.is_some(),
        "total_documents": total_documents,
        "total_triples": total_triples,
        "active_sessions": active_sessions
    }))
    .into_response()
}

async fn events_stream_handler(
    State(state): State<Arc<AppState>>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let rx = state.events_tx.subscribe();
    let stream = BroadcastStream::new(rx).filter_map(|msg| match msg {
        Ok(json) => Some(Ok(Event::default().data(json))),
        Err(_) => None,
    });
    Sse::new(stream).keep_alive(KeepAlive::default())
}

fn emit_event(state: &AppState, event_type: &str, data: serde_json::Value) {
    let payload = serde_json::json!({
        "type": event_type,
        "data": data,
        "timestamp": Utc::now().to_rfc3339()
    });
    let _ = state.events_tx.send(payload.to_string());
}

async fn verify(
    State(state): State<Arc<AppState>>,
    Json(req): Json<VerifyRequest>,
) -> Json<IntegrityReport> {
    let source_id = req
        .source_id
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "manual-verify".to_string());

    let orig_fp = extract_fingerprint(&source_id, &req.original_text);
    let trans_fp = extract_fingerprint(&format!("{source_id}-transformed"), &req.transformed_text);
    let report = compare_fingerprints(&orig_fp, &trans_fp, None);

    record_and_broadcast(&state, &report).await;
    Json(report)
}

async fn run_llm(
    State(state): State<Arc<AppState>>,
    Json(req): Json<RunLlmRequest>,
) -> Response {
    let api_key = req
        .api_key
        .map(|k| k.trim().to_string())
        .filter(|k| !k.is_empty())
        .or_else(|| state.default_api_key.clone());

    let Some(api_key) = api_key else {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "Missing Gemini API key: provide `api_key` in the request or set GEMINI_API_KEY in .env".to_string(),
            }),
        )
            .into_response();
    };

    let model = req
        .model
        .map(|m| m.trim().to_string())
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| state.default_model.clone());

    let instruction = req
        .instruction
        .map(|i| i.trim().to_string())
        .filter(|i| !i.is_empty())
        .unwrap_or_else(|| DEFAULT_INSTRUCTION.to_string());

    let source_id = req
        .source_id
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "llm-verify".to_string());

    let transformed_text = match llm::generate_transformation(
        &state.http_client,
        &api_key,
        &model,
        &instruction,
        &req.original_text,
    )
    .await
    {
        Ok(text) => text,
        Err(err) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(ErrorResponse { error: err }),
            )
                .into_response();
        }
    };

    let orig_fp = extract_fingerprint(&source_id, &req.original_text);
    let trans_fp = extract_fingerprint(&format!("{source_id}-llm"), &transformed_text);
    let report = compare_fingerprints(&orig_fp, &trans_fp, Some(model));

    record_and_broadcast(&state, &report).await;
    (StatusCode::OK, Json(report)).into_response()
}

async fn history(State(state): State<Arc<AppState>>) -> Json<Vec<IntegrityReport>> {
    let guard = state.history.read().await;
    Json(guard.clone())
}

async fn list_documents(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if extract_session_user(&headers, &state).await.is_none() {
        return (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "Authentication required.".to_string(),
            }),
        )
            .into_response();
    }
    let guard = state.documents.read().await;
    (StatusCode::OK, Json(guard.clone())).into_response()
}

async fn create_document(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<CreateDocumentRequest>,
) -> Response {
    let Some(user) = extract_session_user(&headers, &state).await else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "Authentication required.".to_string(),
            }),
        )
            .into_response();
    };
    let title = req.title.trim().to_string();
    let content = req.content.trim().to_string();
    if title.is_empty() || content.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "Both `title` and `content` must be non-empty.".to_string(),
            }),
        )
            .into_response();
    }

    let id = Uuid::new_v4();
    let chunks = chunk_document(id, &title, &content);
    let doc = Document {
        id,
        title,
        file_type: "text".to_string(),
        content,
        chunks,
        created_at: Utc::now(),
    };

    if let Err(err) = persist_and_store_document(&state, &doc).await {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse { error: err }),
        )
            .into_response();
    }

    log_activity(
        &state,
        Some(&user),
        "UPLOAD_DOC",
        format!("Uploaded document: {}", doc.title),
    );

    (StatusCode::OK, Json(doc)).into_response()
}

async fn upload_document(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    mut multipart: Multipart,
) -> Response {
    let Some(user) = extract_session_user(&headers, &state).await else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "Authentication required.".to_string(),
            }),
        )
            .into_response();
    };
    let mut filename: Option<String> = None;
    let mut file_bytes: Option<Vec<u8>> = None;
    let mut custom_title: Option<String> = None;

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or_default().to_string();
        if name == "file" {
            filename = field.file_name().map(str::to_string);
            match field.bytes().await {
                Ok(bytes) => file_bytes = Some(bytes.to_vec()),
                Err(err) => {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(ErrorResponse {
                            error: format!("Failed to read uploaded file: {err}"),
                        }),
                    )
                        .into_response();
                }
            }
        } else if name == "title" {
            if let Ok(text) = field.text().await {
                let trimmed = text.trim().to_string();
                if !trimmed.is_empty() {
                    custom_title = Some(trimmed);
                }
            }
        }
    }

    let Some(bytes) = file_bytes else {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "Missing `file` field in multipart upload.".to_string(),
            }),
        )
            .into_response();
    };

    let raw_filename = filename.unwrap_or_else(|| "uploaded.txt".to_string());
    let content = match ingest::extract_text_from_bytes(&raw_filename, &bytes) {
        Ok(text) => text,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(ErrorResponse { error: err }),
            )
                .into_response();
        }
    };

    let file_type = Path::new(&raw_filename)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_lowercase)
        .filter(|e| !e.is_empty())
        .unwrap_or_else(|| "text".to_string());

    let title = custom_title.unwrap_or_else(|| {
        Path::new(&raw_filename)
            .file_stem()
            .and_then(|s| s.to_str())
            .map(str::to_string)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| raw_filename.clone())
    });

    let id = Uuid::new_v4();
    let chunks = chunk_document(id, &title, &content);
    let doc = Document {
        id,
        title,
        file_type,
        content,
        chunks,
        created_at: Utc::now(),
    };

    if let Err(err) = persist_and_store_document(&state, &doc).await {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse { error: err }),
        )
            .into_response();
    }

    log_activity(
        &state,
        Some(&user),
        "UPLOAD_DOC",
        format!("Uploaded document: {}", doc.title),
    );

    (StatusCode::OK, Json(doc)).into_response()
}

async fn delete_document_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Response {
    if extract_session_user(&headers, &state).await.is_none() {
        return (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "Authentication required.".to_string(),
            }),
        )
            .into_response();
    }
    let deleted_title = {
        let docs = state.documents.read().await;
        docs.iter()
            .find(|d| d.id.to_string() == id)
            .map(|d| d.title.clone())
    };

    let deleted = {
        let mut conn = match state.db.lock() {
            Ok(guard) => guard,
            Err(err) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: format!("Database lock error: {err}"),
                    }),
                )
                    .into_response();
            }
        };
        match db::delete_document(&mut conn, &id) {
            Ok(true) => {
                let _ = db::purge_query_history_for_doc(&conn, &id, deleted_title.as_deref());
                true
            }
            Ok(false) => false,
            Err(err) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: format!("Database delete error: {err}"),
                    }),
                )
                    .into_response();
            }
        }
    };

    if !deleted {
        return (
            StatusCode::NOT_FOUND,
            Json(ErrorResponse {
                error: format!("Document '{id}' not found."),
            }),
        )
            .into_response();
    }

    {
        let mut docs = state.documents.write().await;
        docs.retain(|d| d.id.to_string() != id);
    }
    {
        let mut triples = state.triples.write().await;
        triples.retain(|t| t.doc_id.to_string() != id);
    }

    emit_event(&state, "doc_deleted", serde_json::json!({ "doc_id": id }));
    emit_event(&state, "kg_updated", serde_json::json!({ "doc_id": id }));

    (
        StatusCode::OK,
        Json(serde_json::json!({ "deleted": true, "id": id })),
    )
        .into_response()
}

#[derive(Serialize)]
struct PerDocRebuildStatus {
    doc_id: Uuid,
    title: String,
    triple_count: usize,
    source: String,
    error: Option<String>,
}

async fn extract_triples_for_doc(
    state: &AppState,
    doc: &Document,
    existing_entities: &[String],
) -> (Vec<Triple>, &'static str, Option<String>) {
    let Some(api_key) = state.default_api_key.as_deref() else {
        let heur = kg::extract_triples(doc.id, &doc.title, &doc.content);
        return (
            heur,
            "heuristic",
            Some("GEMINI_API_KEY not configured".to_string()),
        );
    };

    let mut last_err: Option<String> = None;
    for attempt in 0..2 {
        if attempt > 0 {
            tokio::time::sleep(std::time::Duration::from_millis(800)).await;
        }
        match llm::extract_kg_triples_with_llm(
            &state.http_client,
            api_key,
            &state.default_model,
            doc.id,
            &doc.title,
            &doc.chunks,
            &doc.content,
            existing_entities,
        )
        .await
        {
            Ok(llm_triples) if !llm_triples.is_empty() => {
                return (llm_triples, "llm", None);
            }
            Ok(_) => {
                last_err = Some("LLM returned 0 triples".to_string());
            }
            Err(err) => {
                let retryable = err.contains("429")
                    || err.contains("503")
                    || err.contains("502")
                    || err.contains("Failed to send");
                last_err = Some(err);
                if !retryable {
                    break;
                }
            }
        }
    }

    let heur = kg::extract_triples(doc.id, &doc.title, &doc.content);
    (heur, "heuristic", last_err)
}

fn collect_canonical_entities(triples: &[Triple]) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut entities = Vec::new();
    for t in triples {
        for candidate in [&t.subject, &t.object] {
            let trimmed = candidate.trim();
            if !trimmed.is_empty() && seen.insert(trimmed.to_lowercase()) {
                entities.push(trimmed.to_string());
                if entities.len() >= 40 {
                    return entities;
                }
            }
        }
    }
    entities
}

fn connected_entities_for_doc(
    target_doc: &Document,
    other_docs: &[Document],
    existing_triples: &[Triple],
) -> Vec<String> {
    if other_docs.is_empty() {
        return Vec::new();
    }
    let mut combined_docs = Vec::with_capacity(other_docs.len() + 1);
    combined_docs.push(target_doc.clone());
    combined_docs.extend(other_docs.iter().cloned());

    let (relations, _) = compute_doc_relations(&combined_docs, existing_triples);
    let target_id = target_doc.id.to_string();
    let connected_ids: std::collections::HashSet<String> = relations
        .into_iter()
        .filter(|r| r.connected && (r.doc_a_id == target_id || r.doc_b_id == target_id))
        .map(|r| {
            if r.doc_a_id == target_id {
                r.doc_b_id
            } else {
                r.doc_a_id
            }
        })
        .collect();

    if connected_ids.is_empty() {
        return Vec::new();
    }

    let connected_triples: Vec<Triple> = existing_triples
        .iter()
        .filter(|t| connected_ids.contains(&t.doc_id.to_string()))
        .cloned()
        .collect();
    collect_canonical_entities(&connected_triples)
}

async fn persist_and_store_document(state: &AppState, doc: &Document) -> Result<(), String> {
    let existing_entities = {
        let docs_guard = state.documents.read().await;
        let triples_guard = state.triples.read().await;
        connected_entities_for_doc(doc, &docs_guard, &triples_guard)
    };

    let (new_triples, _, _) = extract_triples_for_doc(state, doc, &existing_entities).await;

    {
        let mut conn = state
            .db
            .lock()
            .map_err(|e| format!("Database lock error: {e}"))?;
        db::insert_document(&mut conn, doc)
            .map_err(|e| format!("Failed to persist document in SQLite: {e}"))?;
        db::insert_triples(&mut conn, &new_triples)
            .map_err(|e| format!("Failed to persist KG triples in SQLite: {e}"))?;
    }

    {
        let mut guard = state.documents.write().await;
        guard.push(doc.clone());
    }
    let triple_count = new_triples.len();
    {
        let mut guard = state.triples.write().await;
        guard.extend(new_triples);
    }
    emit_event(
        state,
        "doc_uploaded",
        serde_json::json!({ "doc_id": doc.id, "title": doc.title }),
    );
    emit_event(
        state,
        "kg_updated",
        serde_json::json!({ "doc_id": doc.id, "triple_count": triple_count }),
    );
    Ok(())
}

async fn list_kg_triples(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(params): Query<KgQueryParams>,
) -> Response {
    if extract_session_user(&headers, &state).await.is_none() {
        return (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "Authentication required.".to_string(),
            }),
        )
            .into_response();
    }
    let docs = state.documents.read().await.clone();
    let all_triples = state.triples.read().await.clone();
    let (relations, clusters) = compute_doc_relations(&docs, &all_triples);
    let triples: Vec<Triple> = match params.doc_id {
        Some(doc_id) => all_triples
            .into_iter()
            .filter(|t| t.doc_id == doc_id)
            .collect(),
        None => all_triples,
    };
    (
        StatusCode::OK,
        Json(serde_json::json!({
            "triples": triples,
            "relations": relations,
            "clusters": clusters
        })),
    )
        .into_response()
}

async fn kg_relations_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    if extract_session_user(&headers, &state).await.is_none() {
        return (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "Authentication required.".to_string(),
            }),
        )
            .into_response();
    }
    let docs = state.documents.read().await.clone();
    let triples = state.triples.read().await.clone();
    let (relations, clusters) = compute_doc_relations(&docs, &triples);
    let disconnected_pairs: Vec<_> = relations.iter().filter(|r| !r.connected).cloned().collect();
    (
        StatusCode::OK,
        Json(serde_json::json!({
            "relations": relations,
            "clusters": clusters,
            "disconnected_pairs": disconnected_pairs
        })),
    )
        .into_response()
}

async fn rebuild_kg_handler(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if extract_session_user(&headers, &state).await.is_none() {
        return (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "Authentication required.".to_string(),
            }),
        )
            .into_response();
    }
    let docs_snapshot = {
        let guard = state.documents.read().await;
        guard.clone()
    };
    let prev_triples_snapshot = {
        let guard = state.triples.read().await;
        guard.clone()
    };

    let mut rebuilt_triples: Vec<Triple> = Vec::new();
    let mut processed_docs: Vec<Document> = Vec::new();
    let mut per_doc: Vec<PerDocRebuildStatus> = Vec::with_capacity(docs_snapshot.len());

    for (idx, doc) in docs_snapshot.iter().enumerate() {
        if idx > 0 && state.default_api_key.is_some() {
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        }

        let existing_entities = connected_entities_for_doc(doc, &processed_docs, &rebuilt_triples);
        let (mut doc_triples, source, error) =
            extract_triples_for_doc(&state, doc, &existing_entities).await;
        processed_docs.push(doc.clone());

        if doc_triples.is_empty() {
            let preserved: Vec<Triple> = prev_triples_snapshot
                .iter()
                .filter(|t| t.doc_id == doc.id)
                .cloned()
                .collect();
            if !preserved.is_empty() {
                doc_triples = preserved;
            }
        }

        let triple_count = doc_triples.len();
        println!(
            "KG rebuild [{}/{}] '{}' ({}) -> {} triples [{}]",
            idx + 1,
            docs_snapshot.len(),
            doc.title,
            doc.id,
            triple_count,
            source
        );
        tracing::info!(
            "KG rebuild [{}/{}] '{}' -> {} triples ({})",
            idx + 1,
            docs_snapshot.len(),
            doc.title,
            triple_count,
            source
        );

        per_doc.push(PerDocRebuildStatus {
            doc_id: doc.id,
            title: doc.title.clone(),
            triple_count,
            source: source.to_string(),
            error,
        });
        rebuilt_triples.extend(doc_triples);
    }

    {
        let mut conn = match state.db.lock() {
            Ok(g) => g,
            Err(err) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: format!("Database lock error: {err}"),
                    }),
                )
                    .into_response();
            }
        };
        if let Err(err) = db::replace_all_triples(&mut conn, &rebuilt_triples) {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: format!("Failed to persist rebuilt KG triples: {err}"),
                }),
            )
                .into_response();
        }
    }

    let total_triples = rebuilt_triples.len();
    {
        let mut guard = state.triples.write().await;
        *guard = rebuilt_triples;
    }

    emit_event(
        &state,
        "kg_updated",
        serde_json::json!({ "total_triples": total_triples, "rebuilt": true }),
    );

    (
        StatusCode::OK,
        Json(serde_json::json!({
            "documents_processed": docs_snapshot.len(),
            "total_triples": total_triples,
            "per_doc": per_doc
        })),
    )
        .into_response()
}

async fn rag_query(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<RagQueryRequest>,
) -> Response {
    let Some(user) = extract_session_user(&headers, &state).await else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "Authentication required.".to_string(),
            }),
        )
            .into_response();
    };
    let retrieved_triples = {
        let triples = state.triples.read().await;
        match req.doc_id {
            Some(id) => {
                let scoped: Vec<Triple> = triples.iter().filter(|t| t.doc_id == id).cloned().collect();
                kg::retrieve_related_triples(&scoped, &req.question, 8)
            }
            None => kg::retrieve_related_triples(&triples, &req.question, 8),
        }
    };

    let top_k = req.top_k.unwrap_or(4);
    let mut retrieved_chunks = {
        let docs = state.documents.read().await;
        match req.doc_id {
            Some(id) => {
                let scoped_docs: Vec<Document> =
                    docs.iter().filter(|d| d.id == id).cloned().collect();
                let base_chunks = retrieve_top_k(&scoped_docs, &req.question, top_k);
                let mut expanded = expand_with_neighbors(&scoped_docs, base_chunks, 1);
                expanded.truncate(6);
                expanded
            }
            None => {
                let mut kg_entities = Vec::new();
                for t in &retrieved_triples {
                    kg_entities.push(t.subject.clone());
                    kg_entities.push(t.object.clone());
                }
                let base_chunks =
                    retrieve_multi_doc_balanced(&docs, &req.question, &kg_entities, 6);
                let mut expanded = expand_with_neighbors(&docs, base_chunks, 1);
                expanded.truncate(8);
                expanded
            }
        }
    };
    let _ = &mut retrieved_chunks;

    if retrieved_chunks.is_empty() {
        return (
            StatusCode::NOT_FOUND,
            Json(ErrorResponse {
                error: "No relevant policy chunks found in knowledge base.".to_string(),
            }),
        )
            .into_response();
    }

    let api_key = req
        .api_key
        .map(|k| k.trim().to_string())
        .filter(|k| !k.is_empty())
        .or_else(|| state.default_api_key.clone());

    let Some(api_key) = api_key else {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "Missing Gemini API key: provide `api_key` in the request or set GEMINI_API_KEY in .env".to_string(),
            }),
        )
            .into_response();
    };

    let model = req
        .model
        .map(|m| m.trim().to_string())
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| state.default_model.clone());

    let chunks_context = retrieved_chunks
        .iter()
        .map(|rc| format!("[Document: {}]\n{}", rc.chunk.doc_title, rc.chunk.text))
        .collect::<Vec<_>>()
        .join("\n\n");

    let kg_sentences: Vec<String> = retrieved_triples
        .iter()
        .map(|t| format!("{} {} {}.", t.subject, t.predicate, t.object))
        .collect();

    let kg_context = if retrieved_triples.is_empty() {
        String::new()
    } else {
        let facts = retrieved_triples
            .iter()
            .map(|t| {
                format!(
                    "- [Document: {}] {} {} {}.",
                    t.doc_title, t.subject, t.predicate, t.object
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        format!("\n\nVerified Facts by Document:\n{facts}")
    };

    let prompt_input = format!(
        "Retrieved Policy Chunks:\n{chunks_context}{kg_context}\n\nQuestion: {}",
        req.question
    );

    let (answer, finish_reason) = match llm::generate_rag_answer_detailed(
        &state.http_client,
        &api_key,
        &model,
        RAG_INSTRUCTION,
        &prompt_input,
        req.strict_mode,
    )
    .await
    {
        Ok(parsed) => (parsed.text, parsed.finish_reason),
        Err(err) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(ErrorResponse { error: err }),
            )
                .into_response();
        }
    };

    let finish_non_stop = finish_reason
        .as_deref()
        .is_some_and(|r| !r.eq_ignore_ascii_case("STOP"));
    let missing_terminal_punct =
        !answer.trim_end().ends_with(['.', '!', '?', '"', '\'', ')', ']']);
    let is_truncated_fragment = finish_non_stop && missing_terminal_punct;

    let full_ground_truth = if kg_sentences.is_empty() {
        chunks_context.clone()
    } else {
        format!("{chunks_context}\n\n{}", kg_sentences.join(" "))
    };

    let orig_fp = extract_fingerprint("rag-ground-truth", &full_ground_truth);
    let trans_fp = extract_fingerprint("rag-llm-answer", &answer);
    let mut report = compare_rag_answer_with_question(
        &orig_fp,
        &trans_fp,
        &req.question,
        Some(model),
    );
    if is_truncated_fragment {
        report.violations.push(crate::models::Violation {
            violation_type: crate::models::ViolationType::DroppedEntity,
            severity: 45,
            original_snippet: "Complete sentence expected".to_string(),
            transformed_snippet: Some(answer.chars().rev().take(60).collect::<String>().chars().rev().collect()),
            explanation: format!(
                "LLM response was truncated mid-sentence (finishReason={}) and lacks terminal punctuation.",
                finish_reason.as_deref().unwrap_or("UNKNOWN")
            ),
        });
        let total_sev: u16 = report.violations.iter().map(|v| u16::from(v.severity)).sum();
        report.risk_score = total_sev.min(100) as u8;
        report.status = IntegrityStatus::Failed;
    }

    let abstention = is_context_abstention(&answer) || is_honest_abstention_sentence(&answer);

    let (nli_score, claim_verifications): (Option<u8>, Vec<ClaimVerification>) = if abstention {
        (None, Vec::new())
    } else if let Some(nli_arc) = state.nli.clone() {
        let mut sorted_chunks = retrieved_chunks.clone();
        sorted_chunks.sort_by(|a, b| b.score.total_cmp(&a.score));
        let chunk_texts: Vec<String> = sorted_chunks
            .into_iter()
            .map(|rc| rc.chunk.text)
            .collect();
        let ans_clone = answer.clone();
        let kg_clone = kg_sentences.clone();
        match tokio::task::spawn_blocking(move || {
            let mut guard = nli_arc
                .lock()
                .map_err(|e| format!("NLI mutex poisoned: {e}"))?;
            guard.verify_claims(&chunk_texts, &kg_clone, &ans_clone)
        })
        .await
        {
            Ok(Ok((p, verifs))) => (
                Some((p * 100.0).round().clamp(0.0, 100.0) as u8),
                verifs,
            ),
            Ok(Err(err)) => {
                tracing::warn!("Tier 2 NLI claim verification failed: {err}");
                (None, Vec::new())
            }
            Err(err) => {
                tracing::warn!("Tier 2 NLI task join failed: {err}");
                (None, Vec::new())
            }
        }
    } else {
        (None, Vec::new())
    };

    if matches!(nli_score, Some(score) if score >= 75) {
        report.violations.retain(|v| {
            !(matches!(v.violation_type, ViolationType::NegationFlip)
                && v.explanation.starts_with("Answer omits negation"))
        });
        let total_sev: u16 = report
            .violations
            .iter()
            .map(|v| u16::from(v.severity))
            .sum();
        report.risk_score = total_sev.min(100) as u8;
        report.status = if report.risk_score >= 30 {
            IntegrityStatus::Failed
        } else {
            IntegrityStatus::Passed
        };
    }

    let integrity_score = 100u8.saturating_sub(report.risk_score);
    let top_chunk_score = retrieved_chunks.first().map(|c| c.score).unwrap_or(0.0);
    let base_retrieval = (top_chunk_score * 40.0).clamp(0.0, 90.0).round() as u8;
    let kg_bonus = if retrieved_triples.is_empty() { 0 } else { 10 };
    let retrieval_score = base_retrieval.saturating_add(kg_bonus).min(100);

    let raw_confidence = match nli_score {
        Some(nli) => ((integrity_score as f32 * 0.55)
            + (nli as f32 * 0.30)
            + (retrieval_score as f32 * 0.15))
            .round() as u8,
        None => ((integrity_score as f32 * 0.80) + (retrieval_score as f32 * 0.20)).round() as u8,
    };
    let mut confidence_score = if report.risk_score > 0 {
        raw_confidence.min(integrity_score)
    } else {
        raw_confidence
    };
    if abstention {
        confidence_score = confidence_score.min(50);
    }
    if is_truncated_fragment {
        confidence_score = confidence_score.min(45);
    }

    let confidence_breakdown = ConfidenceBreakdown {
        integrity_score,
        retrieval_score,
        kg_support_count: retrieved_triples.len(),
        nli_score,
        tier2_active: state.nli.is_some(),
    };

    let (all_docs_snapshot, all_triples_snapshot) = {
        let docs = state.documents.read().await.clone();
        let triples = state.triples.read().await.clone();
        (docs, triples)
    };
    let (_, clusters) = compute_doc_relations(&all_docs_snapshot, &all_triples_snapshot);

    let disconnected_query_warning = detect_disconnected_query_warning(
        &req.question,
        req.doc_id,
        &all_docs_snapshot,
        &all_triples_snapshot,
        &clusters,
    );

    let ans_lower = answer.to_lowercase();
    let reports_no_connection = disconnected_query_warning.is_some()
        && (abstention
            || ans_lower.contains("no semantic connection")
            || ans_lower.contains("no connection")
            || ans_lower.contains("not connected")
            || ans_lower.contains("unrelated"));

    let low_confidence_warning = !abstention
        && !reports_no_connection
        && (confidence_score < 50 || nli_score.is_some_and(|s| s < 50));

    let (all_suggested_prompts, all_suggestion_actions) = build_suggested_prompts_with_actions(
        &req.question,
        &retrieved_chunks,
        &retrieved_triples,
        &all_docs_snapshot,
        &all_triples_snapshot,
        &clusters,
        req.doc_id,
    );
    let show_suggestions = low_confidence_warning
        || (abstention && all_suggestion_actions.iter().any(|a| a.target_doc_id.is_some()));
    let (suggested_prompts, suggestion_actions) = if show_suggestions {
        (all_suggested_prompts, all_suggestion_actions)
    } else {
        (Vec::new(), Vec::new())
    };

    record_and_broadcast(&state, &report).await;

    log_activity(
        &state,
        Some(&user),
        "RAG_QUERY",
        format!(
            "Query: \"{}\" (Confidence: {}%, Status: {:?})",
            req.question, confidence_score, report.status
        ),
    );

    {
        let qh = QueryHistoryRecord {
            id: Uuid::new_v4().to_string(),
            username: user.username.clone(),
            question: req.question.clone(),
            doc_scope: req.doc_id.map(|d| d.to_string()).unwrap_or_default(),
            confidence_score,
            nli_score,
            clicked_suggestion: req.clicked_suggestion,
            created_at: Utc::now().to_rfc3339(),
        };
        if let Ok(conn) = state.db.lock() {
            let _ = db::insert_query_history(&conn, &qh);
        }
    }

    (
        StatusCode::OK,
        Json(RagQueryResponse {
            question: req.question,
            retrieved_chunks,
            retrieved_triples,
            answer,
            confidence_score,
            confidence_breakdown,
            claim_verifications,
            is_abstention: abstention,
            low_confidence_warning,
            disconnected_query_warning,
            suggested_prompts,
            suggestion_actions,
            report,
        }),
    )
        .into_response()
}

fn is_clean_entity(s: &str) -> bool {
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed.chars().count() > 35 {
        return false;
    }
    if trimmed.split_whitespace().count() > 4 {
        return false;
    }
    if trimmed.contains("->")
        || trimmed
            .chars()
            .any(|c| matches!(c, '.' | ',' | '"' | '\'' | '≠' | '=' | ':' | ';' | '(' | ')' | '[' | ']'))
    {
        return false;
    }
    true
}

fn truncate_at_word_boundary(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let byte_limit = trimmed
        .char_indices()
        .nth(max_chars)
        .map(|(idx, _)| idx)
        .unwrap_or(trimmed.len());
    let slice = &trimmed[..byte_limit];
    let cut = slice
        .rfind(char::is_whitespace)
        .filter(|&pos| pos > 0)
        .unwrap_or(byte_limit);
    trimmed[..cut]
        .trim_end_matches(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | ':'))
        .to_string()
}

fn contains_word_ci(haystack_lower: &str, needle_lower: &str) -> bool {
    let needle_trimmed = needle_lower.trim();
    if needle_trimmed.is_empty() {
        return false;
    }
    let bytes = haystack_lower.as_bytes();
    let n_len = needle_trimmed.len();
    let mut start = 0;
    while let Some(rel_idx) = haystack_lower[start..].find(needle_trimmed) {
        let abs_idx = start + rel_idx;
        let end_idx = abs_idx + n_len;
        let left_ok = abs_idx == 0 || !bytes[abs_idx - 1].is_ascii_alphanumeric();
        let right_ok = end_idx == bytes.len() || !bytes[end_idx].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = abs_idx + 1;
        if start >= bytes.len() {
            break;
        }
    }
    false
}

fn entity_present_in_doc(entity: &str, doc: &Document, doc_triples: &[&Triple]) -> bool {
    let entity_lower = entity.trim().to_lowercase();
    if entity_lower.is_empty() {
        return false;
    }
    if contains_word_ci(&doc.title.to_lowercase(), &entity_lower)
        || contains_word_ci(&doc.content.to_lowercase(), &entity_lower)
    {
        return true;
    }
    doc_triples.iter().any(|t| {
        contains_word_ci(&t.subject.to_lowercase(), &entity_lower)
            || contains_word_ci(&t.object.to_lowercase(), &entity_lower)
    })
}

fn strip_suggestion_wrappers(question: &str, all_docs: &[Document]) -> String {
    static WHAT_DOES_RE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"(?i)^what does\s+.+?\s+(?:state|say)\s+about\s+").expect("valid regex")
    });
    static QUOTE_FROM_RE: std::sync::LazyLock<regex::Regex> = std::sync::LazyLock::new(|| {
        regex::Regex::new(r"(?i)^quote the exact section from\s+.+?\s+that answers:\s*")
            .expect("valid regex")
    });
    static TRAILING_IN_DOC_RE: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| {
            regex::Regex::new(r"(?i)\s+(?:mentioned\s+)?in\s+[A-Za-z0-9_().-]+\??$")
                .expect("valid regex")
        });

    let mut s = question.trim().to_string();
    let prefixes = [
        "list only the exact facts about",
        "what specific numbers, dates, or conditions apply to",
        "quote the exact section from",
    ];
    loop {
        let lower = s.to_lowercase();
        let mut changed = false;

        for prefix in prefixes {
            if lower.starts_with(prefix) {
                s = s[prefix.len()..].trim().to_string();
                changed = true;
                break;
            }
        }
        if changed {
            continue;
        }

        if let Some(m) = WHAT_DOES_RE.find(&s) {
            s = s[m.end()..].trim().to_string();
            continue;
        }
        if let Some(m) = QUOTE_FROM_RE.find(&s) {
            s = s[m.end()..].trim().to_string();
            continue;
        }

        let mut stripped_doc_suffix = false;
        for d in all_docs {
            let title_lower = d.title.trim().to_lowercase();
            if title_lower.is_empty() {
                continue;
            }
            for suffix in [
                format!(" mentioned in {title_lower}?"),
                format!(" mentioned in {title_lower}"),
                format!(" in {title_lower}?"),
                format!(" in {title_lower}"),
            ] {
                if s.to_lowercase().ends_with(&suffix) {
                    let new_len = s.len().saturating_sub(suffix.len());
                    s = s[..new_len].trim().to_string();
                    stripped_doc_suffix = true;
                    break;
                }
            }
            if stripped_doc_suffix {
                break;
            }
        }
        if stripped_doc_suffix {
            continue;
        }

        if let Some(m) = TRAILING_IN_DOC_RE.find(&s) {
            s = s[..m.start()].trim().to_string();
            continue;
        }

        break;
    }

    s.trim_end_matches('?').trim().to_string()
}

pub(crate) fn find_cross_cluster_redirect(
    question: &str,
    current_doc_id: Option<Uuid>,
    all_docs: &[Document],
    all_triples: &[Triple],
    clusters: &[DocCluster],
) -> Option<(String, Uuid, String)> {
    let cur_id = current_doc_id?;
    let cur_id_str = cur_id.to_string();
    let cur_doc = all_docs.iter().find(|d| d.id == cur_id)?;
    let cur_doc_triples: Vec<&Triple> = all_triples.iter().filter(|t| t.doc_id == cur_id).collect();

    let cur_cluster_docs: std::collections::HashSet<&str> = clusters
        .iter()
        .find(|c| c.doc_ids.iter().any(|id| id == &cur_id_str))
        .map(|c| c.doc_ids.iter().map(String::as_str).collect())
        .unwrap_or_default();

    let q_lower = question.to_lowercase();
    let q_tokens: Vec<String> = question
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 4)
        .map(str::to_lowercase)
        .collect();

    // 1. Check clean entities in other clusters, ensuring the entity is NOT present in current_doc
    for t in all_triples {
        let t_doc = t.doc_id.to_string();
        if cur_cluster_docs.contains(t_doc.as_str()) || t_doc == cur_id_str {
            continue;
        }
        for cand in [&t.subject, &t.object] {
            if !is_clean_entity(cand) {
                continue;
            }
            let cand_trim = cand.trim();
            let cand_lower = cand_trim.to_lowercase();
            let matches_full = contains_word_ci(&q_lower, &cand_lower);
            let matches_token = cand_lower
                .split_whitespace()
                .any(|w| w.len() >= 4 && q_tokens.iter().any(|qt| qt == w));
            if (matches_full || matches_token)
                && !entity_present_in_doc(cand_trim, cur_doc, &cur_doc_triples)
            {
                return Some((cand_trim.to_string(), t.doc_id, t.doc_title.clone()));
            }
        }
    }

    // 2. Fallback: check raw content of docs in other clusters, ensuring the token is NOT in current_doc
    for doc in all_docs {
        let d_id = doc.id.to_string();
        if cur_cluster_docs.contains(d_id.as_str()) || d_id == cur_id_str {
            continue;
        }
        let d_lower = doc.content.to_lowercase();
        if let Some(hit) = q_tokens
            .iter()
            .find(|qt| contains_word_ci(&d_lower, qt) && !entity_present_in_doc(qt, cur_doc, &cur_doc_triples))
        {
            return Some((hit.clone(), doc.id, doc.title.clone()));
        }
    }

    None
}

#[cfg(test)]
pub(crate) fn build_suggested_prompts(
    question: &str,
    retrieved_chunks: &[RetrievedChunk],
    kg_triples: &[Triple],
    all_docs: &[Document],
    all_triples: &[Triple],
    clusters: &[DocCluster],
    explicit_doc_id: Option<Uuid>,
) -> Vec<String> {
    build_suggested_prompts_with_actions(
        question,
        retrieved_chunks,
        kg_triples,
        all_docs,
        all_triples,
        clusters,
        explicit_doc_id,
    )
    .0
}

fn build_suggested_prompts_with_actions(
    question: &str,
    retrieved_chunks: &[RetrievedChunk],
    kg_triples: &[Triple],
    all_docs: &[Document],
    all_triples: &[Triple],
    clusters: &[DocCluster],
    explicit_doc_id: Option<Uuid>,
) -> (Vec<String>, Vec<SuggestionAction>) {
    let top_doc_id = explicit_doc_id
        .or_else(|| retrieved_chunks.first().map(|rc| rc.chunk.doc_id))
        .or_else(|| kg_triples.first().map(|t| t.doc_id));

    let top_doc_title = explicit_doc_id
        .and_then(|id| all_docs.iter().find(|d| d.id == id).map(|d| d.title.as_str()))
        .or_else(|| retrieved_chunks.first().map(|rc| rc.chunk.doc_title.as_str()))
        .or_else(|| kg_triples.first().map(|t| t.doc_title.as_str()))
        .unwrap_or("the document");

    let mut actions: Vec<SuggestionAction> = Vec::new();

    if let Some((matched_entity, other_doc_id, other_doc_title)) =
        find_cross_cluster_redirect(question, top_doc_id, all_docs, all_triples, clusters)
    {
        if other_doc_title != top_doc_title {
            actions.push(SuggestionAction {
                label: format!(
                    "'{matched_entity}' appears in {other_doc_title}, not {top_doc_title} — search in {other_doc_title} instead?"
                ),
                query: format!("What does {other_doc_title} say about {matched_entity}?"),
                target_doc_id: Some(other_doc_id),
            });
        }
    }

    let same_cluster_ids: std::collections::HashSet<String> = match top_doc_id {
        Some(tid) => {
            let tid_str = tid.to_string();
            clusters
                .iter()
                .find(|c| c.doc_ids.iter().any(|id| id == &tid_str))
                .map(|c| c.doc_ids.iter().cloned().collect())
                .unwrap_or_else(|| std::iter::once(tid_str).collect())
        }
        None => all_docs.iter().map(|d| d.id.to_string()).collect(),
    };

    let scoped_triple = kg_triples
        .iter()
        .chain(all_triples.iter())
        .find(|t| {
            same_cluster_ids.contains(&t.doc_id.to_string())
                && (is_clean_entity(&t.subject) || is_clean_entity(&t.object))
        });

    let clean_entity = scoped_triple.and_then(|t| {
        if is_clean_entity(&t.subject) {
            Some((t.subject.trim(), t.doc_title.as_str()))
        } else if is_clean_entity(&t.object) {
            Some((t.object.trim(), t.doc_title.as_str()))
        } else {
            None
        }
    });

    let unwrapped = strip_suggestion_wrappers(question, all_docs);
    let is_already_template = unwrapped.to_lowercase() != question.trim().trim_end_matches('?').trim().to_lowercase();
    let query_focus: String = unwrapped
        .split_whitespace()
        .filter(|w| w.len() >= 3)
        .take(5)
        .collect::<Vec<_>>()
        .join(" ");
    let focus_contains_doc_title = all_docs.iter().any(|d| {
        let tl = d.title.trim().to_lowercase();
        !tl.is_empty() && query_focus.to_lowercase().contains(&tl)
    });
    let valid_focus = query_focus.chars().count() >= 3 && !focus_contains_doc_title;

    let short_question = truncate_at_word_boundary(&unwrapped, 72);

    if !is_already_template && valid_focus {
        if let Some((entity, owner_title)) = clean_entity {
            let p1 = format!("List only the exact facts about {entity} mentioned in {owner_title}");
            let p2 = format!(
                "What specific numbers, dates, or conditions apply to {query_focus} in {owner_title}?"
            );
            actions.push(SuggestionAction {
                label: p1.clone(),
                query: p1,
                target_doc_id: None,
            });
            actions.push(SuggestionAction {
                label: p2.clone(),
                query: p2,
                target_doc_id: None,
            });
            if !short_question.is_empty()
                && !short_question.to_lowercase().contains(&owner_title.to_lowercase())
            {
                let p3 = format!(
                    "Quote the exact section from {owner_title} that answers: {short_question}"
                );
                actions.push(SuggestionAction {
                    label: p3.clone(),
                    query: p3,
                    target_doc_id: None,
                });
            }
        }
    }

    for fallback in [
        format!("Summarize the key sections of {top_doc_title}"),
        format!("List the specific numbers, dates, and conditions in {top_doc_title}"),
        format!("What rules or exceptions are defined in {top_doc_title}?"),
    ] {
        actions.push(SuggestionAction {
            label: fallback.clone(),
            query: fallback,
            target_doc_id: None,
        });
    }

    let q_norm = question.trim().to_lowercase();
    let mut seen = std::collections::HashSet::new();
    let mut out_labels = Vec::new();
    let mut out_actions = Vec::new();
    for act in actions {
        let norm = act.label.trim().to_lowercase();
        let is_redirect = act.target_doc_id.is_some();
        let title_duped = !is_redirect
            && top_doc_title.len() >= 4
            && act.label.matches(top_doc_title).count() > 1;
        let broken_grammar = act.label.to_lowercase().contains("apply to what does");
        if norm != q_norm
            && !title_duped
            && !broken_grammar
            && (is_redirect
                || is_query_cluster_consistent(&act.label, all_docs, all_triples, clusters))
            && seen.insert(norm)
        {
            out_labels.push(act.label.clone());
            out_actions.push(act);
            if out_labels.len() >= 3 {
                break;
            }
        }
    }
    (out_labels, out_actions)
}

fn doc_cluster_index(doc_id: &str, clusters: &[DocCluster]) -> Option<usize> {
    clusters
        .iter()
        .position(|c| c.doc_ids.iter().any(|id| id == doc_id))
}

fn query_mentions_term(q_lower: &str, term: &str) -> bool {
    let t = term.trim().to_lowercase();
    if t.chars().count() < 4 {
        return false;
    }
    if t.contains(' ') {
        return q_lower.contains(&t);
    }
    q_lower
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .any(|w| w == t)
}

pub(crate) fn is_query_cluster_consistent(
    query: &str,
    docs: &[Document],
    triples: &[Triple],
    clusters: &[DocCluster],
) -> bool {
    if clusters.len() < 2 {
        return true;
    }
    let q_lower = query.to_lowercase();

    let mut mentioned_doc_clusters: std::collections::HashSet<usize> =
        std::collections::HashSet::new();
    for d in docs {
        let title_lower = d.title.trim().to_lowercase();
        if title_lower.chars().count() >= 4 && q_lower.contains(&title_lower) {
            if let Some(cidx) = doc_cluster_index(&d.id.to_string(), clusters) {
                mentioned_doc_clusters.insert(cidx);
            }
        }
    }

    // Group clean entities by their normalized text -> set of cluster indices that own them
    let mut entity_clusters: HashMap<String, std::collections::HashSet<usize>> = HashMap::new();
    for t in triples {
        let Some(cidx) = doc_cluster_index(&t.doc_id.to_string(), clusters) else {
            continue;
        };
        for cand in [&t.subject, &t.object] {
            if is_clean_entity(cand) {
                entity_clusters
                    .entry(cand.trim().to_lowercase())
                    .or_default()
                    .insert(cidx);
            }
        }
    }

    if mentioned_doc_clusters.len() >= 2 {
        return false;
    }

    if let Some(&target_cluster) = mentioned_doc_clusters.iter().next() {
        for (entity, owning_clusters) in &entity_clusters {
            if query_mentions_term(&q_lower, entity) && !owning_clusters.contains(&target_cluster) {
                return false;
            }
        }
    }

    true
}

pub(crate) fn detect_disconnected_query_warning(
    question: &str,
    explicit_doc_id: Option<Uuid>,
    docs: &[Document],
    triples: &[Triple],
    clusters: &[DocCluster],
) -> Option<String> {
    if clusters.len() < 2 {
        return None;
    }
    let q_lower = question.to_lowercase();

    let mut touched_clusters: Vec<(usize, String)> = Vec::new();
    let mut seen_cidx = std::collections::HashSet::new();

    if let Some(id) = explicit_doc_id {
        let id_str = id.to_string();
        if let Some(cidx) = doc_cluster_index(&id_str, clusters) {
            let title = docs
                .iter()
                .find(|d| d.id == id)
                .map(|d| d.title.clone())
                .unwrap_or_else(|| clusters[cidx].doc_titles.join(", "));
            if seen_cidx.insert(cidx) {
                touched_clusters.push((cidx, title));
            }
        }
    }

    for d in docs {
        let title_lower = d.title.trim().to_lowercase();
        if title_lower.chars().count() >= 4 && q_lower.contains(&title_lower) {
            if let Some(cidx) = doc_cluster_index(&d.id.to_string(), clusters) {
                if seen_cidx.insert(cidx) {
                    touched_clusters.push((cidx, d.title.clone()));
                }
            }
        }
    }

    // Collect entity -> owning clusters so shared entities don't falsely trigger a split
    let mut entity_owners: HashMap<String, Vec<(usize, String)>> = HashMap::new();
    for t in triples {
        if let Some(cidx) = doc_cluster_index(&t.doc_id.to_string(), clusters) {
            for cand in [&t.subject, &t.object] {
                if is_clean_entity(cand) {
                    entity_owners
                        .entry(cand.trim().to_lowercase())
                        .or_default()
                        .push((cidx, t.doc_title.clone()));
                }
            }
        }
    }

    for (entity, owners) in &entity_owners {
        if !query_mentions_term(&q_lower, entity) {
            continue;
        }
        let unique_cidxs: std::collections::HashSet<usize> =
            owners.iter().map(|(c, _)| *c).collect();
        if unique_cidxs.len() == 1 {
            let (cidx, ref title) = owners[0];
            if seen_cidx.insert(cidx) {
                touched_clusters.push((cidx, title.clone()));
            }
        }
    }

    if touched_clusters.len() >= 2 {
        let (_, ref title_a) = touched_clusters[0];
        let (_, ref title_b) = touched_clusters[1];
        return Some(format!(
            "No semantic connection exists between '{}' and '{}'. They belong to separate document clusters.",
            title_a, title_b
        ));
    }

    None
}

async fn login_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<LoginRequest>,
) -> Response {
    let username = req.username.trim().to_string();
    let user_rec = {
        let conn = match state.db.lock() {
            Ok(g) => g,
            Err(err) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: format!("Database lock error: {err}"),
                    }),
                )
                    .into_response();
            }
        };
        match db::verify_user_credentials(&conn, &username, &req.password) {
            Ok(u) => u,
            Err(err) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: format!("Auth query error: {err}"),
                    }),
                )
                    .into_response();
            }
        }
    };

    let Some(user_rec) = user_rec else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "Invalid username or password.".to_string(),
            }),
        )
            .into_response();
    };

    let token = Uuid::new_v4().to_string();
    let now = Utc::now().to_rfc3339();
    let session = SessionUser {
        username: user_rec.username.clone(),
        display_name: user_rec.display_name.clone(),
        role: user_rec.role.clone(),
        login_time: now,
    };

    {
        let mut sessions = state.sessions.write().await;
        sessions.insert(token.clone(), session.clone());
    }

    log_activity(
        &state,
        Some(&session),
        "LOGIN",
        "Signed in to workspace".to_string(),
    );

    (
        StatusCode::OK,
        Json(LoginResponse {
            token,
            username: user_rec.username,
            display_name: user_rec.display_name,
            role: user_rec.role,
        }),
    )
        .into_response()
}

async fn logout_handler(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Some(token) = extract_bearer_token(&headers) {
        let mut sessions = state.sessions.write().await;
        sessions.remove(&token);
    }
    (
        StatusCode::OK,
        Json(serde_json::json!({ "logged_out": true })),
    )
        .into_response()
}

async fn me_handler(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    match extract_session_user(&headers, &state).await {
        Some(user) => (StatusCode::OK, Json(user)).into_response(),
        None => (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "Not authenticated.".to_string(),
            }),
        )
            .into_response(),
    }
}

async fn demo_accounts_handler(State(state): State<Arc<AppState>>) -> Response {
    let accounts = {
        let conn = match state.db.lock() {
            Ok(g) => g,
            Err(err) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: format!("Database lock error: {err}"),
                    }),
                )
                    .into_response();
            }
        };
        match db::list_demo_accounts(&conn) {
            Ok(list) => list,
            Err(err) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: format!("Failed to load demo accounts: {err}"),
                    }),
                )
                    .into_response();
            }
        }
    };

    (StatusCode::OK, Json(accounts)).into_response()
}

async fn admin_activity_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    let Some(user) = extract_session_user(&headers, &state).await else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "Authentication required.".to_string(),
            }),
        )
            .into_response();
    };

    if user.role != "admin" {
        return (
            StatusCode::FORBIDDEN,
            Json(ErrorResponse {
                error: "Admin privileges required.".to_string(),
            }),
        )
            .into_response();
    }

    let (all_users, logs) = {
        let conn = match state.db.lock() {
            Ok(g) => g,
            Err(err) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: format!("Database lock error: {err}"),
                    }),
                )
                    .into_response();
            }
        };
        let users = match db::list_all_users(&conn) {
            Ok(u) => u,
            Err(err) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: format!("Failed to load users: {err}"),
                    }),
                )
                    .into_response();
            }
        };
        let logs = match db::load_activity_logs(&conn, 500) {
            Ok(l) => l,
            Err(err) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: format!("Failed to load activity logs: {err}"),
                    }),
                )
                    .into_response();
            }
        };
        (users, logs)
    };

    let users_summary = all_users
        .into_iter()
        .map(|u| {
            let mut last_login: Option<String> = None;
            let mut upload_count = 0usize;
            let mut query_count = 0usize;
            for log in logs.iter().filter(|l| l.username == u.username) {
                match log.action.as_str() {
                    "LOGIN" => {
                        if last_login.is_none() {
                            last_login = Some(log.timestamp.clone());
                        }
                    }
                    "UPLOAD_DOC" => upload_count += 1,
                    "RAG_QUERY" => query_count += 1,
                    _ => {}
                }
            }
            AdminUserSummary {
                username: u.username,
                display_name: u.display_name,
                role: u.role,
                last_login,
                upload_count,
                query_count,
            }
        })
        .collect();

    (
        StatusCode::OK,
        Json(AdminActivityResponse {
            users: users_summary,
            logs,
        }),
    )
        .into_response()
}

fn log_activity(state: &AppState, user: Option<&SessionUser>, action: &str, details: String) {
    let (username, display_name) = match user {
        Some(u) => (u.username.clone(), u.display_name.clone()),
        None => ("anonymous".to_string(), "Anonymous".to_string()),
    };
    let entry = ActivityLog {
        id: Uuid::new_v4().to_string(),
        username,
        display_name,
        action: action.to_string(),
        details,
        timestamp: Utc::now().to_rfc3339(),
    };
    if let Ok(conn) = state.db.lock() {
        if let Err(err) = db::insert_activity_log(&conn, &entry) {
            tracing::warn!("Failed to record activity log: {err}");
        }
    }
    emit_event(
        state,
        "activity_logged",
        serde_json::json!({
            "username": entry.username,
            "action": entry.action,
            "details": entry.details
        }),
    );
}

async fn get_preferences_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    let Some(user) = extract_session_user(&headers, &state).await else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "Authentication required.".to_string(),
            }),
        )
            .into_response();
    };

    let prefs = {
        let conn = match state.db.lock() {
            Ok(g) => g,
            Err(err) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: format!("Database lock error: {err}"),
                    }),
                )
                    .into_response();
            }
        };
        db::get_user_preferences(&conn, &user.username).unwrap_or(None)
    };

    let effective = prefs.unwrap_or_else(|| UserPreferences {
        username: user.username,
        default_scope: String::new(),
        default_top_k: 2,
        default_model: state.default_model.clone(),
        strict_mode_default: false,
        recent_topics: Vec::new(),
        updated_at: Utc::now().to_rfc3339(),
    });

    (StatusCode::OK, Json(effective)).into_response()
}

async fn put_preferences_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<UpdatePreferencesRequest>,
) -> Response {
    let Some(user) = extract_session_user(&headers, &state).await else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "Authentication required.".to_string(),
            }),
        )
            .into_response();
    };

    let saved = {
        let conn = match state.db.lock() {
            Ok(g) => g,
            Err(err) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: format!("Database lock error: {err}"),
                    }),
                )
                    .into_response();
            }
        };
        let existing = db::get_user_preferences(&conn, &user.username)
            .unwrap_or(None)
            .unwrap_or_else(|| UserPreferences {
                username: user.username.clone(),
                default_scope: String::new(),
                default_top_k: 2,
                default_model: state.default_model.clone(),
                strict_mode_default: false,
                recent_topics: Vec::new(),
                updated_at: Utc::now().to_rfc3339(),
            });

        let updated = UserPreferences {
            username: user.username,
            default_scope: req.default_scope.unwrap_or(existing.default_scope),
            default_top_k: req.default_top_k.unwrap_or(existing.default_top_k).clamp(1, 5),
            default_model: req
                .default_model
                .filter(|m| !m.trim().is_empty())
                .unwrap_or(existing.default_model),
            strict_mode_default: req
                .strict_mode_default
                .unwrap_or(existing.strict_mode_default),
            recent_topics: req.recent_topics.unwrap_or(existing.recent_topics),
            updated_at: Utc::now().to_rfc3339(),
        };

        if let Err(err) = db::upsert_user_preferences(&conn, &updated) {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ErrorResponse {
                    error: format!("Failed to save preferences: {err}"),
                }),
            )
                .into_response();
        }
        updated
    };

    (StatusCode::OK, Json(saved)).into_response()
}

async fn user_suggestions_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(params): Query<SuggestionsQueryParams>,
) -> Response {
    let user = extract_session_user(&headers, &state).await;
    let docs = state.documents.read().await.clone();
    let triples = state.triples.read().await.clone();
    let (_, clusters) = compute_doc_relations(&docs, &triples);

    let scoped_triples: Vec<Triple> = match params.doc_id {
        Some(id) => triples
            .iter()
            .filter(|t| t.doc_id == id)
            .cloned()
            .collect(),
        None => triples.clone(),
    };

    let history = if let Some(ref u) = user {
        state
            .db
            .lock()
            .ok()
            .and_then(|conn| db::load_user_query_history(&conn, &u.username, 10).ok())
            .unwrap_or_default()
    } else {
        Vec::new()
    };

    let mut suggestions = build_cluster_starting_suggestions(
        &docs,
        &scoped_triples,
        &clusters,
        &history,
        params.doc_id,
    );
    suggestions.truncate(3);

    Json(serde_json::json!({ "suggestions": suggestions })).into_response()
}

pub(crate) fn is_query_grounded_in_active_docs(
    query: &str,
    active_docs: &[Document],
    active_triples: &[Triple],
) -> bool {
    const SUGGESTION_STOPWORDS: &[&str] = &[
        "a", "about", "across", "all", "an", "and", "answers", "any", "applies", "apply", "are",
        "as", "at", "be", "been", "being", "between", "by", "can", "compare", "conditions",
        "could", "dates", "defined", "details", "did", "do", "doc", "document", "documents",
        "does", "each", "every", "exact", "exceptions", "facts", "figures", "findings", "for",
        "from", "had", "has", "have", "he", "her", "here", "his", "how", "in", "into", "is", "it",
        "its", "key", "list", "main", "may", "mentioned", "might", "more", "most", "must",
        "numbers", "of", "on", "only", "onto", "or", "overview", "primary", "quote", "role",
        "rules", "said", "say", "says", "section", "sections", "shared", "she", "should", "some",
        "specific", "state", "states", "such", "summarize", "summary", "suppliers", "synthesize",
        "tell", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this",
        "those", "thresholds", "to", "was", "were", "what", "when", "where", "which", "who",
        "why", "will", "with", "would",
    ];

    if active_docs.is_empty() {
        return false;
    }

    let mut corpus_tokens: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut add_tokens = |text: &str| {
        let lower = text.trim().to_lowercase();
        if !lower.is_empty() {
            corpus_tokens.insert(lower.clone());
        }
        for tok in lower.split(|c: char| !c.is_alphanumeric()) {
            if tok.len() >= 2 {
                corpus_tokens.insert(tok.to_string());
            }
        }
    };

    for d in active_docs {
        add_tokens(&d.title);
        add_tokens(&d.content);
    }
    for t in active_triples {
        add_tokens(&t.subject);
        add_tokens(&t.predicate);
        add_tokens(&t.object);
    }

    let mut matched_any = false;
    for raw_word in query.split(|c: char| !c.is_alphanumeric()) {
        if raw_word.is_empty() {
            continue;
        }
        let is_capitalized = raw_word
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_uppercase());
        let w = raw_word.to_lowercase();
        if SUGGESTION_STOPWORDS.contains(&w.as_str()) {
            continue;
        }
        if !is_capitalized && w.len() < 3 {
            continue;
        }

        let present = corpus_tokens.contains(&w)
            || (w.ends_with('s') && w.len() > 3 && corpus_tokens.contains(&w[..w.len() - 1]))
            || corpus_tokens.contains(&format!("{w}s"));

        if !present {
            return false;
        }
        matched_any = true;
    }

    matched_any
}

pub(crate) fn build_cluster_starting_suggestions(
    docs: &[Document],
    scoped_triples: &[Triple],
    clusters: &[DocCluster],
    history: &[QueryHistoryRecord],
    doc_id: Option<Uuid>,
) -> Vec<String> {
    let mut suggestions = Vec::new();
    let mut seen = std::collections::HashSet::new();

    let active_docs: Vec<Document> = match doc_id {
        Some(id) => docs.iter().filter(|d| d.id == id).cloned().collect(),
        None => docs.to_vec(),
    };

    // 1. Recent queries from user's history positively grounded in active_docs
    let scope_str = doc_id.map(|d| d.to_string()).unwrap_or_default();
    for qh in history.iter().filter(|h| scope_str.is_empty() || h.doc_scope == scope_str) {
        let q = qh.question.trim().to_string();
        if !q.is_empty()
            && is_query_grounded_in_active_docs(&q, &active_docs, scoped_triples)
            && is_query_cluster_consistent(&q, docs, scoped_triples, clusters)
            && seen.insert(q.to_lowercase())
        {
            suggestions.push(q);
            if suggestions.len() >= 2 {
                break;
            }
        }
    }

    // 2. Per-cluster / per-document clean entity prompts (never pairing Doc B's entity with Doc A's title)
    for cluster in clusters {
        if let Some(id) = doc_id {
            let id_str = id.to_string();
            if !cluster.doc_ids.iter().any(|cid| cid == &id_str) {
                continue;
            }
        }

        if cluster.doc_ids.len() >= 2 && doc_id.is_none() {
            let joined = cluster.doc_titles.join(" & ");
            let synth = format!("Synthesize shared findings across {joined}");
            if seen.insert(synth.to_lowercase()) {
                suggestions.push(synth);
            }
        }

        let mut degree: HashMap<String, (usize, String, String)> = HashMap::new();
        for t in scoped_triples {
            let t_doc = t.doc_id.to_string();
            if !cluster.doc_ids.iter().any(|cid| cid == &t_doc) {
                continue;
            }
            for cand in [&t.subject, &t.object] {
                if is_clean_entity(cand) {
                    let key = format!("{}::{}", t.doc_id, cand.trim().to_lowercase());
                    degree
                        .entry(key)
                        .and_modify(|e| e.0 += 1)
                        .or_insert_with(|| (1, cand.trim().to_string(), t.doc_title.clone()));
                }
            }
        }

        let mut ranked: Vec<(usize, String, String)> = degree.into_values().collect();
        ranked.sort_by(|a, b| b.0.cmp(&a.0));

        if let Some((_, entity, owner_title)) = ranked.first() {
            let prompt = format!("What does {owner_title} state about {entity}?");
            if seen.insert(prompt.to_lowercase()) {
                suggestions.push(prompt);
            }
        }
        if suggestions.len() >= 3 {
            break;
        }
    }

    if suggestions.len() < 3 {
        let fallback_title = doc_id
            .and_then(|id| docs.iter().find(|d| d.id == id).map(|d| d.title.as_str()))
            .or_else(|| docs.last().map(|d| d.title.as_str()));
        if let Some(title) = fallback_title {
            for fallback in [
                format!("What are the key figures, dates, and conditions in {title}?"),
                format!("Summarize the primary findings and rules in {title}"),
            ] {
                if seen.insert(fallback.to_lowercase()) {
                    suggestions.push(fallback);
                    if suggestions.len() >= 3 {
                        break;
                    }
                }
            }
        }
    }

    suggestions.truncate(3);
    suggestions
}

async fn admin_create_user_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<CreateUserRequest>,
) -> Response {
    let Some(user) = extract_session_user(&headers, &state).await else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "Authentication required.".to_string(),
            }),
        )
            .into_response();
    };
    if user.role != "admin" {
        return (
            StatusCode::FORBIDDEN,
            Json(ErrorResponse {
                error: "Admin privileges required.".to_string(),
            }),
        )
            .into_response();
    }

    let username = req.username.trim().to_string();
    let display_name = req.display_name.trim().to_string();
    let password = req.password;
    let role = req
        .role
        .as_deref()
        .map(str::trim)
        .filter(|r| *r == "admin" || *r == "user")
        .unwrap_or("user")
        .to_string();

    if username.is_empty() || display_name.is_empty() || password.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "username, display_name, and password are required.".to_string(),
            }),
        )
            .into_response();
    }

    let created = {
        let conn = match state.db.lock() {
            Ok(g) => g,
            Err(err) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: format!("Database lock error: {err}"),
                    }),
                )
                    .into_response();
            }
        };
        match db::create_user(&conn, &username, &display_name, &password, &role) {
            Ok(u) => u,
            Err(err) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(ErrorResponse {
                        error: format!("Failed to create user: {err}"),
                    }),
                )
                    .into_response();
            }
        }
    };

    emit_event(
        &state,
        "user_updated",
        serde_json::json!({ "action": "created", "username": created.username }),
    );
    (StatusCode::OK, Json(created)).into_response()
}

async fn admin_delete_user_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(target_username): AxumPath<String>,
) -> Response {
    let Some(user) = extract_session_user(&headers, &state).await else {
        return (
            StatusCode::UNAUTHORIZED,
            Json(ErrorResponse {
                error: "Authentication required.".to_string(),
            }),
        )
            .into_response();
    };
    if user.role != "admin" {
        return (
            StatusCode::FORBIDDEN,
            Json(ErrorResponse {
                error: "Admin privileges required.".to_string(),
            }),
        )
            .into_response();
    }

    if user.username == target_username {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "Cannot delete your own active admin account.".to_string(),
            }),
        )
            .into_response();
    }

    let deleted = {
        let mut conn = match state.db.lock() {
            Ok(g) => g,
            Err(err) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: format!("Database lock error: {err}"),
                    }),
                )
                    .into_response();
            }
        };
        match db::delete_user(&mut conn, &target_username) {
            Ok(d) => d,
            Err(err) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ErrorResponse {
                        error: format!("Failed to delete user: {err}"),
                    }),
                )
                    .into_response();
            }
        }
    };

    if !deleted {
        return (
            StatusCode::NOT_FOUND,
            Json(ErrorResponse {
                error: format!("User '{target_username}' not found."),
            }),
        )
            .into_response();
    }

    {
        let mut sessions = state.sessions.write().await;
        sessions.retain(|_, s| s.username != target_username);
    }

    emit_event(
        &state,
        "user_updated",
        serde_json::json!({ "action": "deleted", "username": target_username }),
    );
    (
        StatusCode::OK,
        Json(serde_json::json!({ "deleted": true, "username": target_username })),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rag::DocumentChunk;

    #[test]
    fn test_build_suggested_prompts_returns_three_grounded_prompts() {
        let doc_id = Uuid::new_v4();
        let chunks = vec![RetrievedChunk {
            chunk: DocumentChunk {
                id: Uuid::new_v4(),
                doc_id,
                doc_title: "HyRAG Paper".into(),
                chunk_index: 0,
                text: "HyRAG combines dense, sparse, and KG retrieval.".into(),
            },
            score: 1.5,
        }];
        let triples = vec![Triple {
            id: Uuid::new_v4(),
            doc_id,
            doc_title: "HyRAG Paper".into(),
            subject: "HyRAG".into(),
            predicate: "combines".into(),
            object: "dense, sparse, and KG retrieval".into(),
        }];

        let prompts = build_suggested_prompts(
            "How does HyRAG architecture handle latency?",
            &chunks,
            &triples,
            &[],
            &triples,
            &[],
            None,
        );
        assert_eq!(prompts.len(), 3);
        assert!(prompts.iter().all(|p| !p.trim().is_empty()));
        assert!(prompts[0].contains("HyRAG"));
        assert!(prompts[0].contains("HyRAG Paper"));
    }

    #[test]
    fn test_build_suggested_prompts_filters_noisy_entities_and_no_nesting() {
        let doc_id = Uuid::new_v4();
        let noisy_triples = vec![Triple {
            id: Uuid::new_v4(),
            doc_id,
            doc_title: "Supplier Specs".into(),
            subject: r#"FEI. Also, "shortlisted" ≠ "qualified""#.into(),
            predicate: "is".into(),
            object: "strict".into(),
        }];
        let chunks = vec![RetrievedChunk {
            chunk: DocumentChunk {
                id: Uuid::new_v4(),
                doc_id,
                doc_title: "Supplier Specs".into(),
                chunk_index: 0,
                text: "Qualification requires ISO 9001.".into(),
            },
            score: 1.0,
        }];

        let q = "List only the exact facts about Supplier Specs mentioned in Supplier Specs";
        let prompts = build_suggested_prompts(q, &chunks, &noisy_triples, &[], &noisy_triples, &[], None);

        assert_eq!(prompts.len(), 3);
        assert!(prompts.iter().all(|p| !p.contains("shortlisted")));
        assert!(prompts
            .iter()
            .all(|p| !p.to_lowercase().contains("list only the exact facts about")));
        assert!(prompts.iter().all(|p| p.trim().to_lowercase() != q.to_lowercase()));
    }

    #[test]
    fn test_cluster_scoped_suggestions_and_cross_cluster_redirect() {
        let resume_id = Uuid::new_v4();
        let supplier_id = Uuid::new_v4();
        let resume_doc = Document {
            id: resume_id,
            title: "Gulam Resume (09-26)".into(),
            file_type: "pdf".into(),
            content: "Gulam Mohiuddin worked as an AI Product Intern at HireCamp Academy.".into(),
            chunks: vec![],
            created_at: Utc::now(),
        };
        let supplier_doc = Document {
            id: supplier_id,
            title: "Axension_Supplier_Qualification_Parameters".into(),
            file_type: "pdf".into(),
            content: "Supplier qualification requires ISO 9001 certification.".into(),
            chunks: vec![],
            created_at: Utc::now(),
        };
        let triples = vec![
            Triple {
                id: Uuid::new_v4(),
                doc_id: resume_id,
                doc_title: "Gulam Resume (09-26)".into(),
                subject: "Gulam Mohiuddin".into(),
                predicate: "worked at".into(),
                object: "HireCamp Academy".into(),
            },
            Triple {
                id: Uuid::new_v4(),
                doc_id: supplier_id,
                doc_title: "Axension_Supplier_Qualification_Parameters".into(),
                subject: "Supplier qualification".into(),
                predicate: "requires".into(),
                object: "ISO 9001".into(),
            },
        ];
        let clusters = vec![
            DocCluster {
                cluster_id: "cluster-1".into(),
                doc_ids: vec![resume_id.to_string()],
                doc_titles: vec!["Gulam Resume (09-26)".into()],
            },
            DocCluster {
                cluster_id: "cluster-2".into(),
                doc_ids: vec![supplier_id.to_string()],
                doc_titles: vec!["Axension_Supplier_Qualification_Parameters".into()],
            },
        ];

        let starting = build_cluster_starting_suggestions(
            &[resume_doc.clone(), supplier_doc.clone()],
            &triples,
            &clusters,
            &[],
            None,
        );
        assert!(
            !starting.iter().any(|s| s.contains("Gulam Mohiuddin")
                && s.contains("Axension_Supplier_Qualification_Parameters")),
            "Never pair Gulam Mohiuddin with Axension_Supplier_Qualification_Parameters: {:?}",
            starting
        );

        let redirect_prompts = build_suggested_prompts(
            "What does Gulam Mohiuddin do?",
            &[],
            &[],
            &[resume_doc, supplier_doc],
            &triples,
            &clusters,
            Some(supplier_id),
        );
        assert!(
            redirect_prompts[0].contains("Gulam Resume (09-26)"),
            "Expected redirect to Gulam Resume (09-26), got {:?}",
            redirect_prompts
        );
        assert!(redirect_prompts[0].contains("instead?"));
    }

    #[test]
    fn test_rejects_contradictory_history_and_detects_disconnected_query() {
        let resume_id = Uuid::new_v4();
        let supplier_id = Uuid::new_v4();

        let resume_doc = Document {
            id: resume_id,
            title: "Gulam Resume (09-26)".to_string(),
            file_type: "pdf".to_string(),
            content: "Gulam Mohiuddin worked as AI Product Intern at HireCamp Academy."
                .to_string(),
            chunks: vec![],
            created_at: Utc::now(),
        };
        let supplier_doc = Document {
            id: supplier_id,
            title: "Axension_Supplier_Qualification_Parameters".to_string(),
            file_type: "pdf".to_string(),
            content: "Suppliers must score at least 75% on quality audit parameters.".to_string(),
            chunks: vec![],
            created_at: Utc::now(),
        };

        let triples = vec![
            Triple {
                id: Uuid::new_v4(),
                doc_id: resume_id,
                doc_title: "Gulam Resume (09-26)".to_string(),
                subject: "Gulam Mohiuddin".to_string(),
                predicate: "worked at".to_string(),
                object: "HireCamp Academy".to_string(),
            },
            Triple {
                id: Uuid::new_v4(),
                doc_id: supplier_id,
                doc_title: "Axension_Supplier_Qualification_Parameters".to_string(),
                subject: "Suppliers".to_string(),
                predicate: "must score".to_string(),
                object: "75% on quality audit".to_string(),
            },
        ];

        let docs = vec![resume_doc, supplier_doc];
        let (_, clusters) = compute_doc_relations(&docs, &triples);
        assert_eq!(clusters.len(), 2);

        let bad_history = vec![QueryHistoryRecord {
            id: Uuid::new_v4().to_string(),
            username: "admin".to_string(),
            question: "What does Axension_Supplier_Qualification_Parameters state about Gulam Mohiuddin?"
                .to_string(),
            doc_scope: String::new(),
            confidence_score: 0,
            nli_score: None,
            clicked_suggestion: false,
            created_at: Utc::now().to_rfc3339(),
        }];

        let starting =
            build_cluster_starting_suggestions(&docs, &triples, &clusters, &bad_history, None);
        assert!(
            !starting.iter().any(|s| s.contains("Gulam Mohiuddin")
                && s.contains("Axension_Supplier_Qualification_Parameters")),
            "Contradictory query_history must be rejected: {:?}",
            starting
        );

        let warning = detect_disconnected_query_warning(
            "How does Gulam Mohiuddin relate to Axension_Supplier_Qualification_Parameters?",
            None,
            &docs,
            &triples,
            &clusters,
        );
        assert!(
            warning.is_some(),
            "Cross-cluster query should trigger disconnected_query_warning"
        );
        let msg = warning.unwrap();
        assert!(
            msg.contains("Gulam Resume (09-26)")
                && msg.contains("Axension_Supplier_Qualification_Parameters"),
            "Warning should name both disconnected documents: {msg}"
        );
    }

    #[test]
    fn test_shared_org_no_false_redirect_and_no_nested_truncation() {
        let aiml_id = Uuid::new_v4();
        let supplier_id = Uuid::new_v4();

        let aiml_doc = Document {
            id: aiml_id,
            title: "Gulam_AIML".to_string(),
            file_type: "pdf".to_string(),
            content: "Gulam built an LLM evaluation pipeline at Axension AI using Rust and ONNX."
                .to_string(),
            chunks: vec![],
            created_at: Utc::now(),
        };
        let supplier_doc = Document {
            id: supplier_id,
            title: "Axension_Supplier_Qualification_Parameters".to_string(),
            file_type: "pdf".to_string(),
            content: "Axension AI requires every supplier to hold a valid regulatory credential and ISO audit score above 75%."
                .to_string(),
            chunks: vec![],
            created_at: Utc::now(),
        };

        let triples = vec![
            Triple {
                id: Uuid::new_v4(),
                doc_id: aiml_id,
                doc_title: "Gulam_AIML".to_string(),
                subject: "Gulam".to_string(),
                predicate: "worked at".to_string(),
                object: "Axension AI".to_string(),
            },
            Triple {
                id: Uuid::new_v4(),
                doc_id: supplier_id,
                doc_title: "Axension_Supplier_Qualification_Parameters".to_string(),
                subject: "Axension AI".to_string(),
                predicate: "requires".to_string(),
                object: "regulatory credential".to_string(),
            },
        ];

        let docs = vec![aiml_doc, supplier_doc];
        let clusters = vec![
            DocCluster {
                cluster_id: "c1".to_string(),
                doc_ids: vec![aiml_id.to_string()],
                doc_titles: vec!["Gulam_AIML".to_string()],
            },
            DocCluster {
                cluster_id: "c2".to_string(),
                doc_ids: vec![supplier_id.to_string()],
                doc_titles: vec!["Axension_Supplier_Qualification_Parameters".to_string()],
            },
        ];

        // 1. Both docs contain "Axension AI", so no false redirect should be emitted
        let redirect = find_cross_cluster_redirect(
            "What does Axension_Supplier_Qualification_Parameters state about Axension AI?",
            Some(supplier_id),
            &docs,
            &triples,
            &clusters,
        );
        assert!(
            redirect.is_none(),
            "Must NOT redirect when 'Axension AI' appears in both documents: {:?}",
            redirect
        );

        // 2. Wrapped question must not produce nested "apply to What does..." or mid-word truncation
        let prompts = build_suggested_prompts(
            "What does Axension_Supplier_Qualification_Parameters state about regulatory credential?",
            &[],
            &[],
            &docs,
            &triples,
            &clusters,
            Some(supplier_id),
        );
        assert!(!prompts.is_empty());
        assert!(
            prompts.iter().all(|p| !p.to_lowercase().contains("apply to what does")),
            "Found broken nested grammar in prompts: {:?}",
            prompts
        );
        assert!(
            prompts.iter().all(|p| !p.contains("regulatory cred") || p.contains("regulatory credential")),
            "Found mid-word truncation in prompts: {:?}",
            prompts
        );
    }

    #[test]
    fn test_deleted_doc_queries_in_history_are_rejected_by_positive_grounding() {
        let strategy_id = Uuid::new_v4();
        let arch_id = Uuid::new_v4();

        let strategy_doc = Document {
            id: strategy_id,
            title: "Axension_AI_Strategy_Brief".to_string(),
            file_type: "pdf".to_string(),
            content: "Axension AI Strategy Brief outlines enterprise AI governance and deployment milestones."
                .to_string(),
            chunks: vec![],
            created_at: Utc::now(),
        };
        let arch_doc = Document {
            id: arch_id,
            title: "Axension_Ask_Short_Review_and_RAG_Architecture".to_string(),
            file_type: "pdf".to_string(),
            content: "The RAG Architecture uses hybrid retrieval and deterministic checksum verification."
                .to_string(),
            chunks: vec![],
            created_at: Utc::now(),
        };

        let triples = vec![
            Triple {
                id: Uuid::new_v4(),
                doc_id: strategy_id,
                doc_title: "Axension_AI_Strategy_Brief".to_string(),
                subject: "Axension AI Strategy Brief".to_string(),
                predicate: "outlines".to_string(),
                object: "enterprise AI governance".to_string(),
            },
            Triple {
                id: Uuid::new_v4(),
                doc_id: arch_id,
                doc_title: "Axension_Ask_Short_Review_and_RAG_Architecture".to_string(),
                subject: "RAG Architecture".to_string(),
                predicate: "uses".to_string(),
                object: "hybrid retrieval".to_string(),
            },
        ];

        let docs = vec![strategy_doc, arch_doc];
        let (_, clusters) = compute_doc_relations(&docs, &triples);

        let stale_history = vec![
            QueryHistoryRecord {
                id: Uuid::new_v4().to_string(),
                username: "admin".to_string(),
                question: "What does Gulam Resume (09-26) say about Gulam Mohiuddin?".to_string(),
                doc_scope: String::new(),
                confidence_score: 80,
                nli_score: None,
                clicked_suggestion: false,
                created_at: Utc::now().to_rfc3339(),
            },
            QueryHistoryRecord {
                id: Uuid::new_v4().to_string(),
                username: "admin".to_string(),
                question: "what is the role of Gulam in suppliers qualification".to_string(),
                doc_scope: String::new(),
                confidence_score: 20,
                nli_score: None,
                clicked_suggestion: false,
                created_at: Utc::now().to_rfc3339(),
            },
        ];

        let suggestions =
            build_cluster_starting_suggestions(&docs, &triples, &clusters, &stale_history, None);

        assert!(
            !suggestions.is_empty(),
            "Should still return grounded suggestions from active docs"
        );
        assert!(
            suggestions
                .iter()
                .all(|s| !s.to_lowercase().contains("gulam")),
            "Stale queries mentioning deleted 'Gulam' must never appear: {:?}",
            suggestions
        );
        assert!(
            suggestions.iter().all(|s| {
                s.contains("Axension_AI_Strategy_Brief")
                    || s.contains("Axension_Ask_Short_Review_and_RAG_Architecture")
            }),
            "Suggestions must be grounded in active Axension docs: {:?}",
            suggestions
        );
    }
}

fn is_context_abstention(answer: &str) -> bool {
    let lower = answer.to_lowercase();
    [
        "no mention",
        "not mentioned",
        "does not mention",
        "not provided in the context",
        "cannot be determined from the context",
    ]
    .iter()
    .any(|phrase| lower.contains(phrase))
}

async fn stream_reports(
    State(state): State<Arc<AppState>>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let rx = state.tx.subscribe();
    let stream = BroadcastStream::new(rx).filter_map(|msg| match msg {
        Ok(report) => serde_json::to_string(&report)
            .ok()
            .map(|json| Ok(Event::default().data(json))),
        Err(_) => None,
    });

    Sse::new(stream).keep_alive(KeepAlive::default())
}

async fn record_and_broadcast(state: &AppState, report: &IntegrityReport) {
    {
        let mut guard = state.history.write().await;
        guard.insert(0, report.clone());
        guard.truncate(MAX_HISTORY);
    }
    let _ = state.tx.send(report.clone());
}
