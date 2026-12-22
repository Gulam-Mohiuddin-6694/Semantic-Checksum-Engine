mod api;
mod auth;
mod comparator;
mod db;
mod extractor;
mod ingest;
mod kg;
mod llm;
mod models;
mod nli;
mod rag;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::routing::get;
use tokio::sync::{broadcast, RwLock};
use tower_http::cors::CorsLayer;

use crate::api::AppState;

const DB_PATH: &str = "checksum_rag.db";

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt::init();

    let (default_api_key, default_model) = llm::load_gemini_config();
    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|p| p.trim().parse().ok())
        .unwrap_or(3000);

    let mut conn = db::init_db(DB_PATH).expect("failed to initialize SQLite database");
    let mut initial_docs =
        db::load_all_documents(&conn).expect("failed to load documents from SQLite");

    if initial_docs.is_empty() {
        initial_docs = rag::default_documents();
        for doc in &initial_docs {
            db::insert_document(&mut conn, doc).expect("failed to seed default document");
        }
    }

    let mut initial_triples =
        db::load_all_triples(&conn).expect("failed to load KG triples from SQLite");
    if initial_triples.is_empty() && !initial_docs.is_empty() {
        for doc in &initial_docs {
            initial_triples.extend(kg::extract_triples(doc.id, &doc.title, &doc.content));
        }
        db::insert_triples(&mut conn, &initial_triples).expect("failed to seed KG triples");
    }

    let nli = nli::LocalNliVerifier::try_load("models/hhem-2.1-open")
        .map(|v| Arc::new(Mutex::new(v)));

    let (tx, _rx) = broadcast::channel(128);
    let (events_tx, _ev_rx) = broadcast::channel(128);
    let state = Arc::new(AppState {
        tx,
        events_tx,
        history: RwLock::new(Vec::new()),
        documents: RwLock::new(initial_docs),
        triples: RwLock::new(initial_triples),
        db: Arc::new(Mutex::new(conn)),
        sessions: Arc::new(RwLock::new(HashMap::new())),
        nli,
        http_client: reqwest::Client::new(),
        default_api_key,
        default_model,
    });

    let app = api::router(state)
        .route("/", get(api::index_handler))
        .layer(CorsLayer::permissive());

    let addr = format!("127.0.0.1:{port}");
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .expect("failed to bind TCP listener");

    println!("Semantic Checksum Engine is live!");
    println!("Open Dashboard: http://127.0.0.1:{port}");
    println!("Localhost Link: http://localhost:{port}");

    tracing::info!("Semantic Checksum Engine listening on http://{addr}");
    axum::serve(listener, app)
        .await
        .expect("server error");
}
