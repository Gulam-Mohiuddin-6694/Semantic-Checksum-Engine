use axum::http::header::AUTHORIZATION;
use axum::http::HeaderMap;
use serde::{Deserialize, Serialize};

use crate::api::AppState;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionUser {
    pub username: String,
    pub display_name: String,
    pub role: String,
    pub login_time: String,
}

/// Extracts the bearer token from `Authorization: Bearer <token>`.
pub fn extract_bearer_token(headers: &HeaderMap) -> Option<String> {
    let raw = headers.get(AUTHORIZATION)?.to_str().ok()?.trim();
    raw.strip_prefix("Bearer ")
        .or_else(|| raw.strip_prefix("bearer "))
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
}

/// Resolves the authenticated `SessionUser` from the `Authorization` header, if valid.
pub async fn extract_session_user(headers: &HeaderMap, state: &AppState) -> Option<SessionUser> {
    let token = extract_bearer_token(headers)?;
    let sessions = state.sessions.read().await;
    sessions.get(&token).cloned()
}
