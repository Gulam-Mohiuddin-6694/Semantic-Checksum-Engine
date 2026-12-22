use chrono::{DateTime, Utc};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::kg::Triple;
use crate::rag::{Document, DocumentChunk};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserRecord {
    pub username: String,
    pub display_name: String,
    pub role: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DemoAccount {
    pub username: String,
    pub display_name: String,
    pub role: String,
    pub password: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivityLog {
    pub id: String,
    pub username: String,
    pub display_name: String,
    pub action: String,
    pub details: String,
    pub timestamp: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserPreferences {
    pub username: String,
    pub default_scope: String,
    pub default_top_k: usize,
    pub default_model: String,
    pub strict_mode_default: bool,
    pub recent_topics: Vec<String>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryHistoryRecord {
    pub id: String,
    pub username: String,
    pub question: String,
    pub doc_scope: String,
    pub confidence_score: u8,
    pub nli_score: Option<u8>,
    pub clicked_suggestion: bool,
    pub created_at: String,
}

const DEFAULT_USERS: &[(&str, &str, &str, &str)] = &[
    ("admin", "System Admin", "Adm!n#9421", "admin"),
    ("aarav.sharma", "Aarav Sharma", "Aarav@4821", "user"),
    ("priya.nair", "Priya Nair", "Priya#7392", "user"),
    ("rohan.verma", "Rohan Verma", "Rohan$6154", "user"),
    ("ananya.iyer", "Ananya Iyer", "Ananya!2847", "user"),
    ("kabir.mehta", "Kabir Mehta", "Kabir@9035", "user"),
    ("sneha.reddy", "Sneha Reddy", "Sneha#5418", "user"),
    ("vikram.singh", "Vikram Singh", "Vikram$3672", "user"),
    ("meera.joshi", "Meera Joshi", "Meera!8129", "user"),
    ("arjun.patel", "Arjun Patel", "Arjun@4590", "user"),
    ("divya.rao", "Divya Rao", "Divya#6703", "user"),
];

/// Initializes the SQLite database and ensures `documents`, `chunks`, `kg_triples`,
/// `users`, and `activity_logs` tables exist, seeding default users.
pub fn init_db(path: &str) -> rusqlite::Result<Connection> {
    let conn = Connection::open(path)?;
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            file_type TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS chunks (
            id TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL,
            doc_title TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            text TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS kg_triples (
            id TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL,
            doc_title TEXT NOT NULL,
            subject TEXT NOT NULL,
            predicate TEXT NOT NULL,
            object TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            password TEXT NOT NULL,
            role TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS activity_logs (
            id TEXT PRIMARY KEY,
            username TEXT NOT NULL,
            display_name TEXT NOT NULL,
            action TEXT NOT NULL,
            details TEXT NOT NULL,
            timestamp TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS user_preferences (
            username TEXT PRIMARY KEY,
            default_scope TEXT NOT NULL,
            default_top_k INTEGER NOT NULL,
            default_model TEXT NOT NULL,
            strict_mode_default INTEGER NOT NULL,
            recent_topics_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS query_history (
            id TEXT PRIMARY KEY,
            username TEXT NOT NULL,
            question TEXT NOT NULL,
            doc_scope TEXT NOT NULL,
            confidence_score INTEGER NOT NULL,
            nli_score INTEGER,
            clicked_suggestion INTEGER NOT NULL,
            created_at TEXT NOT NULL
        );
        ",
    )?;

    conn.execute(
        "DELETE FROM users WHERE username IN ('user1','user2','user3','user4','user5','user6','user7','user8','user9','user10')",
        [],
    )?;
    conn.execute(
        "UPDATE users SET password = ?1 WHERE username = 'admin' AND password = 'admin123'",
        params!["Adm!n#9421"],
    )?;

    for (username, display_name, password, role) in DEFAULT_USERS {
        conn.execute(
            "INSERT OR IGNORE INTO users (username, display_name, password, role) VALUES (?1, ?2, ?3, ?4)",
            params![username, display_name, password, role],
        )?;
    }

    Ok(conn)
}

/// Inserts a `Document` and all of its `DocumentChunk`s inside a transaction.
pub fn insert_document(conn: &mut Connection, doc: &Document) -> rusqlite::Result<()> {
    let tx = conn.transaction()?;

    tx.execute(
        "INSERT INTO documents (id, title, file_type, content, created_at) VALUES (?1, ?2, ?3, ?4, ?5)",
        params![
            doc.id.to_string(),
            doc.title,
            doc.file_type,
            doc.content,
            doc.created_at.to_rfc3339(),
        ],
    )?;

    for chunk in &doc.chunks {
        tx.execute(
            "INSERT INTO chunks (id, doc_id, doc_title, chunk_index, text) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                chunk.id.to_string(),
                chunk.doc_id.to_string(),
                chunk.doc_title,
                chunk.chunk_index as i64,
                chunk.text,
            ],
        )?;
    }

    tx.commit()
}

/// Loads all documents and their ordered chunks from SQLite.
pub fn load_all_documents(conn: &Connection) -> rusqlite::Result<Vec<Document>> {
    let mut doc_stmt = conn.prepare(
        "SELECT id, title, file_type, content, created_at FROM documents ORDER BY created_at ASC",
    )?;
    let mut chunk_stmt = conn.prepare(
        "SELECT id, doc_id, doc_title, chunk_index, text FROM chunks WHERE doc_id = ?1 ORDER BY chunk_index ASC",
    )?;

    let doc_rows = doc_stmt.query_map([], |row| {
        let id_str: String = row.get(0)?;
        let title: String = row.get(1)?;
        let file_type: String = row.get(2)?;
        let content: String = row.get(3)?;
        let created_str: String = row.get(4)?;
        Ok((id_str, title, file_type, content, created_str))
    })?;

    let mut documents = Vec::new();
    for doc_res in doc_rows {
        let (id_str, title, file_type, content, created_str) = doc_res?;
        let doc_id = Uuid::parse_str(&id_str).unwrap_or_else(|_| Uuid::new_v4());
        let created_at = DateTime::parse_from_rfc3339(&created_str)
            .map(|dt| dt.with_timezone(&Utc))
            .unwrap_or_else(|_| Utc::now());

        let chunk_rows = chunk_stmt.query_map(params![id_str], |row| {
            let cid_str: String = row.get(0)?;
            let did_str: String = row.get(1)?;
            let doc_title: String = row.get(2)?;
            let chunk_index: i64 = row.get(3)?;
            let text: String = row.get(4)?;
            Ok((cid_str, did_str, doc_title, chunk_index, text))
        })?;

        let mut chunks = Vec::new();
        for chunk_res in chunk_rows {
            let (cid_str, did_str, doc_title, chunk_index, text) = chunk_res?;
            chunks.push(DocumentChunk {
                id: Uuid::parse_str(&cid_str).unwrap_or_else(|_| Uuid::new_v4()),
                doc_id: Uuid::parse_str(&did_str).unwrap_or(doc_id),
                doc_title,
                chunk_index: chunk_index.max(0) as usize,
                text,
            });
        }

        documents.push(Document {
            id: doc_id,
            title,
            file_type,
            content,
            chunks,
            created_at,
        });
    }

    Ok(documents)
}

/// Inserts a slice of `Triple`s into `kg_triples` inside a transaction.
pub fn insert_triples(conn: &mut Connection, triples: &[Triple]) -> rusqlite::Result<()> {
    let tx = conn.transaction()?;
    for t in triples {
        tx.execute(
            "INSERT INTO kg_triples (id, doc_id, doc_title, subject, predicate, object) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                t.id.to_string(),
                t.doc_id.to_string(),
                t.doc_title,
                t.subject,
                t.predicate,
                t.object,
            ],
        )?;
    }
    tx.commit()
}

/// Loads all Knowledge Graph triples from SQLite.
pub fn load_all_triples(conn: &Connection) -> rusqlite::Result<Vec<Triple>> {
    let mut stmt = conn.prepare(
        "SELECT id, doc_id, doc_title, subject, predicate, object FROM kg_triples",
    )?;
    let rows = stmt.query_map([], |row| {
        let id_str: String = row.get(0)?;
        let doc_id_str: String = row.get(1)?;
        let doc_title: String = row.get(2)?;
        let subject: String = row.get(3)?;
        let predicate: String = row.get(4)?;
        let object: String = row.get(5)?;
        Ok(Triple {
            id: Uuid::parse_str(&id_str).unwrap_or_else(|_| Uuid::new_v4()),
            doc_id: Uuid::parse_str(&doc_id_str).unwrap_or_else(|_| Uuid::new_v4()),
            doc_title,
            subject,
            predicate,
            object,
        })
    })?;

    let mut triples = Vec::new();
    for row in rows {
        triples.push(row?);
    }
    Ok(triples)
}

/// Replaces all rows in `kg_triples` with `triples` inside a single transaction.
pub fn replace_all_triples(conn: &mut Connection, triples: &[Triple]) -> rusqlite::Result<()> {
    let tx = conn.transaction()?;
    tx.execute("DELETE FROM kg_triples", [])?;
    for t in triples {
        tx.execute(
            "INSERT INTO kg_triples (id, doc_id, doc_title, subject, predicate, object) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                t.id.to_string(),
                t.doc_id.to_string(),
                t.doc_title,
                t.subject,
                t.predicate,
                t.object,
            ],
        )?;
    }
    tx.commit()
}

/// Deletes a document, its chunks, and its KG triples by `doc_id`. Returns `true` if a document row was deleted.
pub fn delete_document(conn: &mut Connection, doc_id: &str) -> rusqlite::Result<bool> {
    let tx = conn.transaction()?;
    tx.execute("DELETE FROM kg_triples WHERE doc_id = ?1", params![doc_id])?;
    tx.execute("DELETE FROM chunks WHERE doc_id = ?1", params![doc_id])?;
    let affected = tx.execute("DELETE FROM documents WHERE id = ?1", params![doc_id])?;
    tx.commit()?;
    Ok(affected > 0)
}

/// Deletes `query_history` rows scoped to `doc_id` or explicitly mentioning `doc_title`.
pub fn purge_query_history_for_doc(
    conn: &Connection,
    doc_id: &str,
    doc_title: Option<&str>,
) -> rusqlite::Result<usize> {
    let mut deleted = conn.execute(
        "DELETE FROM query_history WHERE doc_scope = ?1",
        params![doc_id],
    )?;
    if let Some(title) = doc_title.map(str::trim).filter(|t| !t.is_empty()) {
        let pattern = format!("%{}%", title.to_lowercase());
        deleted += conn.execute(
            "DELETE FROM query_history WHERE LOWER(question) LIKE ?1",
            params![pattern],
        )?;
    }
    Ok(deleted)
}

/// Verifies `(username, password)` against the `users` table.
pub fn verify_user_credentials(
    conn: &Connection,
    username: &str,
    password: &str,
) -> rusqlite::Result<Option<UserRecord>> {
    conn.query_row(
        "SELECT username, display_name, role FROM users WHERE username = ?1 AND password = ?2",
        params![username, password],
        |row| {
            Ok(UserRecord {
                username: row.get(0)?,
                display_name: row.get(1)?,
                role: row.get(2)?,
            })
        },
    )
    .optional()
}

/// Lists all seeded/registered users ordered by role then username.
pub fn list_all_users(conn: &Connection) -> rusqlite::Result<Vec<UserRecord>> {
    let mut stmt = conn.prepare(
        "SELECT username, display_name, role FROM users ORDER BY CASE WHEN role = 'admin' THEN 0 ELSE 1 END, username ASC",
    )?;
    let rows = stmt.query_map([], |row| {
        Ok(UserRecord {
            username: row.get(0)?,
            display_name: row.get(1)?,
            role: row.get(2)?,
        })
    })?;

    let mut users = Vec::new();
    for row in rows {
        users.push(row?);
    }
    Ok(users)
}

/// Lists all accounts including passwords for the Quick Login / Demo Credentials panel,
/// ordered with `admin` first, then alphabetically by `username`.
pub fn list_demo_accounts(conn: &Connection) -> rusqlite::Result<Vec<DemoAccount>> {
    let mut stmt = conn.prepare(
        "SELECT username, display_name, role, password FROM users ORDER BY CASE WHEN role = 'admin' THEN 0 ELSE 1 END, username ASC",
    )?;
    let rows = stmt.query_map([], |row| {
        Ok(DemoAccount {
            username: row.get(0)?,
            display_name: row.get(1)?,
            role: row.get(2)?,
            password: row.get(3)?,
        })
    })?;

    let mut accounts = Vec::new();
    for row in rows {
        accounts.push(row?);
    }
    Ok(accounts)
}

/// Inserts an `ActivityLog` entry into `activity_logs`.
pub fn insert_activity_log(conn: &Connection, log: &ActivityLog) -> rusqlite::Result<()> {
    conn.execute(
        "INSERT INTO activity_logs (id, username, display_name, action, details, timestamp) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        params![
            log.id,
            log.username,
            log.display_name,
            log.action,
            log.details,
            log.timestamp,
        ],
    )?;
    Ok(())
}

/// Loads up to `limit` activity logs ordered newest-first.
pub fn load_activity_logs(conn: &Connection, limit: usize) -> rusqlite::Result<Vec<ActivityLog>> {
    let mut stmt = conn.prepare(
        "SELECT id, username, display_name, action, details, timestamp FROM activity_logs ORDER BY timestamp DESC, rowid DESC LIMIT ?1",
    )?;
    let rows = stmt.query_map(params![limit as i64], |row| {
        Ok(ActivityLog {
            id: row.get(0)?,
            username: row.get(1)?,
            display_name: row.get(2)?,
            action: row.get(3)?,
            details: row.get(4)?,
            timestamp: row.get(5)?,
        })
    })?;

    let mut logs = Vec::new();
    for row in rows {
        logs.push(row?);
    }
    Ok(logs)
}

/// Creates a new user in `users`.
pub fn create_user(
    conn: &Connection,
    username: &str,
    display_name: &str,
    password: &str,
    role: &str,
) -> rusqlite::Result<UserRecord> {
    conn.execute(
        "INSERT INTO users (username, display_name, password, role) VALUES (?1, ?2, ?3, ?4)",
        params![username, display_name, password, role],
    )?;
    Ok(UserRecord {
        username: username.to_string(),
        display_name: display_name.to_string(),
        role: role.to_string(),
    })
}

/// Deletes a user by `username` (and their preferences). Returns `true` if a user row was deleted.
pub fn delete_user(conn: &mut Connection, username: &str) -> rusqlite::Result<bool> {
    let tx = conn.transaction()?;
    tx.execute("DELETE FROM user_preferences WHERE username = ?1", params![username])?;
    let affected = tx.execute("DELETE FROM users WHERE username = ?1", params![username])?;
    tx.commit()?;
    Ok(affected > 0)
}

/// Loads per-user preferences if saved.
pub fn get_user_preferences(
    conn: &Connection,
    username: &str,
) -> rusqlite::Result<Option<UserPreferences>> {
    conn.query_row(
        "SELECT username, default_scope, default_top_k, default_model, strict_mode_default, recent_topics_json, updated_at FROM user_preferences WHERE username = ?1",
        params![username],
        |row| {
            let topics_json: String = row.get(5)?;
            let recent_topics: Vec<String> =
                serde_json::from_str(&topics_json).unwrap_or_default();
            let top_k: i64 = row.get(2)?;
            let strict_int: i64 = row.get(4)?;
            Ok(UserPreferences {
                username: row.get(0)?,
                default_scope: row.get(1)?,
                default_top_k: top_k.max(1) as usize,
                default_model: row.get(3)?,
                strict_mode_default: strict_int != 0,
                recent_topics,
                updated_at: row.get(6)?,
            })
        },
    )
    .optional()
}

/// Inserts or updates per-user preferences.
pub fn upsert_user_preferences(conn: &Connection, prefs: &UserPreferences) -> rusqlite::Result<()> {
    let topics_json =
        serde_json::to_string(&prefs.recent_topics).unwrap_or_else(|_| "[]".to_string());
    conn.execute(
        "
        INSERT INTO user_preferences (username, default_scope, default_top_k, default_model, strict_mode_default, recent_topics_json, updated_at)
        VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
        ON CONFLICT(username) DO UPDATE SET
            default_scope = excluded.default_scope,
            default_top_k = excluded.default_top_k,
            default_model = excluded.default_model,
            strict_mode_default = excluded.strict_mode_default,
            recent_topics_json = excluded.recent_topics_json,
            updated_at = excluded.updated_at
        ",
        params![
            prefs.username,
            prefs.default_scope,
            prefs.default_top_k as i64,
            prefs.default_model,
            if prefs.strict_mode_default { 1 } else { 0 },
            topics_json,
            prefs.updated_at,
        ],
    )?;
    Ok(())
}

/// Inserts a query history record.
pub fn insert_query_history(conn: &Connection, rec: &QueryHistoryRecord) -> rusqlite::Result<()> {
    conn.execute(
        "INSERT INTO query_history (id, username, question, doc_scope, confidence_score, nli_score, clicked_suggestion, created_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        params![
            rec.id,
            rec.username,
            rec.question,
            rec.doc_scope,
            i64::from(rec.confidence_score),
            rec.nli_score.map(i64::from),
            if rec.clicked_suggestion { 1 } else { 0 },
            rec.created_at,
        ],
    )?;
    Ok(())
}

/// Loads recent query history for `username` ordered newest-first.
pub fn load_user_query_history(
    conn: &Connection,
    username: &str,
    limit: usize,
) -> rusqlite::Result<Vec<QueryHistoryRecord>> {
    let mut stmt = conn.prepare(
        "SELECT id, username, question, doc_scope, confidence_score, nli_score, clicked_suggestion, created_at FROM query_history WHERE username = ?1 ORDER BY created_at DESC, rowid DESC LIMIT ?2",
    )?;
    let rows = stmt.query_map(params![username, limit as i64], |row| {
        let conf: i64 = row.get(4)?;
        let nli: Option<i64> = row.get(5)?;
        let clicked: i64 = row.get(6)?;
        Ok(QueryHistoryRecord {
            id: row.get(0)?,
            username: row.get(1)?,
            question: row.get(2)?,
            doc_scope: row.get(3)?,
            confidence_score: conf.clamp(0, 100) as u8,
            nli_score: nli.map(|v| v.clamp(0, 100) as u8),
            clicked_suggestion: clicked != 0,
            created_at: row.get(7)?,
        })
    })?;

    let mut out = Vec::new();
    for row in rows {
        out.push(row?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_seed_users_and_verify_credentials() {
        let conn = init_db(":memory:").expect("init in-memory db");
        let users = list_all_users(&conn).expect("list users");

        assert_eq!(users.len(), 11, "Expected 1 admin + 10 dummy users");
        assert!(users.iter().any(|u| u.username == "admin" && u.role == "admin"));
        assert_eq!(users.iter().filter(|u| u.role == "user").count(), 10);

        let demo = list_demo_accounts(&conn).expect("list demo accounts");
        assert_eq!(demo[0].username, "admin");
        let mut unique_pws = std::collections::HashSet::new();
        for acc in &demo {
            assert!(
                unique_pws.insert(acc.password.clone()),
                "Duplicate password found for {}",
                acc.username
            );
        }

        let ok_admin = verify_user_credentials(&conn, "admin", "Adm!n#9421")
            .expect("query admin")
            .expect("admin should verify");
        assert_eq!(ok_admin.role, "admin");

        let ok_user = verify_user_credentials(&conn, "aarav.sharma", "Aarav@4821")
            .expect("query aarav")
            .expect("aarav.sharma should verify");
        assert_eq!(ok_user.display_name, "Aarav Sharma");

        assert!(verify_user_credentials(&conn, "user1", "pass123")
            .expect("query legacy user1")
            .is_none());
        assert!(verify_user_credentials(&conn, "admin", "admin123")
            .expect("query legacy admin123")
            .is_none());
    }

    #[test]
    fn test_activity_log_persistence_newest_first() {
        let conn = init_db(":memory:").expect("init in-memory db");

        let log1 = ActivityLog {
            id: Uuid::new_v4().to_string(),
            username: "user1".into(),
            display_name: "Aarav Sharma".into(),
            action: "LOGIN".into(),
            details: "Signed in".into(),
            timestamp: "2026-12-20T10:00:00Z".into(),
        };
        let log2 = ActivityLog {
            id: Uuid::new_v4().to_string(),
            username: "user1".into(),
            display_name: "Aarav Sharma".into(),
            action: "RAG_QUERY".into(),
            details: "Queried policy".into(),
            timestamp: "2026-12-20T10:05:00Z".into(),
        };

        insert_activity_log(&conn, &log1).expect("insert log1");
        insert_activity_log(&conn, &log2).expect("insert log2");

        let logs = load_activity_logs(&conn, 10).expect("load logs");
        assert_eq!(logs.len(), 2);
        assert_eq!(logs[0].action, "RAG_QUERY");
        assert_eq!(logs[1].action, "LOGIN");
    }

    #[test]
    fn test_user_preferences_query_history_and_admin_user_crud() {
        let mut conn = init_db(":memory:").expect("init in-memory db");

        let created = create_user(&conn, "analyst1", "Maya Lin", "secret99", "user")
            .expect("create user");
        assert_eq!(created.username, "analyst1");
        assert!(verify_user_credentials(&conn, "analyst1", "secret99")
            .expect("verify")
            .is_some());

        let prefs = UserPreferences {
            username: "analyst1".into(),
            default_scope: "doc-123".into(),
            default_top_k: 3,
            default_model: "gemini-3.8-flash".into(),
            strict_mode_default: true,
            recent_topics: vec!["HyRAG".into(), "latency".into()],
            updated_at: "2026-12-20T12:00:00Z".into(),
        };
        upsert_user_preferences(&conn, &prefs).expect("upsert prefs");
        let loaded_prefs = get_user_preferences(&conn, "analyst1")
            .expect("get prefs")
            .expect("prefs exist");
        assert_eq!(loaded_prefs.default_top_k, 3);
        assert!(loaded_prefs.strict_mode_default);
        assert_eq!(loaded_prefs.recent_topics, vec!["HyRAG", "latency"]);

        let qh = QueryHistoryRecord {
            id: Uuid::new_v4().to_string(),
            username: "analyst1".into(),
            question: "How does HyRAG reduce latency?".into(),
            doc_scope: "doc-123".into(),
            confidence_score: 92,
            nli_score: Some(88),
            clicked_suggestion: true,
            created_at: "2026-12-20T12:01:00Z".into(),
        };
        insert_query_history(&conn, &qh).expect("insert query history");
        let hist = load_user_query_history(&conn, "analyst1", 10).expect("load query history");
        assert_eq!(hist.len(), 1);
        assert_eq!(hist[0].confidence_score, 92);
        assert!(hist[0].clicked_suggestion);

        assert!(delete_user(&mut conn, "analyst1").expect("delete user"));
        assert!(verify_user_credentials(&conn, "analyst1", "secret99")
            .expect("verify after delete")
            .is_none());
    }
}
