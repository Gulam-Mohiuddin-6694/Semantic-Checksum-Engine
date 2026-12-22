use std::collections::HashSet;
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::rag::split_sentences;

const MAX_NODE_CHARS: usize = 120;
const MAX_HEURISTIC_TRIPLES: usize = 25;

static RELATION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(are\s+not\s+eligible\s+for|is\s+not\s+eligible\s+for|may\s+be\s+eligible\s+for|is\s+eligible\s+for|does\s+not\s+cover|do\s+not\s+cover|applies\s+unless|applies\s+if|consists\s+of|focuses\s+on|published\s+by|built\s+with|designed\s+for|used\s+for|integrates\s+with|worked\s+at|intern\s+at|graduated\s+from|requires|require|excludes|includes|provides|supports|offers|tracks|measures|develops|developed|created|managed|built|uses|led|unless|are|is|if)\b",
    )
    .expect("valid relation regex")
});

const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "does", "for", "from",
    "get", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its", "may", "me", "my",
    "of", "on", "or", "our", "should", "that", "the", "their", "them", "they", "this", "to", "was",
    "we", "were", "what", "when", "where", "which", "who", "will", "with", "would", "you", "your",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Triple {
    pub id: Uuid,
    pub doc_id: Uuid,
    pub doc_title: String,
    pub subject: String,
    pub predicate: String,
    pub object: String,
}

/// Extracts concise, deduplicated `(subject, predicate, object)` triples from `text`
/// using general-purpose relation patterns and key-value colon definitions.
pub fn extract_triples(doc_id: Uuid, doc_title: &str, text: &str) -> Vec<Triple> {
    let mut triples = Vec::new();
    let mut seen: HashSet<(String, String, String)> = HashSet::new();

    for raw_line in text.lines() {
        if triples.len() >= MAX_HEURISTIC_TRIPLES {
            break;
        }
        let line = raw_line
            .trim()
            .trim_start_matches(['*', '-', '•', '#'])
            .trim();
        if line.is_empty() {
            continue;
        }

        // Check for concise "Key: Value" definitions (e.g., "CGPA: 8.60", "Tech Stack: Rust, Python")
        if let Some(colon_idx) = line.find(": ") {
            let key_part = line[..colon_idx].trim();
            let val_part = line[colon_idx + 2..]
                .trim()
                .trim_matches(|c: char| matches!(c, '.' | '!' | '?' | ',' | ';'));
            let key_words = key_part.split_whitespace().count();
            if (1..=5).contains(&key_words) && !val_part.is_empty() && !RELATION_RE.is_match(key_part)
            {
                push_unique_triple(
                    &mut triples,
                    &mut seen,
                    doc_id,
                    doc_title,
                    key_part,
                    "is",
                    val_part,
                );
            }
        }

        for sentence in split_sentences(line) {
            if triples.len() >= MAX_HEURISTIC_TRIPLES {
                break;
            }
            if let Some(mat) = RELATION_RE.find(sentence) {
                let raw_subj = sentence[..mat.start()]
                    .trim()
                    .trim_matches(|c: char| matches!(c, ',' | ';' | ':' | '.'));
                let raw_obj = sentence[mat.end()..]
                    .trim()
                    .trim_matches(|c: char| matches!(c, '.' | '!' | '?' | ',' | ';' | ':'));

                if raw_subj.is_empty() || raw_obj.is_empty() {
                    continue;
                }

                let predicate = mat
                    .as_str()
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .to_lowercase();

                push_unique_triple(
                    &mut triples,
                    &mut seen,
                    doc_id,
                    doc_title,
                    raw_subj,
                    &predicate,
                    raw_obj,
                );
            }
        }
    }

    triples
}

const DANGLING_OBJECT_ENDINGS: &[&str] = &[
    "and", "or", "of", "to", "for", "with", "in", "the", "a", "zero",
];

/// Returns true if `s` looks like academic/web metadata noise (ORCID, arXiv ID, URL, email, or affiliation).
pub fn is_noisy_metadata_entity(s: &str) -> bool {
    let lower = s.trim().to_lowercase();
    if lower.is_empty() {
        return true;
    }
    if [
        "orcid",
        "arxiv:",
        "http://",
        "https://",
        "www.",
        "doi.org",
        "corresponding author",
    ]
    .iter()
    .any(|pat| lower.contains(pat))
    {
        return true;
    }
    // Reject email-like tokens
    lower
        .split_whitespace()
        .any(|tok| tok.contains('@') && tok.contains('.'))
}

fn push_unique_triple(
    triples: &mut Vec<Triple>,
    seen: &mut HashSet<(String, String, String)>,
    doc_id: Uuid,
    doc_title: &str,
    raw_subj: &str,
    predicate: &str,
    raw_obj: &str,
) {
    if triples.len() >= MAX_HEURISTIC_TRIPLES {
        return;
    }

    let subj_trimmed = raw_subj.trim();
    if subj_trimmed.is_empty()
        || is_noisy_metadata_entity(subj_trimmed)
        || subj_trimmed.contains(". ")
        || subj_trimmed.contains('≠')
        || subj_trimmed.contains('"')
        || subj_trimmed.contains('\'')
        || subj_trimmed.split_whitespace().count() > 5
        || subj_trimmed.chars().count() > 45
    {
        return;
    }

    let obj_trimmed = raw_obj.trim();
    if obj_trimmed.is_empty() || is_noisy_metadata_entity(obj_trimmed) {
        return;
    }
    if let Some(last_word) = obj_trimmed.split_whitespace().last() {
        let clean_last = last_word
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_lowercase();
        if DANGLING_OBJECT_ENDINGS.contains(&clean_last.as_str()) {
            return;
        }
    }

    let subject = truncate_chars(subj_trimmed, MAX_NODE_CHARS);
    let object = truncate_chars(obj_trimmed, MAX_NODE_CHARS);
    let key = (
        subject.to_lowercase(),
        predicate.to_string(),
        object.to_lowercase(),
    );
    if seen.insert(key) {
        triples.push(Triple {
            id: Uuid::new_v4(),
            doc_id,
            doc_title: doc_title.to_string(),
            subject,
            predicate: predicate.to_string(),
            object,
        });
    }
}

/// Retrieves directly matching triples for `query` and performs 1-hop entity expansion up to `max_triples`.
pub fn retrieve_related_triples(
    triples: &[Triple],
    query: &str,
    max_triples: usize,
) -> Vec<Triple> {
    if max_triples == 0 || triples.is_empty() {
        return Vec::new();
    }

    let query_tokens: HashSet<String> = tokenize(query).into_iter().collect();
    if query_tokens.is_empty() {
        return Vec::new();
    }

    let mut direct: Vec<(usize, &Triple)> = triples
        .iter()
        .filter_map(|t| {
            let combined = format!("{} {} {}", t.subject, t.predicate, t.object);
            let t_tokens: HashSet<String> = tokenize(&combined).into_iter().collect();
            let overlap = query_tokens.intersection(&t_tokens).count();
            if overlap > 0 {
                Some((overlap, t))
            } else {
                None
            }
        })
        .collect();

    direct.sort_by(|a, b| b.0.cmp(&a.0));

    let mut results: Vec<Triple> = Vec::new();
    let mut added_ids: HashSet<Uuid> = HashSet::new();
    let mut seed_entities: HashSet<String> = HashSet::new();

    for (_, t) in direct.iter().take(max_triples) {
        if added_ids.insert(t.id) {
            results.push((*t).clone());
            seed_entities.insert(t.subject.to_lowercase());
            seed_entities.insert(t.object.to_lowercase());
        }
    }

    if results.len() < max_triples && !seed_entities.is_empty() {
        for t in triples {
            if results.len() >= max_triples {
                break;
            }
            if added_ids.contains(&t.id) {
                continue;
            }
            let subj_norm = t.subject.to_lowercase();
            let obj_norm = t.object.to_lowercase();
            if seed_entities.contains(&subj_norm) || seed_entities.contains(&obj_norm) {
                added_ids.insert(t.id);
                results.push(t.clone());
            }
        }
    }

    results.truncate(max_triples);
    results
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_string()
    } else {
        s.chars().take(max_chars).collect()
    }
}

fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .filter(|w| !STOPWORDS.contains(&w.as_str()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_and_retrieve_warranty_triple() {
        let doc_id = Uuid::new_v4();
        let text = "The standard warranty does not cover water damage beyond 30 days.";
        let triples = extract_triples(doc_id, "Warranty Policy", text);

        assert!(
            !triples.is_empty(),
            "Expected at least one triple to be extracted"
        );
        assert_eq!(triples[0].predicate, "does not cover");
        assert!(triples[0].subject.to_lowercase().contains("warranty"));
        assert!(triples[0].object.to_lowercase().contains("water damage"));

        let related = retrieve_related_triples(&triples, "warranty water damage", 5);
        assert!(!related.is_empty(), "Expected related triples for query");
        assert_eq!(related[0].id, triples[0].id);

        let unrelated = retrieve_related_triples(&triples, "quantum cryptography", 5);
        assert!(
            unrelated.is_empty(),
            "Unrelated query should return empty Vec, got {:?}",
            unrelated
        );
    }

    #[test]
    fn test_multi_document_kg_db_and_balanced_retrieval() {
        use chrono::Utc;
        use crate::db;
        use crate::rag::{chunk_document, retrieve_multi_doc_balanced, Document};

        let doc_a_id = Uuid::new_v4();
        let doc_a_text = "Gulam worked at Axension AI as an AI Product Intern. Skills: Rust, SQLite, ONNX.";
        let doc_b_id = Uuid::new_v4();
        let doc_b_text = "Axension AI provides enterprise workflow automation. The platform includes deterministic checksums and knowledge graphs.";

        let triples_a = extract_triples(doc_a_id, "Gulam Resume", doc_a_text);
        let triples_b = extract_triples(doc_b_id, "Axension Study", doc_b_text);

        assert!(!triples_a.is_empty(), "Doc A should produce heuristic triples");
        assert!(!triples_b.is_empty(), "Doc B should produce heuristic triples");
        assert!(triples_a.iter().all(|t| t.doc_id == doc_a_id));
        assert!(triples_b.iter().all(|t| t.doc_id == doc_b_id));

        let mut all_triples = Vec::new();
        all_triples.extend(triples_a.clone());
        all_triples.extend(triples_b.clone());

        let mut conn = db::init_db(":memory:").expect("init in-memory db");
        db::replace_all_triples(&mut conn, &all_triples).expect("replace_all_triples");
        let loaded = db::load_all_triples(&conn).expect("load_all_triples");

        assert_eq!(loaded.len(), all_triples.len());
        assert_eq!(
            loaded.iter().filter(|t| t.doc_id == doc_a_id).count(),
            triples_a.len()
        );
        assert_eq!(
            loaded.iter().filter(|t| t.doc_id == doc_b_id).count(),
            triples_b.len()
        );

        let unscoped = retrieve_related_triples(&loaded, "Axension AI", 10);
        assert!(unscoped.iter().any(|t| t.doc_id == doc_a_id));
        assert!(unscoped.iter().any(|t| t.doc_id == doc_b_id));

        let scoped_a: Vec<Triple> = loaded.iter().filter(|t| t.doc_id == doc_a_id).cloned().collect();
        let res_a = retrieve_related_triples(&scoped_a, "Axension AI", 10);
        assert!(res_a.iter().all(|t| t.doc_id == doc_a_id));

        let doc_a = Document {
            id: doc_a_id,
            title: "Gulam Resume".into(),
            file_type: "pdf".into(),
            content: doc_a_text.into(),
            chunks: chunk_document(doc_a_id, "Gulam Resume", doc_a_text),
            created_at: Utc::now(),
        };
        let doc_b = Document {
            id: doc_b_id,
            title: "Axension Study".into(),
            file_type: "pdf".into(),
            content: doc_b_text.into(),
            chunks: chunk_document(doc_b_id, "Axension Study", doc_b_text),
            created_at: Utc::now(),
        };

        let balanced = retrieve_multi_doc_balanced(&[doc_a, doc_b], "Axension AI", &[], 6);
        assert!(balanced.iter().any(|c| c.chunk.doc_id == doc_a_id));
        assert!(balanced.iter().any(|c| c.chunk.doc_id == doc_b_id));
    }
}
