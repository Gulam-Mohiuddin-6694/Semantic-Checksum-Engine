use std::collections::{HashMap, HashSet};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::kg::Triple;

const MAX_CHUNK_CHARS: usize = 600;

const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "does", "for", "from",
    "get", "has", "have", "how", "i", "if", "in", "into", "is", "it", "its", "may", "me", "my",
    "of", "on", "or", "our", "should", "that", "the", "their", "them", "they", "this", "to", "was",
    "we", "were", "what", "when", "where", "which", "who", "will", "with", "would", "you", "your",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Document {
    pub id: Uuid,
    pub title: String,
    pub file_type: String,
    pub content: String,
    pub chunks: Vec<DocumentChunk>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocumentChunk {
    pub id: Uuid,
    pub doc_id: Uuid,
    pub doc_title: String,
    pub chunk_index: usize,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievedChunk {
    pub chunk: DocumentChunk,
    pub score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocRelation {
    pub doc_a_id: String,
    pub doc_b_id: String,
    pub doc_a_title: String,
    pub doc_b_title: String,
    pub similarity_score: f32,
    pub shared_terms: Vec<String>,
    pub connected: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DocCluster {
    pub cluster_id: String,
    pub doc_ids: Vec<String>,
    pub doc_titles: Vec<String>,
}

/// Splits a paragraph into sentences without breaking on `.` inside decimal numbers (e.g., `8.5%`).
pub(crate) fn split_sentences(paragraph: &str) -> Vec<&str> {
    let mut sentences = Vec::new();
    let bytes = paragraph.as_bytes();
    let len = bytes.len();
    let mut start = 0;
    let mut i = 0;

    while i < len {
        let b = bytes[i];
        if b == b'.' || b == b'!' || b == b'?' {
            let mut end = i + 1;
            while end < len && (bytes[end] == b'.' || bytes[end] == b'!' || bytes[end] == b'?') {
                end += 1;
            }
            let at_boundary = end == len || bytes[end].is_ascii_whitespace();
            let decimal_dot = b == b'.'
                && i > 0
                && bytes[i - 1].is_ascii_digit()
                && i + 1 < len
                && bytes[i + 1].is_ascii_digit();

            if at_boundary && !decimal_dot {
                let slice = paragraph[start..end].trim();
                if !slice.is_empty() {
                    sentences.push(slice);
                }
                start = end;
                while start < len && bytes[start].is_ascii_whitespace() {
                    start += 1;
                }
                i = start;
                continue;
            }
            i = end;
            
        } else {
            i += 1;
        }
    }

    if start < len {
        let slice = paragraph[start..].trim();
        if !slice.is_empty() {
            sentences.push(slice);
        }
    }

    sentences
}

/// Detects short index fragments, bibliography dumps, or URL/dash-heavy directory chunks so they can be downweighted.
pub(crate) fn is_noisy_index_chunk(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.len() < 40 {
        return true;
    }
    let url_dash_hits = trimmed.matches(".com").count()
        + trimmed.matches("http").count()
        + trimmed.matches(" - ").count();
    if url_dash_hits >= 3 && url_dash_hits * 45 > trimmed.len() {
        return true;
    }
    let bracket_cites = trimmed
        .match_indices('[')
        .filter(|(idx, _)| {
            trimmed[*idx + 1..]
                .split(']')
                .next()
                .is_some_and(|inner| !inner.is_empty() && inner.chars().all(|c| c.is_ascii_digit()))
        })
        .count();
    trimmed.starts_with('[') && bracket_cites >= 3
}

fn is_heading_line(line: &str) -> bool {
    let trimmed = line.trim();
    !trimmed.is_empty()
        && (trimmed.len() < 60 || trimmed.split_whitespace().count() < 8)
        && !trimmed.ends_with(['.', '!', '?'])
}

/// Splits `content` by lines/paragraphs and sentences into chunks of at most ~600 characters
/// without cutting sentences in half or emitting standalone short heading chunks.
pub fn chunk_document(doc_id: Uuid, doc_title: &str, content: &str) -> Vec<DocumentChunk> {
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut pending_heading: Option<String> = None;

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            if !current.is_empty() {
                chunks.push(DocumentChunk {
                    id: Uuid::new_v4(),
                    doc_id,
                    doc_title: doc_title.to_string(),
                    chunk_index: chunks.len(),
                    text: std::mem::take(&mut current),
                });
            }
            continue;
        }

        if is_heading_line(line) {
            if !current.is_empty() {
                chunks.push(DocumentChunk {
                    id: Uuid::new_v4(),
                    doc_id,
                    doc_title: doc_title.to_string(),
                    chunk_index: chunks.len(),
                    text: std::mem::take(&mut current),
                });
            }
            pending_heading = Some(match pending_heading.take() {
                Some(prev) => format!("{prev} - {line}"),
                None => line.to_string(),
            });
            continue;
        }

        for sentence in split_sentences(line) {
            let segment = match pending_heading.take() {
                Some(h) => format!("{h}: {sentence}"),
                None => sentence.to_string(),
            };

            if !current.is_empty() && current.len() + 1 + segment.len() > MAX_CHUNK_CHARS {
                chunks.push(DocumentChunk {
                    id: Uuid::new_v4(),
                    doc_id,
                    doc_title: doc_title.to_string(),
                    chunk_index: chunks.len(),
                    text: std::mem::take(&mut current),
                });
            }

            if !current.is_empty() {
                current.push(' ');
            }
            current.push_str(&segment);
        }
    }

    if let Some(h) = pending_heading.take() {
        if !current.is_empty() {
            current.push(' ');
        }
        current.push_str(&h);
    }

    if !current.is_empty() {
        chunks.push(DocumentChunk {
            id: Uuid::new_v4(),
            doc_id,
            doc_title: doc_title.to_string(),
            chunk_index: chunks.len(),
            text: current,
        });
    }

    chunks
}

/// Scores chunks against `query` using normalized TF-IDF-style token overlap,
/// filters out weak noise chunks (`score >= top_score * 0.5`), and returns the top `k`.
pub fn retrieve_top_k(docs: &[Document], query: &str, top_k: usize) -> Vec<RetrievedChunk> {
    if top_k == 0 {
        return Vec::new();
    }

    let query_tokens: Vec<String> = tokenize(query);
    if query_tokens.is_empty() {
        return Vec::new();
    }
    let unique_query_tokens: HashSet<&str> = query_tokens.iter().map(String::as_str).collect();

    let all_chunks: Vec<&DocumentChunk> = docs.iter().flat_map(|d| d.chunks.iter()).collect();
    let total_chunks = all_chunks.len() as f32;
    if total_chunks == 0.0 {
        return Vec::new();
    }

    let chunk_token_lists: Vec<Vec<String>> = all_chunks
        .iter()
        .map(|c| {
            let mut tokens = tokenize(&c.text);
            tokens.extend(tokenize(&c.doc_title));
            tokens
        })
        .collect();

    let mut doc_freq: HashMap<&str, usize> = HashMap::new();
    for tokens in &chunk_token_lists {
        let unique: HashSet<&str> = tokens.iter().map(String::as_str).collect();
        for tok in unique {
            if unique_query_tokens.contains(tok) {
                *doc_freq.entry(tok).or_insert(0) += 1;
            }
        }
    }

    let mut scored: Vec<RetrievedChunk> = all_chunks
        .into_iter()
        .zip(chunk_token_lists.iter())
        .filter_map(|(chunk, tokens)| {
            if tokens.is_empty() {
                return None;
            }

            let mut tf: HashMap<&str, usize> = HashMap::new();
            for tok in tokens {
                *tf.entry(tok.as_str()).or_insert(0) += 1;
            }

            let mut score = 0.0_f32;
            for qtok in &unique_query_tokens {
                if let Some(&count) = tf.get(qtok) {
                    let df = *doc_freq.get(qtok).unwrap_or(&0) as f32;
                    let idf = ((total_chunks + 1.0) / (df + 1.0)).ln() + 1.0;
                    score += (count as f32) * idf;
                }
            }

            let mut norm_score = score / (tokens.len() as f32).sqrt();
            if is_noisy_index_chunk(&chunk.text) {
                norm_score *= 0.35;
            }
            if norm_score > 0.0 {
                Some(RetrievedChunk {
                    chunk: chunk.clone(),
                    score: norm_score,
                })
            } else {
                None
            }
        })
        .collect();

    scored.sort_by(|a, b| b.score.total_cmp(&a.score));
    if let Some(top_score) = scored.first().map(|rc| rc.score) {
        scored.retain(|rc| rc.score > 0.0 && rc.score >= top_score * 0.30);
    }
    scored.truncate(top_k);
    scored
}

/// Scores chunks across all documents using `query` (weight 1.0) and `kg_entities` (weight 0.35),
/// then interleaves top chunks round-robin across matching documents (up to 3 per doc, capped at `max_total`).
pub fn retrieve_multi_doc_balanced(
    docs: &[Document],
    query: &str,
    kg_entities: &[String],
    max_total: usize,
) -> Vec<RetrievedChunk> {
    if max_total == 0 {
        return Vec::new();
    }

    let query_tokens: HashSet<String> = tokenize(query).into_iter().collect();
    let entity_tokens: HashSet<String> = kg_entities
        .iter()
        .flat_map(|e| tokenize(e))
        .filter(|t| !query_tokens.contains(t))
        .collect();

    if query_tokens.is_empty() && entity_tokens.is_empty() {
        return Vec::new();
    }

    let all_chunks: Vec<&DocumentChunk> = docs.iter().flat_map(|d| d.chunks.iter()).collect();
    let total_chunks = all_chunks.len() as f32;
    if total_chunks == 0.0 {
        return Vec::new();
    }

    let chunk_token_lists: Vec<Vec<String>> = all_chunks
        .iter()
        .map(|c| {
            let mut tokens = tokenize(&c.text);
            tokens.extend(tokenize(&c.doc_title));
            tokens
        })
        .collect();

    let mut doc_freq: HashMap<&str, usize> = HashMap::new();
    for tokens in &chunk_token_lists {
        let unique: HashSet<&str> = tokens.iter().map(String::as_str).collect();
        for tok in unique {
            if query_tokens.contains(tok) || entity_tokens.contains(tok) {
                *doc_freq.entry(tok).or_insert(0) += 1;
            }
        }
    }

    let mut scored: Vec<RetrievedChunk> = all_chunks
        .into_iter()
        .zip(chunk_token_lists.iter())
        .filter_map(|(chunk, tokens)| {
            if tokens.is_empty() {
                return None;
            }

            let mut tf: HashMap<&str, usize> = HashMap::new();
            for tok in tokens {
                *tf.entry(tok.as_str()).or_insert(0) += 1;
            }

            let mut score = 0.0_f32;
            for qtok in &query_tokens {
                if let Some(&count) = tf.get(qtok.as_str()) {
                    let df = *doc_freq.get(qtok.as_str()).unwrap_or(&0) as f32;
                    let idf = ((total_chunks + 1.0) / (df + 1.0)).ln() + 1.0;
                    score += (count as f32) * idf;
                }
            }
            for etok in &entity_tokens {
                if let Some(&count) = tf.get(etok.as_str()) {
                    let df = *doc_freq.get(etok.as_str()).unwrap_or(&0) as f32;
                    let idf = ((total_chunks + 1.0) / (df + 1.0)).ln() + 1.0;
                    score += (count as f32) * idf * 0.35;
                }
            }

            let mut norm_score = score / (tokens.len() as f32).sqrt();
            if is_noisy_index_chunk(&chunk.text) {
                norm_score *= 0.35;
            }
            if norm_score > 0.0 {
                Some(RetrievedChunk {
                    chunk: chunk.clone(),
                    score: norm_score,
                })
            } else {
                None
            }
        })
        .collect();

    scored.sort_by(|a, b| b.score.total_cmp(&a.score));
    let Some(top_score) = scored.first().map(|rc| rc.score) else {
        return Vec::new();
    };
    let cutoff = if docs.len() > 1 {
        top_score * 0.20
    } else {
        top_score * 0.30
    };
    scored.retain(|rc| rc.score > 0.0 && rc.score >= cutoff);

    let mut by_doc: HashMap<Uuid, Vec<RetrievedChunk>> = HashMap::new();
    for rc in scored {
        let list = by_doc.entry(rc.chunk.doc_id).or_default();
        if list.len() < 3 {
            list.push(rc);
        }
    }

    let mut doc_lists: Vec<Vec<RetrievedChunk>> = by_doc.into_values().collect();
    doc_lists.sort_by(|a, b| b[0].score.total_cmp(&a[0].score));

    let effective_max = if docs.len() > 1 {
        max_total.max(doc_lists.len() * 2).min(8)
    } else {
        max_total
    };

    let mut interleaved = Vec::with_capacity(effective_max);
    let mut round = 0;
    while interleaved.len() < effective_max {
        let mut added_any = false;
        for list in &doc_lists {
            if round < list.len() {
                interleaved.push(list[round].clone());
                added_any = true;
                if interleaved.len() >= effective_max {
                    break;
                }
            }
        }
        if !added_any {
            break;
        }
        round += 1;
    }

    interleaved
}

/// Expands retrieved chunks with their immediate neighboring chunks (`chunk_index - window..=chunk_index + window`)
/// from the same document, deduplicated by `chunk.id` and ordered by `(doc_id, chunk_index)`.
pub fn expand_with_neighbors(
    docs: &[Document],
    retrieved: Vec<RetrievedChunk>,
    window: usize,
) -> Vec<RetrievedChunk> {
    let mut by_id: HashMap<Uuid, RetrievedChunk> = HashMap::new();

    for rc in &retrieved {
        by_id
            .entry(rc.chunk.id)
            .and_modify(|existing| {
                if rc.score > existing.score {
                    existing.score = rc.score;
                }
            })
            .or_insert_with(|| rc.clone());

        if let Some(doc) = docs.iter().find(|d| d.id == rc.chunk.doc_id) {
            let min_idx = rc.chunk.chunk_index.saturating_sub(window);
            let max_idx = rc.chunk.chunk_index.saturating_add(window);
            let neighbor_score = rc.score * 0.85;

            for chunk in &doc.chunks {
                if chunk.chunk_index >= min_idx && chunk.chunk_index <= max_idx {
                    by_id
                        .entry(chunk.id)
                        .and_modify(|existing| {
                            if neighbor_score > existing.score {
                                existing.score = neighbor_score;
                            }
                        })
                        .or_insert_with(|| RetrievedChunk {
                            chunk: chunk.clone(),
                            score: neighbor_score,
                        });
                }
            }
        }
    }

    let mut expanded: Vec<RetrievedChunk> = by_id.into_values().collect();
    expanded.sort_by(|a, b| {
        a.chunk
            .doc_id
            .cmp(&b.chunk.doc_id)
            .then_with(|| a.chunk.chunk_index.cmp(&b.chunk.chunk_index))
    });
    expanded
}

/// Selects retrieved chunks that share at least one content token with `answer`,
/// falling back to the top-1 chunk if none overlap.
#[allow(dead_code)]
pub fn select_auditing_chunks<'a>(
    retrieved: &'a [RetrievedChunk],
    answer: &str,
) -> Vec<&'a RetrievedChunk> {
    if retrieved.is_empty() {
        return Vec::new();
    }

    let answer_tokens: HashSet<String> = tokenize(answer).into_iter().collect();
    let overlapping: Vec<&RetrievedChunk> = retrieved
        .iter()
        .filter(|rc| tokenize(&rc.chunk.text).iter().any(|t| answer_tokens.contains(t)))
        .collect();

    if overlapping.is_empty() {
        vec![&retrieved[0]]
    } else {
        overlapping
    }
}

/// Seeds 2 default policy documents into the in-memory knowledge base.
pub fn default_documents() -> Vec<Document> {
    let seeds = [
        (
            "Refund & Return Policy",
            "Customers may be eligible for a refund only if they return the product within 15 days of delivery and provide the original invoice. Opened software or digital gift cards are not eligible for a refund.",
        ),
        (
            "Warranty & Loan Policy",
            "The standard warranty does not cover water damage or accidental drops beyond 30 days. For financed purchases, interest is 8.5% per annum unless the borrower misses 2 consecutive EMIs, in which case a 3% penalty applies.",
        ),
    ];

    seeds
        .into_iter()
        .map(|(title, content)| {
            let id = Uuid::new_v4();
            let chunks = chunk_document(id, title, content);
            Document {
                id,
                title: title.to_string(),
                file_type: "text".to_string(),
                content: content.to_string(),
                chunks,
                created_at: Utc::now(),
            }
        })
        .collect()
}

fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .filter(|w| !STOPWORDS.contains(&w.as_str()))
        .collect()
}

fn contains_whole_phrase(haystack_lower: &str, phrase_lower: &str) -> bool {
    if phrase_lower.is_empty() {
        return false;
    }
    let mut start = 0;
    while let Some(pos) = haystack_lower[start..].find(phrase_lower) {
        let abs_start = start + pos;
        let abs_end = abs_start + phrase_lower.len();
        let left_ok = abs_start == 0
            || !haystack_lower[..abs_start]
                .chars()
                .next_back()
                .is_some_and(char::is_alphanumeric);
        let right_ok = abs_end == haystack_lower.len()
            || !haystack_lower[abs_end..]
                .chars()
                .next()
                .is_some_and(char::is_alphanumeric);
        if left_ok && right_ok {
            return true;
        }
        start = abs_start + 1;
    }
    false
}

fn doc_clean_text(doc: &Document) -> String {
    let clean: Vec<&str> = doc
        .chunks
        .iter()
        .filter(|c| !is_noisy_index_chunk(&c.text))
        .map(|c| c.text.as_str())
        .collect();
    if clean.is_empty() {
        doc.content.clone()
    } else {
        clean.join(" ")
    }
}

fn is_generic_domain_term(ent: &str) -> bool {
    const GENERIC_DOMAIN_WORDS: &[&str] = &[
        "ai", "artificial", "intelligence", "generative", "large", "language", "model", "models",
        "llm", "llms", "retrieval", "augmented", "generation", "rag", "machine", "deep",
        "learning", "neural", "network", "networks", "natural", "processing", "nlp", "transformer",
        "transformers", "python", "rust", "sql", "api", "apis", "data", "system", "systems",
        "framework", "architecture", "pipeline", "tool", "tools", "platform", "technology",
        "software", "cloud", "web", "app", "application", "research", "paper", "report", "study",
        "analysis", "approach", "method", "methods", "evaluation", "metric", "metrics", "score",
        "scores", "accuracy", "performance", "introduction", "conclusion", "methodology",
        "results", "references", "abstract", "project", "resume", "experience", "education",
        "skills", "summary", "overview", "document", "documents",
    ];

    let trimmed = ent.trim().to_lowercase();
    if trimmed.is_empty() {
        return true;
    }

    let words: Vec<&str> = trimmed
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    if words.is_empty() {
        return true;
    }

    words
        .iter()
        .all(|w| STOPWORDS.contains(w) || GENERIC_DOMAIN_WORDS.contains(w))
}

/// Computes pairwise TF-IDF cosine similarity and verified shared entities across `docs`,
/// then groups connected documents into `DocCluster`s.
pub fn compute_doc_relations(
    docs: &[Document],
    triples: &[Triple],
) -> (Vec<DocRelation>, Vec<DocCluster>) {
    let n = docs.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }

    let clean_texts: Vec<String> = docs.iter().map(doc_clean_text).collect();
    let lower_contents: Vec<String> = docs.iter().map(|d| d.content.to_lowercase()).collect();
    let doc_tokens: Vec<Vec<String>> = clean_texts
        .iter()
        .map(|t| {
            tokenize(t)
                .into_iter()
                .filter(|w| w.len() >= 3)
                .collect()
        })
        .collect();

    let mut df: HashMap<&str, usize> = HashMap::new();
    for tokens in &doc_tokens {
        let unique: HashSet<&str> = tokens.iter().map(String::as_str).collect();
        for tok in unique {
            *df.entry(tok).or_insert(0) += 1;
        }
    }

    let vectors: Vec<HashMap<&str, f32>> = doc_tokens
        .iter()
        .map(|tokens| {
            let mut tf: HashMap<&str, usize> = HashMap::new();
            for tok in tokens {
                *tf.entry(tok.as_str()).or_insert(0) += 1;
            }
            let mut vec = HashMap::new();
            let mut norm_sq = 0.0_f32;
            for (tok, count) in tf {
                let d = *df.get(tok).unwrap_or(&0) as f32;
                let idf = ((n as f32 + 1.0) / (d + 1.0)).ln() + 1.0;
                let w = (count as f32) * idf;
                norm_sq += w * w;
                vec.insert(tok, w);
            }
            let norm = norm_sq.sqrt();
            if norm > 0.0 {
                for w in vec.values_mut() {
                    *w /= norm;
                }
            }
            vec
        })
        .collect();

    // Candidate entity phrases from KG triples (clean, non-generic identifying phrases)
    let mut candidate_entities: Vec<String> = Vec::new();
    let mut seen_ent: HashSet<String> = HashSet::new();
    for t in triples {
        for raw in [&t.subject, &t.object] {
            let trimmed = raw.trim();
            let wc = trimmed.split_whitespace().count();
            if trimmed.len() >= 3
                && trimmed.len() <= 40
                && (1..=4).contains(&wc)
                && !trimmed.contains(['.', ',', '"', '\'', '≠', '='])
                && !is_generic_domain_term(trimmed)
                && seen_ent.insert(trimmed.to_lowercase())
            {
                candidate_entities.push(trimmed.to_string());
            }
        }
    }

    let mut relations = Vec::new();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];

    for i in 0..n {
        for j in (i + 1)..n {
            let sim: f32 = vectors[i]
                .iter()
                .filter_map(|(k, w1)| vectors[j].get(k).map(|w2| w1 * w2))
                .sum();
            let similarity_score = sim.clamp(0.0, 1.0);

            let mut shared_terms = Vec::new();
            for ent in &candidate_entities {
                let ent_lower = ent.to_lowercase();
                if contains_whole_phrase(&lower_contents[i], &ent_lower)
                    && contains_whole_phrase(&lower_contents[j], &ent_lower)
                {
                    shared_terms.push(ent.clone());
                }
            }

            let has_verified_specific_entity = !shared_terms.is_empty();

            let connected = similarity_score >= 0.28
                || (has_verified_specific_entity && similarity_score >= 0.12);

            tracing::info!(
                "Doc relation check: '{}' <-> '{}' | similarity={:.3} | shared_terms={:?} | connected={}",
                docs[i].title,
                docs[j].title,
                similarity_score,
                shared_terms,
                connected
            );

            if connected {
                adj[i].push(j);
                adj[j].push(i);
            }

            relations.push(DocRelation {
                doc_a_id: docs[i].id.to_string(),
                doc_b_id: docs[j].id.to_string(),
                doc_a_title: docs[i].title.clone(),
                doc_b_title: docs[j].title.clone(),
                similarity_score,
                shared_terms,
                connected,
            });
        }
    }

    let mut visited = vec![false; n];
    let mut clusters = Vec::new();
    for start in 0..n {
        if visited[start] {
            continue;
        }
        let mut queue = std::collections::VecDeque::new();
        let mut comp = Vec::new();
        visited[start] = true;
        queue.push_back(start);

        while let Some(u) = queue.pop_front() {
            comp.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
        comp.sort_unstable();
        clusters.push(DocCluster {
            cluster_id: format!("cluster-{}", clusters.len() + 1),
            doc_ids: comp.iter().map(|&idx| docs[idx].id.to_string()).collect(),
            doc_titles: comp.iter().map(|&idx| docs[idx].title.clone()).collect(),
        });
    }

    (relations, clusters)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_retrieve_refund_policy_first() {
        let docs = default_documents();
        let results = retrieve_top_k(&docs, "Can I get a refund?", 2);

        assert!(!results.is_empty(), "Expected at least one retrieved chunk");
        assert_eq!(results[0].chunk.doc_title, "Refund & Return Policy");
        assert!(results[0].score > 0.0);
    }

    #[test]
    fn test_chunker_preserves_decimal_numbers() {
        let doc_id = Uuid::new_v4();
        let text = "Interest is 8.5% per annum.";
        let chunks = chunk_document(doc_id, "Loan Policy", text);

        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].text, "Interest is 8.5% per annum.");
        assert!(
            !chunks.iter().any(|c| c.text.starts_with("5%")),
            "Decimal number was improperly split: {:?}",
            chunks
        );
    }

    #[test]
    fn test_heading_merged_into_next_chunk() {
        let doc_id = Uuid::new_v4();
        let text = "Experience\nAI Product Intern at HireCamp Academy (June 2026 - Nov 2026)";
        let chunks = chunk_document(doc_id, "Resume", text);

        assert_eq!(chunks.len(), 1, "Expected 1 merged chunk, got {:?}", chunks);
        assert!(chunks[0].text.contains("Experience"));
        assert!(chunks[0].text.contains("AI Product Intern at HireCamp Academy"));
    }

    #[test]
    fn test_expand_with_neighbors_window() {
        let doc_id = Uuid::new_v4();
        let chunks = vec![
            DocumentChunk {
                id: Uuid::new_v4(),
                doc_id,
                doc_title: "Multi".into(),
                chunk_index: 0,
                text: "Chunk zero.".into(),
            },
            DocumentChunk {
                id: Uuid::new_v4(),
                doc_id,
                doc_title: "Multi".into(),
                chunk_index: 1,
                text: "Chunk one.".into(),
            },
            DocumentChunk {
                id: Uuid::new_v4(),
                doc_id,
                doc_title: "Multi".into(),
                chunk_index: 2,
                text: "Chunk two.".into(),
            },
        ];
        let doc = Document {
            id: doc_id,
            title: "Multi".into(),
            file_type: "text".into(),
            content: String::new(),
            chunks: chunks.clone(),
            created_at: Utc::now(),
        };

        let expanded = expand_with_neighbors(
            &[doc],
            vec![RetrievedChunk {
                chunk: chunks[1].clone(),
                score: 1.0,
            }],
            1,
        );

        assert_eq!(expanded.len(), 3);
        let indices: Vec<usize> = expanded.iter().map(|r| r.chunk.chunk_index).collect();
        assert_eq!(indices, vec![0, 1, 2]);
        assert!((expanded[0].score - 0.85).abs() < 1e-5);
        assert!((expanded[1].score - 1.0).abs() < 1e-5);
        assert!((expanded[2].score - 0.85).abs() < 1e-5);
    }

    #[test]
    fn test_compute_doc_relations_clusters_disjoint_vs_related() {
        let resume_id = Uuid::new_v4();
        let resume_text = "Gulam Mohiuddin worked as an AI Product Intern at HireCamp Academy. Skills: Rust, Python, SQLite, ONNX.";
        let resume_doc = Document {
            id: resume_id,
            title: "Gulam Resume (09-26)".into(),
            file_type: "pdf".into(),
            content: resume_text.into(),
            chunks: chunk_document(resume_id, "Gulam Resume (09-26)", resume_text),
            created_at: Utc::now(),
        };

        let supplier_id = Uuid::new_v4();
        let supplier_text = "Axension Supplier Qualification Parameters require ISO 9001 certification, quarterly audits, and defect tolerance below 0.5%.";
        let supplier_doc = Document {
            id: supplier_id,
            title: "Axension_Supplier_Qualification_Parameters".into(),
            file_type: "pdf".into(),
            content: supplier_text.into(),
            chunks: chunk_document(
                supplier_id,
                "Axension_Supplier_Qualification_Parameters",
                supplier_text,
            ),
            created_at: Utc::now(),
        };

        let (disjoint_rels, disjoint_clusters) =
            compute_doc_relations(&[resume_doc, supplier_doc.clone()], &[]);
        assert_eq!(disjoint_rels.len(), 1);
        assert!(!disjoint_rels[0].connected, "Disjoint docs must not connect");
        assert_eq!(disjoint_clusters.len(), 2, "Expected 2 separate clusters");

        let addendum_id = Uuid::new_v4();
        let addendum_text = "Axension Supplier Qualification Addendum: ISO 9001 certification and quarterly audits apply to all tier-1 suppliers.";
        let addendum_doc = Document {
            id: addendum_id,
            title: "Axension_Supplier_Addendum".into(),
            file_type: "pdf".into(),
            content: addendum_text.into(),
            chunks: chunk_document(addendum_id, "Axension_Supplier_Addendum", addendum_text),
            created_at: Utc::now(),
        };

        let (rel_rels, rel_clusters) =
            compute_doc_relations(&[supplier_doc, addendum_doc], &[]);
        assert_eq!(rel_rels.len(), 1);
        assert!(rel_rels[0].connected, "Related procurement docs should connect");
        assert_eq!(rel_clusters.len(), 1, "Expected 1 merged cluster");
    }

    #[test]
    fn test_unrelated_resume_and_project_sharing_generic_ai_terms_stay_disconnected() {
        let resume_id = Uuid::new_v4();
        let resume_text = "\
Gulam Mohiuddin (Roll No: 22CS014)
Education: B.Tech in Computer Science, CGPA 8.60.
Experience: AI Product Intern at HireCamp Academy (June 2026 - Nov 2026).
Built production workflows with Generative AI, Large Language Models (LLMs), and Retrieval-Augmented Generation using Rust and SQLite.";
        let resume_doc = Document {
            id: resume_id,
            title: "Gulam_Resume".into(),
            file_type: "pdf".into(),
            content: resume_text.into(),
            chunks: chunk_document(resume_id, "Gulam_Resume", resume_text),
            created_at: Utc::now(),
        };

        let project_id = Uuid::new_v4();
        let project_text = "\
College Group Project Report: Smart Campus Assistant
Team Alpha: Rohan Verma (21EC089), Sneha Reddy (21EC092).
Department of Electronics Engineering, Spring 2025.
This project evaluates Generative AI, Large Language Models (LLMs), and Retrieval-Augmented Generation for campus timetable queries with 91% accuracy.";
        let project_doc = Document {
            id: project_id,
            title: "College_Group_Project_Report".into(),
            file_type: "pdf".into(),
            content: project_text.into(),
            chunks: chunk_document(project_id, "College_Group_Project_Report", project_text),
            created_at: Utc::now(),
        };

        let triples = vec![
            Triple {
                id: Uuid::new_v4(),
                doc_id: resume_id,
                doc_title: "Gulam_Resume".into(),
                subject: "Gulam Mohiuddin".into(),
                predicate: "used".into(),
                object: "Generative AI".into(),
            },
            Triple {
                id: Uuid::new_v4(),
                doc_id: resume_id,
                doc_title: "Gulam_Resume".into(),
                subject: "Gulam Mohiuddin".into(),
                predicate: "built with".into(),
                object: "Retrieval-Augmented Generation".into(),
            },
            Triple {
                id: Uuid::new_v4(),
                doc_id: project_id,
                doc_title: "College_Group_Project_Report".into(),
                subject: "Smart Campus Assistant".into(),
                predicate: "evaluates".into(),
                object: "Large Language Models (LLMs)".into(),
            },
            Triple {
                id: Uuid::new_v4(),
                doc_id: project_id,
                doc_title: "College_Group_Project_Report".into(),
                subject: "Smart Campus Assistant".into(),
                predicate: "uses".into(),
                object: "Retrieval-Augmented Generation".into(),
            },
        ];

        let (relations, clusters) = compute_doc_relations(&[resume_doc, project_doc], &triples);
        assert_eq!(relations.len(), 1);
        assert!(
            !relations[0].connected,
            "Unrelated resume and college project sharing only generic AI terms must stay disconnected: {:?}",
            relations[0]
        );
        assert_eq!(
            clusters.len(),
            2,
            "Expected 2 separate DocClusters, got {:?}",
            clusters
        );
    }
}
