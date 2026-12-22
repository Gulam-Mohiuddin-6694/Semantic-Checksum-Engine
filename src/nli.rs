use std::collections::HashSet;
use std::path::Path;
use std::sync::LazyLock;

use ndarray::Array2;
use ort::session::Session;
use ort::value::Tensor;
use regex::Regex;
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::rag::split_sentences;

static CITATION_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\s*\[[^\]]+\]").expect("valid citation regex"));
static PAREN_DOC_CITATION_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\s*\(\s*Document:[^)]+\)").expect("valid paren doc regex"));
static LATEX_WRAPPER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\$([^$]+)\$").expect("valid latex regex"));
static ATTRIBUTION_PREFIX_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(?i)(?:(?:based on|according to)\s+[^,]{1,80},\s*|additionally,\s*)")
        .expect("valid attribution prefix regex")
});

const NLI_STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "does", "for", "from",
    "has", "have", "he", "her", "his", "how", "i", "if", "in", "into", "is", "it", "its", "may",
    "of", "on", "or", "our", "she", "that", "the", "their", "them", "they", "this", "to", "was",
    "we", "were", "what", "when", "where", "which", "who", "will", "with", "would", "you", "your",
];

const BOILERPLATE_PREFIXES: &[&str] = &[
    "based on the provided context,",
    "based on the provided context:",
    "based on the provided documents,",
    "based on the provided documents:",
    "based on the provided document,",
    "based on the provided document:",
    "based on the provided information,",
    "based on the provided information:",
    "according to the provided context,",
    "according to the provided documents,",
    "according to the context,",
    "the provided context states that",
    "here are the details:",
    "here is the information:",
];

const ABBREVIATIONS: &[&str] = &[
    "e.g.", "i.e.", "vs.", "dr.", "mr.", "mrs.", "ms.", "prof.", "no.", "inc.", "ltd.", "et al.",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClaimVerification {
    pub claim: String,
    pub score: u8,
    pub supported: bool,
}

pub struct LocalNliVerifier {
    session: Session,
    tokenizer: Tokenizer,
}

impl LocalNliVerifier {
    /// Attempts to load `{model_dir}/model.onnx` and `{model_dir}/tokenizer.json`.
    /// Returns `None` cleanly if either file is missing or fails to load.
    pub fn try_load(model_dir: &str) -> Option<Self> {
        let dir = Path::new(model_dir);
        let model_path = dir.join("model.onnx");
        let tokenizer_path = dir.join("tokenizer.json");

        if !model_path.exists() || !tokenizer_path.exists() {
            tracing::info!(
                "Tier 2 NLI model not found at '{}' (expected model.onnx & tokenizer.json); running Tier 1 only",
                model_dir
            );
            return None;
        }

        let mut tokenizer = match Tokenizer::from_file(&tokenizer_path) {
            Ok(t) => t,
            Err(err) => {
                tracing::info!(
                    "Failed to load Tier 2 tokenizer from '{}': {err}",
                    tokenizer_path.display()
                );
                return None;
            }
        };

        let _ = tokenizer.with_truncation(Some(tokenizers::TruncationParams {
            max_length: 512,
            ..Default::default()
        }));

        let env = match ort::init().with_name("semantic-checksum-engine").build() {
            Ok(e) => e,
            Err(err) => {
                tracing::info!("Failed to initialize ONNX Runtime environment: {err}");
                return None;
            }
        };

        let mut builder = match Session::builder(&env) {
            Ok(b) => b,
            Err(err) => {
                tracing::info!("Failed to create ONNX session builder: {err}");
                return None;
            }
        };

        let session = match builder.commit_from_file(&model_path) {
            Ok(s) => s,
            Err(err) => {
                tracing::info!(
                    "Failed to load Tier 2 ONNX model from '{}': {err}",
                    model_path.display()
                );
                return None;
            }
        };

        tracing::info!("Tier 2 Local NLI verifier loaded from '{}'", model_dir);
        Some(Self { session, tokenizer })
    }

    /// Scores entailment (`p_consistent` in `0.0..=1.0`) for `(premise, hypothesis)`.
    pub fn score_entailment(&mut self, premise: &str, hypothesis: &str) -> Result<f32, String> {
        let prompt = format!(
            "<pad> Determine if the hypothesis is true given the premise?\n\nPremise: {premise}\n\nHypothesis: {hypothesis}"
        );

        let encoding = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| format!("NLI tokenization failed: {e}"))?;

        let ids: Vec<i64> = encoding.get_ids().iter().map(|&id| i64::from(id)).collect();
        let mask: Vec<i64> = encoding
            .get_attention_mask()
            .iter()
            .map(|&m| i64::from(m))
            .collect();
        let seq_len = ids.len();
        if seq_len == 0 {
            return Err("NLI tokenizer produced empty sequence".to_string());
        }

        let ids_arr = Array2::from_shape_vec((1, seq_len), ids)
            .map_err(|e| format!("Failed to shape input_ids array: {e}"))?;
        let mask_arr = Array2::from_shape_vec((1, seq_len), mask)
            .map_err(|e| format!("Failed to shape attention_mask array: {e}"))?;

        let input_ids = Tensor::from_array(ids_arr)
            .map_err(|e| format!("Failed to create input_ids tensor: {e}"))?;
        let attention_mask = Tensor::from_array(mask_arr)
            .map_err(|e| format!("Failed to create attention_mask tensor: {e}"))?;

        let outputs = self
            .session
            .run(ort::inputs![
                "input_ids" => input_ids,
                "attention_mask" => attention_mask,
            ])
            .map_err(|e| format!("ONNX inference failed: {e}"))?;

        let (shape, data) = outputs["logits"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("Failed to extract logits tensor: {e}"))?;

        let dims: &[i64] = shape;
        let valid_shape = (dims.len() == 2 && dims[0] == 1 && dims[1] == 2)
            || (dims.len() == 3 && dims[0] == 1 && dims[1] >= 1 && dims[2] == 2);

        if !valid_shape || data.len() < 2 {
            return Err(format!("Unexpected logits tensor shape: {dims:?}"));
        }

        let (l0, l1) = (data[0], data[1]);
        let max_l = l0.max(l1);
        let e0 = (l0 - max_l).exp();
        let e1 = (l1 - max_l).exp();
        let p_consistent = (e1 / (e0 + e1)).clamp(0.0, 1.0);

        Ok(p_consistent)
    }

    /// Scores `hypothesis` against the top-2 chunks individually (and combined if <= 1,500 chars)
    /// and returns the maximum entailment probability.
    #[allow(dead_code)]
    pub fn score_against_chunks(
        &mut self,
        chunks: &[String],
        hypothesis: &str,
    ) -> Result<f32, String> {
        let top_chunks: Vec<&String> = chunks.iter().take(2).collect();
        if top_chunks.is_empty() {
            return Err("No chunks provided for NLI scoring".to_string());
        }

        let mut best: Option<f32> = None;
        let mut last_err: Option<String> = None;

        for chunk in &top_chunks {
            match self.score_entailment(chunk, hypothesis) {
                Ok(score) => best = Some(best.map_or(score, |b| b.max(score))),
                Err(err) => last_err = Some(err),
            }
        }

        if top_chunks.len() == 2 {
            let combined = format!("{}\n\n{}", top_chunks[0], top_chunks[1]);
            if combined.len() <= 1500 {
                match self.score_entailment(&combined, hypothesis) {
                    Ok(score) => best = Some(best.map_or(score, |b| b.max(score))),
                    Err(err) => last_err = Some(err),
                }
            }
        }

        best.ok_or_else(|| last_err.unwrap_or_else(|| "NLI scoring failed".to_string()))
    }

    /// Splits `answer` into atomic claims (up to 8), ranks `chunks` + `kg_facts` per claim,
    /// scores each claim against its top-2 premises, and returns `(overall_score, claim_verifications)`.
    pub fn verify_claims(
        &mut self,
        chunks: &[String],
        kg_facts: &[String],
        answer: &str,
    ) -> Result<(f32, Vec<ClaimVerification>), String> {
        let mut claims = split_answer_into_claims(answer);
        claims.truncate(8);

        if claims.is_empty() {
            let fallback = clean_claim_text(answer);
            if fallback.is_empty() {
                return Err("Answer contained no verifiable claims".to_string());
            }
            claims.push(fallback);
        }

        let cleaned_chunks: Vec<String> = chunks
            .iter()
            .map(|c| clean_premise_text(c))
            .filter(|c| !c.is_empty())
            .collect();
        let cleaned_kg: Vec<String> = kg_facts
            .iter()
            .map(|k| clean_premise_text(k))
            .filter(|k| !k.is_empty())
            .collect();

        let mut all_premises: Vec<&String> =
            Vec::with_capacity(cleaned_chunks.len() + cleaned_kg.len());
        all_premises.extend(cleaned_chunks.iter());
        all_premises.extend(cleaned_kg.iter());

        if all_premises.is_empty() {
            return Err("No premises provided for claim verification".to_string());
        }

        let premise_tokens: Vec<HashSet<String>> = all_premises
            .iter()
            .map(|p| tokenize_for_overlap(p).into_iter().collect())
            .collect();

        let mut verifications = Vec::with_capacity(claims.len());
        let mut probs = Vec::with_capacity(claims.len());

        for claim in claims {
            let claim_tokens: HashSet<String> =
                tokenize_for_overlap(&claim).into_iter().collect();

            let mut ranked: Vec<(usize, usize)> = premise_tokens
                .iter()
                .enumerate()
                .map(|(idx, pt)| (claim_tokens.intersection(pt).count(), idx))
                .collect();
            ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

            let top_3: Vec<&str> = ranked
                .into_iter()
                .take(3)
                .map(|(_, idx)| all_premises[idx].as_str())
                .collect();

            let mut best_p: Option<f32> = None;
            let mut best_premise: &str = "";
            let mut last_err: Option<String> = None;

            // Score against every individual retrieved chunk AND every relevant KG fact
            // so facts in later chunks are never lost to 512-token truncation.
            for chunk in &cleaned_chunks {
                match self.score_entailment(chunk, &claim) {
                    Ok(p) => {
                        if best_p.is_none_or(|b| p > b) {
                            best_p = Some(p);
                            best_premise = chunk.as_str();
                        }
                    }
                    Err(err) => last_err = Some(err),
                }
            }

            for kg_fact in &cleaned_kg {
                match self.score_entailment(kg_fact, &claim) {
                    Ok(p) => {
                        if best_p.is_none_or(|b| p > b) {
                            best_p = Some(p);
                            best_premise = kg_fact.as_str();
                        }
                    }
                    Err(err) => last_err = Some(err),
                }
            }

            if top_3.len() >= 2 {
                let mut combined = String::new();
                for p in &top_3 {
                    if combined.is_empty() {
                        combined.push_str(p);
                    } else if combined.len() + 2 + p.len() <= 1500 {
                        combined.push_str("\n\n");
                        combined.push_str(p);
                    }
                }
                if combined.len() > top_3[0].len() {
                    match self.score_entailment(&combined, &claim) {
                        Ok(p) => {
                            if best_p.is_none_or(|b| p > b) {
                                best_p = Some(p);
                                best_premise = top_3[0];
                            }
                        }
                        Err(err) => last_err = Some(err),
                    }
                }
            }

            let p = best_p
                .ok_or_else(|| last_err.unwrap_or_else(|| "NLI inference failed".to_string()))?;
            if p < 0.50 {
                let snippet: String = best_premise.chars().take(160).collect();
                tracing::info!(
                    "Tier 2 NLI low score ({:.1}%): claim={:?} | best_premise={:?}",
                    p * 100.0,
                    claim,
                    snippet
                );
            }
            probs.push(p);
            verifications.push(ClaimVerification {
                claim,
                score: (p * 100.0).round().clamp(0.0, 100.0) as u8,
                supported: p >= 0.45,
            });
        }

        let mean = probs.iter().sum::<f32>() / probs.len() as f32;
        let has_blatant_hallucination = probs.iter().any(|&p| p < 0.30);
        let overall = if has_blatant_hallucination {
            mean.min(0.50)
        } else {
            mean
        };

        Ok((overall.clamp(0.0, 1.0), verifications))
    }
}

/// Cleans markdown, citations, LaTeX wrappers, and conversational boilerplate from `answer`
/// and splits it into atomic claims.
pub fn split_answer_into_claims(answer: &str) -> Vec<String> {
    let mut claims = Vec::new();

    for raw_line in answer.lines() {
        let cleaned_line = clean_claim_text(raw_line);
        if cleaned_line.is_empty() || cleaned_line.trim_end().ends_with(':') {
            continue;
        }

        let protected = protect_abbreviations(&cleaned_line);
        for sentence in split_sentences(&protected) {
            let restored = sentence.replace('\u{E000}', ".");
            let no_boiler = strip_attribution_and_boilerplate(&restored);
            let no_heading = strip_short_heading_prefix(&no_boiler);
            for atomic in split_compound_clauses(no_heading) {
                let trimmed = atomic.trim();
                if trimmed.len() >= 15 && !is_non_factual_meta_sentence(trimmed) {
                    claims.push(trimmed.to_string());
                }
            }
        }
    }

    claims
}

fn protect_abbreviations(text: &str) -> String {
    let mut out = text.to_string();
    for abbr in ABBREVIATIONS {
        let lower = out.to_lowercase();
        if !lower.contains(abbr) {
            continue;
        }
        let mut rebuilt = String::with_capacity(out.len());
        let mut idx = 0;
        while let Some(rel) = lower[idx..].find(abbr) {
            let abs = idx + rel;
            let end = abs + abbr.len();
            let left_ok = abs == 0 || !out.as_bytes()[abs - 1].is_ascii_alphanumeric();
            rebuilt.push_str(&out[idx..abs]);
            if left_ok {
                rebuilt.push_str(&out[abs..end].replace('.', "\u{E000}"));
            } else {
                rebuilt.push_str(&out[abs..end]);
            }
            idx = end;
        }
        rebuilt.push_str(&out[idx..]);
        out = rebuilt;
    }
    out
}

fn is_non_factual_meta_sentence(s: &str) -> bool {
    let lower = s.trim().to_lowercase();
    [
        "based on the provided document",
        "based on the provided context",
        "according to the provided document",
        "the provided documents",
        "the retrieved context",
    ]
    .iter()
    .any(|p| lower.starts_with(p))
        && lower.split_whitespace().count() <= 12
}

fn clean_premise_text(raw: &str) -> String {
    let no_md = raw.replace("**", "").replace("__", "").replace('`', "");
    let no_cit = CITATION_RE.replace_all(&no_md, "");
    let no_paren = PAREN_DOC_CITATION_RE.replace_all(&no_cit, "");
    no_paren.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn clean_claim_text(raw: &str) -> String {
    let mut s = raw.trim();
    loop {
        let next = s
            .trim_start_matches(['*', '-', '•', '#'])
            .trim_start();
        if next.len() == s.len() {
            break;
        }
        s = next;
    }

    let no_md = s.replace("**", "").replace("__", "").replace('`', "");
    let no_cit = CITATION_RE.replace_all(&no_md, "");
    let no_paren_doc = PAREN_DOC_CITATION_RE.replace_all(&no_cit, "");
    let no_latex = LATEX_WRAPPER_RE.replace_all(&no_paren_doc, |caps: &regex::Captures| {
        caps[1].replace('\\', "")
    });
    let no_arrows = no_latex
        .replace("->", " ")
        .replace('→', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let normalized = no_arrows.replace(" .", ".").replace(" ,", ",");
    strip_attribution_and_boilerplate(&normalized)
}

fn strip_attribution_and_boilerplate(input: &str) -> String {
    let mut s = strip_boilerplate(input).to_string();
    loop {
        let next = ATTRIBUTION_PREFIX_RE.replace(&s, "").trim().to_string();
        let after_boiler = strip_boilerplate(&next).trim().to_string();
        if after_boiler.len() == s.len() {
            return after_boiler;
        }
        s = after_boiler;
    }
}

fn split_compound_clauses(sentence: &str) -> Vec<String> {
    let markers = [", and he ", ", and she ", ", and it ", ", and they "];
    let mut out = Vec::new();
    let mut remaining = sentence.trim().to_string();

    loop {
        let lower = remaining.to_lowercase();
        let found = markers
            .iter()
            .filter_map(|m| lower.find(m).map(|idx| (idx, *m)))
            .min_by_key(|(idx, _)| *idx);

        let Some((idx, marker)) = found else {
            out.push(remaining);
            break;
        };

        let left = remaining[..idx].trim();
        // Keep the pronoun ("he ", "she ", "it ", "they ") by skipping ", and " (6 bytes)
        let right = remaining[idx + 6..].trim();
        let _ = marker;

        if left.split_whitespace().count() >= 4 && right.split_whitespace().count() >= 4 {
            let left_clean = if left.ends_with(['.', '!', '?']) {
                left.to_string()
            } else {
                format!("{left}.")
            };
            out.push(left_clean);
            remaining = right.to_string();
        } else {
            out.push(remaining);
            break;
        }
    }

    out
}

fn strip_short_heading_prefix(input: &str) -> &str {
    let trimmed = input.trim();
    if let Some(colon_idx) = trimmed.find(": ") {
        let prefix = &trimmed[..colon_idx];
        let word_count = prefix.split_whitespace().count();
        if (1..=5).contains(&word_count) {
            return trimmed[colon_idx + 2..].trim();
        }
    }
    trimmed
}

fn strip_boilerplate(input: &str) -> &str {
    let mut s = input.trim();
    loop {
        let lower = s.to_lowercase();
        let mut matched = false;
        for prefix in BOILERPLATE_PREFIXES {
            if lower.starts_with(prefix) {
                s = s[prefix.len()..].trim();
                matched = true;
                break;
            }
        }
        if !matched {
            break;
        }
    }
    s
}

fn tokenize_for_overlap(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .filter(|w| !NLI_STOPWORDS.contains(&w.as_str()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_try_load_missing_dir_returns_none() {
        assert!(LocalNliVerifier::try_load("models/does-not-exist").is_none());
    }

    #[test]
    fn test_split_answer_into_claims_strips_markdown_and_boilerplate() {
        let answer = "Based on the provided context, **Gulam** has:\n- **CGPA** of 8.60 in B.Tech.\n- Worked at **HireCamp Academy** as an intern.";
        let claims = split_answer_into_claims(answer);

        assert_eq!(claims.len(), 2, "Expected 2 claims, got {:?}", claims);
        assert!(!claims[0].to_lowercase().contains("based on the provided context"));
        assert!(claims.iter().all(|c| !c.contains("**")));
        assert!(claims.iter().any(|c| c.contains("8.60")));
    }

    #[test]
    fn test_split_answer_strips_citations_leadins_and_bullet_headings() {
        let answer = "Based on the provided document, the key details include:\n* **System Overview:** HyRAG is a tri-hybrid retrieval system [HyRAG_IEEE_Research_Paper_Final].";
        let claims = split_answer_into_claims(answer);

        assert_eq!(claims, vec!["HyRAG is a tri-hybrid retrieval system."]);
    }

    #[test]
    fn test_split_answer_strips_paren_doc_citations_and_arrows() {
        let answer = "Supplier -> is -> qualified only after ISO audit (Document: Axension_Supplier_Qualification_Parameters, Knowledge Graph Facts). [Knowledge Graph Facts]";
        let claims = split_answer_into_claims(answer);

        assert_eq!(claims, vec!["Supplier is qualified only after ISO audit."]);
    }

    #[test]
    fn test_split_answer_strips_based_on_doc_and_splits_compound_clauses() {
        let answer = "Based on Gulam Resume (09-26), he has a B.Tech with a CGPA of 8.60, and he has worked as an AI Product Intern at HireCamp Academy.";
        let claims = split_answer_into_claims(answer);

        assert_eq!(claims.len(), 2, "Expected 2 atomic claims, got {:?}", claims);
        assert!(
            claims.iter().all(|c| !c.to_lowercase().contains("based on")),
            "Attribution prefix must be stripped: {:?}",
            claims
        );
        assert!(claims[0].contains("CGPA of 8.60"), "First claim: {:?}", claims[0]);
        assert!(
            claims[1].contains("AI Product Intern at HireCamp Academy"),
            "Second claim: {:?}",
            claims[1]
        );
    }
}
