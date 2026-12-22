use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::kg::Triple;
use crate::rag::{is_noisy_index_chunk, DocumentChunk};

const DEFAULT_GEMINI_MODEL: &str = "gemini-3.5-flash-lite";
const KG_EXTRACTION_INSTRUCTION: &str = "Extract up to 15 key factual knowledge-graph triples from the provided document covering roles, dates, skills, rules, numbers, and entities. Return ONLY a valid JSON array of objects with exact keys \"subject\", \"predicate\", and \"object\". Do not include any commentary.";

#[derive(Serialize)]
struct GeminiRequest<'a> {
    system_instruction: GeminiContent<'a>,
    contents: Vec<GeminiContent<'a>>,
    #[serde(rename = "generationConfig")]
    generation_config: GenerationConfig,
}

#[derive(Serialize)]
struct GenerationConfig {
    #[serde(rename = "maxOutputTokens")]
    max_output_tokens: u32,
    temperature: f32,
}

#[derive(Serialize)]
struct GeminiContent<'a> {
    parts: Vec<GeminiPart<'a>>,
}

#[derive(Serialize)]
struct GeminiPart<'a> {
    text: &'a str,
}

#[derive(Debug, Clone)]
pub struct GeminiParsedResponse {
    pub text: String,
    pub finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct GeminiResponse {
    candidates: Option<Vec<GeminiCandidate>>,
}

#[derive(Deserialize)]
struct GeminiCandidate {
    content: Option<GeminiResponseContent>,
    #[serde(rename = "finishReason")]
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct GeminiResponseContent {
    parts: Option<Vec<GeminiResponsePart>>,
}

#[derive(Deserialize)]
struct GeminiResponsePart {
    text: Option<String>,
}

#[derive(Deserialize)]
struct RawKgTriple {
    subject: String,
    predicate: String,
    object: String,
}

/// Calls the Google Gemini `generateContent` REST API and returns the trimmed generated text.
pub async fn generate_transformation(
    client: &reqwest::Client,
    api_key: &str,
    model: &str,
    instruction: &str,
    input_text: &str,
) -> Result<String, String> {
    generate_with_config(client, api_key, model, instruction, input_text, 150, 0.2).await
}

/// Calls Gemini for RAG synthesis with `1536` output tokens to prevent mid-citation truncation.
#[allow(dead_code)]
pub async fn generate_rag_answer(
    client: &reqwest::Client,
    api_key: &str,
    model: &str,
    instruction: &str,
    input_text: &str,
    strict_mode: bool,
) -> Result<String, String> {
    generate_rag_answer_detailed(client, api_key, model, instruction, input_text, strict_mode)
        .await
        .map(|r| r.text)
}

/// Calls Gemini for RAG synthesis and returns both the full text and `finishReason`.
pub async fn generate_rag_answer_detailed(
    client: &reqwest::Client,
    api_key: &str,
    model: &str,
    instruction: &str,
    input_text: &str,
    strict_mode: bool,
) -> Result<GeminiParsedResponse, String> {
    let strict_prefix = if strict_mode {
        "STRICT GROUNDING MODE: Use ONLY direct, explicit facts from the retrieved text. Do not extrapolate, infer, or combine unrelated points. Keep sentences short and literal. If a detail is not explicitly stated, omit it. "
    } else {
        ""
    };
    let formatted_instruction = format!(
        "{strict_prefix}{instruction} Write natural, complete sentences. Never cite '[Knowledge Graph Facts]' or '[KG]'. Always cite the real document title in square brackets, e.g., [Document_Title]. Never output raw Knowledge Graph arrows like '-> is ->', and never use '(Document: ...)'. Write in clean, well-structured plain text or simple bullet points. Do NOT use Markdown headings (#, ##, ###) or excessive asterisks."
    );

    generate_with_config_detailed(
        client,
        api_key,
        model,
        &formatted_instruction,
        input_text,
        1536,
        0.2,
    )
    .await
}

const MAX_KG_INPUT_CHARS: usize = 12_000;

/// Samples evenly across the document's chunks (beginning, middle, end), skipping pure URL/index tables,
/// up to `~12,000` characters.
fn sample_chunks_for_kg(chunks: &[DocumentChunk], fallback_text: &str) -> String {
    if chunks.is_empty() {
        return fallback_text.chars().take(MAX_KG_INPUT_CHARS).collect();
    }

    let clean: Vec<&DocumentChunk> = chunks
        .iter()
        .filter(|c| !is_noisy_index_chunk(&c.text))
        .collect();
    let pool: Vec<&DocumentChunk> = if clean.is_empty() {
        chunks.iter().collect()
    } else {
        clean
    };

    let mut out = String::new();
    let mut used = vec![false; pool.len()];
    // Pick evenly spaced indices from start, middle, and end first, then fill remaining budget
    let step = (pool.len() as f32 / 12.0).max(1.0);
    let mut pos = 0.0_f32;
    while (pos as usize) < pool.len() {
        let idx = pos as usize;
        if !used[idx] {
            let text = pool[idx].text.trim();
            if out.len() + text.len() + 2 > MAX_KG_INPUT_CHARS {
                break;
            }
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str(text);
            used[idx] = true;
        }
        pos += step;
    }

    for (idx, chunk) in pool.iter().enumerate() {
        if used[idx] {
            continue;
        }
        let text = chunk.text.trim();
        if out.len() + text.len() + 2 > MAX_KG_INPUT_CHARS {
            break;
        }
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(text);
    }

    out
}

/// Uses Gemini to extract up to 15 structured `(subject, predicate, object)` triples from `doc`.
pub async fn extract_kg_triples_with_llm(
    client: &reqwest::Client,
    api_key: &str,
    model: &str,
    doc_id: Uuid,
    doc_title: &str,
    chunks: &[DocumentChunk],
    fallback_text: &str,
    existing_entities: &[String],
) -> Result<Vec<Triple>, String> {
    let canonical_hint = if existing_entities.is_empty() {
        String::new()
    } else {
        format!(
            "Reuse these exact canonical entity names whenever the new document refers to the same person, organization, product, or concept so cross-document links form automatically: [{}]\n\n",
            existing_entities.join(", ")
        )
    };
    let sampled_text = sample_chunks_for_kg(chunks, fallback_text);
    let prompt_input = format!("{canonical_hint}Document Title: {doc_title}\n\n{sampled_text}");
    let raw = generate_with_config(
        client,
        api_key,
        model,
        KG_EXTRACTION_INSTRUCTION,
        &prompt_input,
        800,
        0.1,
    )
    .await?;

    parse_kg_triples_json(&raw, doc_id, doc_title)
}

async fn generate_with_config(
    client: &reqwest::Client,
    api_key: &str,
    model: &str,
    instruction: &str,
    input_text: &str,
    max_output_tokens: u32,
    temperature: f32,
) -> Result<String, String> {
    generate_with_config_detailed(
        client,
        api_key,
        model,
        instruction,
        input_text,
        max_output_tokens,
        temperature,
    )
    .await
    .map(|r| r.text)
}

async fn generate_with_config_detailed(
    client: &reqwest::Client,
    api_key: &str,
    model: &str,
    instruction: &str,
    input_text: &str,
    max_output_tokens: u32,
    temperature: f32,
) -> Result<GeminiParsedResponse, String> {
    let url = format!(
        "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    );

    let payload = GeminiRequest {
        system_instruction: GeminiContent {
            parts: vec![GeminiPart { text: instruction }],
        },
        contents: vec![GeminiContent {
            parts: vec![GeminiPart { text: input_text }],
        }],
        generation_config: GenerationConfig {
            max_output_tokens,
            temperature,
        },
    };

    let response = client
        .post(&url)
        .header("x-goog-api-key", api_key)
        .json(&payload)
        .send()
        .await
        .map_err(|e| format!("Failed to send request to Gemini API: {e}"))?;

    let status = response.status();
    let body = response
        .text()
        .await
        .map_err(|e| format!("Failed to read Gemini API response body (status {status}): {e}"))?;

    if !status.is_success() {
        return Err(format!("Gemini API returned error {status}: {body}"));
    }

    let parsed = parse_gemini_response_detailed(&body)
        .map_err(|e| format!("Gemini API ({status}) {e}; raw body: {body}"))?;

    let reason = parsed.finish_reason.as_deref().unwrap_or("UNKNOWN");
    tracing::info!(
        "Gemini response: model={} chars={} finishReason={}",
        model,
        parsed.text.len(),
        reason
    );
    if !reason.eq_ignore_ascii_case("STOP") {
        tracing::warn!(
            "Gemini response did not finish with STOP: model={} finishReason={} chars={}",
            model,
            reason,
            parsed.text.len()
        );
    }

    Ok(parsed)
}

#[cfg(test)]
fn parse_gemini_response(body: &str) -> Result<String, String> {
    parse_gemini_response_detailed(body).map(|r| r.text)
}

fn parse_gemini_response_detailed(body: &str) -> Result<GeminiParsedResponse, String> {
    let parsed: GeminiResponse =
        serde_json::from_str(body).map_err(|e| format!("failed to parse JSON: {e}"))?;

    let candidate = parsed
        .candidates
        .and_then(|mut c| c.drain(..).next())
        .ok_or_else(|| "response contained no candidates".to_string())?;

    let finish_reason = candidate.finish_reason;
    let parts = candidate
        .content
        .and_then(|c| c.parts)
        .unwrap_or_default();

    let text = parts
        .into_iter()
        .filter_map(|p| p.text)
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join("\n");

    if text.is_empty() {
        return Err("response contained no generated text".to_string());
    }

    Ok(GeminiParsedResponse {
        text,
        finish_reason,
    })
}

fn strip_code_fences(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(after_open) = trimmed.strip_prefix("```") {
        let body = after_open
            .strip_prefix("json")
            .or_else(|| after_open.strip_prefix("JSON"))
            .unwrap_or(after_open);
        body.trim().strip_suffix("```").unwrap_or(body).trim()
    } else {
        trimmed
    }
}

fn parse_kg_triples_json(raw: &str, doc_id: Uuid, doc_title: &str) -> Result<Vec<Triple>, String> {
    let cleaned = strip_code_fences(raw);
    let parsed: Vec<RawKgTriple> =
        serde_json::from_str(cleaned).map_err(|e| format!("failed to parse KG JSON: {e}"))?;

    let triples: Vec<Triple> = parsed
        .into_iter()
        .filter_map(|t| {
            let subject = t.subject.trim().to_string();
            let predicate = t.predicate.trim().to_lowercase();
            let object = t.object.trim().to_string();
            if subject.is_empty()
                || predicate.is_empty()
                || object.is_empty()
                || crate::kg::is_noisy_metadata_entity(&subject)
                || crate::kg::is_noisy_metadata_entity(&object)
            {
                None
            } else {
                Some(Triple {
                    id: Uuid::new_v4(),
                    doc_id,
                    doc_title: doc_title.to_string(),
                    subject: subject.chars().take(120).collect(),
                    predicate: predicate.chars().take(60).collect(),
                    object: object.chars().take(120).collect(),
                })
            }
        })
        .take(15)
        .collect();

    if triples.is_empty() {
        return Err("LLM returned zero valid KG triples".to_string());
    }

    Ok(triples)
}

/// Loads `.env` and returns `(GEMINI_API_KEY, GEMINI_MODEL)`.
pub fn load_gemini_config() -> (Option<String>, String) {
    dotenvy::dotenv().ok();

    let api_key = std::env::var("GEMINI_API_KEY")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty());

    let model = std::env::var("GEMINI_MODEL")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| DEFAULT_GEMINI_MODEL.to_string());

    (api_key, model)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_gemini_response() {
        let sample_json = r#"{
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": "  The customer may be eligible for a refund if they return the product within 15 days and provide the original invoice.\n"
                            }
                        ],
                        "role": "model"
                    },
                    "finishReason": "STOP"
                }
            ]
        }"#;

        let extracted = parse_gemini_response(sample_json).expect("should parse valid Gemini JSON");
        assert_eq!(
            extracted,
            "The customer may be eligible for a refund if they return the product within 15 days and provide the original invoice."
        );
    }

    #[test]
    fn test_parse_kg_triples_json_with_fences() {
        let fenced = r#"```json
[
  {"subject": "Alice", "predicate": "worked as", "object": "AI Product Intern at HireCamp Academy"},
  {"subject": "Internship", "predicate": "duration", "object": "June 2026 - Nov 2026"}
]
```"#;

        let doc_id = Uuid::new_v4();
        let triples = parse_kg_triples_json(fenced, doc_id, "Resume").expect("should parse fenced JSON");
        assert_eq!(triples.len(), 2);
        assert_eq!(triples[0].subject, "Alice");
        assert_eq!(triples[0].predicate, "worked as");
    }

    #[test]
    fn test_parse_gemini_response_detailed_preserves_finish_reason_and_multi_part() {
        let sample_json = r#"{
            "candidates": [
                {
                    "content": {
                        "parts": [
                            { "text": "Retrieval-Augmented Generation integrates retrieval with generation." },
                            { "text": "It grounds responses in external documents [2504.05324v1]." }
                        ],
                        "role": "model"
                    },
                    "finishReason": "STOP"
                }
            ]
        }"#;

        let parsed = parse_gemini_response_detailed(sample_json)
            .expect("should parse multi-part Gemini JSON");
        assert_eq!(parsed.finish_reason.as_deref(), Some("STOP"));
        assert!(parsed.text.contains("integrates retrieval with generation."));
        assert!(parsed.text.contains("[2504.05324v1]."));
    }
}
