use std::io::{Cursor, Read};
use std::path::Path;
use std::sync::LazyLock;

use quick_xml::events::Event;
use quick_xml::Reader;
use regex::Regex;
use zip::ZipArchive;

static DEHYPHENATE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"([A-Za-z]{2,})-\s+([a-z]{2,})").expect("valid dehyphenate regex")
});
static ARXIV_STAMP_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)arxiv:\s*\d{4}\.\d+(?:v\d+)?(?:\s*\[[^\]]+\])?").expect("valid arxiv regex")
});
static BIB_ENTRY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^\[\d+\]\s+[A-Z]").expect("valid bib entry regex")
});

/// Extracts UTF-8 text from uploaded file bytes (`.pdf`, `.docx`, or plain text formats).
pub fn extract_text_from_bytes(filename: &str, bytes: &[u8]) -> Result<String, String> {
    let ext = Path::new(filename)
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_lowercase)
        .unwrap_or_default();

    let raw_text = match ext.as_str() {
        "pdf" => extract_pdf_text(bytes)?,
        "docx" => extract_docx_text(bytes)?,
        _ => String::from_utf8_lossy(bytes).into_owned(),
    };

    let trimmed = raw_text.trim().to_string();
    if trimmed.is_empty() {
        return Err("Extracted document text is empty.".to_string());
    }

    Ok(trimmed)
}

fn extract_pdf_text(bytes: &[u8]) -> Result<String, String> {
    let result = std::panic::catch_unwind(|| pdf_extract::extract_text_from_mem(bytes));
    match result {
        Ok(Ok(text)) => Ok(clean_extracted_pdf_text(&text)),
        Ok(Err(err)) => Err(format!("Failed to extract PDF text: {err}")),
        Err(_) => Err("Failed to parse PDF: malformed or unsupported PDF structure.".to_string()),
    }
}

/// De-hyphenates line-wrap splits and removes academic metadata/reference-dump noise from PDF text.
pub fn clean_extracted_pdf_text(raw: &str) -> String {
    let dehyphenated = DEHYPHENATE_RE.replace_all(raw, "$1$2");

    let mut kept_lines = Vec::new();
    let mut in_references_section = false;

    for raw_line in dehyphenated.lines() {
        let trimmed = raw_line.trim();
        let lower = trimmed.to_lowercase();

        if trimmed.is_empty() {
            if !in_references_section {
                kept_lines.push("");
            }
            continue;
        }

        // Stop at a standalone References / Bibliography section header
        if matches!(lower.as_str(), "references" | "bibliography" | "works cited") {
            in_references_section = true;
            continue;
        }
        if in_references_section {
            continue;
        }

        // Skip academic metadata / stamp lines
        if lower.starts_with("orcid:")
            || lower.contains("orcid.org/")
            || lower.starts_with("corresponding author:")
            || (lower.contains("corresponding") && trimmed.contains('@'))
            || ARXIV_STAMP_RE.is_match(trimmed) && trimmed.len() < 120
            || BIB_ENTRY_RE.is_match(trimmed)
        {
            continue;
        }

        kept_lines.push(trimmed);
    }

    kept_lines.join("\n")
}

fn extract_docx_text(bytes: &[u8]) -> Result<String, String> {
    let cursor = Cursor::new(bytes);
    let mut archive =
        ZipArchive::new(cursor).map_err(|e| format!("Failed to open DOCX archive: {e}"))?;

    let mut doc_xml = archive
        .by_name("word/document.xml")
        .map_err(|e| format!("DOCX missing word/document.xml: {e}"))?;

    let mut xml_content = String::new();
    doc_xml
        .read_to_string(&mut xml_content)
        .map_err(|e| format!("Failed to read word/document.xml: {e}"))?;

    let mut reader = Reader::from_str(&xml_content);
    let mut out = String::new();
    let mut in_text_tag = false;

    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) if e.name().as_ref() == b"w:t" => {
                in_text_tag = true;
            }
            Ok(Event::End(e)) if e.name().as_ref() == b"w:t" => {
                in_text_tag = false;
            }
            Ok(Event::End(e)) if e.name().as_ref() == b"w:p" => {
                if !out.ends_with('\n') && !out.is_empty() {
                    out.push('\n');
                }
            }
            Ok(Event::Text(e)) if in_text_tag => {
                if let Ok(decoded) = e.unescape() {
                    out.push_str(&decoded);
                }
            }
            Ok(Event::Eof) => break,
            Err(e) => return Err(format!("Failed to parse DOCX XML: {e}")),
            _ => {}
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_txt_and_reject_empty() {
        let txt = extract_text_from_bytes("policy.txt", b"  Refund within 15 days.  ")
            .expect("should extract txt");
        assert_eq!(txt, "Refund within 15 days.");

        let empty = extract_text_from_bytes("empty.md", b"   \n  ");
        assert!(empty.is_err());
    }

    #[test]
    fn test_clean_extracted_pdf_text_dehyphenates_and_strips_metadata() {
        let raw = "\
arXiv:2504.05324v1 [cs.IR] 7 Apr 2025
ORCID: https://orcid.org/0000-0001-2345-6789
Corresponding Author: jane.doe@example.edu
Retrieval-Augmented Generation incorpo- rates exter- nal knowledge, in- cluding genera- tive models.
[11] A. Author et al., Journal of RAG, 2024.
References
[1] B. Researcher, Some Citation, 2023.";

        let cleaned = clean_extracted_pdf_text(raw);
        assert!(cleaned.contains("incorporates external knowledge, including generative models."));
        assert!(!cleaned.contains("ORCID:"));
        assert!(!cleaned.contains("Corresponding Author:"));
        assert!(!cleaned.contains("arXiv:2504.05324v1"));
        assert!(!cleaned.contains("Some Citation"));
        assert!(!cleaned.contains("[11]"));
    }
}
