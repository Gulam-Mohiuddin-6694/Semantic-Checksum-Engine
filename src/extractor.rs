use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::LazyLock;

use chrono::Utc;
use regex::Regex;
use uuid::Uuid;

use crate::models::{Claim, Condition, Quantity, SemanticFingerprint};

static SENTENCE_SPLIT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)[^\n.!?]+(?:[.!?]+(?:\s|$)|\n|$)").expect("valid sentence regex")
});

static CONDITION_TRIGGER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(only\s+when|only\s+if|subject\s+to|may\s+be|provided\s+that|unless|mandatory|must|if)\b",
    )
    .expect("valid condition trigger regex")
});

static AND_SPLIT_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\s+\band\b\s+").expect("valid and-split regex"));

static NEGATION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)(?:\b(?:non-refundable|disqualified|unavailable|ineligible|prohibited|forbidden|excluded|excludes|exclude|without|neither|cannot|exempt|unable|denied|waived|refused|except|never|lacks|void|none|not|nor|no)\b|\b[a-z]+n't\b)",
    )
    .expect("valid negation regex")
});

static QUANTITY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?x)
        (?P<currency>[₹$€£¥])\s*(?P<cval>\d+(?:[.,]\d+)?)
        | (?P<pval>\d+(?:[.,]\d+)?)\s*%
        | (?P<date>\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b)
        | \b(?P<nval>\d+(?:[.,]\d+)?)(?:\s+(?P<nunit>[a-zA-Z]+))?\b
        ",
    )
    .expect("valid quantity regex")
});

static PERCENT_WORD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(\d+(?:[.,]\d+)?)\s*(?:percentage|percent)\b")
        .expect("valid percent-word regex")
});

static CURRENCY_WORD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(?:rs\.?|inr)\s*(\d+(?:[.,]\d+)?)\b")
        .expect("valid currency-word regex")
});

static HYPHEN_UNIT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(\d+(?:[.,]\d+)?)-([a-zA-Z]+)\b").expect("valid hyphen-unit regex")
});

static NUMBER_WORD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|sixty|ninety)\b",
    )
    .expect("valid number-word regex")
});

const NON_UNIT_STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "if", "in", "into",
    "is", "it", "nor", "not", "of", "on", "or", "per", "so", "that", "the", "then", "this", "to",
    "was", "were", "with",
];

const REAL_QUANTITY_UNITS: &[&str] = &[
    "%", "day", "days", "month", "months", "year", "years", "hour", "hours", "₹", "$", "€", "£",
    "¥", "inr", "rs", "usd", "eur", "gbp", "emi", "emis", "consecutive", "cgpa", "gpa", "date",
];

fn is_stray_number(val: &str, unit: Option<&str>) -> bool {
    if !val.contains('.') && val.len() > 1 && val.starts_with('0') {
        return true;
    }
    let is_single_digit_int = val.len() == 1 && val.chars().all(|c| c.is_ascii_digit());
    if is_single_digit_int {
        match unit {
            Some(u) => !REAL_QUANTITY_UNITS.contains(&u.to_lowercase().as_str()),
            None => true,
        }
    } else {
        false
    }
}

/// Extracts a deterministic `SemanticFingerprint` from `text`.
pub fn extract_fingerprint(source_id: &str, text: &str) -> SemanticFingerprint {
    let mut claims = Vec::new();

    for mat in SENTENCE_SPLIT_RE.find_iter(text) {
        let raw_slice = mat.as_str();
        let trimmed_start_rel = raw_slice.len() - raw_slice.trim_start().len();
        let trimmed_end_rel = raw_slice.trim_end().len();

        if trimmed_start_rel >= trimmed_end_rel {
            continue;
        }

        let start_offset = mat.start() + trimmed_start_rel;
        let end_offset = mat.start() + trimmed_end_rel;
        let raw_text = &text[start_offset..end_offset];

        let conditions = extract_conditions(raw_text);
        let negations = extract_negations(raw_text);
        let quantities = extract_quantities(raw_text);

        claims.push(Claim {
            id: Uuid::new_v4(),
            raw_text: raw_text.to_string(),
            conditions,
            negations,
            quantities,
            start_offset,
            end_offset,
        });
    }

    let checksum_hash = compute_checksum(&claims);

    SemanticFingerprint {
        source_id: source_id.to_string(),
        raw_text: text.to_string(),
        claims,
        checksum_hash,
        timestamp: Utc::now(),
    }
}

fn extract_conditions(sentence: &str) -> Vec<Condition> {
    let matches: Vec<_> = CONDITION_TRIGGER_RE.find_iter(sentence).collect();
    let mut conditions = Vec::new();

    for (idx, mat) in matches.iter().enumerate() {
        let trigger_raw = mat.as_str();
        let trigger_norm = normalize_whitespace(trigger_raw).to_lowercase();
        let is_mandatory = trigger_norm != "may be";

        let segment_end = matches
            .get(idx + 1)
            .map_or(sentence.len(), |next| next.start());

        // For "may be", include the trigger itself in the clause so the modal phrase stays intact;
        // for other triggers ("if", "unless", etc.), extract the requirement clause following it.
        let clause_slice = if trigger_norm == "may be" {
            &sentence[mat.start()..segment_end]
        } else {
            &sentence[mat.end()..segment_end]
        };

        let cleaned = clause_slice.trim().trim_end_matches(['.', ',', ';']);
        if cleaned.is_empty() {
            continue;
        }

        if is_mandatory {
            for part in AND_SPLIT_RE.split(cleaned) {
                let part_trimmed = part.trim().trim_end_matches(['.', ',', ';']);
                if !part_trimmed.is_empty() {
                    conditions.push(Condition {
                        trigger_word: trigger_norm.clone(),
                        clause_text: part_trimmed.to_string(),
                        is_mandatory,
                    });
                }
            }
        } else {
            conditions.push(Condition {
                trigger_word: trigger_norm,
                clause_text: cleaned.to_string(),
                is_mandatory,
            });
        }
    }

    conditions
}

fn extract_negations(sentence: &str) -> Vec<String> {
    NEGATION_RE
        .find_iter(sentence)
        .map(|m| m.as_str().to_lowercase())
        .collect()
}

pub(crate) fn normalize_quantity_text(text: &str) -> String {
    let with_digits = NUMBER_WORD_RE.replace_all(text, |caps: &regex::Captures| {
        match caps[1].to_lowercase().as_str() {
            "zero" => "0",
            "one" => "1",
            "two" => "2",
            "three" => "3",
            "four" => "4",
            "five" => "5",
            "six" => "6",
            "seven" => "7",
            "eight" => "8",
            "nine" => "9",
            "ten" => "10",
            "eleven" => "11",
            "twelve" => "12",
            "thirteen" => "13",
            "fourteen" => "14",
            "fifteen" => "15",
            "sixteen" => "16",
            "seventeen" => "17",
            "eighteen" => "18",
            "nineteen" => "19",
            "twenty" => "20",
            "thirty" => "30",
            "sixty" => "60",
            "ninety" => "90",
            other => return other.to_string(),
        }
        .to_string()
    });

    let with_percent = PERCENT_WORD_RE.replace_all(&with_digits, "$1%");
    let with_currency = CURRENCY_WORD_RE.replace_all(&with_percent, "₹$1");

    HYPHEN_UNIT_RE
        .replace_all(&with_currency, "$1 $2")
        .into_owned()
}

fn extract_quantities(sentence: &str) -> Vec<Quantity> {
    let normalized = normalize_quantity_text(sentence);
    let mut quantities = Vec::new();

    for caps in QUANTITY_RE.captures_iter(&normalized) {
        let full = caps.get(0).expect("full match").as_str().to_string();

        if let (Some(currency), Some(val)) = (caps.name("currency"), caps.name("cval")) {
            quantities.push(Quantity {
                raw_text: full,
                value: val.as_str().to_string(),
                unit: Some(currency.as_str().to_string()),
            });
        } else if let Some(val) = caps.name("pval") {
            quantities.push(Quantity {
                raw_text: full,
                value: val.as_str().to_string(),
                unit: Some("%".to_string()),
            });
        } else if let Some(date) = caps.name("date") {
            quantities.push(Quantity {
                raw_text: full,
                value: date.as_str().to_string(),
                unit: Some("date".to_string()),
            });
        } else if let Some(val) = caps.name("nval") {
            let val_str = val.as_str();
            let unit = caps.name("nunit").and_then(|u| {
                let u_str = u.as_str();
                if NON_UNIT_STOPWORDS.contains(&u_str.to_lowercase().as_str()) {
                    None
                } else {
                    Some(u_str.to_string())
                }
            });
            if is_stray_number(val_str, unit.as_deref()) {
                continue;
            }
            let raw_text = if unit.is_some() {
                full
            } else {
                val_str.to_string()
            };
            quantities.push(Quantity {
                raw_text,
                value: val_str.to_string(),
                unit,
            });
        }
    }

    quantities
}

fn normalize_whitespace(input: &str) -> String {
    input.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn compute_checksum(claims: &[Claim]) -> String {
    let mut hasher = DefaultHasher::new();

    for claim in claims {
        normalize_whitespace(&claim.raw_text.to_lowercase()).hash(&mut hasher);
        for cond in &claim.conditions {
            cond.trigger_word.hash(&mut hasher);
            normalize_whitespace(&cond.clause_text.to_lowercase()).hash(&mut hasher);
            cond.is_mandatory.hash(&mut hasher);
        }
        for neg in &claim.negations {
            neg.hash(&mut hasher);
        }
        for qty in &claim.quantities {
            qty.value.hash(&mut hasher);
            qty.unit
                .as_deref()
                .map(str::to_lowercase)
                .hash(&mut hasher);
        }
    }

    format!("{:016x}", hasher.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_fingerprint_refund_policy() {
        let original = "I may be eligible for a refund if I return the product within 15 days and provide the original invoice.";

        let fp1 = extract_fingerprint("policy-1", original);
        let fp2 = extract_fingerprint("policy-1", original);

        assert!(
            !fp1.claims.is_empty(),
            "Expected at least one claim to be extracted"
        );

        let claim = &fp1.claims[0];
        assert_eq!(&original[claim.start_offset..claim.end_offset], claim.raw_text);

        assert!(
            claim
                .conditions
                .iter()
                .any(|c| c.trigger_word == "may be" && !c.is_mandatory),
            "Expected 'may be' conditional eligibility to be captured: {:?}",
            claim.conditions
        );

        assert!(
            claim.conditions.iter().any(|c| {
                c.is_mandatory
                    && c.clause_text
                        .contains("return the product within 15 days")
            }),
            "Expected mandatory condition 'return the product within 15 days': {:?}",
            claim.conditions
        );

        assert!(
            claim
                .conditions
                .iter()
                .any(|c| c.is_mandatory && c.clause_text.contains("provide the original invoice")),
            "Expected mandatory condition 'provide the original invoice': {:?}",
            claim.conditions
        );

        assert!(
            claim
                .quantities
                .iter()
                .any(|q| q.value == "15" && q.unit.as_deref() == Some("days")),
            "Expected quantity 15 with unit 'days': {:?}",
            claim.quantities
        );

        assert!(!fp1.checksum_hash.is_empty(), "checksum_hash must be non-empty");
        assert_eq!(
            fp1.checksum_hash, fp2.checksum_hash,
            "checksum_hash must be deterministic across calls"
        );
    }
}
