use chrono::Utc;
use uuid::Uuid;

use crate::models::{
    IntegrityReport, IntegrityStatus, Quantity, SemanticFingerprint, Violation, ViolationType,
};

const CONDITION_STOPWORDS: &[&str] = &[
    "i", "me", "my", "you", "your", "they", "them", "their", "we", "our", "the", "a", "an",
    "and", "or", "of", "to", "in", "on", "at", "by", "for", "from", "with", "within", "into",
    "onto", "upon", "about", "over", "under", "between", "through", "during", "before", "after",
    "is", "are", "was", "were", "be", "been", "being", "that", "this", "these", "those", "it",
    "its", "provide", "have", "get", "make", "give", "take", "do",
];

const SOFT_MODAL_MARKERS: &[&str] = &[
    "may",
    "might",
    "could",
    "qualify",
    "eligible",
    "possible",
    "conditional",
    "depending",
];

const TRUE_MEASUREMENT_UNITS: &[&str] = &[
    "day", "week", "month", "year", "hour", "minute", "second", "annual", "%", "₹", "$", "€", "£",
    "¥", "usd", "eur", "gbp", "inr", "date",
];

const SYNONYM_GROUPS: &[&[&str]] = &[
    &["within", "in", "under"],
    &["beyond", "after", "over"],
    &["unless", "except", "if"],
];

/// Compares `original` and `transformed` semantic fingerprints and produces an `IntegrityReport`.
pub fn compare_fingerprints(
    original: &SemanticFingerprint,
    transformed: &SemanticFingerprint,
    model_used: Option<String>,
) -> IntegrityReport {
    let mut violations = Vec::new();

    check_conditions(original, transformed, &mut violations);
    check_negations(original, transformed, &mut violations);
    check_quantities(original, transformed, &mut violations);

    let total_severity: u16 = violations.iter().map(|v| u16::from(v.severity)).sum();
    let risk_score = total_severity.min(100) as u8;
    let status = if risk_score >= 30 {
        IntegrityStatus::Failed
    } else {
        IntegrityStatus::Passed
    };

    IntegrityReport {
        id: Uuid::new_v4(),
        status,
        risk_score,
        violations,
        original_fingerprint: original.clone(),
        transformed_fingerprint: transformed.clone(),
        model_used,
        timestamp: Utc::now(),
    }
}

/// RAG-aware faithfulness check: verifies that every number, negation, and overlapping
/// mandatory condition in `answer` is faithful to `ground_truth` without penalizing
/// extra numbers or clauses in unrelated chunks.
#[allow(dead_code)]
pub fn compare_rag_answer(
    ground_truth: &SemanticFingerprint,
    answer: &SemanticFingerprint,
    model_used: Option<String>,
) -> IntegrityReport {
    compare_rag_answer_with_question(ground_truth, answer, "", model_used)
}

/// RAG-aware faithfulness check with question-intent awareness (relaxes `MissingCondition`
/// on broad summary/overview queries while keeping strict numeric and negation checks).
pub fn compare_rag_answer_with_question(
    ground_truth: &SemanticFingerprint,
    answer: &SemanticFingerprint,
    question: &str,
    model_used: Option<String>,
) -> IntegrityReport {
    let mut violations = Vec::new();

    check_rag_quantities(ground_truth, answer, &mut violations);
    check_rag_negations(ground_truth, answer, &mut violations);
    if !is_summary_question(question) {
        check_rag_conditions(ground_truth, answer, &mut violations);
    }

    let total_severity: u16 = violations.iter().map(|v| u16::from(v.severity)).sum();
    let risk_score = total_severity.min(100) as u8;
    let status = if risk_score >= 30 {
        IntegrityStatus::Failed
    } else {
        IntegrityStatus::Passed
    };

    IntegrityReport {
        id: Uuid::new_v4(),
        status,
        risk_score,
        violations,
        original_fingerprint: ground_truth.clone(),
        transformed_fingerprint: answer.clone(),
        model_used,
        timestamp: Utc::now(),
    }
}

fn is_summary_question(question: &str) -> bool {
    let lower = question.to_lowercase();
    [
        "summarize",
        "summary",
        "overview",
        "key sections",
        "key details",
        "main points",
    ]
    .iter()
    .any(|kw| lower.contains(kw))
}

const STRICT_MEASUREMENT_UNITS: &[&str] = &[
    "%", "day", "month", "year", "hour", "₹", "$", "inr", "rs", "usd", "emi", "cgpa", "gpa",
];

fn is_strict_measurement_unit(unit: &str) -> bool {
    let norm = normalize_unit(unit);
    STRICT_MEASUREMENT_UNITS.contains(&norm.as_str())
}

fn check_rag_quantities(
    ground_truth: &SemanticFingerprint,
    answer: &SemanticFingerprint,
    violations: &mut Vec<Violation>,
) {
    let gt_quantities: Vec<&Quantity> = ground_truth
        .claims
        .iter()
        .flat_map(|c| c.quantities.iter())
        .collect();
    let gt_tokens = tokenize_alpha(&ground_truth.raw_text);

    for ans_claim in &answer.claims {
        for ans_qty in &ans_claim.quantities {
            let is_strict = ans_qty
                .unit
                .as_deref()
                .is_some_and(is_strict_measurement_unit);

            if is_strict {
                let matched_in_gt = gt_quantities
                    .iter()
                    .any(|gq| quantities_match(ans_qty, gq));

                if matched_in_gt {
                    continue;
                }

                let norm_val = ans_qty.value.trim().to_lowercase();
                let val_in_gt_text = gt_tokens.iter().any(|t| t == &norm_val);

                let has_conflicting_unit = gt_quantities.iter().any(|gq| {
                    gq.value.trim().eq_ignore_ascii_case(ans_qty.value.trim())
                        && gq.unit.as_deref().is_some_and(is_strict_measurement_unit)
                        && !units_match(ans_qty, gq)
                });

                if !val_in_gt_text || has_conflicting_unit {
                    violations.push(Violation {
                        violation_type: ViolationType::NumericalMismatch,
                        severity: 40,
                        original_snippet: String::new(),
                        transformed_snippet: Some(ans_qty.raw_text.clone()),
                        explanation: format!(
                            "Answer introduces ungrounded quantity '{}' not found in retrieved context",
                            ans_qty.raw_text
                        ),
                    });
                }
            } else {
                let norm_val = ans_qty.value.trim().to_lowercase();
                let val_in_gt_quantities = gt_quantities
                    .iter()
                    .any(|gq| gq.value.trim().eq_ignore_ascii_case(ans_qty.value.trim()));
                let val_in_gt_text = gt_tokens.iter().any(|t| t == &norm_val);

                if !val_in_gt_quantities && !val_in_gt_text {
                    violations.push(Violation {
                        violation_type: ViolationType::NumericalMismatch,
                        severity: 40,
                        original_snippet: String::new(),
                        transformed_snippet: Some(ans_qty.raw_text.clone()),
                        explanation: format!(
                            "Answer introduces ungrounded number '{}' not found in retrieved context",
                            ans_qty.raw_text
                        ),
                    });
                }
            }
        }
    }
}

const RAG_NEGATION_PARAPHRASE_MARKERS: &[&str] = &[
    "rather than",
    "instead of",
    "without",
    "unlike",
    "difficult",
    "hard to",
    "unable",
    "fail to",
    "fails to",
    "lack",
    "lacks",
    "exclude",
    "excludes",
    "prevent",
    "prevents",
    "avoid",
    "avoids",
    "never",
    "no longer",
    "cannot",
    "can't",
    "won't",
    "doesn't",
    "don't",
    "isn't",
    "aren't",
];

fn answer_has_paraphrase_negation(raw_text: &str) -> bool {
    let lower = raw_text.to_lowercase();
    RAG_NEGATION_PARAPHRASE_MARKERS
        .iter()
        .any(|marker| lower.contains(marker))
}

const HONEST_ABSTENTION_PHRASES: &[&str] = &[
    "there is no mention",
    "there are no facts",
    "no facts mentioned",
    "no mention of",
    "not mentioned",
    "does not mention",
    "do not mention",
    "does not specify",
    "no information",
    "not found in the provided",
    "not specified in",
    "not stated in",
    "no relevant information",
];

pub fn is_honest_abstention_sentence(text: &str) -> bool {
    let lower = text.to_lowercase();
    HONEST_ABSTENTION_PHRASES
        .iter()
        .any(|phrase| lower.contains(phrase))
}

fn check_rag_negations(
    ground_truth: &SemanticFingerprint,
    answer: &SemanticFingerprint,
    violations: &mut Vec<Violation>,
) {
    let ans_tokens = tokenize_alpha(&answer.raw_text);
    let ans_has_paraphrase = answer_has_paraphrase_negation(&answer.raw_text);
    let full_ans_is_abstention = is_honest_abstention_sentence(&answer.raw_text);

    for ans_claim in &answer.claims {
        if ans_claim.negations.is_empty()
            || full_ans_is_abstention
            || is_honest_abstention_sentence(&ans_claim.raw_text)
        {
            continue;
        }
        let ans_kw = extract_keywords(&ans_claim.raw_text);
        let overlapping_gt: Vec<_> = ground_truth
            .claims
            .iter()
            .filter(|gc| {
                let gt_tokens = tokenize_alpha(&gc.raw_text);
                keyword_overlap_ratio(&ans_kw, &gt_tokens) >= 0.50
            })
            .collect();

        if !overlapping_gt.is_empty() && overlapping_gt.iter().all(|gc| gc.negations.is_empty()) {
            violations.push(Violation {
                violation_type: ViolationType::NegationFlip,
                severity: 50,
                original_snippet: overlapping_gt[0].raw_text.clone(),
                transformed_snippet: Some(ans_claim.negations[0].clone()),
                explanation: format!(
                    "Answer introduces negation '{}' contradicting retrieved context",
                    ans_claim.negations[0]
                ),
            });
        }
    }

    for gt_claim in &ground_truth.claims {
        if gt_claim.negations.is_empty() {
            continue;
        }
        let gt_kw = extract_keywords(&gt_claim.raw_text);
        if gt_kw.is_empty() {
            continue;
        }
        let overlaps_answer = keyword_overlap_ratio(&gt_kw, &ans_tokens) >= 0.70;
        let answer_has_neg = answer.claims.iter().any(|c| !c.negations.is_empty());

        if overlaps_answer && !answer_has_neg && !ans_has_paraphrase {
            violations.push(Violation {
                violation_type: ViolationType::NegationFlip,
                severity: 50,
                original_snippet: gt_claim.negations[0].clone(),
                transformed_snippet: None,
                explanation: format!(
                    "Answer omits negation '{}' from overlapping ground-truth claim",
                    gt_claim.negations[0]
                ),
            });
        }
    }
}

fn check_rag_conditions(
    ground_truth: &SemanticFingerprint,
    answer: &SemanticFingerprint,
    violations: &mut Vec<Violation>,
) {
    let ans_tokens = tokenize_alpha(&answer.raw_text);

    for gt_claim in &ground_truth.claims {
        let gt_kw = extract_keywords(&gt_claim.raw_text);
        let overlaps_topic = keyword_overlap_count(&gt_kw, &ans_tokens) >= 2
            || keyword_overlap_ratio(&gt_kw, &ans_tokens) >= 0.40;
        if !overlaps_topic {
            continue;
        }

        for cond in &gt_claim.conditions {
            if !cond.is_mandatory {
                continue;
            }
            if !matches!(
                cond.trigger_word.as_str(),
                "if" | "unless" | "only if" | "provided that"
            ) {
                continue;
            }

            let cond_kw = extract_keywords(&cond.clause_text);
            if cond_kw.is_empty() {
                continue;
            }

            if keyword_overlap_ratio(&cond_kw, &ans_tokens) < 0.50 {
                violations.push(Violation {
                    violation_type: ViolationType::MissingCondition,
                    severity: 35,
                    original_snippet: cond.clause_text.clone(),
                    transformed_snippet: None,
                    explanation: format!(
                        "Answer omits mandatory condition '{}' from overlapping policy",
                        cond.clause_text
                    ),
                });
            }
        }
    }
}

fn keyword_overlap_count(keywords: &[String], target_tokens: &[String]) -> usize {
    keywords
        .iter()
        .filter(|kw| target_tokens.iter().any(|t| keyword_matches(kw, t)))
        .count()
}

fn keyword_overlap_ratio(keywords: &[String], target_tokens: &[String]) -> f32 {
    if keywords.is_empty() {
        return 0.0;
    }
    keyword_overlap_count(keywords, target_tokens) as f32 / keywords.len() as f32
}

fn check_conditions(
    original: &SemanticFingerprint,
    transformed: &SemanticFingerprint,
    violations: &mut Vec<Violation>,
) {
    let trans_raw_tokens = tokenize_alpha(&transformed.raw_text);
    let trans_lower = transformed.raw_text.to_lowercase();

    for orig_claim in &original.claims {
        for orig_cond in &orig_claim.conditions {
            let preserved = if !orig_cond.is_mandatory {
                trans_lower.contains("subject to")
                    || trans_raw_tokens
                        .iter()
                        .any(|t| SOFT_MODAL_MARKERS.contains(&t.as_str()))
            } else {
                let keywords = extract_keywords(&orig_cond.clause_text);
                if keywords.is_empty() {
                    true
                } else {
                    let matched = keywords
                        .iter()
                        .filter(|kw| {
                            trans_raw_tokens
                                .iter()
                                .any(|t| keyword_matches(kw, t))
                        })
                        .count();
                    matched * 100 >= keywords.len() * 50
                }
            };

            if !preserved {
                let severity = if orig_cond.is_mandatory { 35 } else { 25 };
                let kind_label = if orig_cond.is_mandatory {
                    "mandatory condition"
                } else {
                    "conditional qualifier"
                };

                violations.push(Violation {
                    violation_type: ViolationType::MissingCondition,
                    severity,
                    original_snippet: orig_cond.clause_text.clone(),
                    transformed_snippet: None,
                    explanation: format!(
                        "Missing {kind_label} triggered by '{}': '{}'",
                        orig_cond.trigger_word, orig_cond.clause_text
                    ),
                });
            }
        }
    }
}

fn check_negations(
    original: &SemanticFingerprint,
    transformed: &SemanticFingerprint,
    violations: &mut Vec<Violation>,
) {
    let orig_negations: Vec<&String> = original
        .claims
        .iter()
        .flat_map(|c| c.negations.iter())
        .collect();
    let trans_negations: Vec<&String> = transformed
        .claims
        .iter()
        .flat_map(|c| c.negations.iter())
        .collect();

    let orig_has_neg = !orig_negations.is_empty();
    let trans_has_neg = !trans_negations.is_empty();

    if orig_has_neg && !trans_has_neg {
        violations.push(Violation {
            violation_type: ViolationType::NegationFlip,
            severity: 50,
            original_snippet: orig_negations[0].clone(),
            transformed_snippet: None,
            explanation: format!(
                "Negation '{}' from original text was dropped",
                orig_negations[0]
            ),
        });
    } else if !orig_has_neg && trans_has_neg {
        violations.push(Violation {
            violation_type: ViolationType::NegationFlip,
            severity: 50,
            original_snippet: String::new(),
            transformed_snippet: Some(trans_negations[0].clone()),
            explanation: format!(
                "New negation '{}' was introduced in transformed text",
                trans_negations[0]
            ),
        });
    }
}

fn check_quantities(
    original: &SemanticFingerprint,
    transformed: &SemanticFingerprint,
    violations: &mut Vec<Violation>,
) {
    let trans_quantities: Vec<&Quantity> = transformed
        .claims
        .iter()
        .flat_map(|c| c.quantities.iter())
        .collect();
    let trans_tokens = tokenize_alpha(&transformed.raw_text);

    for orig_claim in &original.claims {
        for orig_qty in &orig_claim.quantities {
            let matched_in_quantities = trans_quantities
                .iter()
                .any(|tq| quantities_match(orig_qty, tq));

            let matched_generic_adjective = if !matched_in_quantities {
                match orig_qty.unit.as_deref() {
                    Some(unit) if !is_true_measurement_unit(unit) => {
                        let norm_val = orig_qty.value.trim().to_lowercase();
                        let has_num = trans_tokens.iter().any(|t| t == &norm_val);
                        let norm_unit = normalize_unit(unit);
                        let has_word = trans_tokens
                            .iter()
                            .any(|t| keyword_matches(&norm_unit, t));
                        has_num && has_word
                    }
                    _ => false,
                }
            } else {
                false
            };

            if !matched_in_quantities && !matched_generic_adjective {
                let candidate_replacement = trans_quantities
                    .iter()
                    .find(|tq| units_match(orig_qty, tq))
                    .map(|tq| tq.raw_text.clone());

                violations.push(Violation {
                    violation_type: ViolationType::NumericalMismatch,
                    severity: 40,
                    original_snippet: orig_qty.raw_text.clone(),
                    transformed_snippet: candidate_replacement.clone(),
                    explanation: match candidate_replacement {
                        Some(rep) => format!(
                            "Quantity '{}' was altered to '{}'",
                            orig_qty.raw_text, rep
                        ),
                        None => format!(
                            "Quantity '{}' from original text is missing",
                            orig_qty.raw_text
                        ),
                    },
                });
            }
        }
    }
}

fn is_true_measurement_unit(unit: &str) -> bool {
    let norm = normalize_unit(unit);
    TRUE_MEASUREMENT_UNITS.contains(&norm.as_str())
}

fn quantities_match(a: &Quantity, b: &Quantity) -> bool {
    a.value.trim() == b.value.trim() && units_match(a, b)
}

fn units_match(a: &Quantity, b: &Quantity) -> bool {
    a.unit.as_deref().map(normalize_unit) == b.unit.as_deref().map(normalize_unit)
}

fn normalize_unit(unit: &str) -> String {
    let lower = unit.trim().to_lowercase();
    match lower.as_str() {
        "per annum" | "annum" | "annual" | "yearly" => "annual".to_string(),
        _ if lower.len() > 2 && lower.ends_with('s') => lower[..lower.len() - 1].to_string(),
        _ => lower,
    }
}

fn tokenize_alpha(text: &str) -> Vec<String> {
    let normalized = crate::extractor::normalize_quantity_text(text);
    normalized
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

fn extract_keywords(text: &str) -> Vec<String> {
    tokenize_alpha(text)
        .into_iter()
        .filter(|w| {
            !CONDITION_STOPWORDS.contains(&w.as_str()) && !w.chars().all(|c| c.is_ascii_digit())
        })
        .collect()
}

fn keyword_matches(keyword: &str, token: &str) -> bool {
    if keyword == token {
        return true;
    }
    if SYNONYM_GROUPS
        .iter()
        .any(|group| group.contains(&keyword) && group.contains(&token))
    {
        return true;
    }
    if keyword.len() >= 4 && token.len() >= 4 {
        return token.starts_with(keyword) || keyword.starts_with(token);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::extractor::extract_fingerprint;

    #[test]
    fn test_corrupted_refund_summary() {
        let original = "I may be eligible for a refund if I return the product within 15 days and provide the original invoice.";
        let transformed = "The customer is eligible for a refund within 15 days.";

        let orig_fp = extract_fingerprint("orig-1", original);
        let trans_fp = extract_fingerprint("trans-1", transformed);
        let report = compare_fingerprints(&orig_fp, &trans_fp, Some("test-model".into()));

        assert!(matches!(report.status, IntegrityStatus::Failed));
        assert!(
            report.risk_score >= 50,
            "Expected risk_score >= 50, got {}",
            report.risk_score
        );
        assert!(
            report
                .violations
                .iter()
                .any(|v| matches!(v.violation_type, ViolationType::MissingCondition)),
            "Expected MissingCondition violations, got {:?}",
            report.violations
        );
    }

    #[test]
    fn test_preserved_meaning() {
        let original = "I may be eligible for a refund if I return the product within 15 days and provide the original invoice.";
        let transformed = "The customer may be eligible for a refund if they return the product within 15 days and provide the original invoice.";

        let orig_fp = extract_fingerprint("orig-2", original);
        let trans_fp = extract_fingerprint("trans-2", transformed);
        let report = compare_fingerprints(&orig_fp, &trans_fp, None);

        assert!(matches!(report.status, IntegrityStatus::Passed));
        assert!(
            report.violations.is_empty(),
            "Expected no violations, got {:?}",
            report.violations
        );
    }

    #[test]
    fn test_negation_flip_and_numerical_change() {
        let original = "The warranty does not cover water damage beyond 30 days.";
        let transformed = "The warranty covers water damage for 60 days.";

        let orig_fp = extract_fingerprint("orig-3", original);
        let trans_fp = extract_fingerprint("trans-3", transformed);
        let report = compare_fingerprints(&orig_fp, &trans_fp, None);

        assert!(matches!(report.status, IntegrityStatus::Failed));
        assert!(
            report
                .violations
                .iter()
                .any(|v| matches!(v.violation_type, ViolationType::NegationFlip)),
            "Expected NegationFlip violation, got {:?}",
            report.violations
        );
        assert!(
            report
                .violations
                .iter()
                .any(|v| matches!(v.violation_type, ViolationType::NumericalMismatch)),
            "Expected NumericalMismatch violation, got {:?}",
            report.violations
        );
    }

    #[test]
    fn test_paraphrased_conditions_preserved() {
        let original = "I may be eligible for a refund if I return the product within 15 days and provide the original invoice.";
        let transformed = "Returning the product within 15 days with the original invoice may qualify you for a refund.";

        let orig_fp = extract_fingerprint("orig-4", original);
        let trans_fp = extract_fingerprint("trans-4", transformed);
        let report = compare_fingerprints(&orig_fp, &trans_fp, None);

        assert!(
            matches!(report.status, IntegrityStatus::Passed),
            "Expected Passed, got {:?} with violations {:?}",
            report.status,
            report.violations
        );
        assert!(
            report.risk_score < 30,
            "Expected risk_score < 30, got {}",
            report.risk_score
        );
    }

    #[test]
    fn test_loan_terms_number_words_preserved() {
        let original = "Interest is 8.5% per annum unless the borrower misses 2 consecutive EMIs, in which case a 3% penalty applies.";
        let transformed = "The loan carries an 8.5% annual interest rate, which increases with a 3% penalty if the borrower misses two consecutive EMIs.";

        let orig_fp = extract_fingerprint("orig-5", original);
        let trans_fp = extract_fingerprint("trans-5", transformed);
        let report = compare_fingerprints(&orig_fp, &trans_fp, None);

        assert!(
            matches!(report.status, IntegrityStatus::Passed),
            "Expected Passed, got {:?} with violations {:?}",
            report.status,
            report.violations
        );
        assert!(
            report.violations.is_empty(),
            "Expected no violations, got {:?}",
            report.violations
        );
    }

    #[test]
    fn test_paraphrased_warranty_preserved() {
        let original = "The warranty does not cover water damage or accidental drops beyond 30 days.";
        let transformed = "Water damage and accidental drops are excluded from the warranty after 30 days.";

        let orig_fp = extract_fingerprint("orig-6", original);
        let trans_fp = extract_fingerprint("trans-6", transformed);
        let report = compare_fingerprints(&orig_fp, &trans_fp, None);

        assert!(
            matches!(report.status, IntegrityStatus::Passed),
            "Expected Passed, got {:?} with violations {:?}",
            report.status,
            report.violations
        );
        assert!(
            report.violations.is_empty(),
            "Expected no violations, got {:?}",
            report.violations
        );
    }

    #[test]
    fn test_rag_faithfulness_resume_and_hallucination() {
        let resume_gt = "Experience: AI Product Intern at HireCamp Academy (June 2026 - Present). Provided continuous improvements across 00 1 prototypes and internal tools.";
        let faithful_answer =
            "Gulam worked at HireCamp Academy (June 2026 - Present) as an AI Product Intern.";

        let gt_fp = extract_fingerprint("rag-gt", resume_gt);
        let ans_fp = extract_fingerprint("rag-ans", faithful_answer);
        let pass_report = compare_rag_answer(&gt_fp, &ans_fp, Some("gemini-3.5-flash-lite".into()));

        assert!(
            matches!(pass_report.status, IntegrityStatus::Passed),
            "Expected Passed, got {:?} with violations {:?}",
            pass_report.status,
            pass_report.violations
        );
        assert_eq!(pass_report.risk_score, 0);

        let hallucinated_answer = "Gulam has 5 years of experience at HireCamp Academy.";
        let bad_fp = extract_fingerprint("rag-bad", hallucinated_answer);
        let fail_report = compare_rag_answer(&gt_fp, &bad_fp, Some("gemini-3.5-flash-lite".into()));

        assert!(matches!(fail_report.status, IntegrityStatus::Failed));
        assert!(
            fail_report
                .violations
                .iter()
                .any(|v| matches!(v.violation_type, ViolationType::NumericalMismatch)),
            "Expected NumericalMismatch, got {:?}",
            fail_report.violations
        );
    }

    #[test]
    fn test_rag_non_unit_quantities_pass() {
        let gt = "The playbook contains 24 chapters with 19 reusable instruments. Chapter 24 focuses on ResearchOps.";
        let ans = "The playbook has 24 chapters and 19 reusable instruments. Chapter 24 focuses on ResearchOps.";

        let gt_fp = extract_fingerprint("rag-gt", gt);
        let ans_fp = extract_fingerprint("rag-ans", ans);
        let report = compare_rag_answer(&gt_fp, &ans_fp, Some("gemini-3.5-flash-lite".into()));

        assert!(
            matches!(report.status, IntegrityStatus::Passed),
            "Expected Passed, got {:?} with violations {:?}",
            report.status,
            report.violations
        );
        assert_eq!(report.risk_score, 0);
    }

    #[test]
    fn test_rag_paraphrased_negation_rather_than_passes() {
        let gt = "Durable advantages do not come from the model itself.";
        let ans = "Durable advantages come from data, rather than the model itself.";

        let gt_fp = extract_fingerprint("rag-gt", gt);
        let ans_fp = extract_fingerprint("rag-ans", ans);
        let report = compare_rag_answer(&gt_fp, &ans_fp, Some("gemini-3.5-flash-lite".into()));

        assert!(
            matches!(report.status, IntegrityStatus::Passed),
            "Expected Passed, got {:?} with violations {:?}",
            report.status,
            report.violations
        );
        assert_eq!(report.risk_score, 0);
    }

    #[test]
    fn test_rag_honest_abstention_not_flagged_as_negation_flip() {
        let gt = "Axension AI builds enterprise workflow tools.";
        let ans = "Based on the provided documents, there is no mention of the specific moat of Axension AI.";

        let gt_fp = extract_fingerprint("rag-gt", gt);
        let ans_fp = extract_fingerprint("rag-ans", ans);
        let report = compare_rag_answer(&gt_fp, &ans_fp, Some("gemini-3.5-flash-lite".into()));

        assert!(
            matches!(report.status, IntegrityStatus::Passed),
            "Expected Passed, got {:?} with violations {:?}",
            report.status,
            report.violations
        );
        assert_eq!(report.risk_score, 0);
    }
}
