use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Condition {
    pub trigger_word: String,
    pub clause_text: String,
    pub is_mandatory: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Quantity {
    pub raw_text: String,
    pub value: String,
    pub unit: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Claim {
    pub id: Uuid,
    pub raw_text: String,
    pub conditions: Vec<Condition>,
    pub negations: Vec<String>,
    pub quantities: Vec<Quantity>,
    pub start_offset: usize,
    pub end_offset: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticFingerprint {
    pub source_id: String,
    pub raw_text: String,
    pub claims: Vec<Claim>,
    pub checksum_hash: String,
    pub timestamp: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ViolationType {
    MissingCondition,
    NegationFlip,
    NumericalMismatch,
    DroppedEntity,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Violation {
    pub violation_type: ViolationType,
    pub severity: u8,
    pub original_snippet: String,
    pub transformed_snippet: Option<String>,
    pub explanation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum IntegrityStatus {
    Passed,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntegrityReport {
    pub id: Uuid,
    pub status: IntegrityStatus,
    pub risk_score: u8,
    pub violations: Vec<Violation>,
    pub original_fingerprint: SemanticFingerprint,
    pub transformed_fingerprint: SemanticFingerprint,
    pub model_used: Option<String>,
    pub timestamp: DateTime<Utc>,
}
