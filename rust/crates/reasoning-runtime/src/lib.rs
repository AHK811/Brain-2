use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::sync::Arc;
use tokio::task::JoinSet;

pub const MAX_REQUEST_BYTES: usize = 64 * 1024;
const MAX_EXPECTED_ANSWER_BYTES: usize = 4096;
const MAX_CONSTRAINTS: usize = 32;
const MAX_CONSTRAINT_BYTES: usize = 1024;

const THINK_START: &str = "<think>";
const THINK_END: &str = "</think>";
const VERIFY_START: &str = "<verify>";
const VERIFY_END: &str = "</verify>";
const ANSWER_START: &str = "<answer>";
const ANSWER_END: &str = "</answer>";

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerifyRequest {
    pub completion: String,
    #[serde(default)]
    pub expected_answer: Option<String>,
    #[serde(default)]
    pub required_phrases: Vec<String>,
    #[serde(default)]
    pub forbidden_phrases: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct VerifyResponse {
    pub format_reward: f32,
    pub logic_reward: Option<f32>,
    pub reward: f32,
    pub answer: Option<String>,
    pub issues: Vec<String>,
}

#[derive(Debug)]
struct ParsedCompletion<'a> {
    answer: &'a str,
}

fn parse_completion(text: &str) -> Result<ParsedCompletion<'_>, String> {
    if text.len() > MAX_REQUEST_BYTES {
        return Err("completion exceeds the request size limit".to_string());
    }
    for (marker, expected_count) in [
        (THINK_START, 1),
        (THINK_END, 1),
        (VERIFY_START, 1),
        (VERIFY_END, 1),
        (ANSWER_START, 1),
        (ANSWER_END, 1),
    ] {
        if text.matches(marker).count() != expected_count {
            return Err(format!(
                "completion must contain exactly one {marker} marker"
            ));
        }
    }

    let start = text.trim();
    let thought_start = start
        .strip_prefix(THINK_START)
        .ok_or_else(|| "completion must begin with <think>".to_string())?;
    let (thought, tail) = thought_start
        .split_once(THINK_END)
        .ok_or_else(|| "completion has no </think> closing marker".to_string())?;
    let verification_start = tail
        .trim_start()
        .strip_prefix(VERIFY_START)
        .ok_or_else(|| "<verify> must follow </think>".to_string())?;
    let (verification, tail) = verification_start
        .split_once(VERIFY_END)
        .ok_or_else(|| "completion has no </verify> closing marker".to_string())?;
    let answer_start = tail
        .trim_start()
        .strip_prefix(ANSWER_START)
        .ok_or_else(|| "<answer> must follow </verify>".to_string())?;
    let (answer, trailing) = answer_start
        .split_once(ANSWER_END)
        .ok_or_else(|| "completion has no </answer> closing marker".to_string())?;
    if !trailing.trim().is_empty() {
        return Err("unexpected content after </answer>".to_string());
    }
    if thought.trim().is_empty() || verification.trim().is_empty() || answer.trim().is_empty() {
        return Err("thought, verification, and answer sections must be non-empty".to_string());
    }
    Ok(ParsedCompletion {
        answer: answer.trim(),
    })
}

fn normalized(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn numeric_value(text: &str) -> Option<f64> {
    if text.len() > 128 || !text.is_ascii() {
        return None;
    }
    let mut parser = ArithmeticParser {
        bytes: text.as_bytes(),
        position: 0,
        depth: 0,
    };
    let value = parser.expression()?;
    parser.whitespace();
    (parser.position == parser.bytes.len() && value.is_finite()).then_some(value)
}

struct ArithmeticParser<'a> {
    bytes: &'a [u8],
    position: usize,
    depth: usize,
}

impl ArithmeticParser<'_> {
    fn whitespace(&mut self) {
        while self.position < self.bytes.len() && self.bytes[self.position].is_ascii_whitespace() {
            self.position += 1;
        }
    }

    fn consume(&mut self, symbol: u8) -> bool {
        self.whitespace();
        if self.bytes.get(self.position) == Some(&symbol) {
            self.position += 1;
            true
        } else {
            false
        }
    }

    fn expression(&mut self) -> Option<f64> {
        let mut value = self.term()?;
        loop {
            if self.consume(b'+') {
                value += self.term()?;
            } else if self.consume(b'-') {
                value -= self.term()?;
            } else {
                break;
            }
        }
        value.is_finite().then_some(value)
    }

    fn term(&mut self) -> Option<f64> {
        let mut value = self.factor()?;
        loop {
            if self.consume(b'*') {
                value *= self.factor()?;
            } else if self.consume(b'/') {
                let divisor = self.factor()?;
                if divisor == 0.0 {
                    return None;
                }
                value /= divisor;
            } else {
                break;
            }
        }
        value.is_finite().then_some(value)
    }

    fn factor(&mut self) -> Option<f64> {
        self.whitespace();
        if self.consume(b'+') {
            return self.factor();
        }
        if self.consume(b'-') {
            return Some(-self.factor()?);
        }
        if self.consume(b'(') {
            self.depth += 1;
            if self.depth > 32 {
                return None;
            }
            let value = self.expression()?;
            if !self.consume(b')') {
                return None;
            }
            self.depth -= 1;
            return Some(value);
        }

        let start = self.position;
        let mut decimal = false;
        while let Some(byte) = self.bytes.get(self.position) {
            if byte.is_ascii_digit() {
                self.position += 1;
            } else if *byte == b'.' && !decimal {
                decimal = true;
                self.position += 1;
            } else {
                break;
            }
        }
        if self.position == start || self.bytes.get(start..self.position) == Some(b".") {
            return None;
        }
        std::str::from_utf8(&self.bytes[start..self.position])
            .ok()?
            .parse::<f64>()
            .ok()
            .filter(|value| value.is_finite())
    }
}

fn answers_match(actual: &str, expected: &str) -> bool {
    if normalized(actual) == normalized(expected) {
        return true;
    }
    match (numeric_value(actual), numeric_value(expected)) {
        (Some(left), Some(right)) => {
            (left - right).abs() <= 1e-8_f64.max(1e-8 * left.abs().max(right.abs()))
        }
        _ => false,
    }
}

pub fn verify(request: VerifyRequest) -> Result<VerifyResponse, String> {
    if request.required_phrases.len() + request.forbidden_phrases.len() > MAX_CONSTRAINTS {
        return Err("too many phrase constraints".to_string());
    }
    if request
        .expected_answer
        .as_ref()
        .is_some_and(|answer| answer.len() > MAX_EXPECTED_ANSWER_BYTES || answer.trim().is_empty())
        || request
            .required_phrases
            .iter()
            .chain(request.forbidden_phrases.iter())
            .any(|phrase| phrase.len() > MAX_CONSTRAINT_BYTES)
    {
        return Err("expected answer or phrase constraint exceeds its size limit".to_string());
    }

    let parsed = match parse_completion(&request.completion) {
        Ok(parsed) => parsed,
        Err(issue) => {
            let logic_reward = request.expected_answer.as_ref().map(|_| 0.0);
            return Ok(VerifyResponse {
                format_reward: 0.0,
                logic_reward,
                reward: 0.0,
                answer: None,
                issues: vec![issue],
            });
        }
    };

    let answer = parsed.answer.to_string();
    let lower_answer = answer.to_lowercase();
    let mut issues = Vec::new();
    for phrase in &request.required_phrases {
        if phrase.trim().is_empty() || !lower_answer.contains(&phrase.to_lowercase()) {
            issues.push(format!("required phrase missing: {phrase}"));
        }
    }
    for phrase in &request.forbidden_phrases {
        if !phrase.trim().is_empty() && lower_answer.contains(&phrase.to_lowercase()) {
            issues.push(format!("forbidden phrase present: {phrase}"));
        }
    }
    let constraints_passed = issues.is_empty();
    let logic_reward = request.expected_answer.as_ref().map(|expected| {
        if constraints_passed && answers_match(&answer, expected) {
            1.0
        } else {
            if constraints_passed {
                issues.push("answer does not match the expected result".to_string());
            }
            0.0
        }
    });
    let format_reward = 1.0;
    let reward = match logic_reward {
        Some(score) => 0.2 * format_reward + 0.8 * score,
        None => 0.2 * format_reward,
    };
    Ok(VerifyResponse {
        format_reward,
        logic_reward,
        reward,
        answer: Some(answer),
        issues,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Difficulty {
    Easy,
    Medium,
    Hard,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectionMode {
    BestOfN,
    SelfConsistency,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct InferenceBudget {
    pub candidates: usize,
    pub max_new_tokens: usize,
}

pub fn budget_for(difficulty: Difficulty, token_cap: usize) -> Result<InferenceBudget, String> {
    if token_cap == 0 {
        return Err("token_cap must be positive".to_string());
    }
    let (candidates, target_tokens) = match difficulty {
        Difficulty::Easy => (1, 64),
        Difficulty::Medium => (3, 192),
        Difficulty::Hard => (6, 512),
    };
    Ok(InferenceBudget {
        candidates,
        max_new_tokens: token_cap.min(target_tokens),
    })
}

#[derive(Debug, Clone)]
pub struct GeneratedCandidate {
    pub completion: String,
    pub model_score: f64,
}

pub trait CandidateGenerator: Send + Sync + 'static {
    fn generate(
        &self,
        prompt: &str,
        max_new_tokens: usize,
        seed: u64,
    ) -> Result<GeneratedCandidate, String>;
}

#[derive(Debug, Clone, Serialize)]
pub struct RoutedCandidate {
    pub completion: String,
    pub model_score: f64,
    pub verification: VerifyResponse,
}

#[derive(Debug, Clone, Serialize)]
pub struct RouterResult {
    pub selected_index: usize,
    pub consensus_votes: usize,
    pub budget: InferenceBudget,
    pub candidates: Vec<RoutedCandidate>,
}

pub async fn route<G: CandidateGenerator>(
    generator: Arc<G>,
    prompt: &str,
    expected_answer: Option<String>,
    difficulty: Difficulty,
    token_cap: usize,
    seed: u64,
    mode: SelectionMode,
) -> Result<RouterResult, String> {
    if prompt.trim().is_empty() {
        return Err("prompt must be non-empty".to_string());
    }
    let budget = budget_for(difficulty, token_cap)?;
    let prompt = Arc::<str>::from(prompt.to_string());
    let mut tasks = JoinSet::new();
    for index in 0..budget.candidates {
        let generator = Arc::clone(&generator);
        let prompt = Arc::clone(&prompt);
        let limit = budget.max_new_tokens;
        let candidate_seed = seed.wrapping_add(index as u64);
        tasks.spawn_blocking(move || generator.generate(&prompt, limit, candidate_seed));
    }

    let mut candidates = Vec::with_capacity(budget.candidates);
    while let Some(joined) = tasks.join_next().await {
        let generated = joined.map_err(|error| format!("candidate task failed: {error}"))??;
        if !generated.model_score.is_finite() {
            return Err("candidate generator returned a non-finite score".to_string());
        }
        let verification = verify(VerifyRequest {
            completion: generated.completion.clone(),
            expected_answer: expected_answer.clone(),
            required_phrases: Vec::new(),
            forbidden_phrases: Vec::new(),
        })?;
        candidates.push(RoutedCandidate {
            completion: generated.completion,
            model_score: generated.model_score,
            verification,
        });
    }
    if candidates.is_empty() {
        return Err("candidate generator produced no completions".to_string());
    }

    let mut votes = BTreeMap::<String, usize>::new();
    for candidate in &candidates {
        if candidate.verification.format_reward > 0.0 {
            if let Some(answer) = &candidate.verification.answer {
                *votes.entry(normalized(answer)).or_default() += 1;
            }
        }
    }
    let (selected_index, consensus_votes) = match mode {
        SelectionMode::BestOfN => {
            let selected = candidates
                .iter()
                .enumerate()
                .max_by(|(left_index, left), (right_index, right)| {
                    left.verification
                        .reward
                        .total_cmp(&right.verification.reward)
                        .then_with(|| left.model_score.total_cmp(&right.model_score))
                        .then_with(|| right_index.cmp(left_index))
                })
                .ok_or_else(|| "no candidate selected".to_string())?;
            let count = selected
                .1
                .verification
                .answer
                .as_ref()
                .map(|answer| *votes.get(&normalized(answer)).unwrap_or(&0))
                .unwrap_or(0);
            (selected.0, count)
        }
        SelectionMode::SelfConsistency if !votes.is_empty() => {
            let consensus = votes
                .iter()
                .max_by(|(left_answer, left_count), (right_answer, right_count)| {
                    left_count
                        .cmp(right_count)
                        .then_with(|| right_answer.cmp(left_answer))
                })
                .map(|(answer, count)| (answer.clone(), *count))
                .ok_or_else(|| "no consensus answer".to_string())?;
            let selected = candidates
                .iter()
                .enumerate()
                .filter(|(_, candidate)| {
                    candidate
                        .verification
                        .answer
                        .as_ref()
                        .is_some_and(|answer| normalized(answer) == consensus.0)
                })
                .max_by(|(left_index, left), (right_index, right)| {
                    left.verification
                        .reward
                        .total_cmp(&right.verification.reward)
                        .then_with(|| left.model_score.total_cmp(&right.model_score))
                        .then_with(|| right_index.cmp(left_index))
                })
                .map(|(index, _)| index)
                .ok_or_else(|| "consensus answer has no candidate".to_string())?;
            (selected, consensus.1)
        }
        SelectionMode::SelfConsistency => {
            let selected = candidates
                .iter()
                .enumerate()
                .max_by(|(left_index, left), (right_index, right)| {
                    left.verification
                        .format_reward
                        .total_cmp(&right.verification.format_reward)
                        .then_with(|| left.model_score.total_cmp(&right.model_score))
                        .then_with(|| right_index.cmp(left_index))
                })
                .map(|(index, _)| index)
                .ok_or_else(|| "no candidate selected".to_string())?;
            (selected, 0)
        }
    };
    Ok(RouterResult {
        selected_index,
        consensus_votes,
        budget,
        candidates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn completion(answer: &str) -> String {
        format!("<think>derive</think><verify>check</verify><answer>{answer}</answer>")
    }

    #[test]
    fn verifies_format_exact_answers_and_numeric_equivalence() {
        let exact = verify(VerifyRequest {
            completion: completion("2 + 3"),
            expected_answer: Some("5".to_string()),
            required_phrases: vec!["2 + 3".to_string()],
            forbidden_phrases: vec![],
        })
        .expect("valid request");
        assert_eq!(exact.format_reward, 1.0);
        assert_eq!(exact.logic_reward, Some(1.0));
        assert_eq!(exact.reward, 1.0);

        let bad = verify(VerifyRequest {
            completion: completion("4"),
            expected_answer: Some("5".to_string()),
            required_phrases: vec![],
            forbidden_phrases: vec![],
        })
        .expect("valid request");
        assert_eq!(bad.logic_reward, Some(0.0));
        assert!(bad
            .issues
            .iter()
            .any(|issue| issue.contains("does not match")));
    }

    #[test]
    fn rejects_malformed_control_structure_and_phrase_constraints() {
        let malformed = verify(VerifyRequest {
            completion: "<think>x</think><answer>1</answer>".to_string(),
            expected_answer: None,
            required_phrases: vec![],
            forbidden_phrases: vec![],
        })
        .expect("well-formed request");
        assert_eq!(malformed.format_reward, 0.0);

        let constrained = verify(VerifyRequest {
            completion: completion("5"),
            expected_answer: Some("5".to_string()),
            required_phrases: vec!["missing".to_string()],
            forbidden_phrases: vec![],
        })
        .expect("well-formed request");
        assert_eq!(constrained.logic_reward, Some(0.0));
    }

    #[test]
    fn arithmetic_parser_obeys_precedence_and_rejects_non_arithmetic_text() {
        assert_eq!(numeric_value("(2 + 3) * 4 / 2"), Some(10.0));
        assert_eq!(numeric_value("1 / 0"), None);
        assert_eq!(numeric_value("answer: 5"), None);
        assert_eq!(numeric_value("1e1000"), None);
    }

    #[test]
    fn budgets_grow_with_declared_difficulty_and_respect_the_cap() {
        assert_eq!(budget_for(Difficulty::Easy, 128).unwrap().candidates, 1);
        assert_eq!(
            budget_for(Difficulty::Hard, 256).unwrap().max_new_tokens,
            256
        );
        assert!(budget_for(Difficulty::Medium, 0).is_err());
    }

    #[test]
    fn inference_budget_serializes_for_router_results() {
        let budget = budget_for(Difficulty::Medium, 128).unwrap();
        let serialized = serde_json::to_value(budget).expect("budget serializes");

        assert_eq!(serialized["candidates"], 3);
        assert_eq!(serialized["max_new_tokens"], 128);
    }

    struct MockGenerator;

    impl CandidateGenerator for MockGenerator {
        fn generate(
            &self,
            _prompt: &str,
            max_new_tokens: usize,
            seed: u64,
        ) -> Result<GeneratedCandidate, String> {
            assert!(max_new_tokens > 0);
            let answer = if seed.is_multiple_of(3) { "5" } else { "4" };
            Ok(GeneratedCandidate {
                completion: completion(answer),
                model_score: seed as f64,
            })
        }
    }

    #[tokio::test]
    async fn concurrent_router_returns_self_consistency_votes() {
        let routed = route(
            Arc::new(MockGenerator),
            "compute",
            None,
            Difficulty::Medium,
            128,
            2,
            SelectionMode::SelfConsistency,
        )
        .await
        .expect("routing succeeds");
        assert_eq!(routed.candidates.len(), 3);
        assert_eq!(routed.consensus_votes, 2);
        assert_eq!(
            routed.candidates[routed.selected_index]
                .verification
                .answer
                .as_deref(),
            Some("4")
        );
    }
}
