//! JSONL evaluation suite loader, bounded-concurrency batch runner, and metric reporting.

use std::collections::HashMap;
use std::future::Future;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use hermes_core::{HermesError, HermesResult};
use hermes_security::Redactor;
use regex::{Regex, RegexBuilder};
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::support::{atomic_write_private, read_to_string_bounded, reject_symlink};

/// Default character limit for [`EvalResult::output_preview`].
pub const DEFAULT_PREVIEW_MAX_CHARS: usize = 240;

/// Maximum allowed JSONL evaluation suite file size on disk (16 MiB).
pub const MAX_EVAL_JSONL_BYTES: usize = 16 * 1024 * 1024;

/// Maximum number of evaluation cases accepted from a single JSONL suite.
pub const MAX_EVAL_CASES: usize = 10_000;

/// Maximum compiled regular expression size in bytes (256 KiB).
const MAX_EVAL_REGEX_SIZE_BYTES: usize = 256 * 1024;

fn compile_bounded_regex(pattern: &str, case_id: &str) -> HermesResult<Regex> {
    RegexBuilder::new(pattern)
        .size_limit(MAX_EVAL_REGEX_SIZE_BYTES)
        .build()
        .map_err(|err| {
            HermesError::Validation(format!(
                "eval case '{case_id}' has invalid expected_regex '{pattern}': {err}"
            ))
        })
}

/// Single evaluation test case loaded from a JSONL evaluation suite.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalCase {
    /// Unique identifier for this evaluation case.
    pub id: String,
    /// Prompt or input passed to the evaluation callback.
    pub prompt: String,
    /// Substrings that must all appear in the model/agent output.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub expected_contains: Vec<String>,
    /// Optional regular expression that must match the output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_regex: Option<String>,
    /// Optional categorization tags for filtering and slicing results.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
}

impl EvalCase {
    /// Validate that this case has a non-empty `id` and a valid `expected_regex` (if present).
    pub fn validate(&self) -> HermesResult<()> {
        if self.id.trim().is_empty() {
            return Err(HermesError::Validation(
                "eval case 'id' must not be empty".to_owned(),
            ));
        }
        if let Some(pattern) = self.expected_regex.as_deref() {
            let _ = compile_bounded_regex(pattern, &self.id)?;
        }
        Ok(())
    }
}

/// Evaluation outcome for one [`EvalCase`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalResult {
    /// Identifier of the evaluated [`EvalCase`].
    pub case_id: String,
    /// Whether all assertions succeeded without error.
    pub passed: bool,
    /// Wall-clock callback execution latency in milliseconds.
    pub latency_ms: u64,
    /// Normalized assertion score in `0.0..=1.0`.
    pub score: f64,
    /// UTF-8 safe bounded preview of the produced output.
    pub output_preview: String,
    /// Error description if the callback or regex check failed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Aggregate evaluation metrics and per-case results for an evaluation batch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalReport {
    /// Total number of evaluated cases.
    pub total: usize,
    /// Number of cases that passed all checks.
    pub passed: usize,
    /// Number of cases that failed or errored.
    pub failed: usize,
    /// Fraction of passing cases in `0.0..=1.0` (`0.0` when `total == 0`).
    pub pass_rate: f64,
    /// Mean execution latency across all cases in milliseconds (`0.0` when `total == 0`).
    pub avg_latency_ms: f64,
    /// Ordered per-case results.
    pub results: Vec<EvalResult>,
}

impl EvalReport {
    /// Aggregate summary statistics from ordered [`EvalResult`] entries.
    #[allow(clippy::cast_precision_loss)]
    pub fn from_results(results: Vec<EvalResult>) -> Self {
        let total = results.len();
        let passed = results.iter().filter(|res| res.passed).count();
        let failed = total.saturating_sub(passed);
        let pass_rate = if total == 0 {
            0.0
        } else {
            passed as f64 / total as f64
        };
        let total_latency: u128 = results.iter().map(|res| u128::from(res.latency_ms)).sum();
        let avg_latency_ms = if total == 0 {
            0.0
        } else {
            total_latency as f64 / total as f64
        };
        Self {
            total,
            passed,
            failed,
            pass_rate,
            avg_latency_ms,
            results,
        }
    }

    /// Atomically write the full [`EvalReport`] as pretty-printed JSON (`0600` permissions),
    /// redacting any secrets in `output_preview` and `error` prior to persistence.
    pub fn write_json(&self, path: &Path) -> HermesResult<()> {
        let sanitized = self.redacted_clone();
        let bytes = serde_json::to_vec_pretty(&sanitized)?;
        atomic_write_private(path, &bytes)
    }

    /// Atomically write per-case [`EvalResult`] records as newline-delimited JSONL (`0600` permissions),
    /// redacting any secrets in `output_preview` and `error` prior to persistence.
    pub fn write_jsonl(&self, path: &Path) -> HermesResult<()> {
        let mut buf = String::new();
        for result in &self.results {
            let sanitized = redact_eval_result(result);
            let line = serde_json::to_string(&sanitized)?;
            buf.push_str(&line);
            buf.push('\n');
        }
        atomic_write_private(path, buf.as_bytes())
    }

    fn redacted_clone(&self) -> Self {
        Self {
            total: self.total,
            passed: self.passed,
            failed: self.failed,
            pass_rate: self.pass_rate,
            avg_latency_ms: self.avg_latency_ms,
            results: self.results.iter().map(redact_eval_result).collect(),
        }
    }
}

fn redact_eval_result(result: &EvalResult) -> EvalResult {
    EvalResult {
        case_id: result.case_id.clone(),
        passed: result.passed,
        latency_ms: result.latency_ms,
        score: result.score,
        output_preview: Redactor::redact_text(&result.output_preview, None),
        error: result
            .error
            .as_deref()
            .map(|msg| Redactor::redact_text(msg, None)),
    }
}

/// Single-case and JSONL-suite evaluation engine.
#[derive(Debug, Clone)]
pub struct EvalRunner {
    preview_max_chars: usize,
    default_concurrency: usize,
}

impl Default for EvalRunner {
    fn default() -> Self {
        Self::new()
    }
}

impl EvalRunner {
    /// Construct an [`EvalRunner`] with default preview truncation and concurrency (`4`).
    pub const fn new() -> Self {
        Self {
            preview_max_chars: DEFAULT_PREVIEW_MAX_CHARS,
            default_concurrency: 4,
        }
    }

    /// Override the maximum preview length stored in [`EvalResult::output_preview`].
    pub const fn with_preview_max_chars(mut self, max_chars: usize) -> Self {
        self.preview_max_chars = max_chars;
        self
    }

    /// Override the default batch concurrency used by [`EvalRunner::run_suite`].
    ///
    /// Returns a validation error for `0` and clamps values above
    /// `tokio::sync::Semaphore::MAX_PERMITS` to that ceiling.
    pub fn with_concurrency(mut self, max_concurrency: usize) -> HermesResult<Self> {
        if max_concurrency == 0 {
            return Err(HermesError::Validation(
                "eval concurrency must be >= 1".to_owned(),
            ));
        }
        self.default_concurrency = max_concurrency.min(Semaphore::MAX_PERMITS);
        Ok(self)
    }

    /// Parse newline-delimited JSONL evaluation cases from an in-memory string.
    ///
    /// Blank lines and `#`-prefixed comment lines are skipped cleanly.
    pub fn parse_jsonl(raw: &str) -> HermesResult<Vec<EvalCase>> {
        let mut cases = Vec::new();
        for (idx, line) in raw.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if cases.len() >= MAX_EVAL_CASES {
                return Err(HermesError::Security(format!(
                    "eval JSONL suite exceeds maximum case count ({MAX_EVAL_CASES})"
                )));
            }
            let case: EvalCase = serde_json::from_str(trimmed).map_err(|err| {
                HermesError::Serialization(format!(
                    "failed parsing eval JSONL line {}: {err}",
                    idx + 1
                ))
            })?;
            case.validate()?;
            cases.push(case);
        }
        Ok(cases)
    }

    /// Load and validate a JSONL evaluation suite from disk (refusing symlinks and files
    /// larger than [`MAX_EVAL_JSONL_BYTES`]).
    pub fn load_jsonl(path: &Path) -> HermesResult<Vec<EvalCase>> {
        reject_symlink(path)?;
        let raw = read_to_string_bounded(path, MAX_EVAL_JSONL_BYTES, "eval JSONL suite")?;
        Self::parse_jsonl(&raw)
    }

    /// Score a candidate output string against an [`EvalCase`]'s assertions.
    pub fn evaluate_output(
        &self,
        case: &EvalCase,
        output: &str,
        latency_ms: u64,
    ) -> HermesResult<EvalResult> {
        let compiled = case
            .expected_regex
            .as_deref()
            .map(|pattern| compile_bounded_regex(pattern, &case.id))
            .transpose()?;
        Ok(self.evaluate_output_with_regex(case, compiled.as_ref(), output, latency_ms))
    }

    #[allow(clippy::cast_precision_loss)]
    fn evaluate_output_with_regex(
        &self,
        case: &EvalCase,
        compiled_regex: Option<&Regex>,
        output: &str,
        latency_ms: u64,
    ) -> EvalResult {
        let mut total_checks: usize = 0;
        let mut matched_checks: usize = 0;

        for expected in &case.expected_contains {
            total_checks += 1;
            if output.contains(expected.as_str()) {
                matched_checks += 1;
            }
        }

        if let Some(regex) = compiled_regex {
            total_checks += 1;
            if regex.is_match(output) {
                matched_checks += 1;
            }
        }

        let (passed, score) = if total_checks == 0 {
            (true, 1.0)
        } else {
            (
                matched_checks == total_checks,
                matched_checks as f64 / total_checks as f64,
            )
        };

        let redacted_output = Redactor::redact_text(output, None);
        EvalResult {
            case_id: case.id.clone(),
            passed,
            latency_ms,
            score,
            output_preview: truncate_preview(&redacted_output, self.preview_max_chars),
            error: None,
        }
    }

    async fn run_case_with_regex<F, Fut>(
        &self,
        case: &EvalCase,
        compiled_regex: Option<&Regex>,
        callback: F,
    ) -> EvalResult
    where
        F: FnOnce(EvalCase) -> Fut,
        Fut: Future<Output = HermesResult<String>>,
    {
        let started = Instant::now();
        let outcome = callback(case.clone()).await;
        let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

        match outcome {
            Ok(output) => {
                self.evaluate_output_with_regex(case, compiled_regex, &output, latency_ms)
            }
            Err(err) => EvalResult {
                case_id: case.id.clone(),
                passed: false,
                latency_ms,
                score: 0.0,
                output_preview: String::new(),
                error: Some(Redactor::redact_text(&err.to_string(), None)),
            },
        }
    }

    /// Execute one [`EvalCase`] against an asynchronous evaluation callback and measure latency.
    pub async fn run_case<F, Fut>(&self, case: &EvalCase, callback: F) -> EvalResult
    where
        F: FnOnce(EvalCase) -> Fut,
        Fut: Future<Output = HermesResult<String>>,
    {
        let started = Instant::now();
        let outcome = callback(case.clone()).await;
        let latency_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

        match outcome {
            Ok(output) => match self.evaluate_output(case, &output, latency_ms) {
                Ok(result) => result,
                Err(err) => EvalResult {
                    case_id: case.id.clone(),
                    passed: false,
                    latency_ms,
                    score: 0.0,
                    output_preview: truncate_preview(
                        &Redactor::redact_text(&output, None),
                        self.preview_max_chars,
                    ),
                    error: Some(Redactor::redact_text(&err.to_string(), None)),
                },
            },
            Err(err) => EvalResult {
                case_id: case.id.clone(),
                passed: false,
                latency_ms,
                score: 0.0,
                output_preview: String::new(),
                error: Some(Redactor::redact_text(&err.to_string(), None)),
            },
        }
    }

    /// Run a suite of cases using [`BatchRunner`] with this runner's configured concurrency.
    pub async fn run_suite<F, Fut>(
        &self,
        cases: Vec<EvalCase>,
        callback: Arc<F>,
    ) -> HermesResult<EvalReport>
    where
        F: Fn(EvalCase) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = HermesResult<String>> + Send + 'static,
    {
        let batch = BatchRunner::new(self.default_concurrency)?
            .with_preview_max_chars(self.preview_max_chars);
        batch.run(cases, callback).await
    }
}

/// Bounded-concurrency asynchronous batch evaluator powered by [`tokio::sync::Semaphore`].
#[derive(Debug, Clone)]
pub struct BatchRunner {
    max_concurrency: usize,
    preview_max_chars: usize,
}

impl BatchRunner {
    /// Construct a [`BatchRunner`] permitting at most `max_concurrency` in-flight evaluations.
    ///
    /// Returns a validation error for `0` and clamps values above
    /// `tokio::sync::Semaphore::MAX_PERMITS` to that ceiling.
    pub fn new(max_concurrency: usize) -> HermesResult<Self> {
        if max_concurrency == 0 {
            return Err(HermesError::Validation(
                "batch runner max_concurrency must be >= 1".to_owned(),
            ));
        }
        Ok(Self {
            max_concurrency: max_concurrency.min(Semaphore::MAX_PERMITS),
            preview_max_chars: DEFAULT_PREVIEW_MAX_CHARS,
        })
    }

    /// Configured concurrency ceiling.
    pub const fn max_concurrency(&self) -> usize {
        self.max_concurrency
    }

    /// Override maximum output preview length captured per result.
    pub const fn with_preview_max_chars(mut self, max_chars: usize) -> Self {
        self.preview_max_chars = max_chars;
        self
    }

    /// Execute `cases` with at most `max_concurrency` concurrent callbacks, preserving original
    /// input ordering in [`EvalReport::results`].
    pub async fn run<F, Fut>(
        &self,
        cases: Vec<EvalCase>,
        callback: Arc<F>,
    ) -> HermesResult<EvalReport>
    where
        F: Fn(EvalCase) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = HermesResult<String>> + Send + 'static,
    {
        let mut regex_cache: HashMap<String, Arc<Regex>> = HashMap::new();
        for case in &cases {
            if case.id.trim().is_empty() {
                return Err(HermesError::Validation(
                    "eval case 'id' must not be empty".to_owned(),
                ));
            }
            if let Some(pattern) = case.expected_regex.as_deref()
                && !regex_cache.contains_key(pattern)
            {
                let compiled = compile_bounded_regex(pattern, &case.id)?;
                regex_cache.insert(pattern.to_owned(), Arc::new(compiled));
            }
        }

        let total = cases.len();
        if total == 0 {
            return Ok(EvalReport::from_results(Vec::new()));
        }

        let permits = self.max_concurrency.clamp(1, Semaphore::MAX_PERMITS);
        let semaphore = Arc::new(Semaphore::new(permits));
        let preview_max_chars = self.preview_max_chars;
        let mut join_set: JoinSet<(usize, EvalResult)> = JoinSet::new();
        let mut ordered: Vec<Option<EvalResult>> = vec![None; total];

        for (index, case) in cases.into_iter().enumerate() {
            let permit = Arc::clone(&semaphore).acquire_owned().await.map_err(|_| {
                HermesError::Tool("evaluation semaphore closed unexpectedly".to_owned())
            })?;
            while let Some(joined) = join_set.try_join_next() {
                let (done_index, result) = joined.map_err(|err| {
                    HermesError::Tool(format!(
                        "evaluation worker task panicked or cancelled: {err}"
                    ))
                })?;
                if let Some(slot) = ordered.get_mut(done_index) {
                    *slot = Some(result);
                }
            }
            let cb = Arc::clone(&callback);
            let runner = EvalRunner::new().with_preview_max_chars(preview_max_chars);
            let compiled_regex = case
                .expected_regex
                .as_deref()
                .and_then(|pattern| regex_cache.get(pattern).cloned());

            join_set.spawn(async move {
                let _permit = permit;
                let result = runner
                    .run_case_with_regex(&case, compiled_regex.as_deref(), move |c| cb(c))
                    .await;
                (index, result)
            });
        }

        while let Some(joined) = join_set.join_next().await {
            let (index, result) = joined.map_err(|err| {
                HermesError::Tool(format!(
                    "evaluation worker task panicked or cancelled: {err}"
                ))
            })?;
            if let Some(slot) = ordered.get_mut(index) {
                *slot = Some(result);
            }
        }

        let results: Vec<EvalResult> = ordered.into_iter().flatten().collect();
        Ok(EvalReport::from_results(results))
    }

    /// Load a JSONL suite from `suite_path`, execute all cases, and optionally write JSON/JSONL reports.
    pub async fn run_jsonl_file<F, Fut>(
        &self,
        suite_path: &Path,
        callback: Arc<F>,
        json_report_path: Option<&Path>,
        jsonl_report_path: Option<&Path>,
    ) -> HermesResult<EvalReport>
    where
        F: Fn(EvalCase) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = HermesResult<String>> + Send + 'static,
    {
        let cases = EvalRunner::load_jsonl(suite_path)?;
        let report = self.run(cases, callback).await?;
        if let Some(path) = json_report_path {
            report.write_json(path)?;
        }
        if let Some(path) = jsonl_report_path {
            report.write_jsonl(path)?;
        }
        Ok(report)
    }
}

fn truncate_preview(output: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let mut chars = output.chars();
    let preview: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{preview}...")
    } else {
        preview
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use hermes_core::HermesError;
    use tokio::sync::Semaphore;

    use super::{BatchRunner, EvalCase, EvalRunner, MAX_EVAL_CASES};

    #[test]
    fn parse_jsonl_rejects_more_than_max_eval_cases() {
        use std::fmt::Write as _;

        let mut raw = String::new();
        for i in 0..=MAX_EVAL_CASES {
            let _ = writeln!(raw, "{{\"id\":\"c{i}\",\"prompt\":\"hi\"}}");
        }
        assert!(matches!(
            EvalRunner::parse_jsonl(&raw),
            Err(HermesError::Security(_))
        ));
    }

    #[test]
    fn eval_case_rejects_oversized_regex() {
        let case = EvalCase {
            id: "big-re".to_owned(),
            prompt: "hi".to_owned(),
            expected_contains: Vec::new(),
            expected_regex: Some("a{1000}{1000}".to_owned()),
            tags: Vec::new(),
        };
        assert!(matches!(case.validate(), Err(HermesError::Validation(_))));
        assert!(matches!(
            EvalRunner::new().evaluate_output(&case, "a", 1),
            Err(HermesError::Validation(_))
        ));
    }

    #[tokio::test]
    async fn batch_runner_acquires_permit_before_spawn_and_preserves_order() {
        let cases: Vec<EvalCase> = (0..12)
            .map(|i| EvalCase {
                id: format!("c{i}"),
                prompt: format!("p{i}"),
                expected_contains: Vec::new(),
                expected_regex: Some(r"^ok-\d+$".to_owned()),
                tags: Vec::new(),
            })
            .collect();
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let a = Arc::clone(&active);
        let p = Arc::clone(&peak);
        let cb = Arc::new(move |case: EvalCase| {
            let a = Arc::clone(&a);
            let p = Arc::clone(&p);
            async move {
                let now = a.fetch_add(1, Ordering::SeqCst) + 1;
                p.fetch_max(now, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(5)).await;
                a.fetch_sub(1, Ordering::SeqCst);
                Ok(format!("ok-{}", &case.id[1..]))
            }
        });
        let report = BatchRunner::new(2).unwrap().run(cases, cb).await.unwrap();
        assert_eq!(report.total, 12);
        assert_eq!(report.passed, 12);
        assert!(peak.load(Ordering::SeqCst) <= 2);
        for (i, res) in report.results.iter().enumerate() {
            assert_eq!(res.case_id, format!("c{i}"));
        }
    }

    #[test]
    fn concurrency_bounds_clamp_high_values_and_reject_zero() {
        assert!(matches!(
            BatchRunner::new(0),
            Err(HermesError::Validation(_))
        ));
        assert!(matches!(
            EvalRunner::new().with_concurrency(0),
            Err(HermesError::Validation(_))
        ));

        let over_limit = Semaphore::MAX_PERMITS.saturating_add(1);
        for requested in [Semaphore::MAX_PERMITS, over_limit, usize::MAX] {
            let batch = BatchRunner::new(requested).unwrap();
            assert_eq!(batch.max_concurrency(), Semaphore::MAX_PERMITS);

            let runner = EvalRunner::new().with_concurrency(requested).unwrap();
            assert_eq!(runner.default_concurrency, Semaphore::MAX_PERMITS);
        }

        assert_eq!(BatchRunner::new(1).unwrap().max_concurrency(), 1);
        assert_eq!(
            EvalRunner::new()
                .with_concurrency(1)
                .unwrap()
                .default_concurrency,
            1
        );
    }

    #[tokio::test]
    async fn runners_execute_with_clamped_usize_max_concurrency_without_panicking() {
        let case = EvalCase {
            id: "c0".to_owned(),
            prompt: "hi".to_owned(),
            expected_contains: vec!["ok".to_owned()],
            expected_regex: None,
            tags: Vec::new(),
        };
        let cb = Arc::new(|_case: EvalCase| async { Ok::<String, HermesError>("ok".to_owned()) });

        let batch_report = BatchRunner::new(usize::MAX)
            .unwrap()
            .run(vec![case.clone()], Arc::clone(&cb))
            .await
            .unwrap();
        assert_eq!(batch_report.total, 1);
        assert_eq!(batch_report.passed, 1);

        let suite_report = EvalRunner::new()
            .with_concurrency(Semaphore::MAX_PERMITS.saturating_add(1))
            .unwrap()
            .run_suite(vec![case], cb)
            .await
            .unwrap();
        assert_eq!(suite_report.total, 1);
        assert_eq!(suite_report.passed, 1);
    }
}
