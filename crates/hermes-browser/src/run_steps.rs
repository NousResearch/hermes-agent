//! Strictly validated, ordered batches of existing computer-use input actions.

#![forbid(unsafe_code)]

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::cdp::MAX_DOM_SNAPSHOT_CHARS;
use crate::session::Viewport;
use crate::tools::{required_key, required_text_value};

/// Maximum number of input actions accepted in one batch.
pub const MAX_BATCH_STEPS: usize = 16;
const MAX_SCROLL_DELTA: f64 = 10_000.0;

/// Input actions which may appear in a batch step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepAction {
    /// Move the pointer without clicking.
    MouseMove,
    /// Click the primary button once.
    LeftClick,
    /// Click the secondary button once.
    RightClick,
    /// Click the primary button twice.
    DoubleClick,
    /// Insert text into the focused element.
    Type,
    /// Press and release one key.
    Key,
    /// Scroll at a viewport coordinate.
    Scroll,
}

impl StepAction {
    /// Return the existing single-action name for this step.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MouseMove => "mouse_move",
            Self::LeftClick => "left_click",
            Self::RightClick => "right_click",
            Self::DoubleClick => "double_click",
            Self::Type => "type",
            Self::Key => "key",
            Self::Scroll => "scroll",
        }
    }

    fn parse(raw: &str) -> Option<Self> {
        match raw {
            "mouse_move" => Some(Self::MouseMove),
            "left_click" => Some(Self::LeftClick),
            "right_click" => Some(Self::RightClick),
            "double_click" => Some(Self::DoubleClick),
            "type" => Some(Self::Type),
            "key" => Some(Self::Key),
            "scroll" => Some(Self::Scroll),
            _ => None,
        }
    }

    const fn requires_coordinates(self) -> bool {
        !matches!(self, Self::Type | Self::Key)
    }
}

/// Typed arguments for one batch step.
///
/// Constructing a value directly does not validate it. Use [`StepBatch::from_steps`]
/// to validate all steps before execution.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchStep {
    /// Input action to dispatch.
    pub action: StepAction,
    /// Horizontal viewport coordinate.
    pub x: Option<f64>,
    /// Vertical viewport coordinate.
    pub y: Option<f64>,
    /// Text for [`StepAction::Type`].
    pub text: Option<String>,
    /// Key for [`StepAction::Key`].
    pub key: Option<String>,
    /// Horizontal wheel delta for [`StepAction::Scroll`].
    pub delta_x: Option<f64>,
    /// Vertical wheel delta for [`StepAction::Scroll`].
    pub delta_y: Option<f64>,
}

impl BatchStep {
    /// Construct a step with no arguments, ready for typed population and validation.
    #[must_use]
    pub const fn new(action: StepAction) -> Self {
        Self {
            action,
            x: None,
            y: None,
            text: None,
            key: None,
            delta_x: None,
            delta_y: None,
        }
    }

    fn from_json(value: &Value, index: usize) -> Result<Self, BatchValidationError> {
        let object = value.as_object().ok_or_else(|| {
            BatchValidationError::step(index, BatchValidationErrorKind::StepNotObject)
        })?;
        let action = match object.get("action") {
            Some(Value::String(raw)) => StepAction::parse(raw).ok_or_else(|| {
                BatchValidationError::step(index, BatchValidationErrorKind::UnsupportedAction)
            })?,
            Some(_) => {
                return Err(BatchValidationError::step(
                    index,
                    BatchValidationErrorKind::ActionNotString,
                ));
            }
            None => {
                return Err(BatchValidationError::step(
                    index,
                    BatchValidationErrorKind::MissingAction,
                ));
            }
        };
        if object.keys().any(|key| {
            !matches!(
                key.as_str(),
                "action" | "x" | "y" | "text" | "key" | "delta_x" | "delta_y"
            )
        }) {
            return Err(BatchValidationError::step(
                index,
                BatchValidationErrorKind::UnsupportedField,
            ));
        }
        Ok(Self {
            action,
            x: optional_number(object, "x", index)?,
            y: optional_number(object, "y", index)?,
            text: optional_string(object, "text", index)?,
            key: optional_string(object, "key", index)?,
            delta_x: optional_number(object, "delta_x", index)?,
            delta_y: optional_number(object, "delta_y", index)?,
        })
    }

    fn validate(&self, viewport: Viewport, index: usize) -> Result<(), BatchValidationError> {
        let invalid = |kind| BatchValidationError::step(index, kind);
        let has_coordinates = self.x.is_some() || self.y.is_some();
        let has_deltas = self.delta_x.is_some() || self.delta_y.is_some();
        let unexpected = match self.action {
            StepAction::Type => has_coordinates || has_deltas || self.key.is_some(),
            StepAction::Key => has_coordinates || has_deltas || self.text.is_some(),
            StepAction::Scroll => self.text.is_some() || self.key.is_some(),
            _ => has_deltas || self.text.is_some() || self.key.is_some(),
        };
        if unexpected {
            return Err(invalid(BatchValidationErrorKind::UnexpectedArgument));
        }

        if self.action.requires_coordinates() {
            let (Some(x), Some(y)) = (self.x, self.y) else {
                return Err(invalid(BatchValidationErrorKind::MissingTarget));
            };
            validate_coordinate(x, viewport.width, index)?;
            validate_coordinate(y, viewport.height, index)?;
        } else if has_coordinates {
            return Err(invalid(BatchValidationErrorKind::UnexpectedArgument));
        }

        match self.action {
            StepAction::Type => {
                let text = self
                    .text
                    .as_deref()
                    .ok_or_else(|| invalid(BatchValidationErrorKind::MissingArgument))?;
                required_text_value(text, "text", MAX_DOM_SNAPSHOT_CHARS)
                    .map_err(|_| invalid(BatchValidationErrorKind::InvalidArgument))?;
            }
            StepAction::Key => {
                let key = self
                    .key
                    .as_deref()
                    .ok_or_else(|| invalid(BatchValidationErrorKind::MissingArgument))?;
                required_key(key)
                    .map_err(|_| invalid(BatchValidationErrorKind::InvalidArgument))?;
            }
            StepAction::Scroll => {
                let delta_x = self.delta_x.unwrap_or(0.0);
                let delta_y = self.delta_y.unwrap_or(0.0);
                if !delta_x.is_finite() || !delta_y.is_finite() {
                    return Err(invalid(BatchValidationErrorKind::NonFiniteNumber));
                }
                if delta_x.abs() > MAX_SCROLL_DELTA
                    || delta_y.abs() > MAX_SCROLL_DELTA
                    || (delta_x == 0.0 && delta_y == 0.0)
                {
                    return Err(invalid(BatchValidationErrorKind::InvalidArgument));
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub(crate) fn arguments(&self) -> Value {
        let mut arguments = Map::new();
        arguments.insert(
            "action".to_owned(),
            Value::String(self.action.as_str().to_owned()),
        );
        insert_optional_number(&mut arguments, "x", self.x);
        insert_optional_number(&mut arguments, "y", self.y);
        insert_optional_string(&mut arguments, "text", self.text.as_deref());
        insert_optional_string(&mut arguments, "key", self.key.as_deref());
        insert_optional_number(&mut arguments, "delta_x", self.delta_x);
        insert_optional_number(&mut arguments, "delta_y", self.delta_y);
        Value::Object(arguments)
    }
}

fn optional_number(
    object: &Map<String, Value>,
    key: &str,
    index: usize,
) -> Result<Option<f64>, BatchValidationError> {
    match object.get(key) {
        None => Ok(None),
        Some(Value::Number(number)) => number.as_f64().map(Some).ok_or_else(|| {
            BatchValidationError::step(index, BatchValidationErrorKind::NonFiniteNumber)
        }),
        Some(_) => Err(BatchValidationError::step(
            index,
            BatchValidationErrorKind::InvalidArgument,
        )),
    }
}

fn optional_string(
    object: &Map<String, Value>,
    key: &str,
    index: usize,
) -> Result<Option<String>, BatchValidationError> {
    match object.get(key) {
        None => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.clone())),
        Some(_) => Err(BatchValidationError::step(
            index,
            BatchValidationErrorKind::InvalidArgument,
        )),
    }
}

fn insert_optional_number(arguments: &mut Map<String, Value>, key: &str, value: Option<f64>) {
    if let Some(value) = value {
        arguments.insert(key.to_owned(), Value::from(value));
    }
}

fn insert_optional_string(arguments: &mut Map<String, Value>, key: &str, value: Option<&str>) {
    if let Some(value) = value {
        arguments.insert(key.to_owned(), Value::String(value.to_owned()));
    }
}

fn validate_coordinate(value: f64, bound: u32, index: usize) -> Result<(), BatchValidationError> {
    if !value.is_finite() {
        return Err(BatchValidationError::step(
            index,
            BatchValidationErrorKind::NonFiniteNumber,
        ));
    }
    if value < 0.0 || value >= f64::from(bound) {
        return Err(BatchValidationError::step(
            index,
            BatchValidationErrorKind::CoordinateOutOfBounds,
        ));
    }
    Ok(())
}

/// A batch whose complete shape and every step argument have passed preflight.
#[derive(Debug, Clone, PartialEq)]
pub struct StepBatch {
    steps: Vec<BatchStep>,
}

impl StepBatch {
    const ACTION: &str = "run_steps";

    /// Validate a complete `run_steps` argument object before approval or dispatch.
    pub fn preflight(args: &Value, viewport: Viewport) -> Result<Self, BatchValidationError> {
        let object = args
            .as_object()
            .ok_or_else(|| BatchValidationError::batch(BatchValidationErrorKind::BatchNotObject))?;
        match object.get("action") {
            None => {
                return Err(BatchValidationError::batch(
                    BatchValidationErrorKind::MissingAction,
                ));
            }
            Some(Value::String(action))
                if action.trim().eq_ignore_ascii_case(StepBatch::ACTION) => {}
            Some(Value::String(_)) => {
                return Err(BatchValidationError::batch(
                    BatchValidationErrorKind::UnsupportedAction,
                ));
            }
            Some(_) => {
                return Err(BatchValidationError::batch(
                    BatchValidationErrorKind::ActionNotString,
                ));
            }
        }
        if object
            .keys()
            .any(|key| !matches!(key.as_str(), "action" | "steps"))
        {
            return Err(BatchValidationError::batch(
                BatchValidationErrorKind::UnsupportedField,
            ));
        }
        let steps = object
            .get("steps")
            .ok_or_else(|| BatchValidationError::batch(BatchValidationErrorKind::MissingSteps))?;
        let steps = steps
            .as_array()
            .ok_or_else(|| BatchValidationError::batch(BatchValidationErrorKind::StepsNotArray))?;
        validate_step_count(steps.len())?;
        let mut parsed = Vec::with_capacity(steps.len());
        for (index, step) in steps.iter().enumerate() {
            parsed.push(BatchStep::from_json(step, index + 1)?);
        }
        Self::from_steps(parsed, viewport)
    }

    /// Validate already typed steps, including non-finite floating-point values.
    pub fn from_steps(
        steps: Vec<BatchStep>,
        viewport: Viewport,
    ) -> Result<Self, BatchValidationError> {
        validate_step_count(steps.len())?;
        if Viewport::new(viewport.width, viewport.height).is_err() {
            return Err(BatchValidationError::batch(
                BatchValidationErrorKind::InvalidViewport,
            ));
        }
        for (index, step) in steps.iter().enumerate() {
            step.validate(viewport, index + 1)?;
        }
        Ok(Self { steps })
    }

    /// Return validated steps in dispatch order.
    #[must_use]
    pub fn steps(&self) -> &[BatchStep] {
        &self.steps
    }
}

fn validate_step_count(count: usize) -> Result<(), BatchValidationError> {
    if count == 0 {
        return Err(BatchValidationError::batch(
            BatchValidationErrorKind::EmptyBatch,
        ));
    }
    if count > MAX_BATCH_STEPS {
        return Err(BatchValidationError::batch(
            BatchValidationErrorKind::TooManySteps { count },
        ));
    }
    Ok(())
}

/// Stable categories for batch preflight failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchValidationErrorKind {
    /// Top-level arguments were not an object.
    BatchNotObject,
    /// The `steps` property was absent.
    MissingSteps,
    /// The `steps` property was not an array.
    StepsNotArray,
    /// No steps were supplied.
    EmptyBatch,
    /// More than [`MAX_BATCH_STEPS`] steps were supplied.
    TooManySteps {
        /// Rejected step count.
        count: usize,
    },
    /// The configured viewport is invalid.
    InvalidViewport,
    /// A step was not a JSON object.
    StepNotObject,
    /// A batch or step had no `action` property.
    MissingAction,
    /// A batch or step `action` property was not a string.
    ActionNotString,
    /// An action was outside the explicit input-action set.
    UnsupportedAction,
    /// An unknown top-level or per-step property was supplied.
    UnsupportedField,
    /// A property does not belong to its action.
    UnexpectedArgument,
    /// A required action argument was absent.
    MissingArgument,
    /// A coordinate action lacked its complete coordinate target.
    MissingTarget,
    /// An argument had the wrong type, key form, text length, or scroll bounds.
    InvalidArgument,
    /// A numeric argument was not finite.
    NonFiniteNumber,
    /// A coordinate was negative or outside the viewport.
    CoordinateOutOfBounds,
}

impl fmt::Display for BatchValidationErrorKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BatchNotObject => formatter.write_str("arguments must be an object"),
            Self::MissingSteps => formatter.write_str("missing steps"),
            Self::StepsNotArray => formatter.write_str("steps must be an array"),
            Self::EmptyBatch => formatter.write_str("batch must contain at least one step"),
            Self::TooManySteps { count } => {
                write!(
                    formatter,
                    "batch has {count} steps; maximum is {MAX_BATCH_STEPS}"
                )
            }
            Self::InvalidViewport => formatter.write_str("viewport is invalid"),
            Self::StepNotObject => formatter.write_str("step must be an object"),
            Self::MissingAction => formatter.write_str("missing action"),
            Self::ActionNotString => formatter.write_str("action must be a string"),
            Self::UnsupportedAction => formatter.write_str("unsupported input action"),
            Self::UnsupportedField => formatter.write_str("unsupported field"),
            Self::UnexpectedArgument => {
                formatter.write_str("argument is not valid for this action")
            }
            Self::MissingArgument => formatter.write_str("missing required argument"),
            Self::MissingTarget => formatter.write_str("missing coordinate target"),
            Self::InvalidArgument => formatter.write_str("malformed or out-of-range argument"),
            Self::NonFiniteNumber => formatter.write_str("numeric arguments must be finite"),
            Self::CoordinateOutOfBounds => {
                formatter.write_str("coordinate is outside the viewport")
            }
        }
    }
}

/// A bounded preflight error which never includes caller-supplied values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchValidationError {
    index: Option<usize>,
    kind: BatchValidationErrorKind,
}

impl BatchValidationError {
    const fn batch(kind: BatchValidationErrorKind) -> Self {
        Self { index: None, kind }
    }

    const fn step(index: usize, kind: BatchValidationErrorKind) -> Self {
        Self {
            index: Some(index),
            kind,
        }
    }

    /// Return the one-based failing step index, or `None` for batch-level errors.
    #[must_use]
    pub const fn step_index(self) -> Option<usize> {
        self.index
    }

    /// Return the stable validation category.
    #[must_use]
    pub const fn kind(self) -> BatchValidationErrorKind {
        self.kind
    }
}

impl fmt::Display for BatchValidationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(index) = self.index {
            write!(formatter, "run_steps step {index}: {}", self.kind)
        } else {
            write!(formatter, "run_steps: {}", self.kind)
        }
    }
}

impl std::error::Error for BatchValidationError {}

/// Reason a lease fence stopped a batch before the next input dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepAbort {
    /// A person took control after the preceding steps.
    HumanHasControl {
        /// Steps completed before the takeover was observed.
        completed: usize,
    },
}

impl StepAbort {
    const fn with_completed(self, completed: usize) -> Self {
        match self {
            Self::HumanHasControl { .. } => Self::HumanHasControl { completed },
        }
    }
}

impl fmt::Display for StepAbort {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HumanHasControl { completed } => write!(
                formatter,
                "human took control after {completed} completed step(s); stopped before the next input. Some inputs may already have landed. Re-capture after handback; do not replay the sequence."
            ),
        }
    }
}

impl std::error::Error for StepAbort {}

/// Synchronous control check run immediately before every input action.
pub trait LeaseFence: Send + Sync {
    /// Permit the next step or abort without dispatching it.
    fn check(&self) -> Result<(), StepAbort>;
}

impl<F> LeaseFence for F
where
    F: Fn() -> Result<(), StepAbort> + Send + Sync,
{
    fn check(&self) -> Result<(), StepAbort> {
        self()
    }
}

/// Shared takeover gate for one computer-use session.
///
/// The bot starts in control. A person signals [`Self::takeover`] to stop all
/// subsequent input checks until [`Self::handback`] returns control to the bot.
#[derive(Debug, Default)]
pub struct SessionLeaseFence {
    human_has_control: AtomicBool,
}

impl SessionLeaseFence {
    /// Create a fence with the bot in control.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            human_has_control: AtomicBool::new(false),
        }
    }

    /// Signal that a person has taken control.
    ///
    /// Returns `true` when this changes the fence from bot to human control.
    pub fn takeover(&self) -> bool {
        !self.human_has_control.swap(true, Ordering::SeqCst)
    }

    /// Return control to the bot.
    ///
    /// Returns `true` when this changes the fence from human to bot control.
    pub fn handback(&self) -> bool {
        self.human_has_control.swap(false, Ordering::SeqCst)
    }

    /// Whether a person currently has control.
    #[must_use]
    pub fn human_has_control(&self) -> bool {
        self.human_has_control.load(Ordering::SeqCst)
    }

    /// Acquire bot control, equivalent to [`Self::handback`].
    pub fn acquire(&self) -> bool {
        self.handback()
    }

    /// Release control to a person, equivalent to [`Self::takeover`].
    pub fn release(&self) -> bool {
        self.takeover()
    }
}

impl LeaseFence for SessionLeaseFence {
    fn check(&self) -> Result<(), StepAbort> {
        if self.human_has_control() {
            return Err(StepAbort::HumanHasControl { completed: 0 });
        }
        Ok(())
    }
}

/// Explicit opt-in fence which permits every action.
///
/// Production tools use [`SessionLeaseFence`] by default. Install this only for
/// isolated tests or deliberately unrestricted callers.
#[derive(Debug, Default)]
pub struct AllowAllLease;

impl LeaseFence for AllowAllLease {
    fn check(&self) -> Result<(), StepAbort> {
        Ok(())
    }
}

/// Outcome classification for one dispatched step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepVerdict {
    /// The input was accepted without independent effect verification.
    Ok,
    /// The expected effect was independently verified.
    Verified,
    /// The input appears not to have changed the target and needs review.
    SuspectedNoop,
}

impl StepVerdict {
    const fn is_escalating(self) -> bool {
        matches!(self, Self::SuspectedNoop)
    }
}

/// Bounded step failure categories safe to include in tool receipts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepErrorKind {
    /// Input or state validation failed.
    Validation,
    /// A security or approval boundary refused the step.
    Security,
    /// The desktop backend failed.
    Backend,
    /// The step exceeded its deadline.
    Timeout,
    /// The step was cancelled.
    Cancelled,
    /// The backend returned an invalid protocol result.
    Protocol,
    /// A required resource was unavailable or changed concurrently.
    Unavailable,
}

/// Asynchronous dispatch through the existing implementation of each action.
#[async_trait]
pub trait StepDispatcher: Send + Sync {
    /// Dispatch one preflighted step and return its narrow verdict.
    async fn dispatch(&self, step: &BatchStep) -> Result<StepVerdict, StepErrorKind>;
}

/// Compact, payload-free result for one attempted step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepReceipt {
    /// One-based position in the original batch.
    pub step: usize,
    /// Typed input action.
    pub action: StepAction,
    /// Narrow outcome classification.
    pub verdict: StepVerdict,
}

/// Compact aggregate receipt for a completed or early-stopped batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchReceipt {
    /// Number of preceding steps with a non-escalating verdict.
    pub completed: usize,
    /// Total number of preflighted steps.
    pub total: usize,
    /// Attempted step verdicts, including an escalating final verdict.
    pub steps: Vec<StepReceipt>,
    /// One-based position of the failed or escalating step.
    pub failed_step: Option<usize>,
    /// Escalating verdict which stopped the batch.
    pub verdict: Option<StepVerdict>,
    /// Bounded error category for a dispatcher failure.
    pub error_kind: Option<StepErrorKind>,
}

impl BatchReceipt {
    /// Whether every step completed without an error or escalating verdict.
    #[must_use]
    pub const fn succeeded(&self) -> bool {
        self.failed_step.is_none()
    }

    /// Convert the receipt to a compact tool-facing JSON object.
    #[must_use]
    pub fn to_json(&self) -> Value {
        let mut output = Map::new();
        output.insert("action".to_owned(), Value::String("run_steps".to_owned()));
        output.insert("ok".to_owned(), Value::Bool(self.succeeded()));
        output.insert("completed".to_owned(), Value::from(self.completed));
        output.insert("of".to_owned(), Value::from(self.total));
        output.insert("steps".to_owned(), serde_json::json!(self.steps));
        if let Some(failed_step) = self.failed_step {
            output.insert("failed_step".to_owned(), Value::from(failed_step));
        }
        if let Some(verdict) = self.verdict {
            output.insert("verdict".to_owned(), serde_json::json!(verdict));
        }
        if let Some(error_kind) = self.error_kind {
            output.insert("error_kind".to_owned(), serde_json::json!(error_kind));
        }
        Value::Object(output)
    }
}

/// Execute a preflighted batch in order, fencing every step and stopping at the
/// first error or escalating verdict.
///
/// [`StepAbort`] is returned directly so a control takeover cannot be collapsed
/// into an ordinary step failure.
pub async fn run_steps<D>(
    batch: &StepBatch,
    dispatcher: &D,
    fence: &dyn LeaseFence,
) -> Result<BatchReceipt, StepAbort>
where
    D: StepDispatcher + ?Sized,
{
    let mut completed = 0;
    let mut receipts = Vec::with_capacity(batch.steps.len());
    for (index, step) in batch.steps.iter().enumerate() {
        fence
            .check()
            .map_err(|abort| abort.with_completed(completed))?;
        let failed_step = index + 1;
        match dispatcher.dispatch(step).await {
            Ok(verdict) => {
                let escalating = verdict.is_escalating();
                receipts.push(StepReceipt {
                    step: failed_step,
                    action: step.action,
                    verdict,
                });
                if escalating {
                    return Ok(BatchReceipt {
                        completed,
                        total: batch.steps.len(),
                        steps: receipts,
                        failed_step: Some(failed_step),
                        verdict: Some(verdict),
                        error_kind: None,
                    });
                }
                completed += 1;
            }
            Err(error_kind) => {
                return Ok(BatchReceipt {
                    completed,
                    total: batch.steps.len(),
                    steps: receipts,
                    failed_step: Some(failed_step),
                    verdict: None,
                    error_kind: Some(error_kind),
                });
            }
        }
    }
    Ok(BatchReceipt {
        completed,
        total: batch.steps.len(),
        steps: receipts,
        failed_step: None,
        verdict: None,
        error_kind: None,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::VecDeque;
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex as StdMutex};

    use hermes_core::{
        ApprovalConfig, ApprovalMode, HermesError, HermesHome, HermesResult, SecretScope, SessionId,
    };
    use hermes_skills::SkillManager;
    use hermes_storage::StateStore;
    use hermes_terminal::{LocalTerminal, TerminalBackend};
    use hermes_tools::{Tool, ToolContext};
    use serde_json::{Value, json};
    use tempfile::TempDir;

    use super::*;
    use crate::tools::{required_key, required_text_value};
    use crate::{ComputerUseTool, DesktopBackend, MouseButton};

    #[derive(Default)]
    struct RecordingDispatcher {
        steps: StdMutex<Vec<BatchStep>>,
        outcomes: StdMutex<VecDeque<Result<StepVerdict, StepErrorKind>>>,
    }

    impl RecordingDispatcher {
        fn with_outcomes(
            outcomes: impl IntoIterator<Item = Result<StepVerdict, StepErrorKind>>,
        ) -> Self {
            Self {
                steps: StdMutex::new(Vec::new()),
                outcomes: StdMutex::new(outcomes.into_iter().collect()),
            }
        }

        fn actions(&self) -> Vec<StepAction> {
            self.steps
                .lock()
                .unwrap()
                .iter()
                .map(|step| step.action)
                .collect()
        }
    }

    #[async_trait]
    impl StepDispatcher for RecordingDispatcher {
        async fn dispatch(&self, step: &BatchStep) -> Result<StepVerdict, StepErrorKind> {
            self.steps.lock().unwrap().push(step.clone());
            self.outcomes
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or(Ok(StepVerdict::Ok))
        }
    }

    #[derive(Default)]
    struct RecordingBackend {
        inputs: StdMutex<Vec<String>>,
        verdicts: StdMutex<VecDeque<StepVerdict>>,
        fail_at: Option<usize>,
        failure_text: Option<String>,
    }

    impl RecordingBackend {
        fn failing(fail_at: usize, failure_text: &str) -> Self {
            Self {
                fail_at: Some(fail_at),
                failure_text: Some(failure_text.to_owned()),
                ..Self::default()
            }
        }

        fn with_verdicts(verdicts: impl IntoIterator<Item = StepVerdict>) -> Self {
            Self {
                verdicts: StdMutex::new(verdicts.into_iter().collect()),
                ..Self::default()
            }
        }

        fn record(&self, input: String) -> HermesResult<()> {
            let mut inputs = self.inputs.lock().unwrap();
            inputs.push(input);
            let failed = self.fail_at == Some(inputs.len());
            drop(inputs);
            if failed {
                return Err(HermesError::Tool(
                    self.failure_text
                        .clone()
                        .unwrap_or_else(|| "backend failed".to_owned()),
                ));
            }
            Ok(())
        }

        fn inputs(&self) -> Vec<String> {
            self.inputs.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl DesktopBackend for RecordingBackend {
        async fn mouse_move(&self, x: f64, y: f64) -> HermesResult<()> {
            self.record(format!("move:{x}:{y}"))
        }

        async fn click(
            &self,
            _x: f64,
            _y: f64,
            _button: MouseButton,
            click_count: u8,
        ) -> HermesResult<()> {
            self.record(format!("click:{click_count}"))
        }

        async fn type_text(&self, text: &str) -> HermesResult<()> {
            self.record(format!("type:{text}"))
        }

        async fn key(&self, key: &str) -> HermesResult<()> {
            self.record(format!("key:{key}"))
        }

        async fn scroll(&self, _x: f64, _y: f64, delta_x: f64, delta_y: f64) -> HermesResult<()> {
            self.record(format!("scroll:{delta_x}:{delta_y}"))
        }

        async fn screenshot(&self, _full_page: bool) -> HermesResult<String> {
            Ok(String::new())
        }

        async fn annotate_preview(
            &self,
            _annotation: &str,
            _full_page: bool,
        ) -> HermesResult<String> {
            Ok(String::new())
        }

        fn take_last_verdict(&self) -> StepVerdict {
            self.verdicts
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or(StepVerdict::Ok)
        }
    }

    /// Lease fence which counts checks and denies takeover after `allow` passes.
    struct CountingFence {
        checks: AtomicUsize,
        allow: usize,
    }

    impl LeaseFence for CountingFence {
        fn check(&self) -> Result<(), StepAbort> {
            if self.checks.fetch_add(1, Ordering::SeqCst) < self.allow {
                Ok(())
            } else {
                Err(StepAbort::HumanHasControl { completed: 0 })
            }
        }
    }

    fn context(root: &Path) -> ToolContext {
        let home = HermesHome::new(root, "default").unwrap();
        let terminal: Arc<dyn TerminalBackend> = Arc::new(LocalTerminal::new(root.to_path_buf()));
        ToolContext {
            call_id: Some("test-call".to_owned()),
            workspace_root: root.to_path_buf(),
            path_policy: hermes_security::PathPolicy::new(root).unwrap(),
            approval: hermes_security::ApprovalEngine::new(ApprovalConfig {
                mode: ApprovalMode::Yolo,
                ..ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(StateStore::open_in_memory().unwrap()),
            skills: Arc::new(SkillManager::new(&home, Vec::new())),
            hermes_home: home,
            terminal,
            bg_processes: Arc::new(hermes_terminal::BackgroundProcessRegistry::new(
                root.to_path_buf(),
            )),
            session_id: SessionId::generate(),
            secrets: Arc::new(SecretScope::default()),
            delegation_depth: 0,
            max_delegation_depth: 2,
            subagent_runner: None,
        }
    }

    fn viewport() -> Viewport {
        Viewport::new(100, 80).unwrap()
    }

    fn valid_batch(steps: &Value) -> StepBatch {
        StepBatch::preflight(&json!({"action": "run_steps", "steps": steps}), viewport()).unwrap()
    }

    fn tool(backend: &Arc<RecordingBackend>) -> ComputerUseTool {
        ComputerUseTool::new(Arc::clone(backend) as Arc<dyn DesktopBackend>, viewport())
    }

    async fn assert_tool_rejects_before_input(args: Value) {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let backend = Arc::new(RecordingBackend::default());
        let tool = tool(&backend);

        let error = tool.prepare_approval(&args, &ctx).unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        let error = tool.execute(args, &ctx).await.unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(backend.inputs(), Vec::<String>::new());
    }

    #[tokio::test]
    async fn valid_multi_step_batch_executes_in_order_with_compact_receipt() {
        let batch = valid_batch(&json!([
            {"action": "type", "text": "typed payload"},
            {"action": "key", "key": "Enter"},
            {"action": "left_click", "x": 10, "y": 20}
        ]));
        let dispatcher = RecordingDispatcher::with_outcomes([
            Ok(StepVerdict::Ok),
            Ok(StepVerdict::Verified),
            Ok(StepVerdict::Ok),
        ]);

        let receipt = run_steps(&batch, &dispatcher, &AllowAllLease)
            .await
            .unwrap();

        assert_eq!(
            dispatcher.actions(),
            vec![StepAction::Type, StepAction::Key, StepAction::LeftClick]
        );
        assert_eq!(receipt.completed, 3);
        assert_eq!(receipt.total, 3);
        assert_eq!(receipt.steps.len(), 3);
        assert_eq!(receipt.steps[1].verdict, StepVerdict::Verified);
        assert!(receipt.succeeded());
        let output = receipt.to_json();
        assert_eq!(output["ok"], true);
        assert_eq!(output["of"], 3);
        assert_eq!(output["steps"][1]["verdict"], "verified");
        assert!(output.get("failed_step").is_none());
        assert!(!output.to_string().contains("typed payload"));
    }

    #[tokio::test]
    async fn non_string_action_is_rejected_in_preflight_before_any_step() {
        let args = json!({
            "action": "run_steps",
            "steps": [
                {"action": "type", "text": "first"},
                {"action": ["left_click"], "x": 1, "y": 2}
            ]
        });
        let error = StepBatch::preflight(&args, viewport()).unwrap_err();
        assert_eq!(error.step_index(), Some(2));
        assert_eq!(error.kind(), BatchValidationErrorKind::ActionNotString);
        assert_tool_rejects_before_input(args).await;
    }

    #[tokio::test]
    async fn malformed_shapes_and_non_finite_coordinates_are_rejected_before_input() {
        let args = json!({
            "action": "run_steps",
            "steps": [
                {"action": "type", "text": "first"},
                {"action": "left_click", "x": "ten", "y": 20}
            ]
        });
        let error = StepBatch::preflight(&args, viewport()).unwrap_err();
        assert_eq!(error.step_index(), Some(2));
        assert_eq!(error.kind(), BatchValidationErrorKind::InvalidArgument);
        assert_tool_rejects_before_input(args).await;

        let error =
            StepBatch::preflight(&json!({"action": "run_steps", "steps": [42]}), viewport())
                .unwrap_err();
        assert_eq!(error.kind(), BatchValidationErrorKind::StepNotObject);

        let first = BatchStep {
            text: Some("first".to_owned()),
            ..BatchStep::new(StepAction::Type)
        };
        let non_finite = BatchStep {
            x: Some(f64::NAN),
            y: Some(20.0),
            ..BatchStep::new(StepAction::LeftClick)
        };
        let error = StepBatch::from_steps(vec![first, non_finite], viewport()).unwrap_err();
        assert_eq!(error.step_index(), Some(2));
        assert_eq!(error.kind(), BatchValidationErrorKind::NonFiniteNumber);
    }

    #[tokio::test]
    async fn targetless_step_is_rejected_before_first_input() {
        let args = json!({
            "action": "run_steps",
            "steps": [
                {"action": "type", "text": "first"},
                {"action": "double_click"}
            ]
        });
        let error = StepBatch::preflight(&args, viewport()).unwrap_err();
        assert_eq!(error.step_index(), Some(2));
        assert_eq!(error.kind(), BatchValidationErrorKind::MissingTarget);
        assert_tool_rejects_before_input(args).await;
    }

    #[test]
    fn empty_and_over_limit_batches_are_rejected_in_preflight() {
        let missing_action = StepBatch::preflight(
            &json!({"steps": [{"action": "key", "key": "Enter"}]}),
            viewport(),
        )
        .unwrap_err();
        assert_eq!(
            missing_action.kind(),
            BatchValidationErrorKind::MissingAction
        );

        let mismatched_action = StepBatch::preflight(
            &json!({"action": "mouse_move", "steps": [{"action": "key", "key": "Enter"}]}),
            viewport(),
        )
        .unwrap_err();
        assert_eq!(
            mismatched_action.kind(),
            BatchValidationErrorKind::UnsupportedAction
        );

        let empty = StepBatch::preflight(&json!({"action": "run_steps", "steps": []}), viewport())
            .unwrap_err();
        assert_eq!(empty.kind(), BatchValidationErrorKind::EmptyBatch);

        let steps = (0..=MAX_BATCH_STEPS)
            .map(|_| json!({"action": "key", "key": "Enter"}))
            .collect::<Vec<_>>();
        let over_limit =
            StepBatch::preflight(&json!({"action": "run_steps", "steps": steps}), viewport())
                .unwrap_err();
        assert_eq!(
            over_limit.kind(),
            BatchValidationErrorKind::TooManySteps {
                count: MAX_BATCH_STEPS + 1
            }
        );
    }

    #[tokio::test]
    async fn mid_batch_takeover_aborts_before_next_input_and_propagates_unchanged() {
        let batch = valid_batch(&json!([
            {"action": "type", "text": "first"},
            {"action": "key", "key": "Enter"},
            {"action": "left_click", "x": 1, "y": 2}
        ]));
        let dispatcher = RecordingDispatcher::default();
        let checks = AtomicUsize::new(0);
        let fence = || {
            if checks.fetch_add(1, Ordering::SeqCst) == 1 {
                Err(StepAbort::HumanHasControl { completed: 0 })
            } else {
                Ok(())
            }
        };

        let error = run_steps(&batch, &dispatcher, &fence).await.unwrap_err();

        assert_eq!(error, StepAbort::HumanHasControl { completed: 1 });
        assert_eq!(
            error.to_string(),
            "human took control after 1 completed step(s); stopped before the next input. Some inputs may already have landed. Re-capture after handback; do not replay the sequence."
        );
        assert_eq!(checks.load(Ordering::SeqCst), 2);
        assert_eq!(dispatcher.actions(), vec![StepAction::Type]);
    }

    #[tokio::test]
    async fn suspected_noop_stops_early_and_reports_verdict_and_completed_steps() {
        let batch = valid_batch(&json!([
            {"action": "type", "text": "first"},
            {"action": "key", "key": "Enter"},
            {"action": "left_click", "x": 1, "y": 2}
        ]));
        let dispatcher = RecordingDispatcher::with_outcomes([
            Ok(StepVerdict::Verified),
            Ok(StepVerdict::SuspectedNoop),
            Ok(StepVerdict::Ok),
        ]);

        let receipt = run_steps(&batch, &dispatcher, &AllowAllLease)
            .await
            .unwrap();

        assert_eq!(receipt.completed, 1);
        assert_eq!(receipt.failed_step, Some(2));
        assert_eq!(receipt.verdict, Some(StepVerdict::SuspectedNoop));
        assert_eq!(receipt.steps.len(), 2);
        assert_eq!(
            dispatcher.actions(),
            vec![StepAction::Type, StepAction::Key]
        );
        let output = receipt.to_json();
        assert_eq!(output["ok"], false);
        assert_eq!(output["completed"], 1);
        assert_eq!(output["verdict"], "suspected_noop");
    }

    #[tokio::test]
    async fn backend_suspected_noop_stops_production_batch_after_second_step() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let backend = Arc::new(RecordingBackend::with_verdicts([
            // Stale verdict from an earlier action, drained before step 1.
            StepVerdict::SuspectedNoop,
            StepVerdict::Verified,
            StepVerdict::SuspectedNoop,
            StepVerdict::Ok,
        ]));
        let tool = tool(&backend);

        let result = tool
            .execute(
                json!({
                    "action": "run_steps",
                    "steps": [
                        {"action": "type", "text": "first"},
                        {"action": "key", "key": "Enter"},
                        {"action": "left_click", "x": 1, "y": 2}
                    ]
                }),
                &ctx,
            )
            .await
            .unwrap();

        assert!(result.is_error);
        assert_eq!(result.metadata["completed"], 1);
        assert_eq!(result.metadata["of"], 3);
        assert_eq!(result.metadata["failed_step"], 2);
        assert_eq!(result.metadata["verdict"], "suspected_noop");
        assert_eq!(result.metadata["steps"].as_array().unwrap().len(), 2);
        assert_eq!(backend.inputs(), vec!["type:first", "key:Enter"]);
    }

    #[tokio::test]
    async fn session_lease_takeover_blocks_single_actions_until_handback() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let backend = Arc::new(RecordingBackend::default());
        let tool = tool(&backend);
        let lease = tool.session_lease_fence().unwrap().clone();
        assert!(!lease.human_has_control());

        assert!(lease.takeover());
        assert!(lease.human_has_control());
        let error = tool
            .execute(json!({"action": "mouse_move", "x": 7, "y": 8}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Cancelled(_)), "{error}");
        assert_eq!(backend.inputs(), Vec::<String>::new());

        assert!(lease.handback());
        assert!(!lease.human_has_control());
        let result = tool
            .execute(json!({"action": "mouse_move", "x": 7, "y": 8}), &ctx)
            .await
            .unwrap();
        assert!(!result.is_error);
        assert_eq!(backend.inputs(), vec!["move:7:8"]);
    }

    #[tokio::test]
    async fn normalized_run_steps_preflights_and_non_string_action_is_rejected() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let backend = Arc::new(RecordingBackend::default());
        let tool = tool(&backend);

        let valid = json!({
            "action": " RUN_STEPS\n",
            "steps": [{"action": "type", "text": "first"}]
        });
        assert!(tool.prepare_approval(&valid, &ctx).unwrap().is_none());
        let result = tool.execute(valid, &ctx).await.unwrap();
        assert!(!result.is_error);
        assert_eq!(backend.inputs(), vec!["type:first"]);

        let malformed = json!({
            "action": " run_steps ",
            "steps": [{"action": "double_click"}]
        });
        let error = tool.prepare_approval(&malformed, &ctx).unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(backend.inputs(), vec!["type:first"]);

        let non_string = json!({"action": 42, "steps": []});
        assert_tool_rejects_before_input(non_string).await;
    }

    #[tokio::test]
    async fn step_failure_reports_progress_and_error_kind_without_payload_text() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let backend = Arc::new(RecordingBackend::failing(2, "private failure payload"));
        let tool = tool(&backend);

        let result = tool
            .execute(
                json!({
                    "action": "run_steps",
                    "steps": [
                        {"action": "type", "text": "first"},
                        {"action": "key", "key": "Enter"},
                        {"action": "left_click", "x": 1, "y": 2}
                    ]
                }),
                &ctx,
            )
            .await
            .unwrap();

        assert!(result.is_error);
        assert_eq!(result.metadata["completed"], 1);
        assert_eq!(result.metadata["of"], 3);
        assert_eq!(result.metadata["failed_step"], 2);
        assert_eq!(result.metadata["error_kind"], "backend");
        assert_eq!(result.metadata["steps"].as_array().unwrap().len(), 1);
        assert_eq!(backend.inputs(), vec!["type:first", "key:Enter"]);
        assert!(!result.output.contains("private failure payload"));
        assert!(
            !result
                .metadata
                .to_string()
                .contains("private failure payload")
        );
    }

    #[tokio::test]
    async fn existing_single_action_path_is_compatible_and_run_steps_is_exposed() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let backend = Arc::new(RecordingBackend::default());
        let tool = tool(&backend);

        let schema = tool.parameters_schema();
        let actions = schema["properties"]["action"]["enum"].as_array().unwrap();
        assert_eq!(actions.len(), 10);
        assert!(actions.contains(&json!("run_steps")));
        assert_eq!(schema["properties"]["steps"]["maxItems"], MAX_BATCH_STEPS);
        assert_eq!(schema["properties"]["steps"]["minItems"], 1);

        let single = tool
            .execute(json!({"action": "mouse_move", "x": 7, "y": 8}), &ctx)
            .await
            .unwrap();
        assert!(!single.is_error);
        assert_eq!(
            single.metadata,
            json!({"action": "mouse_move", "x": 7.0, "y": 8.0})
        );

        let batch = tool
            .execute(
                json!({
                    "action": "run_steps",
                    "steps": [
                        {"action": "type", "text": "hello"},
                        {"action": "key", "key": "Enter"},
                        {"action": "left_click", "x": 10, "y": 20}
                    ]
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert!(!batch.is_error);
        assert_eq!(batch.metadata["action"], "run_steps");
        assert_eq!(batch.metadata["ok"], true);
        assert_eq!(batch.metadata["completed"], 3);
        assert_eq!(batch.metadata["steps"].as_array().unwrap().len(), 3);
        let inputs = backend.inputs();
        assert_eq!(inputs.len(), 4);
        assert!(inputs[0].starts_with("move:"));
        assert_eq!(&inputs[1..], ["type:hello", "key:Enter", "click:1"]);
    }

    #[tokio::test]
    async fn single_action_verdict_does_not_leak_into_first_batch_step() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        // The first queued verdict is drained by the single action itself; the
        // second must be drained at the start of run_steps so neither reaches
        // step 1.
        let backend = Arc::new(RecordingBackend::with_verdicts([
            StepVerdict::SuspectedNoop,
            StepVerdict::SuspectedNoop,
        ]));
        let tool = tool(&backend);

        let single = tool
            .execute(json!({"action": "left_click", "x": 1, "y": 2}), &ctx)
            .await
            .unwrap();
        assert!(!single.is_error);
        assert_eq!(backend.inputs(), vec!["click:1"]);

        let result = tool
            .execute(
                json!({
                    "action": "run_steps",
                    "steps": [
                        {"action": "type", "text": "first"},
                        {"action": "key", "key": "Enter"}
                    ]
                }),
                &ctx,
            )
            .await
            .unwrap();

        assert!(!result.is_error);
        assert_eq!(result.metadata["ok"], true);
        assert_eq!(result.metadata["completed"], 2);
        assert_eq!(backend.inputs(), vec!["click:1", "type:first", "key:Enter"]);
    }

    #[tokio::test]
    async fn run_steps_checks_the_lease_fence_exactly_once_per_step() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let backend = Arc::new(RecordingBackend::default());
        let fence = Arc::new(CountingFence {
            checks: AtomicUsize::new(0),
            allow: usize::MAX,
        });
        let tool =
            ComputerUseTool::new(Arc::clone(&backend) as Arc<dyn DesktopBackend>, viewport())
                .with_lease_fence(Arc::clone(&fence) as Arc<dyn LeaseFence>);

        let result = tool
            .execute(
                json!({
                    "action": "run_steps",
                    "steps": [
                        {"action": "type", "text": "first"},
                        {"action": "key", "key": "Enter"},
                        {"action": "left_click", "x": 1, "y": 2}
                    ]
                }),
                &ctx,
            )
            .await
            .unwrap();

        assert!(!result.is_error);
        assert_eq!(result.metadata["completed"], 3);
        assert_eq!(fence.checks.load(Ordering::SeqCst), 3);
        assert_eq!(backend.inputs(), vec!["type:first", "key:Enter", "click:1"]);
    }

    #[tokio::test]
    async fn mid_batch_takeover_through_the_tool_propagates_the_abort_intact() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let backend = Arc::new(RecordingBackend::default());
        let fence = Arc::new(CountingFence {
            checks: AtomicUsize::new(0),
            allow: 1,
        });
        let tool =
            ComputerUseTool::new(Arc::clone(&backend) as Arc<dyn DesktopBackend>, viewport())
                .with_lease_fence(Arc::clone(&fence) as Arc<dyn LeaseFence>);

        let error = tool
            .execute(
                json!({
                    "action": "run_steps",
                    "steps": [
                        {"action": "type", "text": "first"},
                        {"action": "key", "key": "Enter"},
                        {"action": "left_click", "x": 1, "y": 2}
                    ]
                }),
                &ctx,
            )
            .await
            .unwrap_err();

        assert!(matches!(error, HermesError::Cancelled(_)), "{error}");
        let message = error.to_string();
        assert!(message.contains("human took control after 1 completed step(s)"));
        assert!(message.contains("do not replay the sequence."));
        assert_eq!(backend.inputs(), vec!["type:first"]);
        assert_eq!(fence.checks.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn type_and_key_step_validation_matches_single_action_validation() {
        for key in [
            "Enter",
            "Space",
            "ArrowLeft",
            "a",
            "5",
            "é",
            " a ",
            "Enter\n",
        ] {
            let step = BatchStep {
                key: Some(key.to_owned()),
                ..BatchStep::new(StepAction::Key)
            };
            assert_eq!(
                StepBatch::from_steps(vec![step], viewport()).is_ok(),
                required_key(key).is_ok(),
                "key {key:?} must preflight exactly like a single action"
            );
        }
        for key in ["", " ", "ab", "Ctrl+L", "\u{7}", "EnterEnter"] {
            let step = BatchStep {
                key: Some(key.to_owned()),
                ..BatchStep::new(StepAction::Key)
            };
            assert_eq!(
                StepBatch::from_steps(vec![step], viewport()).is_err(),
                required_key(key).is_err(),
                "key {key:?} must be rejected by preflight exactly like a single action"
            );
        }

        for text in ["payload", " ", "  padded  ", "multi word text", "hé"] {
            let step = BatchStep {
                text: Some(text.to_owned()),
                ..BatchStep::new(StepAction::Type)
            };
            assert_eq!(
                StepBatch::from_steps(vec![step], viewport()).is_ok(),
                required_text_value(text, "text", MAX_DOM_SNAPSHOT_CHARS).is_ok(),
                "text {text:?} must preflight exactly like a single action"
            );
        }

        let oversized = "x".repeat(MAX_DOM_SNAPSHOT_CHARS + 1);
        let rejected_by_single_action =
            required_text_value(&oversized, "text", MAX_DOM_SNAPSHOT_CHARS).is_err();
        let step = BatchStep {
            text: Some(oversized),
            ..BatchStep::new(StepAction::Type)
        };
        assert_eq!(
            StepBatch::from_steps(vec![step], viewport()).is_err(),
            rejected_by_single_action,
            "oversized text must be rejected by preflight exactly like a single action"
        );

        let empty = BatchStep {
            text: Some(String::new()),
            ..BatchStep::new(StepAction::Type)
        };
        assert_eq!(
            StepBatch::from_steps(vec![empty], viewport()).is_err(),
            required_text_value("", "text", MAX_DOM_SNAPSHOT_CHARS).is_err(),
            "empty text must be rejected by preflight exactly like a single action"
        );
    }

    #[tokio::test]
    async fn padded_key_step_and_single_action_accept_the_same_keys() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let backend = Arc::new(RecordingBackend::default());
        let tool = tool(&backend);

        // The single-action path trims this key to "Enter" before dispatch...
        let single = tool
            .execute(json!({"action": "key", "key": "Enter\n"}), &ctx)
            .await
            .unwrap();
        assert!(!single.is_error);
        assert_eq!(backend.inputs(), vec!["key:Enter"]);

        // ...so the identical batch step must pass preflight and dispatch too.
        let result = tool
            .execute(
                json!({
                    "action": "run_steps",
                    "steps": [{"action": "key", "key": "Enter\n"}]
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert!(!result.is_error);
        assert_eq!(result.metadata["completed"], 1);
        assert_eq!(backend.inputs(), vec!["key:Enter", "key:Enter"]);
    }
}
