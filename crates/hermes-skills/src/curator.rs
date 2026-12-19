//! Autonomous learning-loop curator.
//!
//! Hermes nudges itself to capture reusable workflows as skills. The curator
//! tracks how many turns passed since the last nudge and decides — from the
//! shape of the current turn — whether a learning nudge is warranted. Nudges
//! are delivered on the user/tool channel only; they never mutate the system
//! prompt, preserving prompt-cache stability.

/// Tuning knobs for the learning-loop nudge detector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LearningNudgeConfig {
    /// Minimum number of tool calls in a single turn for the turn to count as
    /// a workflow-heavy candidate worth capturing.
    pub min_tool_calls: usize,
    /// Minimum number of turns that must elapse between two nudges.
    pub min_turns_between_nudges: usize,
}

impl Default for LearningNudgeConfig {
    fn default() -> Self {
        Self {
            min_tool_calls: 6,
            min_turns_between_nudges: 10,
        }
    }
}

/// Learning-loop nudge state, tracking turn cadence across an agent session.
///
/// Each call to [`LearningCurator::should_nudge`] observes exactly one agent
/// turn. After acting on a nudge, the caller should invoke
/// [`LearningCurator::record_nudge`] to restart the cadence window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LearningCurator {
    config: LearningNudgeConfig,
    turns_since_nudge: usize,
}

impl LearningCurator {
    /// Construct a curator with an explicit configuration.
    #[must_use]
    pub fn new(config: LearningNudgeConfig) -> Self {
        Self {
            config,
            turns_since_nudge: 0,
        }
    }

    /// Number of turns observed since the last recorded nudge.
    #[must_use]
    pub fn turns_since_nudge(&self) -> usize {
        self.turns_since_nudge
    }

    /// Observe one agent turn and decide whether a learning nudge is warranted.
    ///
    /// A nudge is warranted when the turn was workflow-heavy (at least
    /// `min_tool_calls` tool calls) or involved an error recovery, and the
    /// cooldown window since the last nudge has elapsed. Each call counts as
    /// one observed turn.
    #[must_use]
    pub fn should_nudge(&mut self, tool_calls_in_turn: usize, had_error_recovery: bool) -> bool {
        self.turns_since_nudge = self.turns_since_nudge.saturating_add(1);
        let busy = tool_calls_in_turn >= self.config.min_tool_calls || had_error_recovery;
        let cooled = self.turns_since_nudge >= self.config.min_turns_between_nudges;
        busy && cooled
    }

    /// Record that a nudge was delivered; resets the cadence window.
    pub fn record_nudge(&mut self) {
        self.turns_since_nudge = 0;
    }

    /// Concise, system-safe nudge text to append to the user/tool channel.
    #[must_use]
    pub fn render_nudge_hint(&self) -> &'static str {
        "Learning hint: this turn ran a multi-step workflow or recovered from an error. \
If parts of it were repetitive or hard-won, consider capturing the procedure as a \
reusable skill so future turns can run it with a single slash invocation."
    }
}

impl Default for LearningCurator {
    fn default() -> Self {
        Self::new(LearningNudgeConfig::default())
    }
}
