//! Cron expression parsing, matching, and forward occurrence search.

use std::fmt;
use std::str::FromStr;

use chrono::{DateTime, Datelike, Duration, Months, TimeZone, Timelike, Utc};
use hermes_core::{HermesError, HermesResult};
use thiserror::Error;

#[derive(Debug, Error)]
#[error("{0}")]
struct CronValidationError(String);

/// Maximum number of occurrences returned by [`CronExpr::preview_next`].
pub const MAX_CRON_PREVIEW_COUNT: usize = 1024;

/// Maximum byte length of a cron expression.
pub const MAX_CRON_EXPR_BYTES: usize = 1024;

/// A parsed UTC cron expression.
///
/// Five-field expressions use the order `minute hour day-of-month month
/// day-of-week`. Day-of-week values run from `0` through `7`, where both `0`
/// and `7` denote Sunday. The accepted `every Nm`, `every Nh`, and `every Nd`
/// forms represent fixed elapsed-time intervals anchored to the Unix epoch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CronExpr {
    source: String,
    schedule: Schedule,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Schedule {
    Fields(CronFields),
    Interval { minutes: i64 },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CronFields {
    minutes: CronField,
    hours: CronField,
    days_of_month: CronField,
    months: CronField,
    days_of_week: CronField,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CronField {
    values: u64,
    wildcard: bool,
}

impl CronField {
    fn contains(&self, value: u32) -> bool {
        value < 64 && self.values & (1_u64 << value) != 0
    }
}

impl CronExpr {
    /// Parse a five-field cron expression, a supported `@` macro, or a fixed
    /// interval shorthand.
    ///
    /// All syntax and range failures are returned as
    /// [`HermesError::Validation`].
    pub fn parse(input: &str) -> HermesResult<Self> {
        if input.len() > MAX_CRON_EXPR_BYTES {
            return Err(validation(format!(
                "cron expression exceeds maximum length of {MAX_CRON_EXPR_BYTES} bytes"
            )));
        }
        let source = input.trim();
        if source.is_empty() {
            return Err(validation("cron expression must not be empty"));
        }

        if let Some(minutes) = parse_interval(source)? {
            return Ok(Self {
                source: source.to_ascii_lowercase(),
                schedule: Schedule::Interval { minutes },
            });
        }

        let expanded = expand_macro(source);
        let fields = expanded.split_whitespace().collect::<Vec<_>>();
        if fields.len() != 5 {
            return Err(validation(format!(
                "cron expression must contain exactly 5 fields, got {}",
                fields.len()
            )));
        }

        let schedule = CronFields {
            minutes: parse_field(fields[0], FieldKind::Minute)?,
            hours: parse_field(fields[1], FieldKind::Hour)?,
            days_of_month: parse_field(fields[2], FieldKind::DayOfMonth)?,
            months: parse_field(fields[3], FieldKind::Month)?,
            days_of_week: parse_field(fields[4], FieldKind::DayOfWeek)?,
        };

        Ok(Self {
            source: fields.join(" "),
            schedule: Schedule::Fields(schedule),
        })
    }

    /// Return the normalized expression, with macros expanded and whitespace
    /// collapsed. Interval shorthands are returned in lowercase.
    pub fn as_str(&self) -> &str {
        &self.source
    }

    /// Test whether `dt` falls in a matching UTC minute.
    ///
    /// Seconds and subsecond precision are ignored because cron expressions
    /// have minute resolution.
    pub fn matches(&self, dt: DateTime<Utc>) -> bool {
        match &self.schedule {
            Schedule::Fields(fields) => {
                fields.minutes.contains(dt.minute())
                    && fields.hours.contains(dt.hour())
                    && fields.months.contains(dt.month())
                    && day_matches(fields, dt)
            }
            Schedule::Interval { minutes } => {
                dt.timestamp().div_euclid(60).rem_euclid(*minutes) == 0
            }
        }
    }

    /// Find the first occurrence strictly after `after` in UTC.
    ///
    /// The search is minute-aligned and bounded to 96 months. Impossible
    /// dates, occurrences beyond the bound, and chrono's representable range
    /// produce `None`.
    pub fn next_after(&self, after: DateTime<Utc>) -> Option<DateTime<Utc>> {
        let limit = after.checked_add_months(Months::new(96))?;
        let mut candidate = start_of_next_minute(after)?;

        match &self.schedule {
            Schedule::Interval { minutes } => {
                let epoch_minutes = candidate.timestamp().div_euclid(60);
                let elapsed = epoch_minutes.rem_euclid(*minutes);
                let delta = (*minutes - elapsed).rem_euclid(*minutes);
                candidate = candidate.checked_add_signed(Duration::try_minutes(delta)?)?;
                (candidate <= limit).then_some(candidate)
            }
            Schedule::Fields(fields) => {
                while candidate <= limit {
                    if !fields.months.contains(candidate.month()) {
                        candidate = start_of_next_month(candidate)?;
                        continue;
                    }
                    if !day_matches(fields, candidate) {
                        candidate = start_of_next_day(candidate)?;
                        continue;
                    }
                    if !fields.hours.contains(candidate.hour()) {
                        candidate = next_allowed_hour(candidate, &fields.hours)?;
                        continue;
                    }
                    if !fields.minutes.contains(candidate.minute()) {
                        candidate = next_allowed_minute(candidate, &fields.minutes)?;
                        continue;
                    }
                    return Some(candidate);
                }
                None
            }
        }
    }

    /// Collect successive occurrences strictly after `from`, up to the
    /// smaller of `count` and [`MAX_CRON_PREVIEW_COUNT`].
    pub fn preview_next(&self, from: DateTime<Utc>, count: usize) -> Vec<DateTime<Utc>> {
        let bounded = count.min(MAX_CRON_PREVIEW_COUNT);
        let mut occurrences = Vec::with_capacity(bounded);
        let mut cursor = from;
        while occurrences.len() < bounded {
            let Some(next) = self.next_after(cursor) else {
                break;
            };
            occurrences.push(next);
            cursor = next;
        }
        occurrences
    }
}

impl FromStr for CronExpr {
    type Err = HermesError;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        Self::parse(input)
    }
}

impl fmt::Display for CronExpr {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[derive(Clone, Copy)]
enum FieldKind {
    Minute,
    Hour,
    DayOfMonth,
    Month,
    DayOfWeek,
}

impl FieldKind {
    fn label(self) -> &'static str {
        match self {
            Self::Minute => "minute",
            Self::Hour => "hour",
            Self::DayOfMonth => "day-of-month",
            Self::Month => "month",
            Self::DayOfWeek => "day-of-week",
        }
    }

    fn bounds(self) -> (u32, u32) {
        match self {
            Self::Minute => (0, 59),
            Self::Hour => (0, 23),
            Self::DayOfMonth => (1, 31),
            Self::Month => (1, 12),
            Self::DayOfWeek => (0, 7),
        }
    }
}

fn parse_field(input: &str, kind: FieldKind) -> HermesResult<CronField> {
    if input.is_empty() {
        return Err(field_error(kind, input, "field must not be empty"));
    }

    let (minimum, maximum) = kind.bounds();
    let mut values = 0_u64;
    for item in input.split(',') {
        if item.is_empty() {
            return Err(field_error(
                kind,
                input,
                "comma lists cannot contain empty items",
            ));
        }

        let mut step_parts = item.split('/');
        let base = step_parts.next().unwrap_or_default();
        let step = match (step_parts.next(), step_parts.next()) {
            (None, None) => 1,
            (Some(raw_step), None) => parse_number(raw_step, kind, input)?,
            _ => {
                return Err(field_error(
                    kind,
                    input,
                    "an item may contain at most one step separator",
                ));
            }
        };
        if step == 0 {
            return Err(field_error(kind, input, "step must be greater than zero"));
        }

        let (start, end) = if base == "*" {
            (minimum, maximum)
        } else if base.contains('-') {
            let mut range_parts = base.split('-');
            let raw_start = range_parts.next().unwrap_or_default();
            let raw_end = range_parts.next().unwrap_or_default();
            if range_parts.next().is_some() || raw_start.is_empty() || raw_end.is_empty() {
                return Err(field_error(kind, input, "invalid range"));
            }
            let start = parse_number(raw_start, kind, input)?;
            let end = parse_number(raw_end, kind, input)?;
            if start > end {
                return Err(field_error(
                    kind,
                    input,
                    "range start must not exceed its end",
                ));
            }
            (start, end)
        } else {
            let start = parse_number(base, kind, input)?;
            let end = if item.contains('/') { maximum } else { start };
            (start, end)
        };

        if start < minimum || end > maximum {
            return Err(field_error(
                kind,
                input,
                format!("values must be within {minimum}..={maximum}"),
            ));
        }

        let mut value = start;
        while value <= end {
            let normalized = if matches!(kind, FieldKind::DayOfWeek) && value == 7 {
                0
            } else {
                value
            };
            values |= 1_u64 << normalized;
            let Some(next) = value.checked_add(step) else {
                break;
            };
            if next <= value {
                break;
            }
            value = next;
        }
    }

    Ok(CronField {
        values,
        wildcard: input == "*",
    })
}

fn parse_number(input: &str, kind: FieldKind, whole_field: &str) -> HermesResult<u32> {
    if input.is_empty() || !input.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(field_error(
            kind,
            whole_field,
            format!(
                "'{}' is not an unsigned integer",
                sanitize_field_for_error(input)
            ),
        ));
    }
    input.parse::<u32>().map_err(|_| {
        field_error(
            kind,
            whole_field,
            format!(
                "'{}' is not a representable unsigned integer",
                sanitize_field_for_error(input)
            ),
        )
    })
}

fn expand_macro(input: &str) -> String {
    match input.trim().to_ascii_lowercase().as_str() {
        "@hourly" => "0 * * * *".to_owned(),
        "@daily" | "@midnight" => "0 0 * * *".to_owned(),
        "@weekly" => "0 0 * * 0".to_owned(),
        "@monthly" => "0 0 1 * *".to_owned(),
        "@yearly" | "@annually" => "0 0 1 1 *".to_owned(),
        _ => input.trim().to_owned(),
    }
}

fn parse_interval(input: &str) -> HermesResult<Option<i64>> {
    let normalized = input.trim().to_ascii_lowercase();
    let tokens = normalized.split_whitespace().collect::<Vec<_>>();
    if tokens.len() != 2 || tokens[0] != "every" {
        return Ok(None);
    }

    let value = tokens[1];
    let (number, unit) = value.split_at(
        value
            .find(|character: char| !character.is_ascii_digit())
            .unwrap_or(value.len()),
    );
    let multiplier = match unit {
        "m" | "min" | "mins" | "minute" | "minutes" => 1_i64,
        "h" | "hr" | "hrs" | "hour" | "hours" => 60_i64,
        "d" | "day" | "days" => 1_440_i64,
        _ => return Ok(None),
    };
    if number.is_empty() {
        return Err(validation(format!(
            "invalid interval '{}': missing positive number",
            sanitize_field_for_error(input)
        )));
    }
    let amount = number.parse::<i64>().map_err(|_| {
        validation(format!(
            "invalid interval '{}': interval is too large",
            sanitize_field_for_error(input)
        ))
    })?;
    if amount <= 0 {
        return Err(validation(format!(
            "invalid interval '{}': interval must be greater than zero",
            sanitize_field_for_error(input)
        )));
    }
    let minutes = amount.checked_mul(multiplier).ok_or_else(|| {
        validation(format!(
            "invalid interval '{}': interval is too large",
            sanitize_field_for_error(input)
        ))
    })?;
    Ok(Some(minutes))
}

fn day_matches(fields: &CronFields, dt: DateTime<Utc>) -> bool {
    let day_of_month = fields.days_of_month.contains(dt.day());
    let day_of_week = fields
        .days_of_week
        .contains(dt.weekday().num_days_from_sunday());

    match (fields.days_of_month.wildcard, fields.days_of_week.wildcard) {
        (true, true) => true,
        (true, false) => day_of_week,
        (false, true) => day_of_month,
        (false, false) => day_of_month || day_of_week,
    }
}

fn start_of_next_minute(dt: DateTime<Utc>) -> Option<DateTime<Utc>> {
    dt.with_second(0)?
        .with_nanosecond(0)?
        .checked_add_signed(Duration::minutes(1))
}

fn start_of_next_month(dt: DateTime<Utc>) -> Option<DateTime<Utc>> {
    let (year, month) = if dt.month() == 12 {
        (dt.year().checked_add(1)?, 1)
    } else {
        (dt.year(), dt.month() + 1)
    };
    Utc.with_ymd_and_hms(year, month, 1, 0, 0, 0).single()
}

fn start_of_next_day(dt: DateTime<Utc>) -> Option<DateTime<Utc>> {
    Some(dt.date_naive().succ_opt()?.and_hms_opt(0, 0, 0)?.and_utc())
}

fn start_of_next_hour(dt: DateTime<Utc>) -> Option<DateTime<Utc>> {
    dt.with_minute(0)?
        .with_second(0)?
        .with_nanosecond(0)?
        .checked_add_signed(Duration::hours(1))
}

fn next_allowed_hour(dt: DateTime<Utc>, hours: &CronField) -> Option<DateTime<Utc>> {
    for hour in (dt.hour() + 1)..=23 {
        if hours.contains(hour) {
            return Some(dt.date_naive().and_hms_opt(hour, 0, 0)?.and_utc());
        }
    }
    start_of_next_day(dt)
}

fn next_allowed_minute(dt: DateTime<Utc>, minutes: &CronField) -> Option<DateTime<Utc>> {
    for minute in (dt.minute() + 1)..=59 {
        if minutes.contains(minute) {
            return Some(dt.date_naive().and_hms_opt(dt.hour(), minute, 0)?.and_utc());
        }
    }
    start_of_next_hour(dt)
}

fn field_error(kind: FieldKind, value: &str, reason: impl Into<String>) -> HermesError {
    validation(format!(
        "invalid {} field '{}': {}",
        kind.label(),
        sanitize_field_for_error(value),
        reason.into()
    ))
}

pub(crate) fn sanitize_field_for_error(value: &str) -> String {
    let mut sanitized = String::with_capacity(value.len().min(64));
    for character in value.chars() {
        if character.is_control() {
            continue;
        }
        if sanitized.len() + character.len_utf8() > 64 {
            break;
        }
        sanitized.push(character);
    }
    sanitized
}

fn validation(message: impl Into<String>) -> HermesError {
    HermesError::Validation(CronValidationError(message.into()).to_string())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use chrono::NaiveDate;

    fn utc(year: i32, month: u32, day: u32, hour: u32, minute: u32) -> DateTime<Utc> {
        NaiveDate::from_ymd_opt(year, month, day)
            .unwrap()
            .and_hms_opt(hour, minute, 0)
            .unwrap()
            .and_utc()
    }

    #[test]
    fn parses_and_matches_five_field_expression() {
        let expression = CronExpr::parse("*/15 9-17 * * 1-5").unwrap();
        assert!(expression.matches(utc(2026, 12, 11, 9, 30)));
        assert!(!expression.matches(utc(2026, 12, 11, 9, 31)));
        assert!(!expression.matches(utc(2026, 12, 12, 9, 30)));
    }

    #[test]
    fn expands_all_supported_macros() {
        let cases = [
            ("@hourly", "0 * * * *"),
            ("@daily", "0 0 * * *"),
            ("@midnight", "0 0 * * *"),
            ("@weekly", "0 0 * * 0"),
            ("@monthly", "0 0 1 * *"),
            ("@yearly", "0 0 1 1 *"),
            ("@annually", "0 0 1 1 *"),
        ];
        for (source, expanded) in cases {
            assert_eq!(CronExpr::parse(source).unwrap().as_str(), expanded);
        }
    }

    #[test]
    fn supports_ranges_ranged_steps_and_lists() {
        let expression = CronExpr::parse("1,15,30 1-10/2 * * *").unwrap();
        assert!(expression.matches(utc(2026, 1, 1, 3, 15)));
        assert!(expression.matches(utc(2026, 1, 1, 9, 30)));
        assert!(!expression.matches(utc(2026, 1, 1, 4, 15)));
        assert!(!expression.matches(utc(2026, 1, 1, 3, 16)));
    }

    #[test]
    fn sunday_zero_and_seven_are_equivalent() {
        let sunday = utc(2026, 12, 13, 0, 0);
        let monday = utc(2026, 12, 14, 0, 0);
        let zero = CronExpr::parse("0 0 * * 0").unwrap();
        let seven = CronExpr::parse("0 0 * * 7").unwrap();
        assert!(zero.matches(sunday));
        assert!(seven.matches(sunday));
        assert!(!seven.matches(monday));
        assert_eq!(zero.next_after(monday), seven.next_after(monday));
    }

    #[test]
    fn finds_leap_day_without_minute_by_minute_search() {
        let expression = CronExpr::parse("30 8 29 2 *").unwrap();
        let next = expression.next_after(utc(2023, 3, 1, 0, 0)).unwrap();
        assert_eq!(next, utc(2024, 2, 29, 8, 30));
        assert!(expression.matches(next));
    }

    #[test]
    fn next_occurrence_is_strict_and_minute_aligned() {
        let expression = CronExpr::parse("* * * * *").unwrap();
        let after = utc(2026, 1, 1, 12, 0) + Duration::seconds(30);
        assert_eq!(expression.next_after(after), Some(utc(2026, 1, 1, 12, 1)));
        assert_eq!(
            expression.next_after(utc(2026, 1, 1, 12, 0)),
            Some(utc(2026, 1, 1, 12, 1))
        );
    }

    #[test]
    fn fixed_interval_shorthands_cross_cron_boundaries() {
        let every_five = CronExpr::parse("every 5m").unwrap();
        let every_two_hours = CronExpr::parse("every 2h").unwrap();
        let every_day = CronExpr::parse("every 1d").unwrap();
        assert_eq!(
            every_five.next_after(utc(2026, 1, 1, 0, 3)),
            Some(utc(2026, 1, 1, 0, 5))
        );
        assert_eq!(
            every_two_hours.next_after(utc(2026, 1, 1, 1, 0)),
            Some(utc(2026, 1, 1, 2, 0))
        );
        assert_eq!(
            every_day.next_after(utc(2026, 1, 1, 0, 0)),
            Some(utc(2026, 1, 2, 0, 0))
        );
    }

    #[test]
    fn preview_returns_successive_occurrences() {
        let expression = CronExpr::parse("*/20 * * * *").unwrap();
        assert_eq!(
            expression.preview_next(utc(2026, 1, 1, 0, 0), 3),
            vec![
                utc(2026, 1, 1, 0, 20),
                utc(2026, 1, 1, 0, 40),
                utc(2026, 1, 1, 1, 0),
            ]
        );
        assert_eq!(expression.preview_next(utc(2026, 1, 1, 0, 0), 0).len(), 0);
    }

    #[test]
    fn restricted_day_of_month_and_weekday_use_standard_or_semantics() {
        let expression = CronExpr::parse("0 0 15 * 1").unwrap();
        assert!(expression.matches(utc(2026, 12, 14, 0, 0)));
        assert!(expression.matches(utc(2026, 12, 15, 0, 0)));
        assert!(!expression.matches(utc(2026, 12, 16, 0, 0)));
    }

    #[test]
    fn rejects_invalid_expressions_as_validation_errors() {
        let invalid = [
            "",
            "* * * *",
            "* * * * * *",
            "60 * * * *",
            "* 24 * * *",
            "* * 0 * *",
            "* * * 13 *",
            "* * * * 8",
            "*/0 * * * *",
            "10-1 * * * *",
            "1,,2 * * * *",
            "@reboot",
            "every 0m",
        ];
        for source in invalid {
            let error = CronExpr::parse(source).unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "unexpected error for {source}: {error}"
            );
        }
    }

    #[test]
    fn preview_clamps_unbounded_count_for_impossible_schedule() {
        let expression = CronExpr::parse("0 0 31 2 *").unwrap();
        let occurrences = expression.preview_next(utc(2026, 1, 1, 0, 0), usize::MAX);
        assert_eq!(occurrences.len(), 0);
    }

    #[test]
    fn next_after_covers_non_leap_century_gap() {
        let expression = CronExpr::parse("0 0 29 2 *").unwrap();
        assert_eq!(
            expression.next_after(utc(2096, 3, 1, 0, 0)),
            Some(utc(2104, 2, 29, 0, 0))
        );
    }

    #[test]
    fn rejects_oversized_expression() {
        let oversized = "0".repeat(MAX_CRON_EXPR_BYTES + 1);
        let error = CronExpr::parse(&oversized).unwrap_err();
        assert!(
            matches!(&error, HermesError::Validation(message) if message.contains("maximum length")),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn invalid_field_echo_is_utf8_bounded_and_control_free() {
        let field = format!("\0\x1b{}", "é".repeat(40));
        let error = CronExpr::parse(&format!("{field} * * * *")).unwrap_err();
        let message = error.to_string();
        let echoed = message
            .split("invalid minute field '")
            .nth(1)
            .and_then(|rest| rest.split("':").next())
            .unwrap();
        assert_eq!(echoed.len(), 64);
        assert!(!message.chars().any(char::is_control));
    }

    #[test]
    fn invalid_interval_echo_is_bounded_and_control_free() {
        let input = format!("every\x0b{}m", "9".repeat(80));
        let error = CronExpr::parse(&input).unwrap_err();
        let message = error.to_string();
        let echoed = message
            .split("invalid interval '")
            .nth(1)
            .and_then(|rest| rest.split("':").next())
            .unwrap();
        assert_eq!(echoed.len(), 64);
        assert!(!message.chars().any(char::is_control));
    }
}
