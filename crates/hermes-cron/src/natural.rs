//! Translation of concise human schedule phrases into cron expressions.

use hermes_core::{HermesError, HermesResult};

use crate::CronExpr;
use crate::expr::{MAX_CRON_EXPR_BYTES, sanitize_field_for_error};

/// Translate a friendly schedule phrase into a canonical five-field cron
/// expression.
///
/// Valid five-field expressions and supported `@` macros are accepted as
/// well. Translation is case-insensitive and insensitive to repeated
/// whitespace. Times use 24-hour `HH:MM` notation.
pub fn parse_schedule_input(input: &str) -> HermesResult<String> {
    if input.len() > MAX_CRON_EXPR_BYTES {
        return Err(validation(format!(
            "schedule exceeds maximum length of {MAX_CRON_EXPR_BYTES} bytes"
        )));
    }
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(validation("schedule must not be empty"));
    }

    let normalized = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
    let lowercase = normalized.to_ascii_lowercase();
    let fields = lowercase.split_whitespace().collect::<Vec<_>>();

    if fields.len() == 5
        && let Ok(expression) = CronExpr::parse(&lowercase)
    {
        return Ok(expression.as_str().to_owned());
    }
    if lowercase.starts_with('@') {
        CronExpr::parse(&lowercase)?;
        return Ok(lowercase);
    }

    if fields.len() == 2
        && fields[0] == "every"
        && let Some(expression) = compact_interval(fields[1], &lowercase)?
    {
        return Ok(expression);
    }

    let expression = match fields.as_slice() {
        ["every", "minute"] => "* * * * *".to_owned(),
        ["every", "hour"] | ["hourly"] => "0 * * * *".to_owned(),
        ["every", "day"] | ["daily"] => "0 0 * * *".to_owned(),
        ["weekly"] => "0 0 * * 0".to_owned(),
        ["monthly"] => "0 0 1 * *".to_owned(),
        ["yearly" | "annually"] => "0 0 1 1 *".to_owned(),
        ["every", amount, unit] if is_minute_unit(unit) => minute_interval(amount, &lowercase)?,
        ["every", amount, unit] if is_hour_unit(unit) => hour_interval(amount, &lowercase)?,
        ["every", amount, unit] if is_day_unit(unit) => {
            if parse_positive(amount, &lowercase)? != 1 {
                return Err(validation(format!(
                    "multi-day interval '{}' cannot be represented exactly by five cron fields; use an external interval scheduler",
                    sanitize_field_for_error(&lowercase)
                )));
            }
            "0 0 * * *".to_owned()
        }
        ["daily", "at", time] | ["every", "day", "at", time] => daily_at(time)?,
        ["weekdays", "at", time] => {
            let (hour, minute) = parse_time(time, &lowercase)?;
            format!("{minute} {hour} * * 1-5")
        }
        ["weekends", "at", time] => {
            let (hour, minute) = parse_time(time, &lowercase)?;
            format!("{minute} {hour} * * 0,6")
        }
        ["weekly", "on", weekday, "at", time] => {
            let (hour, minute) = parse_time(time, &lowercase)?;
            let weekday = parse_weekday(weekday, &lowercase)?;
            format!("{minute} {hour} * * {weekday}")
        }
        ["weekly", "on", weekday] | ["every", weekday] if is_weekday(weekday) => {
            let weekday = parse_weekday(weekday, &lowercase)?;
            format!("0 0 * * {weekday}")
        }
        ["every", weekday, "at", time] if is_weekday(weekday) => {
            let (hour, minute) = parse_time(time, &lowercase)?;
            let weekday = parse_weekday(weekday, &lowercase)?;
            format!("{minute} {hour} * * {weekday}")
        }
        _ => {
            return Err(validation(format!(
                "unrecognized schedule '{}'; use a five-field cron expression or a supported friendly phrase",
                sanitize_field_for_error(trimmed)
            )));
        }
    };

    CronExpr::parse(&expression)?;
    Ok(expression)
}

fn compact_interval(value: &str, original: &str) -> HermesResult<Option<String>> {
    let split = value
        .find(|character: char| !character.is_ascii_digit())
        .unwrap_or(value.len());
    let (amount, unit) = value.split_at(split);
    if amount.is_empty() {
        return Ok(None);
    }
    if is_minute_unit(unit) {
        return minute_interval(amount, original).map(Some);
    }
    if is_hour_unit(unit) {
        return hour_interval(amount, original).map(Some);
    }
    if is_day_unit(unit) {
        if parse_positive(amount, original)? != 1 {
            return Err(validation(format!(
                "multi-day interval '{}' cannot be represented exactly by five cron fields",
                sanitize_field_for_error(original)
            )));
        }
        return Ok(Some("0 0 * * *".to_owned()));
    }
    Ok(None)
}

fn minute_interval(amount: &str, original: &str) -> HermesResult<String> {
    let minutes = parse_positive(amount, original)?;
    match minutes {
        1 => return Ok("* * * * *".to_owned()),
        2..=59 => return Ok(format!("*/{minutes} * * * *")),
        60 => return Ok("0 * * * *".to_owned()),
        _ => {}
    }
    Err(validation(format!(
        "minute interval in '{}' must be within 1..=60",
        sanitize_field_for_error(original)
    )))
}

fn hour_interval(amount: &str, original: &str) -> HermesResult<String> {
    let hours = parse_positive(amount, original)?;
    match hours {
        1 => return Ok("0 * * * *".to_owned()),
        2..=23 => return Ok(format!("0 */{hours} * * *")),
        24 => return Ok("0 0 * * *".to_owned()),
        _ => {}
    }
    Err(validation(format!(
        "hour interval in '{}' must be within 1..=24",
        sanitize_field_for_error(original)
    )))
}

fn daily_at(time: &str) -> HermesResult<String> {
    let (hour, minute) = parse_time(time, time)?;
    Ok(format!("{minute} {hour} * * *"))
}

fn parse_positive(input: &str, original: &str) -> HermesResult<u32> {
    if input.is_empty() || !input.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(validation(format!(
            "expected a positive integer in '{}', got '{}'",
            sanitize_field_for_error(original),
            sanitize_field_for_error(input)
        )));
    }
    let value = input.parse::<u32>().map_err(|_| {
        validation(format!(
            "interval in '{}' is too large to represent",
            sanitize_field_for_error(original)
        ))
    })?;
    if value == 0 {
        return Err(validation(format!(
            "interval in '{}' must be greater than zero",
            sanitize_field_for_error(original)
        )));
    }
    Ok(value)
}

fn parse_time(input: &str, original: &str) -> HermesResult<(u32, u32)> {
    let mut parts = input.split(':');
    let hour = parts.next().unwrap_or_default();
    let minute = parts.next().unwrap_or_default();
    if parts.next().is_some()
        || hour.is_empty()
        || minute.len() != 2
        || !hour.bytes().all(|byte| byte.is_ascii_digit())
        || !minute.bytes().all(|byte| byte.is_ascii_digit())
    {
        return Err(validation(format!(
            "invalid time '{}' in '{}'; expected HH:MM",
            sanitize_field_for_error(input),
            sanitize_field_for_error(original)
        )));
    }
    let hour = hour.parse::<u32>().map_err(|_| {
        validation(format!(
            "invalid hour '{}' in '{}'; expected 0..=23",
            sanitize_field_for_error(hour),
            sanitize_field_for_error(original)
        ))
    })?;
    let minute = minute.parse::<u32>().map_err(|_| {
        validation(format!(
            "invalid minute '{}' in '{}'; expected 0..=59",
            sanitize_field_for_error(minute),
            sanitize_field_for_error(original)
        ))
    })?;
    if hour > 23 || minute > 59 {
        return Err(validation(format!(
            "invalid time '{}' in '{}'; expected hour 0..=23 and minute 0..=59",
            sanitize_field_for_error(input),
            sanitize_field_for_error(original)
        )));
    }
    Ok((hour, minute))
}

fn parse_weekday(input: &str, original: &str) -> HermesResult<u32> {
    let value = match input {
        "sunday" | "sun" => 0,
        "monday" | "mon" => 1,
        "tuesday" | "tue" | "tues" => 2,
        "wednesday" | "wed" => 3,
        "thursday" | "thu" | "thur" | "thurs" => 4,
        "friday" | "fri" => 5,
        "saturday" | "sat" => 6,
        _ => {
            return Err(validation(format!(
                "invalid weekday '{}' in '{}'",
                sanitize_field_for_error(input),
                sanitize_field_for_error(original)
            )));
        }
    };
    Ok(value)
}

fn is_weekday(input: &str) -> bool {
    matches!(
        input,
        "sunday"
            | "sun"
            | "monday"
            | "mon"
            | "tuesday"
            | "tue"
            | "tues"
            | "wednesday"
            | "wed"
            | "thursday"
            | "thu"
            | "thur"
            | "thurs"
            | "friday"
            | "fri"
            | "saturday"
            | "sat"
    )
}

fn is_minute_unit(input: &str) -> bool {
    matches!(input, "m" | "min" | "mins" | "minute" | "minutes")
}

fn is_hour_unit(input: &str) -> bool {
    matches!(input, "h" | "hr" | "hrs" | "hour" | "hours")
}

fn is_day_unit(input: &str) -> bool {
    matches!(input, "d" | "day" | "days")
}

fn validation(message: impl Into<String>) -> HermesError {
    HermesError::Validation(message.into())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn translates_interval_phrases() {
        assert_eq!(
            parse_schedule_input("every 15 minutes").unwrap(),
            "*/15 * * * *"
        );
        assert_eq!(parse_schedule_input("every minute").unwrap(), "* * * * *");
        assert_eq!(parse_schedule_input("every hour").unwrap(), "0 * * * *");
        assert_eq!(
            parse_schedule_input("every 2 hours").unwrap(),
            "0 */2 * * *"
        );
    }

    #[test]
    fn translates_daily_and_weekday_phrases() {
        assert_eq!(
            parse_schedule_input("daily at 09:30").unwrap(),
            "30 9 * * *"
        );
        assert_eq!(
            parse_schedule_input("weekdays at 08:00").unwrap(),
            "0 8 * * 1-5"
        );
        assert_eq!(
            parse_schedule_input("weekends at 10:15").unwrap(),
            "15 10 * * 0,6"
        );
    }

    #[test]
    fn translates_named_weekly_schedules() {
        assert_eq!(
            parse_schedule_input("weekly on monday at 09:00").unwrap(),
            "0 9 * * 1"
        );
        assert_eq!(
            parse_schedule_input("Every Friday at 23:05").unwrap(),
            "5 23 * * 5"
        );
        assert_eq!(parse_schedule_input("every sun").unwrap(), "0 0 * * 0");
    }

    #[test]
    fn normalizes_compact_interval_shorthands() {
        assert_eq!(parse_schedule_input("every 5m").unwrap(), "*/5 * * * *");
        assert_eq!(parse_schedule_input("every 2h").unwrap(), "0 */2 * * *");
        assert_eq!(parse_schedule_input("every 1d").unwrap(), "0 0 * * *");
        assert_eq!(parse_schedule_input("every 1h").unwrap(), "0 * * * *");
        assert_eq!(parse_schedule_input("every 60m").unwrap(), "0 * * * *");
        assert_eq!(parse_schedule_input("every 24h").unwrap(), "0 0 * * *");
    }

    #[test]
    fn passes_through_valid_cron_and_macros() {
        assert_eq!(parse_schedule_input("  0 9 * * 1  ").unwrap(), "0 9 * * 1");
        assert_eq!(parse_schedule_input("@DAILY").unwrap(), "@daily");
        assert_eq!(parse_schedule_input("@annually").unwrap(), "@annually");
    }

    #[test]
    fn rejects_oversized_schedule_input() {
        let oversized = "x".repeat(MAX_CRON_EXPR_BYTES + 1);
        let error = parse_schedule_input(&oversized).unwrap_err();
        assert!(
            matches!(&error, HermesError::Validation(message) if message.contains("maximum length")),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn rejects_invalid_natural_schedules() {
        let invalid = [
            "",
            "sometimes",
            "every 0 minutes",
            "every 61 minutes",
            "every 25 hours",
            "every 2d",
            "daily at 24:00",
            "daily at 09:60",
            "daily at noon",
            "weekly on someday at 09:00",
            "@reboot",
            "61 * * * *",
        ];
        for input in invalid {
            assert!(
                matches!(parse_schedule_input(input), Err(HermesError::Validation(_))),
                "input unexpectedly accepted: {input}"
            );
        }
    }

    #[test]
    fn validation_error_echo_is_bounded_and_control_free() {
        let input = format!("sometimes\x1b{}", "x".repeat(100));
        let error = parse_schedule_input(&input).unwrap_err();
        let message = error.to_string();
        let echoed = message
            .split("unrecognized schedule '")
            .nth(1)
            .and_then(|rest| rest.split("'; use").next())
            .unwrap();
        assert_eq!(echoed.len(), 64);
        assert!(!message.chars().any(char::is_control));
    }
}
