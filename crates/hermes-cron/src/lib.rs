//! Zero-external-cron-dependency schedule parsing and persistent job execution
//! for the Hermes Agent Rust workspace.

#![forbid(unsafe_code)]

pub mod delivery;
pub mod expr;
pub mod natural;
pub mod scheduler;

pub use delivery::{
    DEFAULT_MAX_ATTEMPTS, DeliveryFuture, DeliveryItem, DeliveryOutcome, DeliveryQueue,
    DeliverySink, DeliveryStatusSummary, FAILURE_METADATA_HEADROOM_BYTES, FlushReport,
    MAX_DEAD_LETTERS, MAX_DELIVERY_ATTEMPTS, MAX_DELIVERY_FILE_BYTES, MAX_DELIVERY_PAYLOAD_BYTES,
    MAX_ENQUEUE_SNAPSHOT_BYTES, MAX_PENDING_DELIVERIES,
};
pub use expr::CronExpr;
pub use natural::parse_schedule_input;
pub use scheduler::{
    CronScheduler, CronSpreadConfig, DEFAULT_JOB_TIMEOUT, JobDispatchResult, JobExecutor,
    JobFuture, MAX_CRON_SPREAD_SECS, MissedRunPolicy, cron_spread_offset_secs, effective_due_at,
    validate_cron_spread_secs,
};

/// Crate version string.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use hermes_storage::{CronJobRecord, StateStore};
    use time::{Date, Month, OffsetDateTime, Time};

    use super::*;

    fn utc(year: i32, month: u8, day: u8, hour: u8, minute: u8) -> OffsetDateTime {
        OffsetDateTime::new_utc(
            Date::from_calendar_date(year, Month::try_from(month).unwrap(), day).unwrap(),
            Time::from_hms(hour, minute, 0).unwrap(),
        )
    }

    #[tokio::test]
    async fn tick_once_records_malformed_job_and_runs_healthy_jobs() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = CronScheduler::new(store.clone(), 2, MissedRunPolicy::RunOnce).unwrap();
        let now = utc(2026, 12, 12, 10, 0);
        let mut healthy = scheduler
            .create_job("healthy", "* * * * *", "do useful work", "test", None)
            .unwrap();
        healthy.next_run_at = Some(now);
        store.upsert_cron_job(&healthy).unwrap();
        let malformed = CronJobRecord {
            id: "malformed".to_owned(),
            name: "malformed".to_owned(),
            schedule: "99 99 * * *".to_owned(),
            prompt: "must not run".to_owned(),
            platform: "test".to_owned(),
            target: None,
            enabled: true,
            next_run_at: Some(now),
            last_run_at: None,
            last_status: None,
            created_at: now,
        };
        store.upsert_cron_job(&malformed).unwrap();

        let calls = Arc::new(AtomicUsize::new(0));
        let observed = calls.clone();
        let executor = move |job: CronJobRecord| -> JobFuture<'static> {
            observed.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move {
                Ok(JobDispatchResult {
                    ok: true,
                    summary: format!("ran {}", job.id),
                })
            })
        };
        let runs = scheduler.tick_once(now, &executor).await.unwrap();

        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(runs.len(), 2);
        assert!(
            runs.iter()
                .any(|run| run.job_id == healthy.id && run.status == "success")
        );
        let failed = runs.iter().find(|run| run.job_id == malformed.id).unwrap();
        assert_eq!(failed.status, "failed");
        assert!(failed.summary.contains("invalid stored cron schedule"));
        assert_eq!(store.list_cron_runs(&malformed.id, 10).unwrap().len(), 1);
        assert_eq!(store.list_cron_runs(&healthy.id, 10).unwrap().len(), 1);

        let updated_malformed = store.get_cron_job(&malformed.id).unwrap().unwrap();
        assert_eq!(updated_malformed.next_run_at, None);
        assert_eq!(updated_malformed.last_run_at, Some(now));
        assert_eq!(updated_malformed.last_status.as_deref(), Some("failed"));
        let updated_healthy = store.get_cron_job(&healthy.id).unwrap().unwrap();
        assert!(updated_healthy.next_run_at > Some(now));
        assert_eq!(updated_healthy.last_status.as_deref(), Some("success"));
    }
}
