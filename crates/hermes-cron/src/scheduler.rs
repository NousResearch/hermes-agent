//! Persistent cron scheduling with bounded asynchronous job dispatch.

use std::future::{Future, poll_fn};
use std::pin::Pin;
use std::sync::Arc;
use std::task::Poll;
use std::time::Duration;

use chrono::{DateTime, Utc};
use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::Redactor;
use hermes_storage::{CronJobRecord, CronRunRecord, StateStore};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::{Semaphore, watch};
use tokio::time::MissedTickBehavior;
use uuid::Uuid;

use crate::{CronExpr, parse_schedule_input};

/// Future returned by a [`JobExecutor`].
pub type JobFuture<'a> = Pin<Box<dyn Future<Output = HermesResult<JobDispatchResult>> + Send + 'a>>;

/// Result of executing a scheduled job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JobDispatchResult {
    /// Whether execution completed successfully.
    pub ok: bool,
    /// Human-readable execution output or failure detail.
    pub summary: String,
}

/// Asynchronous job execution interface used by [`CronScheduler`].
///
/// Implementations return a boxed future so the crate does not require an
/// async-trait dependency. The future may borrow the executor.
pub trait JobExecutor: Send + Sync {
    /// Execute `job` and return its dispatch outcome.
    ///
    /// Returning an error records a failed cron run; it does not bypass run
    /// history or prevent other due jobs from executing.
    fn execute(&self, job: CronJobRecord) -> JobFuture<'_>;
}

impl<F> JobExecutor for F
where
    F: Fn(CronJobRecord) -> JobFuture<'static> + Send + Sync,
{
    fn execute(&self, job: CronJobRecord) -> JobFuture<'_> {
        self(job)
    }
}

/// Policy for a job whose stored occurrence is followed by additional
/// occurrences that are also in the past.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MissedRunPolicy {
    /// Skip stale occurrences and advance to the first future occurrence.
    Skip,
    /// Execute one catch-up run, then advance to the first future occurrence.
    #[default]
    RunOnce,
}

/// Persistent cron scheduler with bounded concurrent dispatch.
pub struct CronScheduler {
    store: Arc<StateStore>,
    semaphore: Arc<Semaphore>,
    max_concurrency: usize,
    missed_run_policy: MissedRunPolicy,
    secrets: Option<SecretScope>,
}

#[derive(Debug, Error)]
enum SchedulerConfigError {
    #[error("max_concurrency must be greater than zero")]
    ZeroConcurrency,
    #[error("cron poll interval must be greater than zero")]
    ZeroPollInterval,
}

impl SchedulerConfigError {
    fn into_hermes(self) -> HermesError {
        HermesError::Validation(self.to_string())
    }
}

impl CronScheduler {
    /// Construct a scheduler backed by `store`.
    ///
    /// `max_concurrency` must be non-zero. The semaphore is shared by all due
    /// jobs dispatched by this scheduler.
    pub fn new(
        store: Arc<StateStore>,
        max_concurrency: usize,
        missed_run_policy: MissedRunPolicy,
    ) -> HermesResult<Self> {
        if max_concurrency == 0 {
            return Err(SchedulerConfigError::ZeroConcurrency.into_hermes());
        }
        Ok(Self {
            store,
            semaphore: Arc::new(Semaphore::new(max_concurrency)),
            max_concurrency,
            missed_run_policy,
            secrets: None,
        })
    }

    /// Add profile-scoped secrets used to redact every persisted run summary.
    pub fn with_secret_scope(mut self, secrets: SecretScope) -> Self {
        self.secrets = Some(secrets);
        self
    }

    /// Maximum number of jobs that may execute concurrently.
    pub fn max_concurrency(&self) -> usize {
        self.max_concurrency
    }

    /// Configured policy for stale occurrences.
    pub fn missed_run_policy(&self) -> MissedRunPolicy {
        self.missed_run_policy
    }

    /// Validate and persist a new enabled cron job.
    pub fn create_job(
        &self,
        name: &str,
        schedule: &str,
        prompt: &str,
        platform: &str,
        target: Option<String>,
    ) -> HermesResult<CronJobRecord> {
        if name.trim().is_empty() {
            return Err(HermesError::Validation(
                "cron job name must not be empty".to_owned(),
            ));
        }
        if prompt.trim().is_empty() {
            return Err(HermesError::Validation(
                "cron job prompt must not be empty".to_owned(),
            ));
        }
        if platform.trim().is_empty() {
            return Err(HermesError::Validation(
                "cron job platform must not be empty".to_owned(),
            ));
        }

        let schedule = parse_schedule_input(schedule)?;
        let expression = CronExpr::parse(&schedule)?;
        let now = Utc::now();
        let job = CronJobRecord {
            id: Uuid::new_v4().to_string(),
            name: name.trim().to_owned(),
            schedule,
            prompt: prompt.to_owned(),
            platform: platform.trim().to_owned(),
            target,
            enabled: true,
            next_run_at: expression.next_after(now),
            last_run_at: None,
            last_status: None,
            created_at: now,
        };
        self.store.upsert_cron_job(&job)?;
        Ok(job)
    }

    /// Pause or resume a job.
    ///
    /// Pausing clears `next_run_at`; resuming computes a fresh occurrence
    /// strictly after the current UTC time. Enabling an already enabled job
    /// leaves its existing schedule intact.
    pub fn set_enabled(&self, id: &str, enabled: bool) -> HermesResult<CronJobRecord> {
        let mut job = self.get_job(id)?;
        if job.enabled == enabled && (!enabled || job.next_run_at.is_some()) {
            return Ok(job);
        }

        job.enabled = enabled;
        if enabled {
            let expression = CronExpr::parse(&job.schedule)?;
            job.next_run_at = expression.next_after(Utc::now());
        } else {
            job.next_run_at = None;
        }
        self.store.upsert_cron_job(&job)?;
        Ok(job)
    }

    /// Delete a job, returning whether it existed.
    pub fn delete_job(&self, id: &str) -> HermesResult<bool> {
        self.store.delete_cron_job(id)
    }

    /// List all persisted jobs, including paused jobs.
    pub fn list_jobs(&self) -> HermesResult<Vec<CronJobRecord>> {
        self.store.list_cron_jobs()
    }

    /// Execute all enabled jobs whose `next_run_at` is at or before `now`.
    ///
    /// Dispatches run concurrently, bounded by the scheduler semaphore. A
    /// stale job with additional past occurrences is either skipped or run
    /// once according to [`MissedRunPolicy`]. Every dispatched job advances
    /// its next occurrence strictly beyond `now`, regardless of success. An
    /// unusable stored schedule records a failed run for only that job and
    /// does not prevent healthy due jobs from executing.
    pub async fn tick_once(
        &self,
        now: DateTime<Utc>,
        executor: &dyn JobExecutor,
    ) -> HermesResult<Vec<CronRunRecord>> {
        let jobs = self.store.list_cron_jobs()?;
        let mut executions: Vec<ExecutionFuture<'_>> = Vec::new();
        let mut failed_schedules = Vec::new();

        for job in jobs {
            let Some(scheduled_at) = job.next_run_at else {
                continue;
            };
            if !job.enabled || scheduled_at > now {
                continue;
            }

            let expression = match CronExpr::parse(&job.schedule) {
                Ok(expression) => expression,
                Err(error) => {
                    failed_schedules.push(self.record_schedule_failure(
                        job,
                        now,
                        &format!("invalid stored cron schedule: {error}"),
                    )?);
                    continue;
                }
            };
            let Some(next_run_at) = expression.next_after(now) else {
                failed_schedules.push(self.record_schedule_failure(
                    job,
                    now,
                    &format!("stored cron schedule has no occurrence after {now}"),
                )?);
                continue;
            };
            let Some(following) = expression.next_after(scheduled_at) else {
                failed_schedules.push(self.record_schedule_failure(
                    job,
                    now,
                    &format!("stored cron schedule has no occurrence after {scheduled_at}"),
                )?);
                continue;
            };
            let missed = following <= now;

            if missed && self.missed_run_policy == MissedRunPolicy::Skip {
                let mut skipped = job;
                skipped.next_run_at = Some(next_run_at);
                self.store.upsert_cron_job(&skipped)?;
                let event = serde_json::json!({
                    "event": "cron_run_skipped",
                    "job_id": &skipped.id,
                    "scheduled_at": scheduled_at,
                    "next_run_at": next_run_at,
                });
                tracing::info!(event = %event, "stale cron occurrence skipped");
                continue;
            }

            let semaphore = Arc::clone(&self.semaphore);
            executions.push(Box::pin(async move {
                let permit = semaphore.acquire_owned().await.map_err(|error| {
                    HermesError::Cancelled(format!(
                        "cron execution semaphore closed unexpectedly: {error}"
                    ))
                })?;
                let result = self
                    .execute_and_record(job, now, Some(next_run_at), executor)
                    .await;
                drop(permit);
                result
            }));
        }

        let mut runs = failed_schedules;
        runs.extend(
            join_all(executions)
                .await
                .into_iter()
                .collect::<HermesResult<Vec<_>>>()?,
        );
        Ok(runs)
    }

    /// Execute a job immediately, including when it is paused.
    ///
    /// A manual run updates execution metadata but preserves the periodic
    /// `next_run_at` value.
    pub async fn run_job_now(
        &self,
        id: &str,
        now: DateTime<Utc>,
        executor: &dyn JobExecutor,
    ) -> HermesResult<CronRunRecord> {
        let job = self.get_job(id)?;
        let permit = self.semaphore.acquire().await.map_err(|error| {
            HermesError::Cancelled(format!(
                "cron execution semaphore closed unexpectedly: {error}"
            ))
        })?;
        let next_run_at = job.next_run_at;
        let result = self
            .execute_and_record(job, now, next_run_at, executor)
            .await;
        drop(permit);
        result
    }

    /// Poll and dispatch jobs until `shutdown` becomes `true` or its sender is
    /// dropped.
    ///
    /// The polling interval must be non-zero. Tokio's own missed tick behavior
    /// is set to skip so delayed polls do not create a burst of immediate
    /// scheduler ticks.
    pub async fn run_loop(
        self: Arc<Self>,
        executor: Arc<dyn JobExecutor>,
        poll_interval: Duration,
        mut shutdown: watch::Receiver<bool>,
    ) -> HermesResult<()> {
        if poll_interval.is_zero() {
            return Err(SchedulerConfigError::ZeroPollInterval.into_hermes());
        }
        if *shutdown.borrow() {
            return Ok(());
        }

        let mut ticker = tokio::time::interval(poll_interval);
        ticker.set_missed_tick_behavior(MissedTickBehavior::Skip);
        tracing::info!(
            poll_interval_ms = %poll_interval.as_millis(),
            max_concurrency = self.max_concurrency,
            "cron scheduler started"
        );

        loop {
            tokio::select! {
                biased;
                changed = shutdown.changed() => {
                    if changed.is_err() || *shutdown.borrow() {
                        break;
                    }
                }
                _ = ticker.tick() => {
                    let runs = self.tick_once(Utc::now(), executor.as_ref()).await?;
                    if !runs.is_empty() {
                        tracing::debug!(run_count = runs.len(), "cron tick completed");
                    }
                }
            }
        }

        tracing::info!("cron scheduler stopped");
        Ok(())
    }

    fn get_job(&self, id: &str) -> HermesResult<CronJobRecord> {
        self.store
            .get_cron_job(id)?
            .ok_or_else(|| HermesError::NotFound(format!("cron job '{id}'")))
    }

    fn record_schedule_failure(
        &self,
        mut job: CronJobRecord,
        now: DateTime<Utc>,
        raw_summary: &str,
    ) -> HermesResult<CronRunRecord> {
        tracing::warn!(
            job_id = %job.id,
            job_name = %job.name,
            reason = %raw_summary,
            "cron job has an unusable stored schedule"
        );
        let summary = Redactor::redact_text(raw_summary, self.secrets.as_ref());
        let status = "failed".to_owned();
        let mut run = CronRunRecord {
            id: 0,
            job_id: job.id.clone(),
            started_at: now,
            finished_at: Some(now),
            status: status.clone(),
            summary,
        };
        run.id = self.store.record_cron_run(&run)?;

        job.next_run_at = None;
        job.last_run_at = Some(now);
        job.last_status = Some(status);
        self.store.upsert_cron_job(&job)?;
        Ok(run)
    }

    async fn execute_and_record(
        &self,
        mut job: CronJobRecord,
        now: DateTime<Utc>,
        next_run_at: Option<DateTime<Utc>>,
        executor: &dyn JobExecutor,
    ) -> HermesResult<CronRunRecord> {
        let started = serde_json::json!({
            "event": "cron_run_started",
            "job_id": &job.id,
            "job_name": &job.name,
            "platform": &job.platform,
            "target": &job.target,
            "started_at": now,
        });
        tracing::info!(event = %started, "cron job dispatch started");

        let dispatch_job = duplicate_job(&job);
        let (ok, raw_summary) = match executor.execute(dispatch_job).await {
            Ok(result) => (result.ok, result.summary),
            Err(error) => (false, error.to_string()),
        };
        let summary = Redactor::redact_text(&raw_summary, self.secrets.as_ref());
        let status = if ok { "success" } else { "failed" }.to_owned();

        let mut run = CronRunRecord {
            id: 0,
            job_id: job.id.clone(),
            started_at: now,
            finished_at: Some(now),
            status: status.clone(),
            summary: summary.clone(),
        };
        run.id = self.store.record_cron_run(&run)?;

        job.next_run_at = next_run_at;
        job.last_run_at = Some(now);
        job.last_status = Some(status);
        self.store.upsert_cron_job(&job)?;

        let finished = serde_json::json!({
            "event": "cron_run_finished",
            "run_id": run.id,
            "job_id": &run.job_id,
            "status": &run.status,
            "summary": &run.summary,
            "finished_at": run.finished_at,
        });
        tracing::info!(event = %finished, "cron job dispatch finished");
        Ok(run)
    }
}

type ExecutionFuture<'a> = Pin<Box<dyn Future<Output = HermesResult<CronRunRecord>> + Send + 'a>>;

async fn join_all<F>(futures: Vec<F>) -> Vec<F::Output>
where
    F: Future,
{
    let mut pending = futures
        .into_iter()
        .map(|future| Some(Box::pin(future)))
        .collect::<Vec<_>>();
    let mut completed = Vec::with_capacity(pending.len());

    let mut ordered = poll_fn(move |context| {
        let mut remaining = 0_usize;
        for (index, slot) in pending.iter_mut().enumerate() {
            let Some(future) = slot.as_mut() else {
                continue;
            };
            match future.as_mut().poll(context) {
                Poll::Ready(output) => {
                    *slot = None;
                    completed.push((index, output));
                }
                Poll::Pending => remaining += 1,
            }
        }

        if remaining == 0 {
            Poll::Ready(std::mem::take(&mut completed))
        } else {
            Poll::Pending
        }
    })
    .await;

    ordered.sort_unstable_by_key(|(index, _)| *index);
    ordered.into_iter().map(|(_, output)| output).collect()
}

fn duplicate_job(job: &CronJobRecord) -> CronJobRecord {
    CronJobRecord {
        id: job.id.clone(),
        name: job.name.clone(),
        schedule: job.schedule.clone(),
        prompt: job.prompt.clone(),
        platform: job.platform.clone(),
        target: job.target.clone(),
        enabled: job.enabled,
        next_run_at: job.next_run_at,
        last_run_at: job.last_run_at,
        last_status: job.last_status.clone(),
        created_at: job.created_at,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use chrono::NaiveDate;
    use tempfile::tempdir;
    use tokio::time::{sleep, timeout};

    use super::*;

    fn utc(year: i32, month: u32, day: u32, hour: u32, minute: u32) -> DateTime<Utc> {
        NaiveDate::from_ymd_opt(year, month, day)
            .unwrap()
            .and_hms_opt(hour, minute, 0)
            .unwrap()
            .and_utc()
    }

    fn test_scheduler(
        max_concurrency: usize,
        policy: MissedRunPolicy,
    ) -> (Arc<CronScheduler>, Arc<StateStore>) {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler =
            Arc::new(CronScheduler::new(store.clone(), max_concurrency, policy).unwrap());
        (scheduler, store)
    }

    fn success_executor() -> impl JobExecutor {
        |_job: CronJobRecord| -> JobFuture<'static> {
            Box::pin(async {
                Ok(JobDispatchResult {
                    ok: true,
                    summary: "completed".to_owned(),
                })
            })
        }
    }

    fn create_job(scheduler: &CronScheduler, name: &str, schedule: &str) -> CronJobRecord {
        scheduler
            .create_job(name, schedule, "do useful work", "test", None)
            .unwrap()
    }

    fn mark_due(store: &StateStore, id: &str, due_at: DateTime<Utc>) {
        let mut job = store.get_cron_job(id).unwrap().unwrap();
        job.enabled = true;
        job.next_run_at = Some(due_at);
        store.upsert_cron_job(&job).unwrap();
    }

    #[test]
    fn rejects_zero_concurrency() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        assert!(matches!(
            CronScheduler::new(store, 0, MissedRunPolicy::RunOnce),
            Err(HermesError::Validation(_))
        ));
    }

    #[test]
    fn create_list_pause_resume_and_delete_job() {
        let (scheduler, _store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let job = create_job(&scheduler, "daily report", "daily at 09:30");
        assert_eq!(job.schedule, "30 9 * * *");
        assert!(job.enabled);
        assert!(job.next_run_at.is_some());
        assert!(!job.id.is_empty());
        assert_eq!(scheduler.list_jobs().unwrap().len(), 1);

        let paused = scheduler.set_enabled(&job.id, false).unwrap();
        assert!(!paused.enabled);
        assert_eq!(paused.next_run_at, None);
        let resumed = scheduler.set_enabled(&job.id, true).unwrap();
        assert!(resumed.enabled);
        assert!(resumed.next_run_at.is_some());
        assert!(scheduler.delete_job(&job.id).unwrap());
        assert!(!scheduler.delete_job(&job.id).unwrap());
        assert!(scheduler.list_jobs().unwrap().is_empty());
    }

    #[tokio::test]
    async fn tick_executes_due_job_and_advances_next_run() {
        let (scheduler, store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let now = utc(2026, 12, 12, 10, 0);
        let job = create_job(&scheduler, "minute", "* * * * *");
        mark_due(&store, &job.id, now);

        let runs = scheduler.tick_once(now, &success_executor()).await.unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].job_id, job.id);
        assert_eq!(runs[0].status, "success");
        assert_eq!(runs[0].summary, "completed");
        assert!(runs[0].id > 0);
        assert_eq!(store.list_cron_runs(&job.id, 10).unwrap().len(), 1);

        let updated = store.get_cron_job(&job.id).unwrap().unwrap();
        assert_eq!(
            updated.next_run_at,
            Some(now + chrono::Duration::minutes(1))
        );
        assert_eq!(updated.last_run_at, Some(now));
        assert_eq!(updated.last_status.as_deref(), Some("success"));
        assert!(
            scheduler
                .tick_once(now, &success_executor())
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn non_due_and_paused_jobs_do_not_execute() {
        let (scheduler, store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let now = utc(2026, 12, 12, 10, 0);
        let future = create_job(&scheduler, "future", "* * * * *");
        mark_due(&store, &future.id, now + chrono::Duration::minutes(1));
        let paused = create_job(&scheduler, "paused", "* * * * *");
        scheduler.set_enabled(&paused.id, false).unwrap();

        assert!(
            scheduler
                .tick_once(now, &success_executor())
                .await
                .unwrap()
                .is_empty()
        );
        assert!(store.list_cron_runs(&future.id, 10).unwrap().is_empty());
    }

    #[tokio::test]
    async fn missed_skip_advances_without_execution() {
        let (scheduler, store) = test_scheduler(2, MissedRunPolicy::Skip);
        let now = utc(2026, 12, 12, 10, 0);
        let job = create_job(&scheduler, "stale", "0 * * * *");
        mark_due(&store, &job.id, now - chrono::Duration::hours(3));
        let calls = Arc::new(AtomicUsize::new(0));
        let observed = calls.clone();
        let executor = move |_job: CronJobRecord| -> JobFuture<'static> {
            observed.fetch_add(1, Ordering::SeqCst);
            Box::pin(async {
                Ok(JobDispatchResult {
                    ok: true,
                    summary: "unexpected".to_owned(),
                })
            })
        };

        assert!(
            scheduler
                .tick_once(now, &executor)
                .await
                .unwrap()
                .is_empty()
        );
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        let updated = store.get_cron_job(&job.id).unwrap().unwrap();
        assert_eq!(updated.next_run_at, Some(now + chrono::Duration::hours(1)));
    }

    #[tokio::test]
    async fn missed_run_once_executes_single_catch_up_run() {
        let (scheduler, store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let now = utc(2026, 12, 12, 10, 0);
        let job = create_job(&scheduler, "catch up", "0 * * * *");
        mark_due(&store, &job.id, now - chrono::Duration::hours(3));

        let runs = scheduler.tick_once(now, &success_executor()).await.unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(store.list_cron_runs(&job.id, 10).unwrap().len(), 1);
        assert!(store.get_cron_job(&job.id).unwrap().unwrap().next_run_at > Some(now));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn dispatch_respects_bounded_concurrency() {
        let (scheduler, store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let now = utc(2026, 12, 12, 10, 0);
        for index in 0..4 {
            let job = create_job(&scheduler, &format!("job {index}"), "* * * * *");
            mark_due(&store, &job.id, now);
        }

        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let completed = Arc::new(AtomicUsize::new(0));
        let executor = {
            let active = active.clone();
            let peak = peak.clone();
            let completed = completed.clone();
            move |_job: CronJobRecord| -> JobFuture<'static> {
                let active = active.clone();
                let peak = peak.clone();
                let completed = completed.clone();
                Box::pin(async move {
                    let current = active.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(current, Ordering::SeqCst);
                    sleep(Duration::from_millis(40)).await;
                    active.fetch_sub(1, Ordering::SeqCst);
                    completed.fetch_add(1, Ordering::SeqCst);
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "done".to_owned(),
                    })
                })
            }
        };

        let runs = scheduler.tick_once(now, &executor).await.unwrap();
        assert_eq!(runs.len(), 4);
        assert_eq!(completed.load(Ordering::SeqCst), 4);
        assert_eq!(peak.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn executor_errors_are_recorded_as_failed_runs() {
        let (scheduler, store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let now = utc(2026, 12, 12, 10, 0);
        let job = create_job(&scheduler, "failure", "* * * * *");
        mark_due(&store, &job.id, now);
        let executor = |_job: CronJobRecord| -> JobFuture<'static> {
            Box::pin(async { Err(HermesError::Tool("dispatch exploded".to_owned())) })
        };

        let runs = scheduler.tick_once(now, &executor).await.unwrap();
        assert_eq!(runs[0].status, "failed");
        assert!(runs[0].summary.contains("dispatch exploded"));
        let updated = store.get_cron_job(&job.id).unwrap().unwrap();
        assert_eq!(updated.last_status.as_deref(), Some("failed"));
        assert!(updated.next_run_at > Some(now));
    }

    #[tokio::test]
    async fn run_summaries_are_redacted_before_persistence() {
        let directory = tempdir().unwrap();
        let mut secrets = SecretScope::load(&directory.path().join(".env"), false).unwrap();
        secrets.set("API_TOKEN", "secret-value-123456").unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = CronScheduler::new(store.clone(), 2, MissedRunPolicy::RunOnce)
            .unwrap()
            .with_secret_scope(secrets);
        let now = utc(2026, 12, 12, 10, 0);
        let job = create_job(&scheduler, "secret", "* * * * *");
        mark_due(&store, &job.id, now);
        let executor = |_job: CronJobRecord| -> JobFuture<'static> {
            Box::pin(async {
                Ok(JobDispatchResult {
                    ok: true,
                    summary: "token was secret-value-123456".to_owned(),
                })
            })
        };

        let runs = scheduler.tick_once(now, &executor).await.unwrap();
        assert!(!runs[0].summary.contains("secret-value-123456"));
        assert!(runs[0].summary.contains("[REDACTED]"));
        let persisted = store.list_cron_runs(&job.id, 1).unwrap();
        assert!(!persisted[0].summary.contains("secret-value-123456"));
    }

    #[tokio::test]
    async fn failed_dispatch_result_is_recorded_without_returning_error() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let now = utc(2026, 12, 12, 10, 0);
        let job = create_job(&scheduler, "not ok", "* * * * *");
        mark_due(&store, &job.id, now);
        let executor = |_job: CronJobRecord| -> JobFuture<'static> {
            Box::pin(async {
                Ok(JobDispatchResult {
                    ok: false,
                    summary: "reported failure".to_owned(),
                })
            })
        };
        let run = scheduler
            .run_job_now(&job.id, now, &executor)
            .await
            .unwrap();
        assert_eq!(run.status, "failed");
        assert_eq!(run.summary, "reported failure");
    }

    #[tokio::test]
    async fn manual_run_works_while_paused_and_preserves_schedule() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let now = utc(2026, 12, 12, 10, 0);
        let job = create_job(&scheduler, "manual", "@daily");
        scheduler.set_enabled(&job.id, false).unwrap();

        let run = scheduler
            .run_job_now(&job.id, now, &success_executor())
            .await
            .unwrap();
        assert_eq!(run.status, "success");
        let updated = store.get_cron_job(&job.id).unwrap().unwrap();
        assert!(!updated.enabled);
        assert_eq!(updated.next_run_at, None);
        assert_eq!(updated.last_run_at, Some(now));
    }

    #[tokio::test]
    async fn manual_run_of_missing_job_is_not_found() {
        let (scheduler, _store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let error = scheduler
            .run_job_now("missing", Utc::now(), &success_executor())
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::NotFound(_)));
    }

    #[tokio::test]
    async fn run_loop_stops_gracefully_on_watch_shutdown() {
        let (scheduler, _store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let running = tokio::spawn({
            let scheduler = scheduler.clone();
            async move {
                scheduler
                    .run_loop(
                        Arc::new(success_executor()),
                        Duration::from_millis(10),
                        shutdown_rx,
                    )
                    .await
            }
        });

        sleep(Duration::from_millis(40)).await;
        shutdown_tx.send(true).unwrap();
        timeout(Duration::from_secs(1), running)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn run_loop_rejects_zero_poll_interval() {
        let (scheduler, _store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let (_shutdown_tx, shutdown_rx) = watch::channel(false);
        let error = scheduler
            .run_loop(Arc::new(success_executor()), Duration::ZERO, shutdown_rx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)));
    }

    #[tokio::test]
    async fn pre_cancelled_run_loop_returns_immediately() {
        let (scheduler, _store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let (_shutdown_tx, shutdown_rx) = watch::channel(true);
        scheduler
            .run_loop(
                Arc::new(success_executor()),
                Duration::from_millis(10),
                shutdown_rx,
            )
            .await
            .unwrap();
    }
}
