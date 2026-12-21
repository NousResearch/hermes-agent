//! Persistent cron scheduling with bounded asynchronous job dispatch.

use std::collections::{HashSet, VecDeque};
use std::future::{Future, poll_fn};
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::Poll;
use std::time::Duration;

use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::Redactor;
use hermes_storage::{CronJobRecord, CronRunRecord, StateStore};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use time::format_description::well_known::Rfc3339;
use time::{Duration as TimeDuration, OffsetDateTime};
use tokio::sync::{Semaphore, watch};
use tokio::task::{JoinError, JoinSet};
use uuid::Uuid;

use crate::delivery::{DeliveryItem, DeliveryQueue};
use crate::{CronExpr, parse_schedule_input};

/// Default maximum runtime allowed for a single cron job execution.
pub const DEFAULT_JOB_TIMEOUT: Duration = Duration::from_secs(300);

/// Maximum number of cron jobs that may be persisted in the store.
pub const MAX_CRON_JOBS: usize = 1024;

/// Maximum byte length of a cron job name.
pub const MAX_CRON_NAME_BYTES: usize = 128;

/// Maximum byte length of a cron job platform.
pub const MAX_CRON_PLATFORM_BYTES: usize = 64;

/// Maximum byte length of a cron job target.
pub const MAX_CRON_TARGET_BYTES: usize = 512;

/// Maximum byte length of a cron schedule input or normalized expression.
pub const MAX_CRON_SCHEDULE_BYTES: usize = 256;

/// Maximum byte length of a cron job prompt.
pub const MAX_CRON_PROMPT_BYTES: usize = 8192;

/// Maximum byte length of a sanitized cron run summary.
pub const MAX_CRON_SUMMARY_BYTES: usize = 4096;

/// Maximum byte length of a cron run summary before redaction.
///
/// Larger executor output is truncated at a UTF-8 character boundary before
/// redaction so multi-megabyte summaries cannot exhaust CPU or memory.
pub const MAX_CRON_SUMMARY_PRE_REDACT_BYTES: usize = 64 * 1024;

/// Upper bound for the scheduler poll interval (24 hours).
pub const MAX_POLL_INTERVAL: Duration = Duration::from_hours(24);

/// Upper bound for a single job execution timeout (24 hours).
pub const MAX_JOB_TIMEOUT: Duration = Duration::from_hours(24);

const MIN_JOB_TIMEOUT: Duration = Duration::from_secs(1);
const MIN_POLL_INTERVAL: Duration = Duration::from_millis(10);
const INITIAL_TICK_BACKOFF: Duration = Duration::from_secs(1);
const MAX_TICK_BACKOFF: Duration = Duration::from_secs(60);
const CANCEL_SETTLE_GRACE: Duration = Duration::from_millis(200);
const SHUTDOWN_DRAIN_GRACE: Duration = Duration::from_secs(2);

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

    /// Execute `job` with a cancellation watch that flips to `true` (or closes)
    /// when the job exceeds [`CronScheduler::job_timeout`] or the scheduler
    /// shuts down.
    ///
    /// The default implementation delegates to [`JobExecutor::execute`].
    fn execute_with_cancel(
        &self,
        job: CronJobRecord,
        _cancel: watch::Receiver<bool>,
    ) -> JobFuture<'_> {
        self.execute(job)
    }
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
    create_lock: Arc<Mutex<()>>,
    in_flight_jobs: Arc<Mutex<HashSet<String>>>,
    /// Serializes `delete_job` with the post-execution critical section in
    /// `execute_and_record` (final job-existence check, run persistence, and
    /// delivery enqueue) so a delete can never interleave between recording
    /// a run and enqueuing its outbound delivery.
    delivery_delete_lock: Arc<Mutex<()>>,
    max_concurrency: usize,
    missed_run_policy: MissedRunPolicy,
    job_timeout: Duration,
    secrets: Option<SecretScope>,
    delivery_queue: Option<Arc<DeliveryQueue>>,
    default_executor: Option<Arc<dyn JobExecutor>>,
    #[cfg(test)]
    fail_next_ticks: std::sync::atomic::AtomicUsize,
}

#[derive(Debug, Error)]
enum SchedulerConfigError {
    #[error("max_concurrency must be greater than zero")]
    ZeroConcurrency,
    #[error("max_concurrency exceeds the semaphore permit limit")]
    ExcessiveConcurrency,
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
    /// `max_concurrency` must be non-zero and within the semaphore permit limit.
    /// The semaphore is shared by all due jobs dispatched by this scheduler.
    pub fn new(
        store: Arc<StateStore>,
        max_concurrency: usize,
        missed_run_policy: MissedRunPolicy,
    ) -> HermesResult<Self> {
        if max_concurrency == 0 {
            return Err(SchedulerConfigError::ZeroConcurrency.into_hermes());
        }
        if max_concurrency > Semaphore::MAX_PERMITS {
            return Err(SchedulerConfigError::ExcessiveConcurrency.into_hermes());
        }
        Ok(Self {
            store,
            semaphore: Arc::new(Semaphore::new(max_concurrency)),
            create_lock: Arc::new(Mutex::new(())),
            in_flight_jobs: Arc::new(Mutex::new(HashSet::new())),
            delivery_delete_lock: Arc::new(Mutex::new(())),
            max_concurrency,
            missed_run_policy,
            job_timeout: DEFAULT_JOB_TIMEOUT,
            secrets: None,
            delivery_queue: None,
            default_executor: None,
            #[cfg(test)]
            fail_next_ticks: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    /// Add profile-scoped secrets used to redact every persisted run summary.
    pub fn with_secret_scope(mut self, secrets: SecretScope) -> Self {
        self.secrets = Some(secrets);
        self
    }

    /// Override the per-job execution timeout (clamped to between one second
    /// and [`MAX_JOB_TIMEOUT`]).
    pub fn with_job_timeout(mut self, timeout: Duration) -> Self {
        self.job_timeout = timeout.clamp(MIN_JOB_TIMEOUT, MAX_JOB_TIMEOUT);
        self
    }

    /// Attach a durable delivery queue that records one outbound
    /// [`crate::delivery::DeliveryItem`] per completed run of jobs configured
    /// with both a non-empty `platform` and `target`.
    ///
    /// Enqueue failures are logged without failing the recorded run.
    pub fn with_delivery_queue(mut self, queue: Arc<DeliveryQueue>) -> Self {
        self.delivery_queue = Some(queue);
        self
    }

    /// Attach the executor used by [`CronScheduler::run_now`].
    pub fn with_executor(mut self, executor: Arc<dyn JobExecutor>) -> Self {
        self.default_executor = Some(executor);
        self
    }

    /// Configured maximum runtime for a single job execution.
    pub fn job_timeout(&self) -> Duration {
        self.job_timeout
    }

    #[cfg(test)]
    fn with_test_job_timeout(mut self, timeout: Duration) -> Self {
        self.job_timeout = timeout;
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
        if name.len() > MAX_CRON_NAME_BYTES {
            return Err(HermesError::Validation(format!(
                "cron job name exceeds maximum length of {MAX_CRON_NAME_BYTES} bytes"
            )));
        }
        if name.chars().any(char::is_control) {
            return Err(HermesError::Validation(
                "cron job name must not contain control characters".to_owned(),
            ));
        }
        if schedule.len() > MAX_CRON_SCHEDULE_BYTES {
            return Err(HermesError::Validation(format!(
                "cron job schedule exceeds maximum length of {MAX_CRON_SCHEDULE_BYTES} bytes"
            )));
        }
        if prompt.trim().is_empty() {
            return Err(HermesError::Validation(
                "cron job prompt must not be empty".to_owned(),
            ));
        }
        if prompt.len() > MAX_CRON_PROMPT_BYTES {
            return Err(HermesError::Validation(format!(
                "cron job prompt exceeds maximum length of {MAX_CRON_PROMPT_BYTES} bytes"
            )));
        }
        if platform.trim().is_empty() {
            return Err(HermesError::Validation(
                "cron job platform must not be empty".to_owned(),
            ));
        }
        if platform.len() > MAX_CRON_PLATFORM_BYTES {
            return Err(HermesError::Validation(format!(
                "cron job platform exceeds maximum length of {MAX_CRON_PLATFORM_BYTES} bytes"
            )));
        }
        if platform.chars().any(char::is_control) {
            return Err(HermesError::Validation(
                "cron job platform must not contain control characters".to_owned(),
            ));
        }
        if let Some(target) = target.as_deref() {
            if target.trim().is_empty() {
                return Err(HermesError::Validation(
                    "cron job target must not be empty".to_owned(),
                ));
            }
            if target.len() > MAX_CRON_TARGET_BYTES {
                return Err(HermesError::Validation(format!(
                    "cron job target exceeds maximum length of {MAX_CRON_TARGET_BYTES} bytes"
                )));
            }
            if target.chars().any(char::is_control) {
                return Err(HermesError::Validation(
                    "cron job target must not contain control characters".to_owned(),
                ));
            }
        }

        let schedule = parse_schedule_input(schedule)?;
        if schedule.len() > MAX_CRON_SCHEDULE_BYTES {
            return Err(HermesError::Validation(format!(
                "cron job schedule exceeds maximum length of {MAX_CRON_SCHEDULE_BYTES} bytes"
            )));
        }
        let expression = CronExpr::parse(&schedule)?;
        let now = OffsetDateTime::now_utc();
        let next_run_at = expression.next_after(now).ok_or_else(|| {
            HermesError::Validation("schedule has no future occurrence".to_owned())
        })?;
        let job = CronJobRecord {
            id: Uuid::new_v4().to_string(),
            name: name.trim().to_owned(),
            schedule,
            prompt: prompt.to_owned(),
            platform: platform.trim().to_owned(),
            target,
            enabled: true,
            next_run_at: Some(next_run_at),
            last_run_at: None,
            last_status: None,
            created_at: now,
        };
        let _create_guard = lock_mutex(&self.create_lock);
        self.store.upsert_cron_job_bounded(
            &job,
            MAX_CRON_JOBS,
            hermes_storage::store::DEFAULT_MAX_CRON_JOBS_PER_SESSION,
        )?;
        Ok(job)
    }

    /// Pause or resume a job.
    ///
    /// Pausing clears `next_run_at`; resuming computes a fresh occurrence
    /// strictly after the current UTC time. Enabling an already enabled job
    /// leaves its existing schedule intact.
    pub fn set_enabled(&self, id: &str, enabled: bool) -> HermesResult<CronJobRecord> {
        let job = self.get_job(id)?;
        if job.enabled == enabled && (!enabled || job.next_run_at.is_some()) {
            return Ok(job);
        }

        let next_run_at = if enabled {
            let expression = CronExpr::parse(&job.schedule)?;
            Some(
                expression
                    .next_after(OffsetDateTime::now_utc())
                    .ok_or_else(|| {
                        HermesError::Validation("schedule has no future occurrence".to_owned())
                    })?,
            )
        } else {
            None
        };
        if !self.store.set_cron_job_enabled(id, enabled, next_run_at)? {
            return Err(HermesError::NotFound(format!("cron job '{id}'")));
        }
        self.get_job(id)
    }

    /// Delete a job, returning whether it existed.
    ///
    /// Deletion is serialized against the post-execution record-and-deliver
    /// critical section in `execute_and_record` through `delivery_delete_lock`:
    /// a delete either commits before that section starts (the in-flight
    /// completion then observes the missing job and skips both run
    /// persistence and the delivery enqueue) or waits until the run is
    /// recorded and its delivery enqueued. The lock is held only around the
    /// fast synchronous store delete and never together with `create_lock`
    /// or `in_flight_jobs`.
    pub fn delete_job(&self, id: &str) -> HermesResult<bool> {
        let _delete_guard = lock_mutex(&self.delivery_delete_lock);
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
        now: OffsetDateTime,
        executor: &dyn JobExecutor,
    ) -> HermesResult<Vec<CronRunRecord>> {
        self.tick_once_inner(now, executor, None).await
    }

    async fn collect_due_jobs(
        &self,
        now: OffsetDateTime,
        shutdown: Option<&watch::Receiver<bool>>,
    ) -> HermesResult<DueScan> {
        self.collect_due_jobs_with_spread(now, shutdown, None).await
    }

    async fn collect_due_jobs_with_spread(
        &self,
        now: OffsetDateTime,
        shutdown: Option<&watch::Receiver<bool>>,
        spread: Option<&CronSpreadConfig>,
    ) -> HermesResult<DueScan> {
        #[cfg(test)]
        {
            let remaining = self
                .fail_next_ticks
                .load(std::sync::atomic::Ordering::SeqCst);
            if remaining > 0
                && self
                    .fail_next_ticks
                    .compare_exchange(
                        remaining,
                        remaining - 1,
                        std::sync::atomic::Ordering::SeqCst,
                        std::sync::atomic::Ordering::SeqCst,
                    )
                    .is_ok()
            {
                return Err(HermesError::Storage(
                    "simulated transient cron storage failure".to_owned(),
                ));
            }
        }
        let jobs = run_blocking_store(&self.store, StateStore::list_cron_jobs).await?;
        let mut ready = Vec::new();
        let mut failed_schedules = Vec::new();

        for job in jobs {
            if shutdown_requested(shutdown) {
                break;
            }
            let Some(scheduled_at) = job.next_run_at else {
                continue;
            };
            if !job.enabled
                || scheduled_at > now
                || lock_mutex(&self.in_flight_jobs).contains(&job.id)
            {
                continue;
            }
            if !is_due_with_spread(&job, now, spread)? {
                continue;
            }

            let expression = match CronExpr::parse(&job.schedule) {
                Ok(expression) => expression,
                Err(error) => {
                    if let Some(run) = self
                        .record_schedule_failure(
                            &job,
                            now,
                            &format!("invalid stored cron schedule: {error}"),
                        )
                        .await?
                    {
                        failed_schedules.push(run);
                    }
                    continue;
                }
            };
            let (next_run_at, missed) = match evaluate_occurrence(&expression, scheduled_at, now) {
                Ok(evaluated) => evaluated,
                Err(reason) => {
                    if let Some(run) = self.record_schedule_failure(&job, now, &reason).await? {
                        failed_schedules.push(run);
                    }
                    continue;
                }
            };

            if missed && self.missed_run_policy == MissedRunPolicy::Skip {
                self.skip_stale_occurrence(&job.id, scheduled_at, next_run_at, now)
                    .await?;
                continue;
            }
            ready.push(ReadyJob {
                job,
                expression,
                scheduled_at,
            });
        }

        Ok(DueScan {
            ready,
            failed_schedules,
        })
    }

    fn claim_lease_secs(&self) -> u64 {
        self.job_timeout
            .min(MAX_JOB_TIMEOUT)
            .as_secs()
            .saturating_add(60)
            .max(hermes_storage::store::DEFAULT_CRON_LEASE_SECS)
    }

    async fn skip_stale_occurrence(
        &self,
        job_id: &str,
        scheduled_at: OffsetDateTime,
        next_run_at: OffsetDateTime,
        now: OffsetDateTime,
    ) -> HermesResult<()> {
        let id = job_id.to_owned();
        if run_blocking_store(&self.store, move |store| {
            store.claim_scheduled_cron_job_with_lease(&id, scheduled_at, next_run_at, now, 0)
        })
        .await?
        .is_some()
        {
            let event = serde_json::json!({
                "event": "cron_run_skipped",
                "job_id": job_id,
                "scheduled_at": format_time(scheduled_at),
                "next_run_at": format_time(next_run_at),
            });
            tracing::info!(event = %event, "stale cron occurrence skipped");
        }
        Ok(())
    }

    async fn claim_if_current(
        &self,
        ready: &ReadyJob,
        now: OffsetDateTime,
        effective_now: OffsetDateTime,
    ) -> HermesResult<ClaimOutcome> {
        let (next_run_at, missed) =
            match evaluate_occurrence(&ready.expression, ready.scheduled_at, effective_now) {
                Ok(evaluated) => evaluated,
                Err(reason) => {
                    let run = self
                        .record_schedule_failure(&ready.job, now, &reason)
                        .await?;
                    return Ok(ClaimOutcome::Done(run));
                }
            };
        if missed && self.missed_run_policy == MissedRunPolicy::Skip {
            self.skip_stale_occurrence(
                &ready.job.id,
                ready.scheduled_at,
                next_run_at,
                effective_now,
            )
            .await?;
            return Ok(ClaimOutcome::Done(None));
        }
        let job_id = ready.job.id.clone();
        let scheduled_at = ready.scheduled_at;
        let lease_secs = self.claim_lease_secs();
        let Some(claim_generation) = run_blocking_store(&self.store, move |store| {
            store.claim_scheduled_cron_job_with_lease(
                &job_id,
                scheduled_at,
                next_run_at,
                effective_now,
                lease_secs,
            )
        })
        .await?
        else {
            return Ok(ClaimOutcome::Done(None));
        };
        Ok(ClaimOutcome::Claimed(claim_generation))
    }

    async fn run_ready_job(
        &self,
        ready: ReadyJob,
        now: OffsetDateTime,
        queued_at: tokio::time::Instant,
        executor: &dyn JobExecutor,
        mut shutdown: Option<watch::Receiver<bool>>,
    ) -> HermesResult<Option<CronRunRecord>> {
        if shutdown_requested(shutdown.as_ref()) {
            return Ok(None);
        }
        let semaphore = Arc::clone(&self.semaphore);
        let permit = if let Some(receiver) = shutdown.as_mut() {
            tokio::select! {
                biased;
                () = wait_for_shutdown(receiver) => return Ok(None),
                permit = semaphore.acquire_owned() => permit.map_err(|error| {
                    HermesError::Cancelled(format!(
                        "cron execution semaphore closed unexpectedly: {error}"
                    ))
                })?,
            }
        } else {
            semaphore.acquire_owned().await.map_err(|error| {
                HermesError::Cancelled(format!(
                    "cron execution semaphore closed unexpectedly: {error}"
                ))
            })?
        };
        if shutdown_requested(shutdown.as_ref()) {
            return Ok(None);
        }
        let Some(in_flight) = InFlightJobGuard::try_acquire(&self.in_flight_jobs, &ready.job.id)
        else {
            return Ok(None);
        };
        let effective_now = advance_time(now, queued_at.elapsed());
        let claim_generation = match self.claim_if_current(&ready, now, effective_now).await? {
            ClaimOutcome::Claimed(generation) => generation,
            ClaimOutcome::Done(run) => return Ok(run),
        };
        let result = self
            .execute_and_record(ready.job, now, Some(claim_generation), executor, shutdown)
            .await;
        drop(in_flight);
        drop(permit);
        result
    }

    async fn tick_once_inner(
        &self,
        now: OffsetDateTime,
        executor: &dyn JobExecutor,
        shutdown: Option<watch::Receiver<bool>>,
    ) -> HermesResult<Vec<CronRunRecord>> {
        if shutdown_requested(shutdown.as_ref()) {
            return Ok(Vec::new());
        }
        let queued_at = tokio::time::Instant::now();
        let scan = self.collect_due_jobs(now, shutdown.as_ref()).await?;
        let executions: Vec<ExecutionFuture<'_>> = scan
            .ready
            .into_iter()
            .map(|ready| {
                let execution_shutdown = shutdown.clone();
                Box::pin(self.run_ready_job(ready, now, queued_at, executor, execution_shutdown))
                    as ExecutionFuture<'_>
            })
            .collect();

        let mut runs = scan.failed_schedules;
        for outcome in run_bounded(executions, self.max_concurrency).await {
            match outcome {
                Ok(Some(run)) => runs.push(run),
                Ok(None) => {}
                Err(error) => {
                    let detail = self.sanitize_summary(&error.to_string());
                    tracing::warn!(error = %detail, "cron job execution/persistence failed");
                }
            }
        }
        Ok(runs)
    }

    async fn dispatch_due_jobs(
        self: &Arc<Self>,
        now: OffsetDateTime,
        executor: &Arc<dyn JobExecutor>,
        shutdown: &watch::Receiver<bool>,
        running_jobs: &mut JoinSet<HermesResult<Option<CronRunRecord>>>,
    ) -> HermesResult<DispatchOutcome> {
        if shutdown_requested(Some(shutdown)) {
            return Ok(DispatchOutcome::default());
        }
        let queued_at = tokio::time::Instant::now();
        let scan = self.collect_due_jobs(now, Some(shutdown)).await?;
        let mut started = 0_usize;
        let mut failed_schedules = scan.failed_schedules.len();
        let mut deferred = false;
        for ready in scan.ready {
            if shutdown_requested(Some(shutdown)) {
                break;
            }
            if lock_mutex(&self.in_flight_jobs).contains(&ready.job.id) {
                continue;
            }
            let Ok(permit) = Arc::clone(&self.semaphore).try_acquire_owned() else {
                deferred = true;
                break;
            };
            let Some(in_flight) =
                InFlightJobGuard::try_acquire(&self.in_flight_jobs, &ready.job.id)
            else {
                continue;
            };
            let effective_now = advance_time(now, queued_at.elapsed());
            let claim_generation = match self.claim_if_current(&ready, now, effective_now).await? {
                ClaimOutcome::Claimed(generation) => generation,
                ClaimOutcome::Done(run) => {
                    if run.is_some() {
                        failed_schedules += 1;
                    }
                    continue;
                }
            };
            let scheduler = Arc::clone(self);
            let executor = Arc::clone(executor);
            let job_shutdown = shutdown.clone();
            running_jobs.spawn(async move {
                let _permit = permit;
                let _in_flight = in_flight;
                scheduler
                    .execute_and_record(
                        ready.job,
                        now,
                        Some(claim_generation),
                        executor.as_ref(),
                        Some(job_shutdown),
                    )
                    .await
            });
            started += 1;
        }
        Ok(DispatchOutcome {
            started,
            failed_schedules,
            deferred,
        })
    }

    /// Execute a job immediately, including when it is paused.
    ///
    /// A manual run updates execution metadata but preserves the periodic
    /// `next_run_at` value.
    pub async fn run_job_now(
        &self,
        id: &str,
        now: OffsetDateTime,
        executor: &dyn JobExecutor,
    ) -> HermesResult<CronRunRecord> {
        // Acquire the in-flight guard before fetching the job so a concurrent
        // run or delete cannot interleave between the lookup and the claim.
        let in_flight = InFlightJobGuard::try_acquire(&self.in_flight_jobs, id)
            .ok_or_else(|| HermesError::Conflict(format!("cron job '{id}' is already running")))?;
        let lookup_id = id.to_owned();
        let job = run_blocking_store(&self.store, move |store| store.get_cron_job(&lookup_id))
            .await?
            .ok_or_else(|| HermesError::NotFound(format!("cron job '{id}'")))?;
        let permit = self.semaphore.acquire().await.map_err(|error| {
            HermesError::Cancelled(format!(
                "cron execution semaphore closed unexpectedly: {error}"
            ))
        })?;
        let result = {
            let _permit = permit;
            let _in_flight = in_flight;
            self.execute_and_record(job, now, None, executor, None)
                .await
        };
        result?.ok_or_else(|| HermesError::NotFound(format!("cron job '{id}'")))
    }

    /// Execute an existing job immediately through the scheduler's configured
    /// executor, so manual runs reuse the exact scheduled-execution path.
    ///
    /// Requires an executor attached via [`CronScheduler::with_executor`];
    /// without one the call fails closed instead of silently skipping the
    /// run. See [`CronScheduler::run_job_now`] for the execution semantics.
    pub async fn run_now(&self, job_id: &str) -> HermesResult<CronRunRecord> {
        let executor = self.default_executor.as_ref().ok_or_else(|| {
            HermesError::Tool("manual cron run requires an active scheduler executor".to_owned())
        })?;
        self.run_job_now(job_id, OffsetDateTime::now_utc(), executor.as_ref())
            .await
    }

    /// Poll and dispatch jobs until `shutdown` becomes `true` or its sender is
    /// dropped.
    ///
    /// Due jobs are spawned into a `JoinSet` bounded by the scheduler semaphore
    /// so slow executions never block subsequent ticks or shutdown. Transient
    /// storage/tick errors are logged and retried with exponential backoff
    /// (1 s to 60 s, reset on success) instead of terminating the loop.
    /// `poll_interval` must be non-zero; it is clamped to between 10
    /// milliseconds and [`MAX_POLL_INTERVAL`] so poll sleeps can never
    /// overflow or silently halt the loop.
    pub async fn run_loop(
        self: Arc<Self>,
        executor: Arc<dyn JobExecutor>,
        poll_interval: Duration,
        shutdown: watch::Receiver<bool>,
    ) -> HermesResult<()> {
        if poll_interval.is_zero() {
            return Err(SchedulerConfigError::ZeroPollInterval.into_hermes());
        }
        self.run_loop_with_backoff(
            executor,
            clamp_poll_interval(poll_interval),
            shutdown,
            INITIAL_TICK_BACKOFF,
            MAX_TICK_BACKOFF,
            SHUTDOWN_DRAIN_GRACE,
        )
        .await
    }

    async fn run_loop_with_backoff(
        self: Arc<Self>,
        executor: Arc<dyn JobExecutor>,
        poll_interval: Duration,
        mut shutdown: watch::Receiver<bool>,
        initial_backoff: Duration,
        max_backoff: Duration,
        drain_grace: Duration,
    ) -> HermesResult<()> {
        if poll_interval.is_zero() {
            return Err(SchedulerConfigError::ZeroPollInterval.into_hermes());
        }
        let poll_interval = clamp_poll_interval(poll_interval);
        if *shutdown.borrow() || shutdown.has_changed().is_err() {
            return Ok(());
        }

        let base_backoff = initial_backoff.min(max_backoff);
        let mut backoff = base_backoff;
        let mut has_error_backoff = false;
        let mut deferred = false;
        let mut next_poll = tokio::time::Instant::now();
        let mut running_jobs = JoinSet::new();

        tracing::info!(
            poll_interval_ms = %poll_interval.as_millis(),
            max_concurrency = self.max_concurrency,
            job_timeout_secs = %self.job_timeout.as_secs(),
            "cron scheduler started"
        );

        loop {
            let sleep = tokio::time::sleep_until(next_poll);
            tokio::pin!(sleep);
            tokio::select! {
                biased;
                () = wait_for_shutdown(&mut shutdown) => break,
                completed = running_jobs.join_next(), if !running_jobs.is_empty() => {
                    log_completed_job(completed, self.secrets.as_ref());
                    if deferred && !has_error_backoff {
                        next_poll = tokio::time::Instant::now();
                    }
                }
                () = &mut sleep => {
                    match self.dispatch_due_jobs(OffsetDateTime::now_utc(), &executor, &shutdown, &mut running_jobs).await {
                        Ok(dispatched) => {
                            backoff = base_backoff;
                            has_error_backoff = false;
                            deferred = dispatched.deferred;
                            if dispatched.started > 0 || dispatched.failed_schedules > 0 {
                                tracing::debug!(
                                    started = dispatched.started,
                                    failed_schedules = dispatched.failed_schedules,
                                    deferred = dispatched.deferred,
                                    "cron tick dispatched"
                                );
                            }
                            next_poll = poll_deadline(poll_interval);
                        }
                        Err(error) => {
                            let detail = redact_log_text(&error.to_string(), self.secrets.as_ref());
                            tracing::warn!(
                                error = %detail,
                                backoff_ms = %backoff.as_millis(),
                                "cron scheduler tick failed; backing off"
                            );
                            next_poll = poll_deadline(backoff);
                            has_error_backoff = true;
                            backoff = backoff
                                .checked_mul(2)
                                .unwrap_or(max_backoff)
                                .min(max_backoff);
                        }
                    }
                }
            }
        }

        drain_running_jobs(&mut running_jobs, drain_grace, self.secrets.as_ref()).await;
        tracing::info!("cron scheduler stopped");
        Ok(())
    }

    fn get_job(&self, id: &str) -> HermesResult<CronJobRecord> {
        self.store
            .get_cron_job(id)?
            .ok_or_else(|| HermesError::NotFound(format!("cron job '{id}'")))
    }

    fn sanitize_summary(&self, raw: &str) -> String {
        sanitize_summary(raw, self.secrets.as_ref())
    }

    async fn record_schedule_failure(
        &self,
        job: &CronJobRecord,
        now: OffsetDateTime,
        raw_summary: &str,
    ) -> HermesResult<Option<CronRunRecord>> {
        let scheduled_at = job.next_run_at.ok_or_else(|| {
            HermesError::Storage(format!("cron job '{}' has no occurrence to fail", job.id))
        })?;
        let summary = self.sanitize_summary(raw_summary);
        tracing::warn!(
            job_id = %job.id,
            job_name = %redact_log_text(&job.name, self.secrets.as_ref()),
            reason = %summary,
            "cron job has an unusable stored schedule"
        );
        let mut run = CronRunRecord {
            id: 0,
            job_id: job.id.clone(),
            started_at: now,
            finished_at: Some(now),
            status: "failed".to_owned(),
            summary,
        };
        let to_store = duplicate_run(&run);
        let Some(run_id) = run_blocking_store(&self.store, move |store| {
            store.fail_scheduled_cron_job(&to_store, scheduled_at)
        })
        .await?
        else {
            return Ok(None);
        };
        run.id = run_id;
        Ok(Some(run))
    }

    async fn execute_and_record(
        &self,
        job: CronJobRecord,
        now: OffsetDateTime,
        claim_generation: Option<i64>,
        executor: &dyn JobExecutor,
        shutdown: Option<watch::Receiver<bool>>,
    ) -> HermesResult<Option<CronRunRecord>> {
        let secrets = self.secrets.as_ref();
        let started = serde_json::json!({
            "event": "cron_run_started",
            "job_id": &job.id,
            "job_name": redact_log_text(&job.name, secrets),
            "platform": &job.platform,
            "target": job.target.as_deref().map(|target| redact_log_text(target, secrets)),
            "started_at": format_time(now),
        });
        tracing::info!(event = %started, "cron job dispatch started");

        let dispatch_job = duplicate_job(&job);
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let job_timeout = self.job_timeout.min(MAX_JOB_TIMEOUT);
        let run_start = tokio::time::Instant::now();
        let (ok, raw_summary) = {
            let mut exec_future = executor.execute_with_cancel(dispatch_job, cancel_rx);
            let sleep = tokio::time::sleep(job_timeout);
            tokio::pin!(sleep);
            if let Some(mut shutdown_rx) = shutdown {
                tokio::select! {
                    biased;
                    result = &mut exec_future => match result {
                        Ok(result) => (result.ok, result.summary),
                        Err(error) => (false, error.to_string()),
                    },
                    () = wait_for_shutdown(&mut shutdown_rx) => {
                        let _ = cancel_tx.send(true);
                        let _ = tokio::time::timeout(CANCEL_SETTLE_GRACE, &mut exec_future).await;
                        (false, "cron job cancelled by scheduler shutdown".to_owned())
                    }
                    () = &mut sleep => {
                        let _ = cancel_tx.send(true);
                        let _ = tokio::time::timeout(CANCEL_SETTLE_GRACE, &mut exec_future).await;
                        (false, format!("cron job timed out after {}ms", job_timeout.as_millis()))
                    }
                }
            } else {
                tokio::select! {
                    biased;
                    result = &mut exec_future => match result {
                        Ok(result) => (result.ok, result.summary),
                        Err(error) => (false, error.to_string()),
                    },
                    () = &mut sleep => {
                        let _ = cancel_tx.send(true);
                        let _ = tokio::time::timeout(CANCEL_SETTLE_GRACE, &mut exec_future).await;
                        (false, format!("cron job timed out after {}ms", job_timeout.as_millis()))
                    }
                }
            }
        };
        let finished_at = advance_time(now, run_start.elapsed());
        let summary = self.sanitize_summary(&raw_summary);
        let status = if ok { "success" } else { "failed" }.to_owned();

        let mut run = CronRunRecord {
            id: 0,
            job_id: job.id.clone(),
            started_at: now,
            finished_at: Some(finished_at),
            status,
            summary,
        };
        let to_store = duplicate_run(&run);
        let liveness_job_id = job.id.clone();
        let delivery_queue = self.delivery_queue.clone();
        let delivery_delete_lock = Arc::clone(&self.delivery_delete_lock);
        let recorded = run_blocking_store(&self.store, move |store| {
            // Delete-serialized critical section: `delete_job` holds the same
            // lock around `delete_cron_job`, so a concurrent delete either
            // commits before this section (the checks below observe the
            // missing job and skip both run persistence and the delivery
            // enqueue) or waits until the run is recorded and its delivery
            // enqueued — it can never interleave between the two. The guard
            // spans only fast synchronous store/queue calls and is never
            // held across an await, and neither `in_flight_jobs` nor
            // `create_lock` is ever acquired while it is held.
            let _delete_guard = lock_mutex(&delivery_delete_lock);
            let run_id = match claim_generation {
                Some(generation) => store.complete_scheduled_cron_run(&to_store, generation)?,
                // Manual runs have no claim generation, so verify the job still
                // exists before recording a run or enqueueing a delivery; a job
                // deleted mid-execution must not produce a stray post-delete run.
                None => {
                    if store.get_cron_job(&liveness_job_id)?.is_some() {
                        Some(store.record_cron_run(&to_store)?)
                    } else {
                        None
                    }
                }
            };
            let Some(run_id) = run_id else {
                return Ok(PostExecutionOutcome::Skipped);
            };
            let mut delivered_run = duplicate_run(&to_store);
            delivered_run.id = run_id;
            let delivery = delivery_queue.as_ref().and_then(|queue| {
                build_run_delivery(&job, &delivered_run).map(|item| queue.enqueue(item))
            });
            Ok(PostExecutionOutcome::Persisted { run_id, delivery })
        })
        .await?;
        let PostExecutionOutcome::Persisted { run_id, delivery } = recorded else {
            tracing::info!(
                job_id = %run.job_id,
                status = %run.status,
                "cron job was deleted, paused, or superseded while in flight; skipping run persistence"
            );
            return Ok(None);
        };
        run.id = run_id;
        match delivery {
            Some(Ok(true)) => tracing::debug!(
                job_id = %run.job_id,
                run_id = %run.id,
                "cron run delivery enqueued"
            ),
            Some(Ok(false)) => tracing::debug!(
                job_id = %run.job_id,
                run_id = %run.id,
                "cron run delivery already queued"
            ),
            Some(Err(error)) => tracing::warn!(
                job_id = %run.job_id,
                run_id = %run.id,
                error = %redact_log_text(&error.to_string(), secrets),
                "cron run delivery enqueue failed"
            ),
            None => {}
        }

        let finished = serde_json::json!({
            "event": "cron_run_finished",
            "run_id": run.id,
            "job_id": &run.job_id,
            "status": &run.status,
            "summary": &run.summary,
            "finished_at": run.finished_at.map(format_time),
        });
        tracing::info!(event = %finished, "cron job dispatch finished");
        Ok(Some(run))
    }
}

struct ReadyJob {
    job: CronJobRecord,
    expression: CronExpr,
    scheduled_at: OffsetDateTime,
}

enum ClaimOutcome {
    Claimed(i64),
    Done(Option<CronRunRecord>),
}

/// Outcome of the delete-serialized post-execution critical section.
enum PostExecutionOutcome {
    /// The job was deleted, paused, or superseded while in flight, so
    /// neither a run nor a delivery was recorded.
    Skipped,
    /// The run was persisted with `run_id`; `delivery` holds the enqueue
    /// outcome when the job was eligible for an outbound delivery and
    /// `None` otherwise.
    Persisted {
        run_id: i64,
        delivery: Option<HermesResult<bool>>,
    },
}

struct DueScan {
    ready: Vec<ReadyJob>,
    failed_schedules: Vec<CronRunRecord>,
}

struct InFlightJobGuard {
    in_flight: Arc<Mutex<HashSet<String>>>,
    job_id: String,
}

impl InFlightJobGuard {
    fn try_acquire(in_flight: &Arc<Mutex<HashSet<String>>>, job_id: &str) -> Option<Self> {
        let mut active = lock_mutex(in_flight);
        if active.insert(job_id.to_owned()) {
            Some(Self {
                in_flight: Arc::clone(in_flight),
                job_id: job_id.to_owned(),
            })
        } else {
            None
        }
    }
}

impl Drop for InFlightJobGuard {
    fn drop(&mut self) {
        lock_mutex(&self.in_flight).remove(&self.job_id);
    }
}

fn lock_mutex<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

async fn run_blocking_store<T, F>(store: &Arc<StateStore>, operation: F) -> HermesResult<T>
where
    T: Send + 'static,
    F: FnOnce(&StateStore) -> HermesResult<T> + Send + 'static,
{
    let store = Arc::clone(store);
    tokio::task::spawn_blocking(move || operation(&store))
        .await
        .map_err(|error| {
            if error.is_cancelled() {
                HermesError::Cancelled(format!("cron storage task cancelled: {error}"))
            } else {
                HermesError::Storage(format!("cron storage task failed: {error}"))
            }
        })?
}

/// Build one durable delivery for a completed run, or `None` when the job
/// has no non-empty `platform` and `target` pair.
///
/// The `replay_marker` is deterministic (`cron:{job_id}:{run_id}`) so replays
/// deduplicate on the queue. The item is enqueued inside the blocking
/// record-and-deliver critical section in `execute_and_record` (it performs
/// file I/O under a process-local queue lock); enqueue failures are logged
/// with `secrets`-redacted errors and never fail the recorded run.
fn build_run_delivery(job: &CronJobRecord, run: &CronRunRecord) -> Option<DeliveryItem> {
    let platform = job.platform.trim();
    if platform.is_empty() {
        return None;
    }
    let target = job
        .target
        .as_deref()
        .map(str::trim)
        .filter(|target| !target.is_empty())?;
    let created_at_epoch_secs = run
        .finished_at
        .unwrap_or_else(OffsetDateTime::now_utc)
        .unix_timestamp();
    Some(DeliveryItem::new_run_delivery(
        job.id.clone(),
        run.id.to_string(),
        platform.to_owned(),
        target.to_owned(),
        run.summary.clone(),
        format!("cron:{}:{}", job.id, run.id),
        created_at_epoch_secs,
    ))
}

/// Maximum late-only start spread for a cron occurrence (one hour).
pub const MAX_CRON_SPREAD_SECS: i64 = 3600;

/// Opt-in deterministic delay applied to a job's nominal cron slot.
///
/// The spread affects only due-time filtering; it does not replace `next_run_at`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CronSpreadConfig {
    /// Maximum delay in seconds, inclusive.
    max_spread_secs: i64,
    /// Stable salt used to derive each job's delay.
    salt: String,
}

impl CronSpreadConfig {
    /// Construct a validated spread configuration.
    ///
    /// `max_spread_secs` must be within `0..=MAX_CRON_SPREAD_SECS`; zero
    /// disables spreading.
    pub fn new(max_spread_secs: i64, salt: impl Into<String>) -> HermesResult<Self> {
        validate_cron_spread_secs(max_spread_secs)?;
        Ok(Self {
            max_spread_secs,
            salt: salt.into(),
        })
    }

    /// Return the maximum delay in seconds, inclusive.
    ///
    /// A zero value disables spreading.
    #[must_use]
    pub const fn max_spread_secs(&self) -> i64 {
        self.max_spread_secs
    }

    /// Return the stable salt used to derive each job's delay.
    #[must_use]
    pub fn salt(&self) -> &str {
        &self.salt
    }
}

/// Validate an opt-in per-job start spread in seconds.
///
/// Zero disables spreading. Values outside `0..=MAX_CRON_SPREAD_SECS` are
/// rejected rather than clamped.
pub fn validate_cron_spread_secs(max_spread_secs: i64) -> HermesResult<()> {
    if (0..=MAX_CRON_SPREAD_SECS).contains(&max_spread_secs) {
        Ok(())
    } else {
        Err(invalid_cron_spread_secs(max_spread_secs))
    }
}

/// Return a deterministic late-only offset for one job's nominal cron slot.
///
/// The result is in `0..=max_spread_secs` and depends only on the normalized
/// salt, job ID, and UTC slot identity, so recreating process state does not
/// change it. A zero spread always returns zero.
pub fn cron_spread_offset_secs(
    job_id: &str,
    nominal_slot: OffsetDateTime,
    max_spread_secs: i64,
    salt: &str,
) -> HermesResult<u64> {
    validate_cron_spread_secs(max_spread_secs)?;
    if max_spread_secs == 0 {
        return Ok(0);
    }
    let bucket_count = u64::try_from(max_spread_secs)
        .ok()
        .and_then(|bound| bound.checked_add(1))
        .ok_or_else(|| invalid_cron_spread_secs(max_spread_secs))?;
    Ok(cron_spread_hash(job_id, nominal_slot, salt) % bucket_count)
}

/// Return the effective due instant without changing the nominal cron slot.
///
/// This is the nominal slot plus [`cron_spread_offset_secs`]. Timestamp or
/// duration overflow is returned as a validation error.
pub fn effective_due_at(
    nominal_slot: OffsetDateTime,
    job_id: &str,
    max_spread_secs: i64,
    salt: &str,
) -> HermesResult<OffsetDateTime> {
    let offset = cron_spread_offset_secs(job_id, nominal_slot, max_spread_secs, salt)?;
    let delay = TimeDuration::try_from(Duration::from_secs(offset))
        .map_err(|error| HermesError::Validation(format!("invalid cron spread delay: {error}")))?;
    nominal_slot.checked_add(delay).ok_or_else(|| {
        HermesError::Validation("effective cron due time exceeds the timestamp range".to_owned())
    })
}

fn is_due_with_spread(
    job: &CronJobRecord,
    now: OffsetDateTime,
    spread: Option<&CronSpreadConfig>,
) -> HermesResult<bool> {
    let Some(nominal_slot) = job.next_run_at else {
        return Ok(false);
    };
    if !job.enabled || nominal_slot > now {
        return Ok(false);
    }
    match spread {
        Some(spread) => Ok(effective_due_at(
            nominal_slot,
            &job.id,
            spread.max_spread_secs(),
            spread.salt(),
        )? <= now),
        None => Ok(true),
    }
}

fn invalid_cron_spread_secs(max_spread_secs: i64) -> HermesError {
    HermesError::Validation(format!(
        "cron spread must be between 0 and {MAX_CRON_SPREAD_SECS} seconds, got {max_spread_secs}"
    ))
}

fn normalize_spread_salt(mut salt: &str) -> &str {
    loop {
        let trimmed = salt.trim_matches(|c: char| c.is_whitespace() || c == '\u{feff}');
        if trimmed == salt {
            return salt;
        }
        salt = trimmed;
    }
}

fn cron_spread_hash(job_id: &str, nominal_slot: OffsetDateTime, salt: &str) -> u64 {
    const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

    let salt = normalize_spread_salt(salt);
    let unix_seconds = nominal_slot.unix_timestamp();
    let nanoseconds = nominal_slot.nanosecond();
    let key = format!("{salt}\u{1f}{job_id}\u{1f}{unix_seconds}:{nanoseconds:09}");
    key.bytes().fold(FNV_OFFSET_BASIS, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME)
    })
}

fn evaluate_occurrence(
    expression: &CronExpr,
    scheduled_at: OffsetDateTime,
    reference_now: OffsetDateTime,
) -> Result<(OffsetDateTime, bool), String> {
    let next_run_at = expression
        .next_after(reference_now)
        .ok_or_else(|| format!("stored cron schedule has no occurrence after {reference_now}"))?;
    let following = expression.next_after(scheduled_at);
    let missed = following.is_none_or(|following| following <= reference_now);
    Ok((next_run_at, missed))
}

fn advance_time(base: OffsetDateTime, elapsed: Duration) -> OffsetDateTime {
    TimeDuration::try_from(elapsed)
        .ok()
        .and_then(|delta| base.checked_add(delta))
        .unwrap_or_else(|| time::PrimitiveDateTime::MAX.assume_utc())
}

fn format_time(value: OffsetDateTime) -> String {
    value.format(&Rfc3339).unwrap_or_else(|_| value.to_string())
}

fn sanitize_summary(raw: &str, secrets: Option<&SecretScope>) -> String {
    let bounded = truncate_char_boundary(raw, MAX_CRON_SUMMARY_PRE_REDACT_BYTES);
    let redacted = Redactor::redact_text(bounded, secrets);
    let mut cleaned = String::with_capacity(redacted.len().min(MAX_CRON_SUMMARY_BYTES));
    for ch in redacted.chars() {
        let mapped = match ch {
            '\r' | '\n' | '\t' => ' ',
            other if other.is_control() => continue,
            other => other,
        };
        if cleaned.len() + mapped.len_utf8() > MAX_CRON_SUMMARY_BYTES {
            break;
        }
        cleaned.push(mapped);
    }
    cleaned
}

/// Truncate `value` to at most `max_bytes` without splitting a UTF-8 character.
fn truncate_char_boundary(value: &str, max_bytes: usize) -> &str {
    let mut end = max_bytes.min(value.len());
    while end > 0 && !value.is_char_boundary(end) {
        end -= 1;
    }
    &value[..end]
}

/// Redact `text` for structured tracing fields and strip ASCII control
/// characters (`\r`, `\n`, tabs, and other non-printables) so secrets never
/// reach logs and log-injection payloads cannot forge additional log lines.
fn redact_log_text(text: &str, secrets: Option<&SecretScope>) -> String {
    let redacted = Redactor::redact_text(text, secrets);
    let mut cleaned = String::with_capacity(redacted.len());
    for ch in redacted.chars() {
        match ch {
            '\r' | '\n' | '\t' => cleaned.push(' '),
            ch if ch.is_control() => {}
            ch => cleaned.push(ch),
        }
    }
    cleaned
}

#[derive(Default)]
struct DispatchOutcome {
    started: usize,
    failed_schedules: usize,
    deferred: bool,
}

fn log_completed_job(
    completed: Option<Result<HermesResult<Option<CronRunRecord>>, JoinError>>,
    secrets: Option<&SecretScope>,
) {
    match completed {
        Some(Err(error)) => tracing::warn!(
            error = %redact_log_text(&error.to_string(), secrets),
            "cron job task panicked"
        ),
        Some(Ok(Err(error))) => tracing::warn!(
            error = %redact_log_text(&error.to_string(), secrets),
            "cron job failed while persisting outcome"
        ),
        Some(Ok(Ok(_))) | None => {}
    }
}

async fn drain_running_jobs(
    running_jobs: &mut JoinSet<HermesResult<Option<CronRunRecord>>>,
    drain_grace: Duration,
    secrets: Option<&SecretScope>,
) {
    if running_jobs.is_empty() {
        return;
    }
    let deadline = tokio::time::Instant::now().checked_add(drain_grace);
    while !running_jobs.is_empty() {
        let next = match deadline {
            Some(deadline) => tokio::time::timeout_at(deadline, running_jobs.join_next())
                .await
                .ok(),
            None => Some(running_jobs.join_next().await),
        };
        match next {
            Some(completed @ Some(_)) => log_completed_job(completed, secrets),
            Some(None) => break,
            None => {
                tracing::warn!(
                    remaining = running_jobs.len(),
                    "aborting cron jobs still running after shutdown drain grace"
                );
                running_jobs.abort_all();
                while running_jobs.join_next().await.is_some() {}
                break;
            }
        }
    }
}

type ExecutionFuture<'a> =
    Pin<Box<dyn Future<Output = HermesResult<Option<CronRunRecord>>> + Send + 'a>>;

fn shutdown_requested(shutdown: Option<&watch::Receiver<bool>>) -> bool {
    shutdown.is_some_and(|receiver| *receiver.borrow() || receiver.has_changed().is_err())
}

/// Clamp a scheduler poll interval into `MIN_POLL_INTERVAL..=MAX_POLL_INTERVAL`
/// so poll sleeps can never overflow or silently halt the loop.
fn clamp_poll_interval(poll_interval: Duration) -> Duration {
    poll_interval.clamp(MIN_POLL_INTERVAL, MAX_POLL_INTERVAL)
}

/// Compute the next poll deadline for `wait` without ever yielding `None`.
///
/// A `checked_add` overflow (only possible with a near-`Duration::MAX` wait,
/// which callers clamp anyway) falls back to one second in the future so the
/// poll loop can never silently halt on `std::future::pending()`.
fn poll_deadline(wait: Duration) -> tokio::time::Instant {
    let now = tokio::time::Instant::now();
    now.checked_add(wait)
        .or_else(|| now.checked_add(Duration::from_secs(1)))
        .unwrap_or(now)
}

async fn wait_for_shutdown(shutdown: &mut watch::Receiver<bool>) {
    if *shutdown.borrow() || shutdown.has_changed().is_err() {
        return;
    }
    let _ = shutdown.wait_for(|requested| *requested).await;
}

/// Poll at most `max_active` futures concurrently while preserving input order.
///
/// Unlike an unbounded `join_all` (which re-polls all `N` futures on every wakeup,
/// `O(N^2)`), waiting futures stay unpinned in a `VecDeque` until a slot opens in
/// the active window of size `<= max_active.max(1)`. This supports borrowed
/// non-`'static` futures (such as `&dyn JobExecutor`) without extra dependencies.
async fn run_bounded<F>(futures: Vec<F>, max_active: usize) -> Vec<F::Output>
where
    F: Future,
{
    let total = futures.len();
    let window = max_active.max(1).min(total);
    let mut pending: VecDeque<(usize, F)> = futures.into_iter().enumerate().collect();
    let mut active: Vec<(usize, Pin<Box<F>>)> = Vec::with_capacity(window);
    let mut completed = Vec::with_capacity(total);

    let mut ordered = poll_fn(move |context| {
        while active.len() < window {
            let Some((index, future)) = pending.pop_front() else {
                break;
            };
            active.push((index, Box::pin(future)));
        }

        let mut index = 0_usize;
        while index < active.len() {
            match active[index].1.as_mut().poll(context) {
                Poll::Ready(output) => {
                    let (slot, _) = active.swap_remove(index);
                    completed.push((slot, output));
                    if let Some((next_slot, next_future)) = pending.pop_front() {
                        active.push((next_slot, Box::pin(next_future)));
                    }
                }
                Poll::Pending => index += 1,
            }
        }

        if active.is_empty() {
            Poll::Ready(std::mem::take(&mut completed))
        } else {
            Poll::Pending
        }
    })
    .await;

    ordered.sort_unstable_by_key(|(index, _)| *index);
    ordered.into_iter().map(|(_, output)| output).collect()
}

fn duplicate_run(run: &CronRunRecord) -> CronRunRecord {
    CronRunRecord {
        id: run.id,
        job_id: run.job_id.clone(),
        started_at: run.started_at,
        finished_at: run.finished_at,
        status: run.status.clone(),
        summary: run.summary.clone(),
    }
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

    use tempfile::tempdir;
    use time::{Date, Month, Time};
    use tokio::time::{sleep, timeout};

    use super::*;

    fn utc(year: i32, month: u8, day: u8, hour: u8, minute: u8) -> OffsetDateTime {
        OffsetDateTime::new_utc(
            Date::from_calendar_date(year, Month::try_from(month).unwrap(), day).unwrap(),
            Time::from_hms(hour, minute, 0).unwrap(),
        )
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

    fn mark_due(store: &StateStore, id: &str, due_at: OffsetDateTime) {
        let mut job = store.get_cron_job(id).unwrap().unwrap();
        job.enabled = true;
        job.next_run_at = Some(due_at);
        store.upsert_cron_job(&job).unwrap();
    }

    #[test]
    fn cron_spread_validation_rejects_negative_and_excessive_values() {
        for value in [0, 1, MAX_CRON_SPREAD_SECS] {
            assert!(validate_cron_spread_secs(value).is_ok());
        }
        for value in [i64::MIN, -1, MAX_CRON_SPREAD_SECS + 1, i64::MAX] {
            assert!(matches!(
                validate_cron_spread_secs(value),
                Err(HermesError::Validation(_))
            ));
            assert!(
                cron_spread_offset_secs("job", utc(2026, 12, 19, 9, 0), value, "salt").is_err()
            );
        }
    }

    #[test]
    fn cron_spread_offset_is_restart_stable_and_spreads_job_ids() {
        let slot = utc(2026, 12, 19, 9, 0);
        let first = cron_spread_offset_secs("job-a", slot, 300, "stable salt").unwrap();
        let restored_salt = "stable salt".to_owned();
        let after_restart = cron_spread_offset_secs("job-a", slot, 300, &restored_salt).unwrap();
        assert_eq!(first, after_restart);

        let mut offsets = HashSet::new();
        for index in 0..16 {
            let offset =
                cron_spread_offset_secs(&format!("job-{index}"), slot, 300, "stable salt").unwrap();
            assert!(offset <= 300);
            offsets.insert(offset);
        }
        assert!(offsets.len() > 1);
    }

    #[test]
    fn zero_cron_spread_preserves_the_nominal_due_instant() {
        let slot = utc(2026, 12, 19, 9, 0);
        assert_eq!(
            cron_spread_offset_secs("job", slot, 0, "unused salt").unwrap(),
            0
        );
        assert_eq!(
            effective_due_at(slot, "job", 0, "unused salt").unwrap(),
            slot
        );
    }

    #[test]
    fn effective_due_at_is_late_only_and_leaves_nominal_slot_unchanged() {
        let nominal_slot = utc(2026, 12, 19, 9, 0);
        let original_slot = nominal_slot;
        let offset = cron_spread_offset_secs("job-a", nominal_slot, 300, "stable salt").unwrap();
        let effective = effective_due_at(nominal_slot, "job-a", 300, "stable salt").unwrap();
        let delay = TimeDuration::try_from(Duration::from_secs(offset)).unwrap();

        assert_eq!(effective, nominal_slot + delay);
        assert!(effective >= nominal_slot);
        assert!(effective <= nominal_slot + TimeDuration::seconds(300));
        assert_eq!(nominal_slot, original_slot);
    }

    #[test]
    fn effective_due_at_reports_timestamp_overflow() {
        let max_slot = time::PrimitiveDateTime::MAX.assume_utc();
        let mut found_late_job = false;
        for index in 0..64 {
            let job_id = format!("overflow-{index}");
            if cron_spread_hash(&job_id, max_slot, "salt") % 2 == 1 {
                found_late_job = true;
                assert!(matches!(
                    effective_due_at(max_slot, &job_id, 1, "salt"),
                    Err(HermesError::Validation(_))
                ));
            }
        }
        assert!(found_late_job);
    }

    #[test]
    fn cron_spread_config_rejects_invalid_bounds() {
        let config = CronSpreadConfig::new(MAX_CRON_SPREAD_SECS, "stable salt").unwrap();
        assert_eq!(config.max_spread_secs(), MAX_CRON_SPREAD_SECS);
        assert_eq!(config.salt(), "stable salt");

        for value in [i64::MIN, -1, MAX_CRON_SPREAD_SECS + 1, i64::MAX] {
            assert!(matches!(
                CronSpreadConfig::new(value, "stable salt"),
                Err(HermesError::Validation(_))
            ));
        }
    }

    #[test]
    fn cron_spread_salt_normalization_reaches_a_fixpoint() {
        let raw = "\u{feff} \u{feff}stable salt";
        let normalized = normalize_spread_salt(raw);
        assert_eq!(normalized, "stable salt");
        assert_eq!(normalize_spread_salt(normalized), normalized);
    }

    #[test]
    fn cron_spread_salt_normalizes_repeated_boms_and_leading_whitespace() {
        let slot = utc(2026, 12, 19, 9, 0);
        let plain = cron_spread_offset_secs("job", slot, 300, "stable salt").unwrap();
        let variants = [
            "\u{feff}\u{feff}stable salt\r\n",
            " \t\u{feff}stable salt\r\n",
            " \t\u{feff}\u{feff}stable salt\r\n",
        ];

        for loaded in variants {
            let normalized = normalize_spread_salt(loaded);
            assert_eq!(normalized, "stable salt");
            assert_eq!(normalize_spread_salt(normalized), normalized);
            assert_eq!(
                plain,
                cron_spread_offset_secs("job", slot, 300, loaded).unwrap()
            );
        }
    }

    #[tokio::test]
    async fn spread_due_gate_holds_jobs_until_effective_due_at() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let scheduled_at = utc(2026, 12, 12, 10, 0);
        let spread = CronSpreadConfig::new(1, "stable salt").unwrap();
        let (job_id, effective) = (0..2)
            .find_map(|index| {
                let job_id = format!("spread-{index}");
                let effective = effective_due_at(
                    scheduled_at,
                    &job_id,
                    spread.max_spread_secs(),
                    spread.salt(),
                )
                .unwrap();
                (effective > scheduled_at).then_some((job_id, effective))
            })
            .unwrap();
        let job = CronJobRecord {
            id: job_id,
            name: "spread".to_owned(),
            schedule: "* * * * *".to_owned(),
            prompt: "do useful work".to_owned(),
            platform: "test".to_owned(),
            target: None,
            enabled: true,
            next_run_at: Some(scheduled_at),
            last_run_at: None,
            last_status: None,
            created_at: scheduled_at,
        };
        store.upsert_cron_job(&job).unwrap();

        assert!(is_due_with_spread(&job, scheduled_at, None).unwrap());
        let before = effective - TimeDuration::seconds(1);
        assert!(before >= scheduled_at);
        assert!(!is_due_with_spread(&job, before, Some(&spread)).unwrap());
        let held_back = scheduler
            .collect_due_jobs_with_spread(before, None, Some(&spread))
            .await
            .unwrap();
        assert!(held_back.ready.is_empty());
        assert!(held_back.failed_schedules.is_empty());
        assert_eq!(
            store.get_cron_job(&job.id).unwrap().unwrap().next_run_at,
            Some(scheduled_at)
        );

        assert!(is_due_with_spread(&job, effective, Some(&spread)).unwrap());
        let due = scheduler
            .collect_due_jobs_with_spread(effective, None, Some(&spread))
            .await
            .unwrap();
        assert_eq!(due.ready.len(), 1);
        assert_eq!(due.ready[0].scheduled_at, scheduled_at);
        assert_eq!(due.ready[0].job.next_run_at, Some(scheduled_at));
        assert!(due.failed_schedules.is_empty());
        assert_eq!(
            store.get_cron_job(&job.id).unwrap().unwrap().next_run_at,
            Some(scheduled_at)
        );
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
    fn rejects_concurrency_above_semaphore_permit_limit() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        assert!(matches!(
            CronScheduler::new(store, Semaphore::MAX_PERMITS + 1, MissedRunPolicy::RunOnce),
            Err(HermesError::Validation(message)) if message.contains("permit limit")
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

    #[test]
    fn set_enabled_fails_for_deleted_job_without_resurrecting_it() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let job = create_job(&scheduler, "ephemeral", "* * * * *");
        assert!(scheduler.delete_job(&job.id).unwrap());

        let error = scheduler.set_enabled(&job.id, false).unwrap_err();

        assert!(matches!(error, HermesError::NotFound(_)));
        assert!(store.get_cron_job(&job.id).unwrap().is_none());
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
        assert_eq!(updated.next_run_at, Some(now + time::Duration::minutes(1)));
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
        mark_due(&store, &future.id, now + time::Duration::minutes(1));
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
        mark_due(&store, &job.id, now - time::Duration::hours(3));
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
        assert_eq!(updated.next_run_at, Some(now + time::Duration::hours(1)));
    }

    #[tokio::test]
    async fn missed_run_once_executes_single_catch_up_run() {
        let (scheduler, store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let now = utc(2026, 12, 12, 10, 0);
        let job = create_job(&scheduler, "catch up", "0 * * * *");
        mark_due(&store, &job.id, now - time::Duration::hours(3));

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
            .run_job_now("missing", OffsetDateTime::now_utc(), &success_executor())
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::NotFound(_)));
    }

    #[tokio::test]
    async fn queued_job_paused_before_its_permit_does_not_execute() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let now = utc(2026, 12, 12, 10, 0);
        let mut blocker = create_job(&scheduler, "blocker", "* * * * *");
        blocker.created_at = now - time::Duration::minutes(2);
        store.upsert_cron_job(&blocker).unwrap();
        mark_due(&store, &blocker.id, now);
        let mut queued = create_job(&scheduler, "queued", "* * * * *");
        queued.created_at = now - time::Duration::minutes(1);
        store.upsert_cron_job(&queued).unwrap();
        mark_due(&store, &queued.id, now);

        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let queued_calls = Arc::new(AtomicUsize::new(0));
        let executor = {
            let started = started.clone();
            let release = release.clone();
            let queued_calls = queued_calls.clone();
            move |job: CronJobRecord| {
                let started = started.clone();
                let release = release.clone();
                let queued_calls = queued_calls.clone();
                Box::pin(async move {
                    if job.name == "blocker" {
                        started.notify_one();
                        release.notified().await;
                    } else {
                        queued_calls.fetch_add(1, Ordering::SeqCst);
                    }
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "completed".to_owned(),
                    })
                }) as JobFuture<'static>
            }
        };
        let tick = tokio::spawn({
            let scheduler = scheduler.clone();
            async move { scheduler.tick_once(now, &executor).await }
        });
        timeout(Duration::from_secs(1), started.notified())
            .await
            .unwrap();
        scheduler.set_enabled(&queued.id, false).unwrap();
        release.notify_one();
        let runs = timeout(Duration::from_secs(1), tick)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].job_id, blocker.id);
        assert_eq!(queued_calls.load(Ordering::SeqCst), 0);
        let paused = store.get_cron_job(&queued.id).unwrap().unwrap();
        assert!(!paused.enabled);
        assert_eq!(paused.next_run_at, None);
        assert!(store.list_cron_runs(&queued.id, 10).unwrap().is_empty());
    }

    #[tokio::test]
    async fn simultaneous_ticks_claim_an_occurrence_only_once() {
        let (first, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let second =
            Arc::new(CronScheduler::new(store.clone(), 1, MissedRunPolicy::RunOnce).unwrap());
        let now = utc(2026, 12, 12, 10, 0);
        let job = create_job(&first, "shared", "* * * * *");
        mark_due(&store, &job.id, now);
        let calls = Arc::new(AtomicUsize::new(0));
        let executor = {
            let calls = calls.clone();
            move |_job: CronJobRecord| {
                calls.fetch_add(1, Ordering::SeqCst);
                Box::pin(async {
                    tokio::task::yield_now().await;
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "completed".to_owned(),
                    })
                }) as JobFuture<'static>
            }
        };

        let (first_runs, second_runs) = tokio::join!(
            first.tick_once(now, &executor),
            second.tick_once(now, &executor),
        );
        assert_eq!(first_runs.unwrap().len() + second_runs.unwrap().len(), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(store.list_cron_runs(&job.id, 10).unwrap().len(), 1);
    }

    #[tokio::test]
    async fn stale_completion_cannot_overwrite_pause_and_resume() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let now = OffsetDateTime::now_utc();
        let job = create_job(&scheduler, "replaceable", "0 0 1 1 *");
        mark_due(&store, &job.id, now);
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let executor = {
            let started = started.clone();
            let release = release.clone();
            move |_job: CronJobRecord| {
                let started = started.clone();
                let release = release.clone();
                Box::pin(async move {
                    started.notify_one();
                    release.notified().await;
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "old result".to_owned(),
                    })
                }) as JobFuture<'static>
            }
        };
        let tick = tokio::spawn({
            let scheduler = scheduler.clone();
            async move { scheduler.tick_once(now, &executor).await }
        });
        timeout(Duration::from_secs(1), started.notified())
            .await
            .unwrap();
        let claimed_next_run_at = store.get_cron_job(&job.id).unwrap().unwrap().next_run_at;
        scheduler.set_enabled(&job.id, false).unwrap();
        let resumed = scheduler.set_enabled(&job.id, true).unwrap();
        // Even when pause+resume recomputes the identical `next_run_at` timestamp (ABA),
        // `schedule_generation` advances so the stale in-flight completion cannot clobber status.
        assert_eq!(resumed.next_run_at, claimed_next_run_at);
        assert_eq!(resumed.last_status, None);
        release.notify_one();
        timeout(Duration::from_secs(1), tick)
            .await
            .unwrap()
            .unwrap()
            .unwrap();

        let current = store.get_cron_job(&job.id).unwrap().unwrap();
        assert_eq!(current.next_run_at, resumed.next_run_at);
        assert_eq!(current.last_status, None);
        assert_eq!(store.list_cron_runs(&job.id, 10).unwrap().len(), 0);
    }

    #[tokio::test]
    async fn shutdown_prevents_a_queued_job_from_starting() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let now = OffsetDateTime::now_utc();
        let mut blocker = create_job(&scheduler, "blocker", "* * * * *");
        blocker.created_at = now - time::Duration::minutes(2);
        store.upsert_cron_job(&blocker).unwrap();
        mark_due(&store, &blocker.id, now);
        let mut queued = create_job(&scheduler, "queued", "* * * * *");
        queued.created_at = now - time::Duration::minutes(1);
        store.upsert_cron_job(&queued).unwrap();
        mark_due(&store, &queued.id, now);

        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let queued_calls = Arc::new(AtomicUsize::new(0));
        let executor = {
            let started = started.clone();
            let release = release.clone();
            let queued_calls = queued_calls.clone();
            move |job: CronJobRecord| {
                let started = started.clone();
                let release = release.clone();
                let queued_calls = queued_calls.clone();
                Box::pin(async move {
                    if job.name == "blocker" {
                        started.notify_one();
                        release.notified().await;
                    } else {
                        queued_calls.fetch_add(1, Ordering::SeqCst);
                    }
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "completed".to_owned(),
                    })
                }) as JobFuture<'static>
            }
        };
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let running = tokio::spawn({
            let scheduler = scheduler.clone();
            async move {
                scheduler
                    .run_loop(Arc::new(executor), Duration::from_millis(1), shutdown_rx)
                    .await
            }
        });
        timeout(Duration::from_secs(1), started.notified())
            .await
            .unwrap();
        shutdown_tx.send(true).unwrap();
        release.notify_one();
        timeout(Duration::from_secs(1), running)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(queued_calls.load(Ordering::SeqCst), 0);
        assert!(store.list_cron_runs(&queued.id, 10).unwrap().is_empty());
        // Queued job was never claimed before shutdown so it remains due on next startup.
        assert_eq!(
            store.get_cron_job(&queued.id).unwrap().unwrap().next_run_at,
            Some(now)
        );
    }

    #[tokio::test]
    async fn deleting_an_in_flight_job_does_not_fail_tick_or_run_loop() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let now = OffsetDateTime::now_utc();
        let job = create_job(&scheduler, "ephemeral", "* * * * *");
        mark_due(&store, &job.id, now);
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let executor = {
            let started = started.clone();
            let release = release.clone();
            move |_job: CronJobRecord| {
                let started = started.clone();
                let release = release.clone();
                Box::pin(async move {
                    started.notify_one();
                    release.notified().await;
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "finished after delete".to_owned(),
                    })
                }) as JobFuture<'static>
            }
        };
        let tick = tokio::spawn({
            let scheduler = scheduler.clone();
            async move { scheduler.tick_once(now, &executor).await }
        });
        timeout(Duration::from_secs(1), started.notified())
            .await
            .unwrap();
        assert!(scheduler.delete_job(&job.id).unwrap());
        release.notify_one();
        let runs = timeout(Duration::from_secs(1), tick)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(runs.len(), 0);
        assert!(store.get_cron_job(&job.id).unwrap().is_none());
    }

    #[tokio::test]
    async fn manual_run_on_paused_job_with_next_run_updates_status_and_preserves_schedule() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let now = utc(2026, 12, 12, 10, 0);
        let preserved_next = utc(2026, 12, 12, 11, 0);
        let mut job = create_job(&scheduler, "paused-with-schedule", "0 * * * *");
        job.enabled = false;
        job.next_run_at = Some(preserved_next);
        store.upsert_cron_job(&job).unwrap();

        let run = scheduler
            .run_job_now(&job.id, now, &success_executor())
            .await
            .unwrap();
        assert_eq!(run.status, "success");
        let after = store.get_cron_job(&job.id).unwrap().unwrap();
        assert!(!after.enabled);
        assert_eq!(after.next_run_at, Some(preserved_next));
        assert_eq!(after.last_run_at, Some(now));
        assert_eq!(after.last_status.as_deref(), Some("success"));
    }

    #[tokio::test]
    async fn dropped_shutdown_sender_stops_run_loop_immediately() {
        let (scheduler, _store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        drop(shutdown_tx);
        timeout(
            Duration::from_secs(1),
            scheduler.run_loop(
                Arc::new(success_executor()),
                Duration::from_secs(60),
                shutdown_rx,
            ),
        )
        .await
        .unwrap()
        .unwrap();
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

    struct CancelAwareExecutor {
        started: Arc<tokio::sync::Notify>,
        cancelled: Arc<std::sync::atomic::AtomicBool>,
        fast_done: Arc<tokio::sync::Notify>,
    }

    impl JobExecutor for CancelAwareExecutor {
        fn execute(&self, job: CronJobRecord) -> JobFuture<'_> {
            let (_tx, rx) = watch::channel(false);
            self.execute_with_cancel(job, rx)
        }

        fn execute_with_cancel(
            &self,
            job: CronJobRecord,
            mut cancel: watch::Receiver<bool>,
        ) -> JobFuture<'_> {
            let started = Arc::clone(&self.started);
            let cancelled = Arc::clone(&self.cancelled);
            let fast_done = Arc::clone(&self.fast_done);
            Box::pin(async move {
                if job.name == "hanging" {
                    started.notify_one();
                    wait_for_shutdown(&mut cancel).await;
                    cancelled.store(true, Ordering::SeqCst);
                    Err(HermesError::Cancelled("cancelled".to_owned()))
                } else {
                    fast_done.notify_one();
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "fast-ok".to_owned(),
                    })
                }
            })
        }
    }

    #[tokio::test]
    async fn job_timeout_cancels_hanging_job_without_blocking_other_jobs_or_shutdown() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let clamped = CronScheduler::new(store.clone(), 2, MissedRunPolicy::RunOnce).unwrap();
        assert_eq!(clamped.job_timeout(), DEFAULT_JOB_TIMEOUT);
        assert_eq!(
            clamped
                .with_job_timeout(Duration::from_millis(10))
                .job_timeout(),
            Duration::from_secs(1)
        );

        let scheduler = Arc::new(
            CronScheduler::new(store.clone(), 2, MissedRunPolicy::RunOnce)
                .unwrap()
                .with_test_job_timeout(Duration::from_millis(60)),
        );
        let now = OffsetDateTime::now_utc();
        let hanging = create_job(&scheduler, "hanging", "* * * * *");
        let fast = create_job(&scheduler, "fast", "* * * * *");
        mark_due(&store, &hanging.id, now);
        mark_due(&store, &fast.id, now);

        let started = Arc::new(tokio::sync::Notify::new());
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let fast_done = Arc::new(tokio::sync::Notify::new());
        let executor: Arc<dyn JobExecutor> = Arc::new(CancelAwareExecutor {
            started: Arc::clone(&started),
            cancelled: Arc::clone(&cancelled),
            fast_done: Arc::clone(&fast_done),
        });

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let running = tokio::spawn({
            let scheduler = Arc::clone(&scheduler);
            async move {
                scheduler
                    .run_loop(executor, Duration::from_millis(5), shutdown_rx)
                    .await
            }
        });

        timeout(Duration::from_secs(1), fast_done.notified())
            .await
            .unwrap();
        timeout(Duration::from_secs(1), async {
            while store.list_cron_runs(&hanging.id, 10).unwrap().is_empty() {
                sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .unwrap();

        assert!(cancelled.load(Ordering::SeqCst));
        let hanging_runs = store.list_cron_runs(&hanging.id, 10).unwrap();
        assert_eq!(hanging_runs[0].status, "failed");
        assert!(hanging_runs[0].summary.contains("timed out"));

        let fast_runs = store.list_cron_runs(&fast.id, 10).unwrap();
        assert_eq!(fast_runs[0].status, "success");

        shutdown_tx.send(true).unwrap();
        timeout(Duration::from_secs(1), running)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn transient_tick_errors_back_off_without_exiting_run_loop() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        scheduler.fail_next_ticks.store(2, Ordering::SeqCst);
        let job = create_job(&scheduler, "recoverable", "* * * * *");
        mark_due(&store, &job.id, OffsetDateTime::now_utc());

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let running = tokio::spawn({
            let scheduler = Arc::clone(&scheduler);
            async move {
                scheduler
                    .run_loop_with_backoff(
                        Arc::new(success_executor()),
                        Duration::from_millis(5),
                        shutdown_rx,
                        Duration::from_millis(5),
                        Duration::from_millis(20),
                        Duration::from_millis(200),
                    )
                    .await
            }
        });

        timeout(Duration::from_secs(1), async {
            while store.list_cron_runs(&job.id, 10).unwrap().is_empty() {
                sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        assert!(!running.is_finished());
        assert_eq!(scheduler.fail_next_ticks.load(Ordering::SeqCst), 0);
        assert_eq!(
            store.list_cron_runs(&job.id, 10).unwrap()[0].status,
            "success"
        );

        shutdown_tx.send(true).unwrap();
        timeout(Duration::from_secs(1), running)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }

    #[tokio::test]
    async fn shutdown_signals_cancel_and_exits_promptly_for_in_flight_job() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = Arc::new(
            CronScheduler::new(store.clone(), 1, MissedRunPolicy::RunOnce)
                .unwrap()
                .with_job_timeout(Duration::from_secs(60)),
        );
        let job = create_job(&scheduler, "hanging", "* * * * *");
        mark_due(&store, &job.id, OffsetDateTime::now_utc());

        let started = Arc::new(tokio::sync::Notify::new());
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let fast_done = Arc::new(tokio::sync::Notify::new());
        let executor: Arc<dyn JobExecutor> = Arc::new(CancelAwareExecutor {
            started: Arc::clone(&started),
            cancelled: Arc::clone(&cancelled),
            fast_done,
        });

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let running = tokio::spawn({
            let scheduler = Arc::clone(&scheduler);
            async move {
                scheduler
                    .run_loop(executor, Duration::from_millis(10), shutdown_rx)
                    .await
            }
        });

        timeout(Duration::from_secs(1), started.notified())
            .await
            .unwrap();
        shutdown_tx.send(true).unwrap();
        timeout(Duration::from_secs(1), running)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(cancelled.load(Ordering::SeqCst));
        let runs = store.list_cron_runs(&job.id, 10).unwrap();
        assert_eq!(runs[0].status, "failed");
        assert!(runs[0].summary.contains("cancelled"));
    }

    #[test]
    fn create_job_rejects_impossible_schedule() {
        let (scheduler, _store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let error = scheduler
            .create_job("impossible", "0 0 31 2 *", "work", "test", None)
            .unwrap_err();
        assert!(
            matches!(&error, HermesError::Validation(message) if message == "schedule has no future occurrence"),
            "unexpected error: {error}"
        );
        assert!(scheduler.list_jobs().unwrap().is_empty());
    }

    #[test]
    fn create_job_rejects_control_characters_in_routing_fields() {
        let (scheduler, _store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let cases = [
            ("bad\nname", "test", None),
            ("ok", "bad\x1bplatform", None),
            ("ok", "test", Some("bad\0target".to_owned())),
        ];

        for (name, platform, target) in cases {
            assert!(matches!(
                scheduler.create_job(name, "* * * * *", "work", platform, target),
                Err(HermesError::Validation(message)) if message.contains("control characters")
            ));
        }
        assert!(scheduler.list_jobs().unwrap().is_empty());
    }

    #[test]
    fn create_job_rejects_oversized_fields() {
        let (scheduler, _store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let long_name = "a".repeat(MAX_CRON_NAME_BYTES + 1);
        assert!(matches!(
            scheduler.create_job(&long_name, "* * * * *", "work", "test", None),
            Err(HermesError::Validation(_))
        ));

        let long_schedule = format!("* * * * *{}", " ".repeat(MAX_CRON_SCHEDULE_BYTES));
        assert!(matches!(
            scheduler.create_job("ok", &long_schedule, "work", "test", None),
            Err(HermesError::Validation(_))
        ));

        let long_prompt = "p".repeat(MAX_CRON_PROMPT_BYTES + 1);
        assert!(matches!(
            scheduler.create_job("ok", "* * * * *", &long_prompt, "test", None),
            Err(HermesError::Validation(_))
        ));

        let long_platform = "p".repeat(MAX_CRON_PLATFORM_BYTES + 1);
        assert!(matches!(
            scheduler.create_job("ok", "* * * * *", "work", &long_platform, None),
            Err(HermesError::Validation(_))
        ));

        let padded_platform = " ".repeat(MAX_CRON_PLATFORM_BYTES + 1) + "cli";
        assert!(matches!(
            scheduler.create_job("ok", "* * * * *", "work", &padded_platform, None),
            Err(HermesError::Validation(_))
        ));

        let long_target = "t".repeat(MAX_CRON_TARGET_BYTES + 1);
        assert!(matches!(
            scheduler.create_job("ok", "* * * * *", "work", "test", Some(long_target)),
            Err(HermesError::Validation(_))
        ));
    }

    #[test]
    fn create_job_enforces_max_job_count() {
        let (scheduler, store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let template = create_job(&scheduler, "seed", "* * * * *");
        for index in 1..MAX_CRON_JOBS {
            let mut extra = duplicate_job(&template);
            extra.id = format!("seed-{index}");
            extra.name = format!("seed-{index}");
            store.upsert_cron_job(&extra).unwrap();
        }
        assert!(matches!(
            scheduler.create_job("overflow", "* * * * *", "work", "test", None),
            Err(HermesError::Validation(_))
        ));
    }

    #[tokio::test]
    async fn concurrent_run_job_now_rejects_overlap_and_releases_on_finish_or_drop() {
        let (scheduler, store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        let job = create_job(&scheduler, "exclusive", "* * * * *");
        let now = utc(2026, 12, 12, 10, 0);
        mark_due(&store, &job.id, now);

        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let blocking_executor = {
            let started = Arc::clone(&started);
            let release = Arc::clone(&release);
            move |_job: CronJobRecord| -> JobFuture<'static> {
                let started = Arc::clone(&started);
                let release = Arc::clone(&release);
                Box::pin(async move {
                    started.notify_one();
                    release.notified().await;
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "done".to_owned(),
                    })
                })
            }
        };

        let first = tokio::spawn({
            let scheduler = Arc::clone(&scheduler);
            let id = job.id.clone();
            let executor = blocking_executor.clone();
            async move { scheduler.run_job_now(&id, now, &executor).await }
        });
        timeout(Duration::from_secs(1), started.notified())
            .await
            .unwrap();

        let duplicate = scheduler
            .run_job_now(&job.id, now, &success_executor())
            .await
            .unwrap_err();
        assert!(matches!(duplicate, HermesError::Conflict(_)), "{duplicate}");

        // Scheduled tick also skips the already in-flight job without overlapping.
        assert!(
            scheduler
                .tick_once(now, &success_executor())
                .await
                .unwrap()
                .is_empty()
        );

        release.notify_one();
        let first_run = timeout(Duration::from_secs(1), first)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(first_run.status, "success");

        // Cancelling/dropping an in-flight run_job_now releases the guard as well.
        let second = tokio::spawn({
            let scheduler = Arc::clone(&scheduler);
            let id = job.id.clone();
            async move { scheduler.run_job_now(&id, now, &blocking_executor).await }
        });
        timeout(Duration::from_secs(1), started.notified())
            .await
            .unwrap();
        second.abort();
        let _ = second.await;

        let third = scheduler
            .run_job_now(&job.id, now, &success_executor())
            .await
            .unwrap();
        assert_eq!(third.status, "success");
    }

    #[tokio::test]
    async fn execute_and_record_sanitizes_truncates_and_advances_finished_at() {
        let directory = tempdir().unwrap();
        let mut secrets = SecretScope::load(&directory.path().join(".env"), false).unwrap();
        secrets
            .set("CRON_SECRET", "super-secret-token-999")
            .unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = CronScheduler::new(store.clone(), 1, MissedRunPolicy::RunOnce)
            .unwrap()
            .with_secret_scope(secrets);
        let job = create_job(&scheduler, "noisy", "* * * * *");
        let now = utc(2026, 12, 12, 10, 0);

        let executor = |_job: CronJobRecord| -> JobFuture<'static> {
            Box::pin(async {
                sleep(Duration::from_millis(15)).await;
                let mut text = "line1\nline2\r\t\x1b[31m\x00super-secret-token-999 ".to_owned();
                text.push_str(&"é".repeat(12 * 1024));
                Ok(JobDispatchResult {
                    ok: true,
                    summary: text,
                })
            })
        };

        let run = scheduler
            .run_job_now(&job.id, now, &executor)
            .await
            .unwrap();
        assert!(run.summary.len() <= MAX_CRON_SUMMARY_BYTES);
        assert!(run.summary.starts_with("line1 line2  [31m[REDACTED] "));
        assert!(!run.summary.contains("super-secret-token-999"));
        assert!(!run.summary.chars().any(char::is_control));
        assert!(
            run.finished_at > Some(now),
            "expected finished_at > {now}, got {:?}",
            run.finished_at
        );
    }

    #[tokio::test]
    async fn record_schedule_failure_sanitizes_and_redacts_persisted_summary() {
        let directory = tempdir().unwrap();
        let mut secrets = SecretScope::load(&directory.path().join(".env"), false).unwrap();
        secrets
            .set("SCHED_SECRET", "leaked-sched-secret-42")
            .unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = CronScheduler::new(store.clone(), 1, MissedRunPolicy::RunOnce)
            .unwrap()
            .with_secret_scope(secrets);
        let now = utc(2026, 12, 12, 10, 0);
        let mut job = create_job(&scheduler, "bad-sched", "* * * * *");
        job.next_run_at = Some(now);
        store.upsert_cron_job(&job).unwrap();

        let run = scheduler
            .record_schedule_failure(&job, now, "bad\n\x1b\x00leaked-sched-secret-42\treason")
            .await
            .unwrap()
            .unwrap();
        assert!(!run.summary.contains("leaked-sched-secret-42"));
        assert!(run.summary.contains("[REDACTED]"));
        assert!(!run.summary.chars().any(char::is_control));
        assert_eq!(
            store.list_cron_runs(&job.id, 1).unwrap()[0].summary,
            run.summary
        );
    }

    #[test]
    fn redact_log_text_redacts_job_name_secrets_and_control_characters() {
        let directory = tempdir().unwrap();
        let mut secrets = SecretScope::load(&directory.path().join(".env"), false).unwrap();
        let secret = concat!("job-", "name-secret-token-77");
        secrets.set("JOB_NAME_SECRET", secret).unwrap();

        // A job name routed through the unusable-schedule tracing path must
        // never leak its secret or forge extra log lines.
        let raw_name = format!("invoice\r\n{secret}\treport\x1bfinal");
        let redacted = redact_log_text(&raw_name, Some(&secrets));

        assert!(!redacted.contains(secret));
        assert!(redacted.contains("[REDACTED]"));
        assert!(!redacted.contains('\r'));
        assert!(!redacted.contains('\n'));
        assert!(!redacted.chars().any(char::is_control));
    }

    #[tokio::test]
    async fn queued_job_going_stale_while_waiting_for_permit_is_skipped() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::Skip);
        let scheduled_at = utc(2026, 12, 12, 10, 0);
        // Start 500 ms before the next minute boundary so both jobs are current at scan time
        // even under slow `spawn_blocking` scheduling, then hold the sole permit across 10:01:00
        // (700 ms) so `queued` becomes stale before its permit.
        let now = scheduled_at + time::Duration::milliseconds(59_500);
        let mut blocker = create_job(&scheduler, "blocker", "* * * * *");
        blocker.created_at = scheduled_at - time::Duration::minutes(2);
        store.upsert_cron_job(&blocker).unwrap();
        mark_due(&store, &blocker.id, scheduled_at);
        let mut queued = create_job(&scheduler, "queued", "* * * * *");
        queued.created_at = scheduled_at - time::Duration::minutes(1);
        store.upsert_cron_job(&queued).unwrap();
        mark_due(&store, &queued.id, scheduled_at);

        let queued_calls = Arc::new(AtomicUsize::new(0));
        let executor = {
            let queued_calls = Arc::clone(&queued_calls);
            move |job: CronJobRecord| -> JobFuture<'static> {
                let queued_calls = Arc::clone(&queued_calls);
                Box::pin(async move {
                    if job.name == "blocker" {
                        sleep(Duration::from_millis(700)).await;
                    } else {
                        queued_calls.fetch_add(1, Ordering::SeqCst);
                    }
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "done".to_owned(),
                    })
                })
            }
        };

        let runs = scheduler.tick_once(now, &executor).await.unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].job_id, blocker.id);
        assert_eq!(queued_calls.load(Ordering::SeqCst), 0);
        let updated = store.get_cron_job(&queued.id).unwrap().unwrap();
        assert_eq!(
            updated.next_run_at,
            Some(scheduled_at + time::Duration::minutes(2))
        );
    }

    #[tokio::test]
    async fn tick_once_preserves_completed_runs_when_another_job_errors() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let now = utc(2026, 12, 12, 10, 0);
        let mut first = create_job(&scheduler, "first", "* * * * *");
        first.created_at = now - time::Duration::minutes(2);
        store.upsert_cron_job(&first).unwrap();
        mark_due(&store, &first.id, now);
        let mut second = create_job(&scheduler, "second", "* * * * *");
        second.created_at = now - time::Duration::minutes(1);
        store.upsert_cron_job(&second).unwrap();
        mark_due(&store, &second.id, now);
        let first_id = first.id.clone();

        // With concurrency 1, closing the semaphore inside `first` forces `second` to
        // fail `acquire_owned()` with `Err(HermesError::Cancelled)` while `first` finishes.
        let sem = Arc::clone(&scheduler.semaphore);
        let executor = move |job: CronJobRecord| -> JobFuture<'static> {
            let sem = Arc::clone(&sem);
            let is_first = job.id == first_id;
            Box::pin(async move {
                assert!(
                    is_first,
                    "second job must not execute after semaphore closes"
                );
                sem.close();
                Ok(JobDispatchResult {
                    ok: true,
                    summary: "ok".to_owned(),
                })
            })
        };
        let runs = scheduler.tick_once(now, &executor).await.unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].job_id, first.id);
        assert_eq!(runs[0].status, "success");
        assert_eq!(store.list_cron_runs(&second.id, 10).unwrap().len(), 0);
    }

    #[tokio::test]
    async fn completed_runs_enqueue_delivery_when_platform_and_target_set() {
        let directory = tempdir().unwrap();
        let queue = Arc::new(DeliveryQueue::open(directory.path()).unwrap());
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = CronScheduler::new(store.clone(), 2, MissedRunPolicy::RunOnce)
            .unwrap()
            .with_delivery_queue(Arc::clone(&queue));
        let now = utc(2026, 12, 12, 10, 0);

        let mut delivered = create_job(&scheduler, "deliver me", "* * * * *");
        delivered.target = Some("sess-1".to_owned());
        store.upsert_cron_job(&delivered).unwrap();
        mark_due(&store, &delivered.id, now);
        let untargeted = create_job(&scheduler, "no target", "* * * * *");
        mark_due(&store, &untargeted.id, now);
        let mut unplatformed = create_job(&scheduler, "no platform", "* * * * *");
        unplatformed.platform = String::new();
        unplatformed.target = Some("sess-2".to_owned());
        store.upsert_cron_job(&unplatformed).unwrap();
        mark_due(&store, &unplatformed.id, now);

        let runs = scheduler.tick_once(now, &success_executor()).await.unwrap();
        assert_eq!(runs.len(), 3);
        let status = queue.status().unwrap();
        assert_eq!(status.pending, 1);
        let pending = queue.pending().unwrap();
        let run = runs.iter().find(|run| run.job_id == delivered.id).unwrap();
        assert_eq!(
            pending[0].replay_marker,
            format!("cron:{}:{}", delivered.id, run.id)
        );
        assert_eq!(pending[0].job_id, delivered.id);
        assert_eq!(pending[0].run_id, run.id.to_string());
        assert_eq!(pending[0].platform, "test");
        assert_eq!(pending[0].target, "sess-1");
        assert_eq!(pending[0].payload, "completed");
        assert!(!pending[0].is_reconnect_report);
        assert_eq!(pending[0].attempts, 0);
    }

    #[tokio::test]
    async fn delivery_enqueue_failure_does_not_fail_the_run() {
        let directory = tempdir().unwrap();
        let queue = Arc::new(DeliveryQueue::open(directory.path()).unwrap());
        // Removing the queue directory makes every snapshot write fail.
        std::fs::remove_dir(directory.path()).unwrap();
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = CronScheduler::new(store.clone(), 1, MissedRunPolicy::RunOnce)
            .unwrap()
            .with_delivery_queue(queue);
        let now = utc(2026, 12, 12, 10, 0);
        let mut job = create_job(&scheduler, "undeliverable", "* * * * *");
        job.target = Some("sess-1".to_owned());
        store.upsert_cron_job(&job).unwrap();
        mark_due(&store, &job.id, now);

        let runs = scheduler.tick_once(now, &success_executor()).await.unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].status, "success");
        assert_eq!(runs[0].summary, "completed");
        assert_eq!(store.list_cron_runs(&job.id, 10).unwrap().len(), 1);
    }

    #[tokio::test]
    async fn run_now_executes_job_through_configured_executor() {
        let bare = CronScheduler::new(
            Arc::new(StateStore::open_in_memory().unwrap()),
            1,
            MissedRunPolicy::RunOnce,
        )
        .unwrap();
        let error = bare.run_now("missing").await.unwrap_err();
        assert!(
            matches!(error, HermesError::Tool(ref message) if message.contains("requires an active scheduler")),
            "unexpected error: {error:?}"
        );

        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = Arc::new(
            CronScheduler::new(store.clone(), 1, MissedRunPolicy::RunOnce)
                .unwrap()
                .with_executor(Arc::new(success_executor())),
        );
        let error = scheduler.run_now("missing").await.unwrap_err();
        assert!(matches!(error, HermesError::NotFound(_)), "{error:?}");

        let job = create_job(&scheduler, "manual", "@daily");
        let run = scheduler.run_now(&job.id).await.unwrap();
        assert_eq!(run.status, "success");
        assert_eq!(run.summary, "completed");
        assert_eq!(store.list_cron_runs(&job.id, 10).unwrap().len(), 1);
        let updated = store.get_cron_job(&job.id).unwrap().unwrap();
        assert_eq!(updated.last_status.as_deref(), Some("success"));
    }

    #[test]
    fn with_job_timeout_clamps_duration_max_and_keeps_lease_bounded() {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = CronScheduler::new(store, 1, MissedRunPolicy::RunOnce)
            .unwrap()
            .with_job_timeout(Duration::MAX);
        assert_eq!(scheduler.job_timeout(), MAX_JOB_TIMEOUT);
        let lease_secs = scheduler.claim_lease_secs();
        assert_ne!(lease_secs, u64::MAX);
        assert!(lease_secs <= MAX_JOB_TIMEOUT.as_secs() + 60);
    }

    #[test]
    fn clamp_poll_interval_clamps_duration_max_and_zero() {
        assert_eq!(clamp_poll_interval(Duration::MAX), MAX_POLL_INTERVAL);
        assert_eq!(clamp_poll_interval(Duration::ZERO), MIN_POLL_INTERVAL);
        assert_eq!(
            clamp_poll_interval(Duration::from_millis(5)),
            MIN_POLL_INTERVAL
        );
    }

    #[test]
    fn sanitize_summary_bounds_oversized_input_and_redacts_secrets() {
        let token = concat!("sk-", "0123456789abcdef");
        let mut raw = String::from("leaked ");
        raw.push_str(token);
        raw.push_str(&"x".repeat(256 * 1024));
        raw.push(' ');
        raw.push_str(token);
        assert!(raw.len() > MAX_CRON_SUMMARY_PRE_REDACT_BYTES);

        let sanitized = sanitize_summary(&raw, None);

        assert!(sanitized.len() <= MAX_CRON_SUMMARY_BYTES);
        assert!(!sanitized.contains(token));
        assert!(sanitized.contains("[REDACTED]"));
        assert!(!sanitized.chars().any(char::is_control));
    }

    #[test]
    fn create_job_rejects_whitespace_only_target() {
        let (scheduler, _store) = test_scheduler(2, MissedRunPolicy::RunOnce);
        for target in ["", "   ", " \t\r\n "] {
            assert!(
                matches!(
                    scheduler.create_job(
                        "ok",
                        "* * * * *",
                        "work",
                        "test",
                        Some(target.to_owned())
                    ),
                    Err(HermesError::Validation(message))
                        if message.contains("target must not be empty")
                ),
                "expected whitespace-only target rejection for {target:?}"
            );
        }
        assert!(
            scheduler
                .create_job("ok", "* * * * *", "work", "test", Some("sess-1".to_owned()))
                .is_ok()
        );
        assert!(
            scheduler
                .create_job("ok", "* * * * *", "work", "test", None)
                .is_ok()
        );
        assert_eq!(scheduler.list_jobs().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn run_job_now_on_missing_job_returns_not_found_and_releases_guard() {
        let (scheduler, _store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        // The in-flight guard is acquired before the store lookup, so a missing
        // job must release it cleanly instead of stranding a phantom entry that
        // would turn a retry into a Conflict.
        for _ in 0..2 {
            let error = scheduler
                .run_job_now("missing", OffsetDateTime::now_utc(), &success_executor())
                .await
                .unwrap_err();
            assert!(matches!(error, HermesError::NotFound(_)));
        }
    }

    #[tokio::test]
    async fn run_job_now_deleted_mid_execution_records_no_stray_run_or_delivery() {
        let directory = tempdir().unwrap();
        let queue = Arc::new(DeliveryQueue::open(directory.path()).unwrap());
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = Arc::new(
            CronScheduler::new(store.clone(), 1, MissedRunPolicy::RunOnce)
                .unwrap()
                .with_delivery_queue(Arc::clone(&queue)),
        );
        let now = utc(2026, 12, 12, 10, 0);
        let mut job = create_job(&scheduler, "vanishing", "* * * * *");
        job.target = Some("sess-1".to_owned());
        store.upsert_cron_job(&job).unwrap();

        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let executor = {
            let started = Arc::clone(&started);
            let release = Arc::clone(&release);
            move |_job: CronJobRecord| -> JobFuture<'static> {
                let started = Arc::clone(&started);
                let release = Arc::clone(&release);
                Box::pin(async move {
                    started.notify_one();
                    release.notified().await;
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "stray".to_owned(),
                    })
                })
            }
        };

        let handle = tokio::spawn({
            let scheduler = Arc::clone(&scheduler);
            let id = job.id.clone();
            async move { scheduler.run_job_now(&id, now, &executor).await }
        });
        timeout(Duration::from_secs(1), started.notified())
            .await
            .unwrap();
        assert!(scheduler.delete_job(&job.id).unwrap());
        release.notify_one();
        let result = timeout(Duration::from_secs(1), handle)
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(result, Err(HermesError::NotFound(_))));
        assert!(store.list_cron_runs(&job.id, 10).unwrap().is_empty());
        assert_eq!(queue.status().unwrap().pending, 0);
    }

    #[tokio::test]
    async fn deleting_an_in_flight_scheduled_job_records_no_run_or_delivery() {
        let directory = tempdir().unwrap();
        let queue = Arc::new(DeliveryQueue::open(directory.path()).unwrap());
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        let scheduler = Arc::new(
            CronScheduler::new(store.clone(), 1, MissedRunPolicy::RunOnce)
                .unwrap()
                .with_delivery_queue(Arc::clone(&queue)),
        );
        let now = utc(2026, 12, 12, 10, 0);
        let mut job = create_job(&scheduler, "vanishing-scheduled", "* * * * *");
        job.target = Some("sess-1".to_owned());
        store.upsert_cron_job(&job).unwrap();
        mark_due(&store, &job.id, now);

        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let executor = {
            let started = Arc::clone(&started);
            let release = Arc::clone(&release);
            move |_job: CronJobRecord| -> JobFuture<'static> {
                let started = Arc::clone(&started);
                let release = Arc::clone(&release);
                Box::pin(async move {
                    started.notify_one();
                    release.notified().await;
                    Ok(JobDispatchResult {
                        ok: true,
                        summary: "stray post-delete summary".to_owned(),
                    })
                })
            }
        };

        let tick = tokio::spawn({
            let scheduler = Arc::clone(&scheduler);
            async move { scheduler.tick_once(now, &executor).await }
        });
        timeout(Duration::from_secs(1), started.notified())
            .await
            .unwrap();
        // The delete commits while the executor is still in flight — before
        // the delete-serialized record-and-deliver critical section starts —
        // so that section must observe the missing job and skip both run
        // persistence and the delivery enqueue.
        assert!(scheduler.delete_job(&job.id).unwrap());
        release.notify_one();
        let runs = timeout(Duration::from_secs(1), tick)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(runs.is_empty());
        assert!(store.list_cron_runs(&job.id, 10).unwrap().is_empty());
        assert_eq!(queue.status().unwrap().pending, 0);
        assert!(store.get_cron_job(&job.id).unwrap().is_none());
    }

    #[tokio::test]
    async fn delete_job_waits_for_the_record_and_delivery_critical_section() {
        let (scheduler, store) = test_scheduler(1, MissedRunPolicy::RunOnce);
        let job = create_job(&scheduler, "serialized-delete", "* * * * *");

        // Model an in-flight `execute_and_record` critical section by holding
        // the lock it takes across run persistence and delivery enqueue; the
        // holder runs on the blocking pool so the async runtime never blocks.
        let lock = Arc::clone(&scheduler.delivery_delete_lock);
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let holder = tokio::task::spawn_blocking(move || {
            let _guard = lock_mutex(&lock);
            held_tx.send(()).expect("critical-section holder signal");
            release_rx.recv().expect("critical-section holder release");
        });
        held_rx.recv().unwrap();

        let deleter = tokio::task::spawn_blocking({
            let scheduler = Arc::clone(&scheduler);
            let id = job.id.clone();
            move || scheduler.delete_job(&id)
        });
        // The delete is blocked on the same lock the record+delivery section
        // holds, so a job can never be cascaded away between a run being
        // recorded and its delivery being enqueued.
        sleep(Duration::from_millis(100)).await;
        assert!(!deleter.is_finished());

        release_tx.send(()).unwrap();
        holder.await.unwrap();
        assert!(deleter.await.unwrap().unwrap());
        assert!(store.get_cron_job(&job.id).unwrap().is_none());
    }
}
