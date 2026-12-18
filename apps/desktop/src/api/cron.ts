import { stampRowsWithOwningConnection } from '@/lib/session-owner-stamp'
import type {
  AutomationBlueprint,
  CronCancelResult,
  CronDeliveryTarget,
  CronForecast,
  CronJob,
  CronJobCreatePayload,
  CronJobUpdates,
  CronJobUsage,
  CronRunUsage
} from '@/types/cron'
import type { SessionInfo } from '@/types/hermes'

import {
  capabilityScoped,
  connectionScoped,
  getApiRequestConnection,
  hermesApi,
  hermesApiAs,
  profileScoped,
  resolveOwnerNow,
  STARTUP_REQUEST_TIMEOUT_MS
} from './client'

/** A routine's owner: its agent (profile) and, when pinned, the machine (connection) serving it. The
 *  per-job calls below take one so a surface listing several agents' routines acts on each in its own
 *  profile; without it they keep the ambient scope, exactly as before. */
export interface CronOwnerScope {
  connectionId?: null | string
  profile?: null | string
}

function cronScoped(owner?: CronOwnerScope) {
  return owner ? capabilityScoped(owner) : { ...profileScoped(), ...connectionScoped() }
}

/** `?profile=` names the owning profile for the backend (a hint it verifies for per-job calls). */
function ownerQuery(owner: CronOwnerScope | undefined, joiner: '?' | '&' = '?'): string {
  const profile = owner?.profile?.trim()

  return profile ? `${joiner}profile=${encodeURIComponent(profile)}` : ''
}

// The cron trigger endpoint intentionally waits for the whole job so its
// response reflects the persisted execution result. Agent jobs can run far
// longer than the Electron fetch default; keep this override local to the one
// synchronous long-operation endpoint rather than weakening all API timeouts.
const CRON_TRIGGER_REQUEST_TIMEOUT_MS = 24 * 60 * 60 * 1000

// Cron jobs are stored per-profile (<HERMES_HOME>/cron/jobs.json), and the
// backend's list endpoint defaults to 'all'. Pass a concrete profile key to
// list just that profile's jobs, or 'all' for the unified cross-profile view.
// Omitting the arg keeps the legacy 'all' default for non-profile callers.
// profileScoped() still rides along for backend-process routing.
export function getCronJobs(profile?: string): Promise<CronJob[]> {
  const suffix = profile ? `?profile=${encodeURIComponent(profile)}` : ''

  return hermesApi<CronJob[]>({
    ...profileScoped(),
    ...connectionScoped(),
    path: `/api/cron/jobs${suffix}`,
    timeoutMs: STARTUP_REQUEST_TIMEOUT_MS
  })
}

export function getCronJob(jobId: string): Promise<CronJob> {
  return hermesApi<CronJob>({
    ...profileScoped(),
    ...connectionScoped(),
    path: `/api/cron/jobs/${encodeURIComponent(jobId)}`
  })
}

/** A Run-history row: a run session, plus the verdict of its own matched scheduler execution, the
 *  run's whole usage (absent on a row with no agent session behind it, and on older backends) and,
 *  for a re-try of an occurrence an earlier attempt already fired, its attempt number. */
export interface CronRunRow extends SessionInfo {
  execution_outcome?: { delivery_outcome?: string; status: string }
  retry_attempt?: number
  run_usage?: CronRunUsage
}

/** Each of one agent's routines with its checks, model runs and spend over `days` (7, 30 or 90). */
export async function getCronUsage(days: number, scope: CronOwnerScope, jobId?: string): Promise<CronJobUsage[]> {
  const job = jobId ? `&job_id=${encodeURIComponent(jobId)}` : ''

  const { jobs } = await hermesApi<{ jobs: CronJobUsage[] }>({
    ...cronScoped(scope),
    path: `/api/cron/usage?days=${days}${job}${ownerQuery(scope, '&')}`
  })

  return jobs ?? []
}

export interface CronForecastRequest {
  schedule: string
  /** The run limit; with `completed`, the runs it leaves cap the count. With `jobId`, omit it to let
   *  the backend derive the limit the save would store; `0` is an explicit "no limit". */
  repeat?: null | number
  completed?: number
  timezone?: null | string
  /** A saved routine: the forecast starts from its pinned zone, stored next fire and run count. */
  jobId?: null | string
}

/** How many checks a schedule would make over the next day, read by the scheduler itself. */
export function getCronForecast(request: CronForecastRequest, scope?: CronOwnerScope): Promise<CronForecast> {
  const params = new URLSearchParams({ schedule: request.schedule })

  if (request.repeat !== undefined && request.repeat !== null) {
    params.set('repeat', String(request.repeat))
    params.set('completed', String(request.completed ?? 0))
  }

  if (request.jobId) {
    params.set('job_id', request.jobId)
  }

  if (request.timezone) {
    params.set('timezone', request.timezone)
  }

  return hermesApi<CronForecast>({
    ...cronScoped(scope),
    path: `/api/cron/forecast?${params.toString()}${ownerQuery(scope, '&')}`
  })
}

export async function getCronJobRuns(jobId: string, limit = 20, scope?: CronOwnerScope): Promise<CronRunRow[]> {
  // Captured before awaiting: runs belong to the source the request is pinned
  // to, `local` included. An unpinned request rides the profile door, which can
  // resolve to a legacy per-profile remote override, so its runs stay untagged.
  const owner = scope?.connectionId?.trim() || getApiRequestConnection()

  const { runs } = await hermesApi<{ runs: CronRunRow[] }>({
    ...cronScoped(scope),
    path: `/api/cron/jobs/${encodeURIComponent(jobId)}/runs?limit=${limit}${ownerQuery(scope, '&')}`
  })

  // Run rows are backend-returned sessions like any other page, so they carry
  // the same ownership contract: tag each with the registry connection that
  // served it so a later resume can name the backend that actually holds the
  // run. Without the tag the row's bare (or backend-only) profile is not an
  // exact owner, and clicking a run — especially over SSH/remote, where the
  // run lives on a host the local pool has never seen — fell to the ambient
  // id-only resume and the transcript never loaded (#82527). The backend
  // stamps `profile` (the job's owning profile); this adds the connection
  // half, exactly as /api/sessions and the sidebar slices do.
  return stampRowsWithOwningConnection(runs ?? [], owner, true)
}

// The single source of truth for cron delivery targets (local + configured
// gateways). Both the manual cron editor and the blueprint dialog use this so
// they never offer a platform that isn't connected. Mirrors the dashboard.
export async function getCronDeliveryTargets(): Promise<CronDeliveryTarget[]> {
  const { targets } = await hermesApi<{ targets: CronDeliveryTarget[] }>({
    ...profileScoped(),
    ...connectionScoped(),
    path: '/api/cron/delivery-targets'
  })

  return targets ?? []
}

/** The same targets for one routine owner: its own profile's gateways, on its machine. */
export async function getOwnerCronDeliveryTargets(scope: CronOwnerScope): Promise<CronDeliveryTarget[]> {
  const { targets } = await hermesApi<{ targets: CronDeliveryTarget[] }>({
    ...cronScoped(scope),
    path: `/api/cron/delivery-targets${ownerQuery(scope)}`
  })

  return targets ?? []
}

export function createCronJob(body: CronJobCreatePayload, scope?: CronOwnerScope): Promise<CronJob> {
  return hermesApi<CronJob>({
    ...cronScoped(scope),
    path: `/api/cron/jobs${ownerQuery(scope)}`,
    method: 'POST',
    body
  })
}

export interface PausedCronTarget {
  install_id: string
  profile: string
}

function pausedPath(draftId: string, scope: CronOwnerScope): string {
  return `/api/cron/jobs/paused/${encodeURIComponent(draftId)}${ownerQuery(scope)}`
}

/** Read through the same route as creation: Electron translates a Desktop alias into its backend profile. */
export function getPausedCronTarget(draftId: string, scope: CronOwnerScope): Promise<PausedCronTarget> {
  return hermesApiAs<PausedCronTarget>(resolveOwnerNow(scope), { path: pausedPath(draftId, scope) })
}

/** Never fall back to ordinary creation: servers predating paused creation ignore unknown fields. */
export function createPausedCronJob(
  draftId: string,
  body: CronJobCreatePayload,
  scope: CronOwnerScope,
  expected: PausedCronTarget
): Promise<CronJob> {
  const guard = new URLSearchParams({ expected_install: expected.install_id, expected_profile: expected.profile })

  return hermesApiAs<CronJob>(resolveOwnerNow(scope), {
    path: `${pausedPath(draftId, scope)}&${guard}`,
    method: 'POST',
    body: { ...body, paused: true }
  })
}

export function updateCronJob(jobId: string, updates: CronJobUpdates, scope?: CronOwnerScope): Promise<CronJob> {
  return hermesApi<CronJob>({
    ...cronScoped(scope),
    path: `/api/cron/jobs/${encodeURIComponent(jobId)}${ownerQuery(scope)}`,
    method: 'PUT',
    body: { updates }
  })
}

export function pauseCronJob(jobId: string, scope?: CronOwnerScope): Promise<CronJob> {
  return hermesApi<CronJob>({
    ...cronScoped(scope),
    path: `/api/cron/jobs/${encodeURIComponent(jobId)}/pause${ownerQuery(scope)}`,
    method: 'POST'
  })
}

export function resumeCronJob(jobId: string, scope?: CronOwnerScope): Promise<CronJob> {
  return hermesApi<CronJob>({
    ...cronScoped(scope),
    path: `/api/cron/jobs/${encodeURIComponent(jobId)}/resume${ownerQuery(scope)}`,
    method: 'POST'
  })
}

export function triggerCronJob(jobId: string, scope?: CronOwnerScope): Promise<CronJob> {
  return hermesApi<CronJob>({
    ...cronScoped(scope),
    path: `/api/cron/jobs/${encodeURIComponent(jobId)}/trigger${ownerQuery(scope)}`,
    method: 'POST',
    timeoutMs: CRON_TRIGGER_REQUEST_TIMEOUT_MS
  })
}

// Asks the job's live run to stop; the run books a 'cancelled' attempt at its next cancel
// check (a second or two), so callers poll the job list for the ledger to settle.
export function cancelCronJobRun(jobId: string, scope?: CronOwnerScope): Promise<CronCancelResult> {
  return hermesApi<CronCancelResult>({
    ...cronScoped(scope),
    path: `/api/cron/jobs/${encodeURIComponent(jobId)}/cancel${ownerQuery(scope)}`,
    method: 'POST'
  })
}

export function deleteCronJob(jobId: string, scope?: CronOwnerScope): Promise<{ ok: boolean }> {
  return hermesApi<{ ok: boolean }>({
    ...cronScoped(scope),
    path: `/api/cron/jobs/${encodeURIComponent(jobId)}${ownerQuery(scope)}`,
    method: 'DELETE'
  })
}

// Automation Blueprints — parameterized cron templates the backend serves from
// cron/blueprint_catalog.py. getAutomationBlueprints returns the gallery
// (deliver options already rewritten to this machine's configured gateways);
// instantiateAutomationBlueprint fills the slots and creates a real cron job via
// the same create_job path as createCronJob.
//
// Both calls name the target profile via ?profile=: the catalog is per profile
// (built-ins plus that profile's plugin-registered blueprints, deliver options
// from its gateways), and instantiate creates the job in that profile. Fetch the
// catalog for the same profile you instantiate into. Mirrors the dashboard's api.ts.
export function getAutomationBlueprints(
  profile: string,
  connectionId?: null | string
): Promise<{ blueprints: AutomationBlueprint[] }> {
  return hermesApi<{ blueprints: AutomationBlueprint[] }>({
    ...(connectionId ? capabilityScoped({ connectionId, profile }) : { ...profileScoped(), ...connectionScoped() }),
    path: `/api/cron/blueprints?profile=${encodeURIComponent(profile)}`,
    timeoutMs: STARTUP_REQUEST_TIMEOUT_MS
  })
}

export function instantiateAutomationBlueprint(
  body: { blueprint: string; values: Record<string, string> },
  profile: string,
  connectionId?: null | string
): Promise<CronJob> {
  return hermesApi<CronJob>({
    ...(connectionId ? capabilityScoped({ connectionId, profile }) : { ...profileScoped(), ...connectionScoped() }),
    path: `/api/cron/blueprints/instantiate?profile=${encodeURIComponent(profile)}`,
    method: 'POST',
    body
  })
}
