import { stampRowsWithOwningConnection } from '@/lib/session-owner-stamp'
import { noteUnreadAgents } from '@/store/cron'
import { portalPresentation } from '@/store/shell-presentation'
import type {
  AutomationBlueprint,
  CronCancelResult,
  CronDeliveryTarget,
  CronJob,
  CronJobCreatePayload,
  CronJobUpdates
} from '@/types/cron'
import type { SessionInfo } from '@/types/hermes'

import {
  capabilityScoped,
  connectionScoped,
  getApiRequestConnection,
  hermesApi,
  hermesApiAs,
  hermesApiFresh,
  profileScoped,
  type ResolvedOwner,
  resolveOwnerNow,
  STARTUP_REQUEST_TIMEOUT_MS
} from './client'

/** A routine's owner: its agent (profile) and, when pinned, the machine (connection) serving it. The
 *  per-job calls below take one so a surface listing several agents' routines acts on each in its own
 *  profile; without it they keep the ambient scope, exactly as before. */
export interface CronOwnerScope {
  connectionId?: null | string
  /** `profile` is the name the backend's own job list gave, not this app's name for an agent. The call
   *  goes to the backend that list came from, and only that agent's store answers it. */
  listed?: true
  /** A read nobody asked for: only a machine that is already connected answers it. */
  passive?: true
  profile?: null | string
  /** The app's agent a listed job was read through where no saved connection names its machine: the
   *  window may have moved on by the time the call is made. */
  routeProfile?: null | string
}

function cronScoped(owner?: CronOwnerScope) {
  if (owner && !owner.listed && !owner.passive) {
    return capabilityScoped(owner)
  }

  // A listed owner is named by the path alone. As the route it could pick another backend (an agent
  // with a connection of its own) than the one that listed the job.
  const connectionId = owner?.connectionId?.trim()

  const route =
    connectionId && connectionId !== getApiRequestConnection()
      ? capabilityScoped({ connectionId })
      : owner?.routeProfile !== undefined
        ? { ...profileScoped(owner.routeProfile), connectionId: undefined }
        : { ...profileScoped(), ...connectionScoped() }

  return owner?.passive ? { ...route, passive: owner.passive } : route
}

/** `?profile=` names the owning profile for the backend (a hint it verifies for per-job calls). For a
 *  listed job `exact_profile` makes that agent's store alone answer (404 when the job is not in it),
 *  never another agent holding the same id, and keeps Electron from reading the name as an app-side
 *  alias. A backend that predates it takes the name as a hint. */
function ownerQuery(owner: CronOwnerScope | undefined, joiner: '?' | '&' = '?'): string {
  const profile = owner?.profile?.trim()

  return profile ? `${joiner}profile=${encodeURIComponent(profile)}${owner?.listed ? '&exact_profile=true' : ''}` : ''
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
export async function getCronJobs(profile?: string): Promise<CronJob[]> {
  // The classic views know a job by its id alone, so they keep the list with one row per id.
  const everyAgent = profile === 'all' && portalPresentation()
  const suffix = everyAgent ? ALL_JOBS_QUERY : profile ? `?profile=${encodeURIComponent(profile)}` : ''

  return listedJobs(
    await hermesApi<CronJobsAnswer>({
      ...profileScoped(),
      ...connectionScoped(),
      path: `/api/cron/jobs${suffix}`,
      timeoutMs: STARTUP_REQUEST_TIMEOUT_MS
    })
  )
}

// A list across agents also names the agents it could not read, and lists an id two agents hold once
// per agent. A backend that predates `include_errors` ignores it and answers the plain array.
const ALL_JOBS_QUERY = '?profile=all&include_errors=true'

type CronJobsAnswer = CronJob[] | { errors?: { profile: string }[]; jobs: CronJob[] }

function listedJobs(answer: CronJobsAnswer): CronJob[] {
  if (Array.isArray(answer) || !answer?.jobs) {
    return answer as CronJob[]
  }

  noteUnreadAgents(
    answer.jobs,
    (answer.errors ?? []).map(error => error.profile)
  )

  return answer.jobs
}

/** Every agent's jobs on one saved machine, whichever machine the window is on. `passive` never
 *  connects a machine that is not connected. */
export async function getMachineCronJobs(
  connectionId: string,
  { passive = false }: { passive?: boolean } = {}
): Promise<CronJob[]> {
  return listedJobs(
    await hermesApiFresh<CronJobsAnswer>({
      connectionId,
      path: `/api/cron/jobs${ALL_JOBS_QUERY}`,
      timeoutMs: STARTUP_REQUEST_TIMEOUT_MS,
      ...(passive ? { passive } : {})
    })
  )
}

/** One agent's own jobs, read now. */
export function getOwnerCronJobs(scope: CronOwnerScope): Promise<CronJob[]> {
  return hermesApiFresh<CronJob[]>({ ...cronScoped(scope), path: `/api/cron/jobs${ownerQuery(scope)}` })
}

export function getCronJob(jobId: string): Promise<CronJob> {
  return hermesApi<CronJob>({
    ...profileScoped(),
    ...connectionScoped(),
    path: `/api/cron/jobs/${encodeURIComponent(jobId)}`
  })
}

/** Every job in one resolved owner's store, sent as is: an owner with no connection never borrows the window's. */
export function getCronJobsAs(owner: ResolvedOwner): Promise<CronJob[]> {
  return hermesApiAs<CronJob[]>(owner, { path: `/api/cron/jobs${ownerQuery(owner)}` })
}

/** One job, found by the same lookup its delete uses; rejects with `isCronJobGone` when nothing holds it. */
export function getCronJobAs(jobId: string, owner: ResolvedOwner): Promise<CronJob> {
  return hermesApiAs<CronJob>(owner, { path: `/api/cron/jobs/${encodeURIComponent(jobId)}${ownerQuery(owner)}` })
}

/** The backend's own "Job not found", never another 404 (an unknown profile, a missing route). */
export const isCronJobGone = (error: unknown) =>
  /\bjob not found\b/i.test(error instanceof Error ? error.message : String(error))

/** A Run-history row: a run session, plus the verdict of its own matched scheduler execution. */
export interface CronRunRow extends SessionInfo {
  execution_outcome?: { delivery_outcome?: string; status: string }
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

/** `undoSession`: the chat whose Undo removed the job; it is told at its next turn. `scope` is then that
 *  chat's resolved owner, sent as is: an owner with no connection never borrows the window's. That chat
 *  can have saved the job for another agent, so its Undo keeps the backend's search. */
export function deleteCronJob(jobId: string, scope?: CronOwnerScope, undoSession?: string): Promise<{ ok: boolean }> {
  const query = ownerQuery(scope)
  const undo = undoSession ? `${query ? '&' : '?'}undo_session=${encodeURIComponent(undoSession)}` : ''

  const request = { path: `/api/cron/jobs/${encodeURIComponent(jobId)}${query}${undo}`, method: 'DELETE' }

  return undoSession && scope
    ? hermesApiAs<{ ok: boolean }>(
        { connectionId: scope.connectionId ?? null, profile: scope.profile ?? null },
        request
      )
    : hermesApi<{ ok: boolean }>({ ...cronScoped(scope), ...request })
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
