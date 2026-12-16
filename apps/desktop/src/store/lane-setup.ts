// Project setup for a worktree lane the user just created from the New worktree dialog.
//
// A `git worktree add` success says nothing about whether the lane can build or test. Users who
// declare `hooks.project_setup` tasks with `phase: worktree` may tick "Run project setup" in the
// dialog; only that explicit opt-in runs them (never the composer hand-off, never an agent). The
// run is fire-and-forget: the new session opens at once, a persistent card says the lane is being
// set up, then whether it is ready. A failed, unapproved or edited script leaves the lane in place
// (usable but not ready) with the retry command; nothing is ever cleaned up here.
import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { atom } from 'nanostores'

import { translateNow } from '@/i18n'
import { type GitOwnerRoute, laneSetupApi } from '@/lib/desktop-git'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { dismissNotification, notify } from '@/store/notifications'
import { remoteHostLabel } from '@/store/profile-remote-override'
import { $connection } from '@/store/session'

export type LaneSetupTaskStatus =
  | 'cancelled'
  | 'changed'
  | 'error'
  | 'failed'
  | 'needs_consent'
  | 'ok'
  | 'skipped'
  | 'timed_out'

export interface LaneSetupTaskRow {
  command: string
  status: LaneSetupTaskStatus
  returncode?: null | number
  error?: null | string
  consent?: 'approved' | 'changed' | 'needs_consent' | 'unverifiable'
}

export interface LaneSetupReport {
  status: 'cancelled' | 'failed' | 'needs_consent' | 'plan' | 'ready'
  project_root: string
  tasks: LaneSetupTaskRow[]
  /** Set on a plan (`run: false`): the id of exactly this task list. A run must quote it. */
  plan_id?: string
}

/** The setup the dialog displayed for one target (repo + owning gateway). A run binds to `planId`,
 *  so the backend refuses it if the tasks changed since the user saw them. */
export interface LaneSetupPlan {
  planId: string
  target: string
  tasks: LaneSetupTaskRow[]
}

/** Identity of a dialog target: the repo and the gateway (connection, profile) that owns it.
 *  A plan made for one target is stale for any other. */
export const laneSetupTargetKey = (repoPath: string, owner?: GitOwnerRoute) =>
  JSON.stringify([repoPath, owner?.connectionId ?? '', owner?.profile ?? ''])

export type LaneSetupState =
  | { state: 'not_ready'; reason: string; retry: string }
  | { state: 'ready'; tasks: number }
  | { state: 'running' }

/** Setup state per lane path, for the lanes the user opted in on in this window. */
export const $laneSetup = atom<Record<string, LaneSetupState>>({})

const setLane = (lane: string, value: LaneSetupState) => $laneSetup.set({ ...$laneSetup.get(), [lane]: value })

const shellQuote = (value: string) => (/^[\w@%+=:,./-]+$/.test(value) ? value : `'${value.replaceAll("'", `'"'"'`)}'`)

/** Where the lane lives: the profile that ran setup and, when it is not this computer, the host. */
export interface LaneSetupWhere {
  host: null | string
  profile: string
}

/** The profile and machine a lane's setup runs on. `host` is null only for this computer. */
export function laneSetupWhere(owner?: GitOwnerRoute): LaneSetupWhere {
  const connection = $connection.get()

  if (owner) {
    const local = !owner.connectionId || owner.connectionId === LOCAL_CONNECTION_ID
    const row = $connectionsRegistry.get()?.connections.find(entry => entry.id === owner.connectionId)

    return {
      host: local ? null : row?.label || row?.host || remoteHostLabel(row?.url ?? '') || owner.connectionId,
      profile: owner.profile || 'default'
    }
  }

  const remote = connection?.mode === 'remote'

  return {
    host: remote ? connection?.remoteHost || remoteHostLabel(connection?.baseUrl ?? '') || 'remote' : null,
    profile: connection?.profile || 'default'
  }
}

/** The CLI command that re-runs this lane's setup (and asks for consent on a TTY), for the
 *  profile that owns the lane. Run it on the host the retry line names. */
export const laneSetupRetryCommand = (lane: string, profile = 'default') =>
  `hermes --profile ${shellQuote(profile)} hooks setup --phase worktree --project ${shellQuote(lane)}`

/** Why a finished report is not ready, in the user's words; '' when it is ready. */
export function laneSetupReason(report: LaneSetupReport): string {
  if (report.status === 'ready') {
    return ''
  }

  const copy = (status: string) => translateNow('sidebar.projects.laneSetupReason', status)
  const bad = report.tasks.find(task => task.status !== 'ok' && task.status !== 'skipped') ?? report.tasks[0]

  if (!bad) {
    return copy(report.status)
  }

  const why =
    bad.status === 'failed'
      ? `${copy('failed')} (exit ${bad.returncode ?? '?'})`
      : bad.status === 'error' && bad.error
        ? `${copy('error')}: ${bad.error}`
        : copy(bad.status)

  // The script by its file name: a full path wraps the card's detail box past its retry line.
  return `${bad.command.split(/[\\/]/).pop() || bad.command}: ${why}`
}

/** The tasks that would run in a lane cut from `repoPath`, bound to the backend's plan id. Null =
 *  hide the opt-in (no tasks, or a backend that cannot bind a run to a plan). Never runs anything. */
export async function planLaneSetup(repoPath: string, owner?: GitOwnerRoute): Promise<LaneSetupPlan | null> {
  try {
    const result = await laneSetupApi(owner)<{ setup: LaneSetupReport | null }>('/api/git/worktree/setup', {
      lane: repoPath,
      path: repoPath,
      run: false
    })

    const setup = result?.setup
    const planId = typeof setup?.plan_id === 'string' ? setup.plan_id : ''

    // No plan id = the run could not be tied to the list shown: offer nothing.
    return setup && planId && setup.tasks.length > 0
      ? { planId, target: laneSetupTargetKey(repoPath, owner), tasks: setup.tasks }
      : null
  } catch {
    // An older backend has no setup door: offer nothing rather than a control that cannot work.
    return null
  }
}

const notifyLane = (lane: string, branch: string, value: LaneSetupState, host: null | string) => {
  const id = `lane-setup:${lane}`

  if (value.state === 'running') {
    notify({
      id,
      kind: 'info',
      message: translateNow('sidebar.projects.laneSetupRunning', branch),
      persistent: true,
      title: translateNow('sidebar.projects.laneSetupTitle')
    })

    return
  }

  if (value.state === 'ready') {
    notify({
      id,
      kind: 'success',
      message: translateNow('sidebar.projects.laneSetupReady', branch, value.tasks),
      title: translateNow('sidebar.projects.laneSetupTitle')
    })

    return
  }

  notify({
    id,
    detail: `${value.reason}\n${translateNow('sidebar.projects.laneSetupRetry', host)} ${value.retry}`,
    kind: 'warning',
    message: translateNow('sidebar.projects.laneSetupNotReady', branch),
    onDismiss: () => dismissNotification(id),
    persistent: true,
    title: translateNow('sidebar.projects.laneSetupTitle')
  })
}

/** Run the opted-in setup in `lane`, without blocking the caller. The lane is never removed.
 *  `plan` is the list the user saw for exactly this repo + owner; without it nothing runs. */
export function runLaneSetup(options: {
  branch: string
  lane: string
  owner?: GitOwnerRoute
  plan: LaneSetupPlan
  repoPath: string
}): Promise<LaneSetupState | null> {
  const { branch, lane, owner, plan, repoPath } = options

  if (!plan.planId || plan.target !== laneSetupTargetKey(repoPath, owner)) {
    return Promise.resolve(null)
  }

  const where = laneSetupWhere(owner)
  const retry = laneSetupRetryCommand(lane, where.profile)
  const running: LaneSetupState = { state: 'running' }

  setLane(lane, running)
  notifyLane(lane, branch, running, where.host)

  const settle = (value: LaneSetupState) => {
    setLane(lane, value)
    notifyLane(lane, branch, value, where.host)

    return value
  }

  return laneSetupApi(owner)<{ setup: LaneSetupReport | null }>('/api/git/worktree/setup', {
    lane,
    path: repoPath,
    plan_id: plan.planId,
    run: true
  }).then(
    ({ setup }) =>
      settle(
        !setup || setup.status === 'ready'
          ? { state: 'ready', tasks: setup?.tasks.length ?? 0 }
          : { reason: laneSetupReason(setup), retry, state: 'not_ready' }
      ),
    (err: unknown) =>
      settle({
        reason: err instanceof Error ? err.message : String(err),
        retry,
        state: 'not_ready'
      })
  )
}
