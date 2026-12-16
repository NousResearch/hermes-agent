// Project setup for a worktree lane the user just created from the New worktree dialog.
//
// A `git worktree add` success says nothing about whether the lane can build or test. Users who
// declare `hooks.project_setup` tasks with `phase: worktree` may tick "Run project setup" in the
// dialog; only that explicit opt-in runs them (never the composer hand-off, never an agent). The
// run is fire-and-forget: the new session opens at once, a persistent card says the lane is being
// set up, then whether it is ready. A failed, unapproved or edited script leaves the lane in place
// (usable but not ready) with the retry command; nothing is ever cleaned up here.
import { atom } from 'nanostores'

import { translateNow } from '@/i18n'
import { type GitOwnerRoute, laneSetupApi } from '@/lib/desktop-git'
import { dismissNotification, notify } from '@/store/notifications'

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
  consent?: 'approved' | 'changed' | 'needs_consent'
}

export interface LaneSetupReport {
  status: 'cancelled' | 'failed' | 'needs_consent' | 'plan' | 'ready'
  project_root: string
  tasks: LaneSetupTaskRow[]
}

export type LaneSetupState =
  | { state: 'not_ready'; reason: string; retry: string }
  | { state: 'ready'; tasks: number }
  | { state: 'running' }

/** Setup state per lane path, for the lanes the user opted in on in this window. */
export const $laneSetup = atom<Record<string, LaneSetupState>>({})

const setLane = (lane: string, value: LaneSetupState) => $laneSetup.set({ ...$laneSetup.get(), [lane]: value })

const shellQuote = (value: string) => (/^[\w@%+=:,./-]+$/.test(value) ? value : `'${value.replaceAll("'", `'"'"'`)}'`)

/** The CLI command that re-runs this lane's setup (and asks for consent on a TTY). */
export const laneSetupRetryCommand = (lane: string) =>
  `hermes hooks setup --phase worktree --project ${shellQuote(lane)}`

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

/** The tasks that would run in a lane cut from `repoPath` (none = hide the opt-in). Never runs anything. */
export async function planLaneSetup(repoPath: string, owner?: GitOwnerRoute): Promise<LaneSetupTaskRow[]> {
  try {
    const result = await laneSetupApi(owner)<{ setup: LaneSetupReport | null }>('/api/git/worktree/setup', {
      lane: repoPath,
      path: repoPath,
      run: false
    })

    return result?.setup?.tasks ?? []
  } catch {
    // An older backend has no setup door: offer nothing rather than a control that cannot work.
    return []
  }
}

const notifyLane = (lane: string, branch: string, value: LaneSetupState) => {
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
    detail: `${value.reason}\n${translateNow('sidebar.projects.laneSetupRetry')} ${value.retry}`,
    kind: 'warning',
    message: translateNow('sidebar.projects.laneSetupNotReady', branch),
    onDismiss: () => dismissNotification(id),
    persistent: true,
    title: translateNow('sidebar.projects.laneSetupTitle')
  })
}

/** Run the opted-in setup in `lane`, without blocking the caller. The lane is never removed. */
export function runLaneSetup(options: { branch: string; lane: string; owner?: GitOwnerRoute; repoPath: string }) {
  const { branch, lane, owner, repoPath } = options
  const running: LaneSetupState = { state: 'running' }

  setLane(lane, running)
  notifyLane(lane, branch, running)

  const settle = (value: LaneSetupState) => {
    setLane(lane, value)
    notifyLane(lane, branch, value)

    return value
  }

  return laneSetupApi(owner)<{ setup: LaneSetupReport | null }>('/api/git/worktree/setup', {
    lane,
    path: repoPath,
    run: true
  }).then(
    ({ setup }) =>
      settle(
        !setup || setup.status === 'ready'
          ? { state: 'ready', tasks: setup?.tasks.length ?? 0 }
          : { reason: laneSetupReason(setup), retry: laneSetupRetryCommand(lane), state: 'not_ready' }
      ),
    (err: unknown) =>
      settle({
        reason: err instanceof Error ? err.message : String(err),
        retry: laneSetupRetryCommand(lane),
        state: 'not_ready'
      })
  )
}
