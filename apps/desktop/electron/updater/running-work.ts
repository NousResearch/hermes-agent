// Windows installs an App Installer package only once the gateways running from it have exited, so an
// update keeps Hermes closed until their work ends. Every install passes here first, and again after a
// download: the work is named to the user, and the update starts when they confirm. A macOS or Linux
// source update waits the same way, and can also stop the work (`hermes update --force`).

import type { UpdaterApplyResultWire, UpdaterStrategy } from './index'

/** Why this apply waits for the user, or null to go ahead: nothing it would wait for is running. */
export async function runningWorkRefusal(
  strategy: Pick<UpdaterStrategy, 'activeWork' | 'canStopActiveWork' | 'mechanism'>,
  confirmed: boolean
): Promise<UpdaterApplyResultWire | null> {
  const activeWork = confirmed ? [] : ((await strategy.activeWork?.()) ?? [])

  if (activeWork.length === 0) {
    return null
  }

  return {
    ok: false,
    mechanism: strategy.mechanism,
    error: 'active-work',
    activeWork,
    ...(strategy.canStopActiveWork?.() ? { canStopActiveWork: true } : {})
  }
}

/** This device's row in "Update all": the window asks about running work, so that is a skip, not a failure. */
export function localUpdateAllRow<Row extends object>(base: Row, result: UpdaterApplyResultWire) {
  return {
    ...base,
    ok: result.ok,
    ...(result.error === 'active-work'
      ? { skipped: true, reason: result.error, activeWork: result.activeWork, canStopActiveWork: result.canStopActiveWork }
      : { detail: result.message || 'update started' })
  }
}

/** The gateway's own list of what a stop would interrupt (`hermes_cli/web_routers/actions.py`). */
export const ACTIVE_WORK_PATH = '/api/hermes/update/active-work'

/** What this device is running; empty when that cannot be told, as an unreadable answer never blocks an update. */
export async function readActiveWork(
  fetchWork: () => Promise<unknown>,
  log: (message: string) => void
): Promise<readonly unknown[]> {
  try {
    const work = ((await fetchWork()) as { active_work?: unknown } | null)?.active_work

    return Array.isArray(work) ? work : []
  } catch (error) {
    log(`[updates] could not tell what this device is running: ${error instanceof Error ? error.message : String(error)}`)

    return []
  }
}

/** The answer for an apply that threw. */
export function applyFailed(error: unknown): UpdaterApplyResultWire {
  return { ok: false, error: 'apply-failed', message: (error as Error | null)?.message || String(error) }
}
