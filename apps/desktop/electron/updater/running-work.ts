// Windows installs an App Installer package only once the gateway running from it has exited, so an
// update keeps Hermes closed until that gateway's work ends. Every install passes here first: the work
// is named to the user, and the update starts when they confirm.

import type { UpdaterApplyResultWire, UpdaterMechanism } from './index'

const LOOKUP_TIMEOUT_MS = 5_000

/** Why this apply waits for the user, or null to go ahead: nothing runs, or the gateway cannot say. */
export async function runningWorkRefusal(
  mechanism: UpdaterMechanism,
  confirmed: boolean,
  readActiveWork: () => Promise<{ active_work?: unknown }>
): Promise<UpdaterApplyResultWire | null> {
  if (mechanism !== 'app-installer' || confirmed) {
    return null
  }

  const timeout = Promise.withResolvers<null>()
  const timer = setTimeout(() => timeout.resolve(null), LOOKUP_TIMEOUT_MS)
  const answer = await Promise.race([readActiveWork().catch(() => null), timeout.promise])
  clearTimeout(timer)
  const activeWork = answer?.active_work

  return Array.isArray(activeWork) && activeWork.length > 0
    ? { ok: false, mechanism, error: 'active-work', activeWork }
    : null
}

/** This device's row in "Update all": the window asks about running work, so that is a skip, not a failure. */
export function localUpdateAllRow<Row extends object>(base: Row, result: UpdaterApplyResultWire) {
  return {
    ...base,
    ok: result.ok,
    detail: result.message || 'update started',
    ...(result.error === 'active-work' ? { skipped: true, reason: result.error } : {})
  }
}
