// Windows installs an App Installer package only once the gateways running from it have exited, so an
// update keeps Hermes closed until their work ends. Every install passes here first, and again after a
// download: the work is named to the user, and the update starts when they confirm.

import type { UpdaterApplyResultWire, UpdaterStrategy } from './index'

/** Why this apply waits for the user, or null to go ahead: nothing it would wait for is running. */
export async function runningWorkRefusal(
  strategy: Pick<UpdaterStrategy, 'activeWork' | 'mechanism'>,
  confirmed: boolean
): Promise<UpdaterApplyResultWire | null> {
  const activeWork = confirmed ? [] : ((await strategy.activeWork?.()) ?? [])

  return activeWork.length > 0 ? { ok: false, mechanism: strategy.mechanism, error: 'active-work', activeWork } : null
}

/** This device's row in "Update all": the window asks about running work, so that is a skip, not a failure. */
export function localUpdateAllRow<Row extends object>(base: Row, result: UpdaterApplyResultWire) {
  return {
    ...base,
    ok: result.ok,
    ...(result.error === 'active-work'
      ? { skipped: true, reason: result.error, activeWork: result.activeWork }
      : { detail: result.message || 'update started' })
  }
}
