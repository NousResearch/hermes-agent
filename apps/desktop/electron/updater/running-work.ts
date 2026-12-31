// Windows installs an App Installer package only once the gateways running from it have exited, so an
// update keeps Hermes closed until their work ends. Every install passes here first, and again after a
// download: the work is named to the user, and the update starts when they confirm.
//
// On macOS and Linux `hermes update` waits for the same work after Hermes closed, so the user is asked
// here too, and may stop the work instead (`stopActiveWork`, `hermes update --force`).

import type { UpdaterApplyResultWire, UpdaterStrategy } from './index'

/** Why this apply waits for the user, or null to go ahead: nothing it would wait for is running. */
export async function runningWorkRefusal(
  strategy: Pick<UpdaterStrategy, 'activeWork' | 'mechanism'>,
  confirmed: boolean
): Promise<UpdaterApplyResultWire | null> {
  const activeWork = confirmed ? [] : ((await strategy.activeWork?.()) ?? [])

  return activeWork.length > 0 ? { ok: false, mechanism: strategy.mechanism, error: 'active-work', activeWork } : null
}

// Only for the user's information: an update never waits longer than this for it.
const LOCAL_WORK_TIMEOUT_MS = 5_000

/**
 * What this device's gateway is doing: the work `hermes update` would wait for. A passive request over the
 * connection Hermes already has, so a remote window starts no local gateway to ask it. Without an answer in
 * time the update goes on, and still waits for the work.
 */
export async function localGatewayWork(
  request: (request: { connectionId: string; passive: true; path: string; timeoutMs: number }) => Promise<unknown>,
  log: (message: string) => void
): Promise<readonly unknown[]> {
  let timer: NodeJS.Timeout | undefined

  try {
    const answer = await Promise.race([
      request({
        connectionId: 'local',
        passive: true,
        path: '/api/hermes/update/active-work',
        timeoutMs: LOCAL_WORK_TIMEOUT_MS
      }),
      // The request's own timeout does not cover finding the gateway.
      new Promise<never>((_resolve, reject) => {
        timer = setTimeout(() => reject(new Error('timed out')), LOCAL_WORK_TIMEOUT_MS)
      })
    ])

    const work = (answer as { active_work?: unknown } | null)?.active_work

    return Array.isArray(work) ? work : []
  } catch (error) {
    log(`[updates] could not tell what this device's gateway is doing: ${String(error)}`)

    return []
  } finally {
    clearTimeout(timer)
  }
}

/** This device's row in "Update all": the window asks about running work, so that is a skip, not a failure. */
export function localUpdateAllRow<Row extends object>(base: Row, result: UpdaterApplyResultWire) {
  return {
    ...base,
    ok: result.ok,
    ...(result.error === 'active-work'
      ? { skipped: true, reason: result.error, activeWork: result.activeWork, mechanism: result.mechanism }
      : { detail: result.message || 'update started' })
  }
}
