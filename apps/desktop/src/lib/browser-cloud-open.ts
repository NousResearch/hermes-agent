import { cloudMachinesCopy } from '@/app/settings/cloud-machines-copy'
import { getRuntimeI18nLocale } from '@/i18n/runtime'
import { WEBAPP_LAUNCH_REQUIRED } from '@/lib/browser-launch-session'
import type { BrowserSavedConnections } from '@/lib/browser-saved-connections'
import { browserApi, BrowserReauthRequiredError, CloudSignInRequiredError } from '@/lib/browser-transport'
import { cloudSignInNoticeId } from '@/lib/cloud-signin-refusal'
import { dismissNotification, notify } from '@/store/notifications'
import { startCloudNousSignIn } from '@/store/onboarding'

/**
 * A user's open of a Hermes Cloud machine from the Webapp, before its socket is dialed: one relayed
 * request the user made, so a sleeping machine wakes on it (INTENT: user requests wake, background
 * never does). It is an ordinary request through the relay, so it waits as long as the machine's
 * cold start takes (bounded by CLOUD_WAKE_TIMEOUT_MS) instead of the socket's 15 s open budget, and
 * a pass the portal refuses to this Hermes's Nous login comes back typed (409
 * `cloud_signin_required`, `CloudSignInRequiredError`), which a socket refused before its handshake
 * cannot carry.
 */

/** The longest an open waits for a scale-to-zero machine's cold start. */
export const CLOUD_WAKE_TIMEOUT_MS = 120_000
/** An answer slower than this is a cold start: the user is told the machine is waking. */
const WAKING_NOTICE_AFTER_MS = 1_500

const copy = () => cloudMachinesCopy(getRuntimeI18nLocale())

/** The sign-in prompt for a refused Nous login (one per machine; a repeat replaces it). Its button
 *  starts the sign-in and retires the prompt; the machine's next good answer retires it too. */
export function offerNousSignIn(refusal: CloudSignInRequiredError) {
  const id = cloudSignInNoticeId(refusal.connectionId)

  notify({
    action: {
      label: copy().signInNous,
      onClick: () => {
        dismissNotification(id)
        startCloudNousSignIn()
      }
    },
    id,
    kind: 'warning',
    message: refusal.message,
    title: copy().signInAgain
  })
}

/** What the open must stop on: a refused Nous login, or this page's own sign-in gate. Anything
 *  else (a timeout, a relay error) is left to the dial, which reports it as it always has. */
const stopsTheOpen = (error: unknown) =>
  error instanceof CloudSignInRequiredError ||
  error instanceof BrowserReauthRequiredError ||
  (error instanceof Error && error.message === WEBAPP_LAUNCH_REQUIRED)

/** One reach per machine at a time: overlapping opens share it (and its one waking notice). */
const reaching = new Map<string, Promise<void>>()

/** Reach *connectionId* first when it is a Hermes Cloud machine; any other row dials as before.
 *  Throws CloudSignInRequiredError (the relay already offered the sign-in) and this page's own
 *  sign-in gates. */
export function reachCloudMachine(relays: BrowserSavedConnections, connectionId: string): Promise<void> {
  const row = relays.gateway(connectionId)

  if (!row?.cloudMachineId) {
    return Promise.resolve()
  }

  const held = reaching.get(connectionId)

  if (held) {
    return held
  }

  const reach = reachOnce(relays, connectionId, row.label || connectionId).finally(() => reaching.delete(connectionId))
  reaching.set(connectionId, reach)

  return reach
}

async function reachOnce(relays: BrowserSavedConnections, connectionId: string, label: string): Promise<void> {
  const noticeId = `cloud-waking:${connectionId}`

  const notice = setTimeout(
    () => notify({ durationMs: CLOUD_WAKE_TIMEOUT_MS, id: noticeId, kind: 'info', message: copy().waking(label) }),
    WAKING_NOTICE_AFTER_MS
  )

  try {
    await browserApi(relays.bootstrapFor(connectionId), { path: '/api/status', timeoutMs: CLOUD_WAKE_TIMEOUT_MS })
    dismissNotification(cloudSignInNoticeId(connectionId))
  } catch (error) {
    if (stopsTheOpen(error)) {
      throw error
    }
  } finally {
    clearTimeout(notice)
    dismissNotification(noticeId)
  }
}
