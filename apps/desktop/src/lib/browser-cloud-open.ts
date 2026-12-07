import { cloudMachinesCopy } from '@/app/settings/cloud-machines-copy'
import { getRuntimeI18nLocale } from '@/i18n/runtime'
import type { BrowserSavedConnections } from '@/lib/browser-saved-connections'
import { browserApi, BrowserApiError } from '@/lib/browser-transport'
import { dismissNotification, notify } from '@/store/notifications'
import { startManualProviderOAuth } from '@/store/onboarding'

/**
 * A user's open of a Hermes Cloud machine from the Webapp, before its socket is dialed: one relayed
 * request the user made, so a sleeping machine wakes on it (INTENT: user requests wake, background
 * never does). It is an ordinary request through the relay, so it waits as long as the machine's
 * cold start takes (bounded by CLOUD_WAKE_TIMEOUT_MS) instead of the socket's 15 s open budget, and
 * a pass the portal refuses to this Hermes's Nous login comes back typed (409
 * `cloud_signin_required`), which a socket refused before its handshake cannot carry.
 */

/** The longest an open waits for a scale-to-zero machine's cold start. */
export const CLOUD_WAKE_TIMEOUT_MS = 120_000
/** An answer slower than this is a cold start: the user is told the machine is waking. */
const WAKING_NOTICE_AFTER_MS = 1_500

const copy = () => cloudMachinesCopy(getRuntimeI18nLocale())

/** The portal refused this Hermes's Nous login a machine pass: a new Nous sign-in is the fix. */
export class CloudSignInRequiredError extends Error {
  constructor() {
    super(copy().scopeRequiredHint)
    this.name = 'CloudSignInRequiredError'
  }
}

export function isCloudSignInRefusal(error: unknown): boolean {
  if (!(error instanceof BrowserApiError) || error.status !== 409) {
    return false
  }

  try {
    return (JSON.parse(error.body) as { error?: unknown } | null)?.error === 'cloud_signin_required'
  } catch {
    return false
  }
}

function offerNousSignIn(connectionId: string, error: CloudSignInRequiredError) {
  notify({
    action: { label: copy().signInNous, onClick: () => startManualProviderOAuth('nous') },
    id: `cloud-signin:${connectionId}`,
    kind: 'warning',
    message: error.message,
    title: copy().signInAgain
  })
}

/** Reach *connectionId* first when it is a Hermes Cloud machine; any other row dials as before.
 *  Throws CloudSignInRequiredError (after offering the sign-in); every other failure is left to the
 *  dial, which reports it as it always has. */
export async function reachCloudMachine(relays: BrowserSavedConnections, connectionId: string): Promise<void> {
  const row = relays.gateway(connectionId)

  if (!row?.cloudMachineId) {
    return
  }

  const label = row.label || connectionId
  const noticeId = `cloud-waking:${connectionId}`

  const notice = setTimeout(
    () => notify({ durationMs: CLOUD_WAKE_TIMEOUT_MS, id: noticeId, kind: 'info', message: copy().waking(label) }),
    WAKING_NOTICE_AFTER_MS
  )

  try {
    await browserApi(relays.bootstrapFor(connectionId), { path: '/api/status', timeoutMs: CLOUD_WAKE_TIMEOUT_MS })
  } catch (error) {
    if (isCloudSignInRefusal(error)) {
      const refusal = new CloudSignInRequiredError()
      offerNousSignIn(connectionId, refusal)

      throw refusal
    }
  } finally {
    clearTimeout(notice)
    dismissNotification(noticeId)
  }
}
