import { errorMessageOf, isGatewayReauthRequired } from '@hermes/shared'

import { translateNow } from '@/i18n'
import { WEBAPP_LAUNCH_REQUIRED } from '@/lib/browser-launch-session'
import { type CloudSignInRequiredError, offerCloudSignInRefusal } from '@/lib/browser-transport'
import { $desktopBoot, completeDesktopBoot, failDesktopBoot } from '@/store/boot'
import { signedOutTitle } from '@/store/connection-names'
import { activeGateway, isActivePrimary } from '@/store/gateway'
import { notify, RECOVERY_ACTIONS } from '@/store/notifications'
import { $connection } from '@/store/session'

export interface PrimaryReauthState {
  clear: () => void
  finishBootOverlay: () => void
  getCauseError: () => unknown
  getError: () => string | null
  recordFailure: (err: unknown) => unknown
  setProgressError: (message: string) => void
  sync: () => void
}

export function createPrimaryReauthState(options: {
  isBootCompleted: () => boolean
  isCancelled: () => boolean
  markBootCompleted: () => void
}): PrimaryReauthState {
  let error: string | null = null
  let cause: unknown = null
  let notified = false
  // A Cloud machine's refused Nous login: parks every automatic redial (backoff, focus, wake) like a
  // sign-in verdict, shows only its own prompt, and lifts on the user's explicit open (clear()).
  let refused: CloudSignInRequiredError | null = null

  const sync = () => {
    if (!options.isBootCompleted() || !error) {
      return
    }

    if (isActivePrimary()) {
      failDesktopBoot(error)
    } else if (activeGateway()?.connectionState === 'open' && $desktopBoot.get().error === error) {
      completeDesktopBoot()
    }
  }

  return {
    clear() {
      error = null
      cause = null
      notified = false
      refused = null
    },
    finishBootOverlay() {
      options.markBootCompleted()

      if (error && isActivePrimary()) {
        failDesktopBoot(error)
      } else {
        completeDesktopBoot()
      }
    },
    getCauseError() {
      if (!error) {
        return refused
      }

      return cause ?? Object.assign(new Error(error), { needsOauthLogin: true })
    },
    getError: () => error ?? refused?.message ?? null,
    recordFailure(err: unknown): unknown {
      if (options.isCancelled()) {
        return null
      }

      // A Cloud machine's refused Nous login: its own sign-in prompt, and no more automatic redials
      // (the user's next open or a new sign-in tries again), never the gateway's re-auth notice.
      const refusal = offerCloudSignInRefusal(err)

      if (refusal) {
        refused = refusal

        return refusal
      }

      if (!isGatewayReauthRequired(err)) {
        return null
      }

      cause = err

      if (!notified) {
        error = errorMessageOf(err)
        sync()
        notified = true
        notifyPrimaryReauth(error, () => error ?? '')
      }

      return err
    },
    setProgressError(message: string) {
      error = message
      cause = null
    },
    sync
  }
}

/**
 * Plain "signed out" copy for a reconnect that needs a new sign-in; the raw ticket/HTTP text stays
 * under Details. In the foreground the boot overlay carries the sign-in flow, so the button hands
 * off to it (desktop-14), and a Webapp tab's sign-in view already says how to sign back in. A parked
 * background primary no longer retries by itself, so it must still offer a way to Settings.
 */
export function notifyPrimaryReauth(detail: string, currentError: () => string): void {
  const foreground = isActivePrimary()

  if (foreground && detail === WEBAPP_LAUNCH_REQUIRED) {
    return
  }

  notify({
    kind: 'error',
    title: signedOutTitle(foreground ? $connection.get()?.connectionId : null),
    message: translateNow('boot.errors.gatewaySignInRequiredDetail'),
    detail,
    action: foreground
      ? { label: translateNow('boot.errors.signInAgain'), onClick: () => failDesktopBoot(currentError()) }
      : RECOVERY_ACTIONS.openGateways()
  })
}
