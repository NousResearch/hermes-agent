import { isGatewayReauthRequired } from '@hermes/shared'

import { translateNow } from '@/i18n'
import { WEBAPP_LAUNCH_REQUIRED } from '@/lib/browser-launch-session'
import { offerCloudSignInRefusal } from '@/lib/browser-transport'
import { $desktopBoot, completeDesktopBoot, failDesktopBoot } from '@/store/boot'
import { activeGateway, isActivePrimary } from '@/store/gateway'
import { notify, RECOVERY_ACTIONS } from '@/store/notifications'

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
        return null
      }

      return cause ?? Object.assign(new Error(error), { needsOauthLogin: true })
    },
    getError: () => error,
    recordFailure(err: unknown): unknown {
      if (options.isCancelled()) {
        return null
      }

      // A Cloud machine's refused Nous login: its own sign-in prompt, and no more automatic redials
      // (the user's next open or a new sign-in tries again), never the gateway's re-auth notice.
      const refusal = offerCloudSignInRefusal(err)

      if (refusal) {
        return refusal
      }

      if (!isGatewayReauthRequired(err)) {
        return null
      }

      cause = err

      if (!notified) {
        error = err instanceof Error ? err.message : String(err)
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
    title: translateNow('boot.errors.gatewaySignInRequired'),
    message: translateNow('boot.errors.gatewaySignInRequiredDetail'),
    detail,
    action: foreground
      ? { label: translateNow('boot.errors.signInAgain'), onClick: () => failDesktopBoot(currentError()) }
      : RECOVERY_ACTIONS.openGateways()
  })
}
