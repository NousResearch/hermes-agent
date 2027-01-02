import { cloudMachinesCopy } from '@/app/settings/cloud-machines-copy'
import { getRuntimeI18nLocale } from '@/i18n/runtime'
import type { CloudSignInRequiredError } from '@/lib/browser-transport'
import {
  clearCloudSignInRefused,
  cloudSignInNoticeId,
  markCloudSignInRefused,
  onCloudSignInRefused,
  setCloudSignInWording,
  takeCloudSignInRefusals
} from '@/lib/cloud-signin-refusal'
import { $notifications, dismissNotification, notify } from '@/store/notifications'
import { $desktopOnboarding, startCloudNousSignIn } from '@/store/onboarding'
import { isAuxiliaryWindow } from '@/store/windows'

/**
 * The one Hermes Cloud sign-in prompt, for Desktop and the Webapp alike: a Cloud machine whose pass
 * the Hermes that owns Cloud machines (this computer's gateway on Desktop, the serving one in the
 * Webapp) cannot mint for its Nous login. Both shells deliver that refusal as the one typed error
 * (`CloudSignInRequiredError`, read by `cloudSignInRefusalOf`); a request the user made announces
 * it (`announceCloudSignIn`) and this prompt answers, worded for the portal's reason, with one
 * action: the Nous sign-in on that same gateway (`startCloudNousSignIn`).
 */

const copy = () => cloudMachinesCopy(getRuntimeI18nLocale())

// The relay's `reason` (the portal's code) worded on its own; any other reads as scope.
setCloudSignInWording(reason =>
  reason === 'org_selection_required' || reason === 'portal_signin_required'
    ? copy().errors[reason]
    : copy().scopeRequiredHint
)

/** The sign-in prompt for a refused Nous login (one per machine; a repeat replaces it). Its button
 *  starts the sign-in and retires the prompt; the machine's next good answer retires it too. */
export function offerNousSignIn(refusal: CloudSignInRequiredError) {
  const id = cloudSignInNoticeId(refusal.connectionId)
  markCloudSignInRefused(refusal.connectionId, refusal)

  notify({
    action: {
      label: copy().signInNous,
      onClick: () => {
        dismissNotification(id)
        runCloudNousSignIn()
      }
    },
    id,
    kind: 'warning',
    message: refusal.message,
    title: copy().signInAgain
  })
}

/** A machine answered: its sign-in prompt, if any, no longer applies. */
export function cloudSignInAnswered(connectionId: string) {
  clearCloudSignInRefused(connectionId)
  dismissNotification(cloudSignInNoticeId(connectionId))
}

/** The Nous sign-in, where it can run: only the main window mounts onboarding, so a pop-out's
 *  button asks the main window for it (electron/cloud-signin-window.ts). */
export function runCloudNousSignIn() {
  const request = window.hermesDesktop?.requestCloudSignIn

  if (isAuxiliaryWindow() && request) {
    request()
  } else {
    signInToNous()
  }
}

function signInToNous() {
  startCloudNousSignIn()
}

/**
 * Every successful Nous sign-in in this window, whichever entry point ran it (a prompt, Settings →
 * Machines, Settings → Providers, onboarding): only the main window mounts the sign-in, and every one
 * settles through the onboarding flow. Each is the one sign-in-success signal: main tells every
 * window (and drops its parked refusals); without Electron (the Webapp) this tab hears it directly.
 */
function watchNousSignIns(signedIn: () => void): () => void {
  const nousSuccess = ({ flow }: ReturnType<typeof $desktopOnboarding.get>) =>
    flow.status === 'success' && flow.provider.id === 'nous'

  let succeeded = nousSuccess($desktopOnboarding.get())

  return $desktopOnboarding.listen(state => {
    const success = nousSuccess(state)

    if (success && !succeeded) {
      const done = window.hermesDesktop?.cloudSignInDone

      if (done) {
        done()
      } else {
        signedIn()
      }
    }

    succeeded = success
  })
}

/** A sign-in succeeded: the refusals this window was parked on are lifted, and their Sign in again
 *  prompts retired (a new refusal raises its own). Returns those machines. */
function liftCloudSignInRefusals(): ReadonlySet<string> {
  const lifted = takeCloudSignInRefusals()

  for (const notice of $notifications.get()) {
    if (notice.id.startsWith(cloudSignInNoticeId(''))) {
      dismissNotification(notice.id)
    }
  }

  return lifted
}

/** Offer the prompt for every refusal a user's request meets (both shells, once, at boot); the main
 *  window also runs a pop-out's sign-in request and watches for every successful Nous sign-in.
 *  *onSignedIn* runs in every window when one succeeds, with the refusals it lifted there (their
 *  prompts retired; main.tsx passes `redialAfterNousSignIn`). */
export function listenForCloudSignIn(onSignedIn: (refused: ReadonlySet<string>) => void): () => void {
  const offRefused = onCloudSignInRefused(offerNousSignIn)
  const desktop = window.hermesDesktop

  const signedIn = () => onSignedIn(liftCloudSignInRefusals())

  const offSignedIn = desktop?.onCloudSignedIn?.(signedIn)

  if (isAuxiliaryWindow()) {
    return () => {
      offRefused()
      offSignedIn?.()
    }
  }

  // A pop-out's request is queued in main until this window takes it: when poked, and once now
  // (a request made while this window was closed or still loading).

  const takeRequest = () =>
    void desktop?.takeCloudSignInRequest?.().then(queued => {
      if (queued) {
        signInToNous()
      }
    })

  const offRequested = desktop?.onCloudSignInRequested?.(takeRequest)
  const offSignIns = watchNousSignIns(signedIn)
  takeRequest()

  return () => {
    offRefused()
    offRequested?.()
    offSignedIn?.()
    offSignIns()
  }
}
