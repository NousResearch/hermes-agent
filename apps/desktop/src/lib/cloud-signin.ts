import { cloudMachinesCopy } from '@/app/settings/cloud-machines-copy'
import { getRuntimeI18nLocale } from '@/i18n/runtime'
import type { CloudSignInRequiredError } from '@/lib/browser-transport'
import { cloudSignInNoticeId, onCloudSignInRefused } from '@/lib/cloud-signin-refusal'
import { dismissNotification, notify } from '@/store/notifications'
import { startCloudNousSignIn } from '@/store/onboarding'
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

/** The sign-in prompt for a refused Nous login (one per machine; a repeat replaces it). Its button
 *  starts the sign-in and retires the prompt; the machine's next good answer retires it too. */
export function offerNousSignIn(refusal: CloudSignInRequiredError) {
  const id = cloudSignInNoticeId(refusal.connectionId)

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

/** The sign-in, then (once it succeeds) the word to every Desktop window through main: the user
 *  signed in to reach the machine that asked, so a window parked on that refusal redials it. */
function signInToNous() {
  startCloudNousSignIn(() => window.hermesDesktop?.cloudSignInDone?.())
}

/** Offer the prompt for every refusal a user's request meets (both shells, once, at boot); the main
 *  window also runs a pop-out's sign-in request. *onSignedIn* runs in every Desktop window when the
 *  sign-in succeeds (main.tsx passes `redialParkedCloudWindowMachine`). */
export function listenForCloudSignIn(onSignedIn: () => void): () => void {
  const offRefused = onCloudSignInRefused(offerNousSignIn)
  const desktop = window.hermesDesktop
  const offSignedIn = desktop?.onCloudSignedIn?.(onSignedIn)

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
  takeRequest()

  return () => {
    offRefused()
    offRequested?.()
    offSignedIn?.()
  }
}
