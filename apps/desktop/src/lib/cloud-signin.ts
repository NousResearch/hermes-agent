import { cloudMachinesCopy } from '@/app/settings/cloud-machines-copy'
import { getRuntimeI18nLocale } from '@/i18n/runtime'
import type { CloudSignInRequiredError } from '@/lib/browser-transport'
import { cloudSignInNoticeId, onCloudSignInRefused } from '@/lib/cloud-signin-refusal'
import { dismissNotification, notify } from '@/store/notifications'
import { startCloudNousSignIn } from '@/store/onboarding'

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
        startCloudNousSignIn()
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

/** Offer the prompt for every refusal a user's request meets (both shells, once, at boot). */
export function listenForCloudSignIn(): () => void {
  return onCloudSignInRefused(offerNousSignIn)
}
