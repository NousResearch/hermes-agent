import type { CloudSignInRequiredError } from '@/lib/browser-transport'

/**
 * Who hears that a request the user made met a refused Nous login (the relay's 409
 * `cloud_signin_required`, typed by `browserApi` as `CloudSignInRequiredError`): the Webapp's
 * sign-in prompt. Every relayed request lands here, so whichever request meets the refusal first
 * the user sees the one prompt, never a raw 409.
 */

export const cloudSignInNoticeId = (connectionId: string) => `cloud-signin:${connectionId}`

type Listener = (refusal: CloudSignInRequiredError) => void

const listeners = new Set<Listener>()

/** Offer the sign-in for every refusal a user's request meets; returns the unsubscribe. */
export function onCloudSignInRefused(listener: Listener): () => void {
  listeners.add(listener)

  return () => listeners.delete(listener)
}

/** Tell the listeners (once per refusal); a refusal no one heard stays unannounced. */
export function announceCloudSignIn(refusal: CloudSignInRequiredError): void {
  if (listeners.size === 0) {
    return
  }

  refusal.announced = true
  listeners.forEach(listener => listener(refusal))
}
