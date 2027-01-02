import type { CloudSignInRequiredError } from '@/lib/browser-transport'

/**
 * Who hears that a request the user made met a refused Nous login (the relay's 409
 * `cloud_signin_required`, typed by `browserApi` as `CloudSignInRequiredError`): the Webapp's
 * sign-in prompt. Every relayed request lands here, so whichever request meets the refusal first
 * the user sees the one prompt, never a raw 409.
 */

export const cloudSignInNoticeId = (connectionId: string) => `cloud-signin:${connectionId}`

/** The refusal's text for the portal's *reason*, in the app's language. `./cloud-signin` installs it
 *  with the app; until then (nothing is on screen yet) there is none. */
let wording: ((reason: string) => string) | null = null

export function setCloudSignInWording(next: (reason: string) => string): void {
  wording = next
}

export function cloudSignInWording(reason: string): null | string {
  return wording?.(reason) ?? null
}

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

/**
 * The machines this window is parked on a refused Nous login for: raised with its Sign in again
 * prompt, cleared by the machine's next good answer, and taken (all at once) by a successful Nous
 * sign-in. One rule for both: a sign-in retires exactly these prompts and redials only a window
 * parked on one of them, never one whose machine is merely asleep (background never wakes).
 */
const refusedHere = new Map<string, CloudSignInRequiredError>()

export function markCloudSignInRefused(connectionId: string, refusal: CloudSignInRequiredError): void {
  refusedHere.set(connectionId, refusal)
}

export function clearCloudSignInRefused(connectionId: string): void {
  refusedHere.delete(connectionId)
}

export function cloudSignInRefusedHere(connectionId: string): boolean {
  return refusedHere.has(connectionId)
}

/** The refusal this window is parked on for *connectionId*: the answer to an open of it. */
export function cloudSignInRefusalHere(connectionId: string): CloudSignInRequiredError | null {
  return refusedHere.get(connectionId) ?? null
}

/** A sign-in succeeded: every refusal this window was parked on, now lifted. */
export function takeCloudSignInRefusals(): ReadonlySet<string> {
  const taken = new Set(refusedHere.keys())
  refusedHere.clear()

  return taken
}
