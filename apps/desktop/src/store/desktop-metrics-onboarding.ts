/**
 * First-run (onboarding) delivery bookkeeping for desktop-metrics.ts.
 *
 * A step transition is claimed once in the profile's metadata (`onboarding.sent`), and also kept
 * in a small unacknowledged list until the backend answers that its row and its own claim
 * committed together (`recorded` is not false). A rejected RPC, a backend restart or a scope switch
 * therefore no longer loses the step: the list is resent on the next flush/tick, and the backend's
 * claim makes a duplicate resend count once. The list lives under the scope's `:frames:` family,
 * so a consent withdrawal or a profile rename (which cover that prefix) purge or move it with
 * everything else. Mutations run under the metadata coordination lock (the caller's
 * `withMetaState`); values are only `<step>:<event>` ids from the closed sets.
 */

import { readJson, writeJson } from '@/lib/storage'

/** Funnel evidence excludes the consent answer (it only ever reports a yes) and the first-message
 *  steps themselves: a first message with no earlier first-run step is reported apart. */
const NOT_FUNNEL_EVIDENCE = new Set(['consent', 'first_message', 'first_message_unattributed'])

export function onboardingUnackedKey(stateKey: string): string {
  return `${stateKey}:frames:onboarding:unacked`
}

export function readUnackedOnboarding(stateKey: string): string[] {
  const value = readJson<unknown>(onboardingUnackedKey(stateKey))

  return Array.isArray(value) ? value.filter((key): key is string => typeof key === 'string') : []
}

/** Call under the metadata lock. */
export function noteUnackedOnboarding(stateKey: string, key: string): void {
  const unacked = readUnackedOnboarding(stateKey)

  if (!unacked.includes(key)) {
    writeJson(onboardingUnackedKey(stateKey), [...unacked, key])
  }
}

/** Call under the metadata lock, once the backend acknowledged `key`. */
export function ackOnboarding(stateKey: string, key: string): void {
  const unacked = readUnackedOnboarding(stateKey)

  if (unacked.includes(key)) {
    const rest = unacked.filter(entry => entry !== key)

    writeJson(onboardingUnackedKey(stateKey), rest.length > 0 ? rest : null)
  }
}

/** Settled unless the backend said `recorded: false` (an older backend answers `{ok: true}`). */
export function onboardingSettled(result: unknown): boolean {
  return !(result && typeof result === 'object' && (result as { recorded?: unknown }).recorded === false)
}

/** Which first-message step a profile's first sent message reports, or null once reported. */
export function firstMessageStep(sent: readonly string[]): 'first_message' | 'first_message_unattributed' | null {
  if (sent.includes('first_message:completed') || sent.includes('first_message_unattributed:completed')) {
    return null
  }

  const funnel = sent.some(key => !NOT_FUNNEL_EVIDENCE.has(key.slice(0, key.indexOf(':'))))

  return funnel ? 'first_message' : 'first_message_unattributed'
}
