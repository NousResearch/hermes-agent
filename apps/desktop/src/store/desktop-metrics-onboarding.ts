/**
 * First-run (onboarding) bookkeeping for desktop-metrics.ts.
 *
 * Everything lives in the profile's onboarding metadata (`:frames:meta`), written under the
 * metadata coordination lock: `open` (steps reached but not ended, by launch id), `sent` (the
 * once-only claim per `<step>:<event>`) and `pending` (claims the backend has not yet confirmed
 * committed: `recorded` is not false). A claim and its pending entry are one write, so a step can
 * never be claimed without its retry; a rejected RPC, a backend restart or a scope switch resends
 * it on the next flush/tick and the backend's own claim makes a duplicate count once. Values are
 * only `<step>:<event>` ids from the closed sets.
 */

/** Funnel evidence excludes the consent answer (it only ever reports a yes) and the first-message
 *  steps themselves: a first message with no earlier first-run step is reported apart. */
const NOT_FUNNEL_EVIDENCE = new Set(['consent', 'first_message', 'first_message_unattributed'])

export interface OnboardingMeta {
  open: Record<string, string>
  pending: string[]
  sent: string[]
}

const keys = (value: unknown): string[] =>
  Array.isArray(value) ? value.filter((key): key is string => typeof key === 'string') : []

export function sanitizeOnboarding(raw: unknown): OnboardingMeta {
  const value = raw && typeof raw === 'object' ? (raw as { open?: unknown; pending?: unknown; sent?: unknown }) : {}
  const sent = keys(value.sent)

  return {
    open: value.open && typeof value.open === 'object' ? { ...(value.open as Record<string, string>) } : {},
    // Only a claimed transition can be pending.
    pending: keys(value.pending).filter(key => sent.includes(key)),
    sent
  }
}

export function cloneOnboarding(value: OnboardingMeta): OnboardingMeta {
  return { open: { ...value.open }, pending: [...value.pending], sent: [...value.sent] }
}

/** Add this window's changes over `base` to what a peer stored: a step this window closed stays
 *  closed even when a peer still has it open, claims union, and a pending entry this window
 *  acknowledged is dropped while one a peer or this window added since is kept. */
export function mergeOnboarding(stored: OnboardingMeta, view: OnboardingMeta, base: OnboardingMeta): OnboardingMeta {
  const open = { ...stored.open }

  for (const step of Object.keys(base.open)) {
    if (!(step in view.open)) {
      delete open[step]
    }
  }

  for (const [step, launch] of Object.entries(view.open)) {
    if (base.open[step] !== launch) {
      open[step] = launch
    }
  }

  const acked = new Set(base.pending.filter(key => !view.pending.includes(key)))
  const added = view.pending.filter(key => !base.pending.includes(key))

  return {
    open,
    pending: [...new Set([...stored.pending.filter(key => !acked.has(key)), ...added])],
    sent: [...new Set([...stored.sent, ...view.sent])]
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
