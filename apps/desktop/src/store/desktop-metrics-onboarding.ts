/** The ordered first-use funnel (DESKTOP_FIRST_USE_REQUIRES in shared_metrics_desktop_contract.py). */
export type DesktopFirstUseStep =
  | 'agent_ready'
  | 'auth_cancel'
  | 'auth_error'
  | 'auth_return'
  | 'auth_start'
  | 'choice_hosted'
  | 'choice_local'
  | 'choice_other'
  | 'first_exposure'
  | 'first_reply'

export const FIRST_USE_STEPS: ReadonlySet<DesktopOnboardingStep> = new Set<DesktopFirstUseStep>([
  'agent_ready',
  'auth_cancel',
  'auth_error',
  'auth_return',
  'auth_start',
  'choice_hosted',
  'choice_local',
  'choice_other',
  'first_exposure',
  'first_reply'
])

export type DesktopOnboardingStep =
  | DesktopFirstUseStep
  | 'choose_later'
  | 'consent'
  | 'first_message'
  | 'free_tier_ready'
  | 'guide'
  | 'guide_skip'
  | 'model_pick'
  | 'provider_api_key'
  | 'provider_local'
  | 'provider_oauth'
  | 'provider_setup'
  | 'sign_in'

/** Counts only after one `after` key (`step:event`) was recorded for this profile and while no `unless` key was. */
export interface OnboardingOrder {
  after?: readonly string[]
  /** First-use only: the agent (`connection|profile` halves) the transition belongs to. A step for
   *  any other agent than the bound one is dropped, never attributed to the bound one. */
  owner?: { connectionId?: null | string; profile?: null | string } | null
  unless?: readonly string[]
}

export type DesktopOnboardingEvent = 'abandoned' | 'completed' | 'reached'

export function updateOnboarding(
  launchId: string,
  current: { onboarding: { open: Record<string, string>; sent: string[] } },
  step: DesktopOnboardingStep,
  event: DesktopOnboardingEvent,
  order: OnboardingOrder = {}
): boolean {
  const { sent } = current.onboarding

  if ((order.after && !order.after.some(key => sent.includes(key))) || order.unless?.some(key => sent.includes(key))) {
    return false
  }

  // First-use funnel steps are bare markers: they never open, so they are never reported abandoned.
  if (event === 'reached' && !FIRST_USE_STEPS.has(step)) {
    current.onboarding.open[step] = launchId
  } else {
    delete current.onboarding.open[step]
  }

  const key = `${step}:${event}`
  const fresh = !current.onboarding.sent.includes(key)

  if (fresh) {
    current.onboarding.sent.push(key)
  }

  return fresh
}

type OnboardingMeta = { open: Record<string, string>; sent: string[] }

/** Three-way merge of a window's onboarding latch into the stored one: a step this window closed and
 *  a key it un-latched (an undelivered first-use step) stay out; everything else is a union. */
export function mergeOnboardingMeta(stored: OnboardingMeta, view: OnboardingMeta, base: OnboardingMeta): OnboardingMeta {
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

  const kept = stored.sent.filter(key => view.sent.includes(key) || !base.sent.includes(key))

  return { open, sent: [...new Set([...kept, ...view.sent])] }
}

/** An explicit transition owner must name exactly the bound `connection|profile` (two connections
 *  that both have a `default` profile are different agents). Absent = the bound agent itself. */
export function ownsFirstUseOwner(boundOwner: null | string, target: OnboardingOrder['owner']): boolean {
  if (target === undefined) {
    return true
  }

  if (target === null || boundOwner === null) {
    return false
  }

  const at = boundOwner.lastIndexOf('|')

  return (target.connectionId ?? '') === boundOwner.slice(0, at) &&
    (target.profile?.trim() || 'default') === boundOwner.slice(at + 1)
}
