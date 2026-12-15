/**
 * First-run funnel telemetry (hermes.desktop.onboarding). Observes the
 * onboarding stores' own transitions — the provider picker, first-run
 * onboarding, free-tier sign-in — and maps them onto the closed step set; nothing here
 * changes onboarding behavior. Manual (Settings "add provider") flows are not
 * first run and are ignored, except that they can make the agent ready.
 *
 * The first-use funnel rides the same opt-in metric, latches and consent hold (no attempt id:
 * the profile's first run is the attempt): first_exposure -> one choice (hosted / local / other)
 * -> auth_start -> one outcome (return / error / cancel) -> agent_ready -> first_reply. Each step
 * counts only after its parent and only the first sibling counts, here and again in the backend
 * (DESKTOP_FIRST_USE_REQUIRES), so every numerator is a subset of its base. Every funnel step is a
 * `reached` marker that never opens (no `completed`/`abandoned`), so the metric's generic
 * completed-vs-abandoned rate is untouched; drop-off is the difference between steps.
 */

import { closeOnboardingStep, recordDislike, recordOnboarding } from '@/store/desktop-metrics'
import type { DesktopFirstUseStep } from '@/store/desktop-metrics-onboarding'
import { $freeTierSignIn, type FreeTierSignInState } from '@/store/free-tier-sign-in'
import { $desktopOnboarding, type DesktopOnboardingState } from '@/store/onboarding'
import { $onboardingPhase, $onboardingRerun, $setupGuidePhase, type OnboardingPhase } from '@/store/onboarding-phase'
import type { OnboardingScope } from '@/store/onboarding-scope'
import { $guideScope, $setupGuideRerun } from '@/store/setup-guide'

const OAUTH_PENDING = new Set(['awaiting_user', 'error', 'external_pending', 'polling', 'starting', 'submitting'])
const OAUTH_RETURNED = new Set(['cli_account_done', 'confirming_model', 'success'])
const HOSTED_PROVIDER = 'nous'

const CHOICES = ['choice_hosted:reached', 'choice_local:reached', 'choice_other:reached']
const AUTH_OUTCOMES = ['auth_cancel:reached', 'auth_error:reached', 'auth_return:reached']

/** The agent a transition belongs to: `undefined` = the bound (focused) agent; a scope = exactly that
 *  agent (a step for any other agent is dropped, never credited to the focused one). */
type Owner = null | OnboardingScope | undefined

function firstExposure(owner?: Owner): void {
  recordOnboarding('first_exposure', 'reached', { owner })
}

/** The first explicit choice on a first-run surface: Nous (hosted), this machine (local) or another provider. */
export function noteFirstUseChoice(choice: 'hosted' | 'local' | 'other', owner?: Owner): void {
  recordOnboarding(`choice_${choice}`, 'reached', { after: ['first_exposure:reached'], owner, unless: CHOICES })
}

function authStart(owner?: Owner): void {
  recordOnboarding('auth_start', 'reached', { after: ['choice_hosted:reached', 'choice_other:reached'], owner })
}

/** The sign-in's first outcome; a retry's later outcome does not replace it. */
function authOutcome(step: Extract<DesktopFirstUseStep, 'auth_cancel' | 'auth_error' | 'auth_return'>, owner?: Owner): void {
  recordOnboarding(step, 'reached', { after: ['auth_start:reached'], owner, unless: AUTH_OUTCOMES })
}

function agentReady(owner?: Owner): void {
  recordOnboarding('agent_ready', 'reached', { after: ['first_exposure:reached'], owner })
}

/** A manual (Settings / guide) overlay acts for its pinned target, even after completion cleared it. */
function transitionOwner(prev: DesktopOnboardingState, next: DesktopOnboardingState): Owner {
  if (!prev.manual && !next.manual) {
    return undefined
  }

  // A manual overlay with no captured target cannot be attributed (null never matches).
  return next.targetScope ?? prev.targetScope ?? null
}

function isOAuthCancel(prev: DesktopOnboardingState, next: DesktopOnboardingState): boolean {
  return next.flow.status === 'idle' && OAUTH_PENDING.has(prev.flow.status) && next.configured !== true &&
    !next.firstRunSkipped
}

/** A turn finished with an answer (not an error or a stop): the first one after the agent was ready. */
export function noteFirstReply(): void {
  recordOnboarding('first_reply', 'reached', { after: ['agent_ready:reached'] })
}

function oauthFunnel(prev: DesktopOnboardingState, next: DesktopOnboardingState, owner: Owner): void {
  // A sign-in begins when the flow first leaves rest for a pending state (`starting`, or straight to
  // `external_pending` when the browser hand-off opens first).
  if (
    OAUTH_PENDING.has(next.flow.status) &&
    next.flow.status !== 'error' &&
    'provider' in next.flow &&
    !OAUTH_PENDING.has(prev.flow.status)
  ) {
    noteFirstUseChoice(next.flow.provider.id === HOSTED_PROVIDER ? 'hosted' : 'other', owner)
    authStart(owner)
  } else if (OAUTH_RETURNED.has(next.flow.status) && OAUTH_PENDING.has(prev.flow.status)) {
    authOutcome('auth_return', owner)
  } else if (next.flow.status === 'error') {
    authOutcome('auth_error', owner)
  } else if (isOAuthCancel(prev, next)) {
    // Backed out (Cancel / Back), in a first-run or a guide-opened manual picker alike.
    authOutcome('auth_cancel', owner)
  }
}

function providerStepFor(state: DesktopOnboardingState): 'provider_api_key' | 'provider_local' | null {
  return state.localEndpoint ? 'provider_local' : state.mode === 'apikey' ? 'provider_api_key' : null
}

function firstUseTransition(prev: DesktopOnboardingState, next: DesktopOnboardingState): void {
  const owner = transitionOwner(prev, next)

  // The free tier carries inference with no choice made: the "Hermes is ready" screen is the first one.
  if (next.freeTierReady && !prev.freeTierReady) {
    firstExposure(owner)
  }

  // The agent becomes usable on the picker, on the free tier, or later from Settings (after "choose later").
  if ((next.configured === true && prev.configured !== true) || (next.freeTierReady && !prev.freeTierReady)) {
    agentReady(owner)
  }

  // Only the first readiness answer of a never-configured install is a first run: a configured
  // install that later becomes unconfigured (a removed key) is not a new user.
  if (next.configured === false && prev.configured === null && !next.firstRunSkipped && !next.manual) {
    firstExposure(owner)
  }

  // An explicit "set up a local endpoint" entry is a local choice. API-key mode alone is not a choice:
  // a failed or empty provider lookup selects it automatically (see the explicit pick in the Picker).
  if (next.localEndpoint && !prev.localEndpoint && (next.configured === false || next.manual)) {
    noteFirstUseChoice('local', owner)
  }

  if (next.flow.status !== prev.flow.status) {
    oauthFunnel(prev, next, owner)
  }
}

function legacyOAuthStep(prev: DesktopOnboardingState, next: DesktopOnboardingState): void {
  if (next.flow.status === 'starting') {
    recordOnboarding('provider_oauth', 'reached')
  } else if (next.flow.status === 'success') {
    recordOnboarding('provider_oauth', 'completed')
  } else if (next.flow.status === 'confirming_model') {
    recordOnboarding('model_pick', 'reached')
  } else if (isOAuthCancel(prev, next)) {
    // The sign-in was backed out of (Cancel / Back), not finished (auth_cancel: firstUseTransition).
    recordDislike('cancelled', 'provider_oauth')
    closeOnboardingStep('provider_oauth')
  }
}

export function onboardingTransition(prev: DesktopOnboardingState, next: DesktopOnboardingState): void {
  firstUseTransition(prev, next)

  if (prev.manual || next.manual) {
    return
  }

  if (next.configured === false && prev.configured !== false && !next.firstRunSkipped) {
    recordOnboarding('provider_setup', 'reached')
  }

  const prevStep = providerStepFor(prev)
  const nextStep = providerStepFor(next)

  if (next.configured === false && nextStep && nextStep !== prevStep) {
    recordOnboarding(nextStep, 'reached')
  }

  if (next.flow.status !== prev.flow.status) {
    legacyOAuthStep(prev, next)
  }

  // Only a picker the user actually saw (configured was false) completes a step: the boot readiness
  // probe flips unknown → configured on every launch of an already-set-up install.
  if (next.configured === true && prev.configured === false) {
    if (prev.flow.status === 'confirming_model') {
      recordOnboarding('model_pick', 'completed')
    }

    if (prevStep) {
      recordOnboarding(prevStep, 'completed')
    }

    recordOnboarding('provider_setup', 'completed')
  }

  if (next.firstRunSkipped && !prev.firstRunSkipped) {
    recordOnboarding('choose_later', 'completed')

    for (const step of [
      'provider_setup',
      'provider_oauth',
      'provider_api_key',
      'provider_local',
      'model_pick'
    ] as const) {
      closeOnboardingStep(step)
    }
  }

  if (next.freeTierReady !== prev.freeTierReady) {
    recordOnboarding('free_tier_ready', next.freeTierReady ? 'reached' : 'completed')
  }
}

/** D10: `guide` is reached when onboarding shows and completed when it finishes. */
export function guidePhaseTransition(prev: OnboardingPhase, next: OnboardingPhase): void {
  if (prev === next) {
    return
  }

  if (next === 'shown') {
    // "Run onboarding again" is not a first run.
    if (!$onboardingRerun.get()) {
      firstExposure()
    }

    recordOnboarding('guide', 'reached')
  } else if (next === 'skipped') {
    recordOnboarding('guide_skip', 'completed')
    closeOnboardingStep('guide')
  } else if (next === 'done') {
    recordOnboarding('guide', 'completed')
  } else if (next === 'failed') {
    closeOnboardingStep('guide')
  }
}

/** Redesign setup guide: a first-run showing (never a Settings rerun) is a first exposure, and an
 *  agent that was already usable when it showed is ready at once. */
export function setupGuideTransition(prev: OnboardingPhase, next: OnboardingPhase): void {
  if (prev === next || next !== 'shown' || $setupGuideRerun.get()) {
    return
  }

  // The guide acts for the agent it was pinned to, not whichever one is focused now.
  const owner = $guideScope.get() ?? undefined

  firstExposure(owner)
  const onboarding = $desktopOnboarding.get()

  if (onboarding.configured === true || onboarding.freeTierReady) {
    agentReady(owner)
  }
}

const SIGN_IN_OPEN = new Set(['code', 'failed', 'finishing', 'requested', 'setting_up'])

export function signInTransition(prev: FreeTierSignInState, next: FreeTierSignInState): void {
  if (prev.status === next.status) {
    return
  }

  // Signing in to Nous is the hosted choice (a no-op once another choice counted).
  if (next.status === 'setting_up' && prev.status !== 'failed') {
    noteFirstUseChoice('hosted')
    authStart()
  }

  // The offer reaches the step too: its Sign in goes straight to `setting_up`, never through
  // `requested`. "Not now" closes the step without counting as a cancelled sign-in.
  if (next.status === 'requested' || next.status === 'offer') {
    recordOnboarding('sign_in', 'reached')
  } else if (next.status === 'completed' || next.status === 'already_signed_in') {
    authOutcome('auth_return')
    recordOnboarding('sign_in', 'completed')
  } else if (next.status === 'failed') {
    authOutcome('auth_error')
  } else if (next.status === 'closed' && prev.status === 'offer') {
    closeOnboardingStep('sign_in')
  } else if (next.status === 'closed' && SIGN_IN_OPEN.has(prev.status)) {
    authOutcome('auth_cancel')
    recordDislike('cancelled', 'free_tier_sign_in')
    closeOnboardingStep('sign_in')
  }
}

/** Subscribe the three first-run stores; returns the unsubscribe. */
export function observeOnboardingMetrics(): () => void {
  let onboarding = $desktopOnboarding.get()
  let phase = $onboardingPhase.get()
  let guide = $setupGuidePhase.get()
  let signIn = $freeTierSignIn.get()

  const stops = [
    $desktopOnboarding.listen(next => {
      const prev = onboarding

      onboarding = next
      onboardingTransition(prev, next)
    }),
    $onboardingPhase.listen(next => {
      const prev = phase

      phase = next
      guidePhaseTransition(prev, next)
    }),
    $setupGuidePhase.listen(next => {
      const prev = guide

      guide = next
      setupGuideTransition(prev, next)
    }),
    $freeTierSignIn.listen(next => {
      const prev = signIn

      signIn = next
      signInTransition(prev, next)
    })
  ]

  return () => stops.forEach(stop => stop())
}
