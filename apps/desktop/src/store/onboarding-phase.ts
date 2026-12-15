import { atom } from 'nanostores'

/** Where first-run onboarding is: `shown` while it runs, then how it ended. Funnel telemetry reads it. */
export type OnboardingPhase = 'done' | 'failed' | 'idle' | 'shown' | 'skipped'

export const $onboardingPhase = atom<OnboardingPhase>('idle')
/** The classic onboarding now showing was started by "Run onboarding again", not a first run. */
export const $onboardingRerun = atom(false)
export const $setupGuidePhase = atom<OnboardingPhase>('idle')
