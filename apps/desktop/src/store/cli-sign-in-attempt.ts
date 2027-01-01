import { atom } from 'nanostores'

import { cancelOAuthSession } from '@/hermes'
import type { OnboardingScope } from '@/store/onboarding-scope'

/** One CLI sign-in the user asked for, from the click that picked its account to the moment it ends.
 *  `requested`: a Settings action named the account and the overlay has not started it yet; `starting`: the
 *  backend is spawning the CLI; `running`: `sessionId` is that CLI; `failed`: it stopped, and Try again signs the
 *  same account in. It is the only place the account and the backend session live, so ending it is one call. */
export interface CliSignInAttempt {
  /** `primary` (this profile's login), `new` (another account for the pool) or a pool row id. */
  account: string
  phase: 'failed' | 'requested' | 'running' | 'starting'
  provider: string
  scope?: OnboardingScope
  sessionId: null | string
}

export const $cliSignInAttempt = atom<CliSignInAttempt | null>(null)

/** Replace whatever attempt there was (ending it) with a new one, and return it as the owner token callers
 *  compare against: a reply for an attempt that is no longer current is never applied. */
export function beginCliAttempt(next: Omit<CliSignInAttempt, 'sessionId'>): CliSignInAttempt {
  endCliAttempt()
  const attempt = { ...next, sessionId: null }
  $cliSignInAttempt.set(attempt)

  return attempt
}

export const isCurrentCliAttempt = (attempt: CliSignInAttempt) => $cliSignInAttempt.get() === attempt

/** Record the CLI the backend started for `attempt`. A start that answers after its attempt ended is cancelled. */
export function attachCliSession(attempt: CliSignInAttempt, sessionId: string, scope?: OnboardingScope) {
  if (!isCurrentCliAttempt(attempt)) {
    void cancelOAuthSession(sessionId, scope).catch(() => undefined)

    return null
  }

  const running: CliSignInAttempt = { ...attempt, phase: 'running', sessionId }
  $cliSignInAttempt.set(running)

  return running
}

/** Every way an attempt ends (failure, close, retry, a replacing sign-in, success) comes through here: its CLI is
 *  stopped if one runs. `failed` keeps the account (no CLI) so Try again repeats it; anything else drops it.
 *  `finished` is for a CLI that already exited on its own (it saved the login), so there is nothing to stop. */
export function endCliAttempt(outcome: 'failed' | 'finished' | 'gone' = 'gone') {
  const attempt = $cliSignInAttempt.get()

  if (!attempt) {
    return
  }

  if (attempt.sessionId && outcome !== 'finished') {
    void cancelOAuthSession(attempt.sessionId, attempt.scope).catch(() => undefined)
  }

  $cliSignInAttempt.set(outcome === 'failed' ? { ...attempt, phase: 'failed', sessionId: null } : null)
}
