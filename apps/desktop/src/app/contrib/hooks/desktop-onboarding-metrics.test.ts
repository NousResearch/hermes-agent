// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { bindDesktopMetrics, captureDesktopMetricsGate, resetDesktopMetricsForTests } from '@/store/desktop-metrics'
import { immediateMetricsLocks, setMetricsGate } from '@/store/desktop-metrics-test-locks'
import type { FreeTierSignInState } from '@/store/free-tier-sign-in'
import type { DesktopOnboardingState, OnboardingFlow } from '@/store/onboarding'
import type { SharedMetricsRequester } from '@/store/shared-metrics'

import {
  noteFirstReply,
  noteFirstUseChoice,
  onboardingTransition,
  signInTransition
} from './desktop-onboarding-metrics'

const flush = () => new Promise(resolve => setTimeout(resolve, 0))

async function record(steps: () => void, gate: 'off' | 'on' = 'on'): Promise<string[]> {
  const sent: string[] = []

  const request: SharedMetricsRequester = async (_method, params) => {
    sent.push(params?.step ? `${params.step}:${params.event}` : `${params?.signal}:${params?.target}`)

    // SAFETY: the metrics store fires and forgets (`void request(...).catch`); it never reads the answer.
    return undefined as never
  }

  bindDesktopMetrics(request)
  await setMetricsGate(captureDesktopMetricsGate, gate)
  steps()
  await flush()

  return sent
}

async function walk(...states: FreeTierSignInState[]): Promise<string[]> {
  return record(() => {
    for (let i = 1; i < states.length; i++) {
      signInTransition(states[i - 1], states[i])
    }
  })
}

const BOOT: DesktopOnboardingState = {
  configured: null,
  firstRunSkipped: false,
  flow: { status: 'idle' },
  freeTierReady: false,
  localEndpoint: false,
  manual: false,
  mode: 'oauth',
  providers: [],
  reason: null,
  requested: false
}

const NOUS = { id: 'nous', name: 'Nous Portal' } as unknown as Extract<
  OnboardingFlow,
  { status: 'starting' }
>['provider']

/** Apply each patch to the onboarding state in turn, feeding every transition to the observer. */
function onboardingWalk(...patches: Partial<DesktopOnboardingState>[]): void {
  let state = BOOT

  for (const patch of patches) {
    const next = { ...state, ...patch }

    onboardingTransition(state, next)
    state = next
  }
}

const funnel = (sent: string[]) => sent.filter(key => /^(first_|choice_|auth_|agent_ready)/.test(key))

const CLOSED: FreeTierSignInState = { status: 'closed' }
const OFFER: FreeTierSignInState = { kind: 'trial', status: 'offer' }
const SETTING_UP: FreeTierSignInState = { minting: false, status: 'setting_up' }

beforeEach(() => {
  immediateMetricsLocks()
  window.localStorage.clear()
  resetDesktopMetricsForTests()
})

afterEach(() => {
  resetDesktopMetricsForTests()
  vi.unstubAllGlobals()
})

describe('sign-in funnel from the offer', () => {
  it('an offer the user signs in from and then cancels is a reach followed by a cancel', async () => {
    expect(await walk(CLOSED, OFFER, SETTING_UP, CLOSED)).toEqual(['sign_in:reached', 'cancelled:free_tier_sign_in'])
  })

  it('"Not now" on the offer is a reach, not a cancelled sign-in', async () => {
    expect(await walk(CLOSED, OFFER, CLOSED)).toEqual(['sign_in:reached'])
  })
})

describe('first-use funnel', () => {
  it('records picker -> hosted sign-in -> its first outcome -> ready -> first reply, in order', async () => {
    const sent = await record(() => {
      onboardingWalk(
        { configured: false },
        { flow: { provider: NOUS, status: 'starting' } },
        { flow: { message: 'denied', status: 'error' } },
        { flow: { provider: NOUS, status: 'starting' } },
        { flow: { provider: NOUS, status: 'success' } },
        { configured: true, flow: { status: 'idle' } }
      )
      noteFirstReply()
      noteFirstReply()
    })

    expect(funnel(sent)).toEqual([
      'first_exposure:reached',
      'choice_hosted:completed',
      'auth_start:reached',
      'auth_error:completed',
      'agent_ready:completed',
      'first_reply:completed'
    ])
  })

  it('counts only the first choice and nothing before the first rendered choice', async () => {
    const sent = await record(() => {
      noteFirstUseChoice('hosted')
      noteFirstReply()
      onboardingWalk({ configured: false })
      noteFirstUseChoice('local')
      noteFirstUseChoice('hosted')
    })

    expect(funnel(sent)).toEqual(['first_exposure:reached', 'choice_local:completed'])
  })

  it('sends nothing while shared metrics are off', async () => {
    const sent = await record(() => {
      onboardingWalk({ configured: false }, { flow: { provider: NOUS, status: 'starting' } }, { configured: true })
      noteFirstReply()
    }, 'off')

    expect(sent).toEqual([])
  })
})
