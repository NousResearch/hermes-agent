// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { bindDesktopMetrics, captureDesktopMetricsGate, resetDesktopMetricsForTests } from '@/store/desktop-metrics'
import { immediateMetricsLocks, setMetricsGate } from '@/store/desktop-metrics-test-locks'
import type { FreeTierSignInState } from '@/store/free-tier-sign-in'
import type { DesktopOnboardingState, OnboardingFlow } from '@/store/onboarding'
import { $desktopOnboarding } from '@/store/onboarding'
import { $onboardingRerun } from '@/store/onboarding-phase'
import { $setupGuideRerun } from '@/store/setup-guide'
import type { SharedMetricsRequester } from '@/store/shared-metrics'

import {
  guidePhaseTransition,
  noteFirstReply,
  noteFirstUseChoice,
  onboardingTransition,
  setupGuideTransition,
  signInTransition
} from './desktop-onboarding-metrics'

const flush = async () => {
  for (let i = 0; i < 8; i++) {
    await new Promise(resolve => setTimeout(resolve, 0))
  }
}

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
  $desktopOnboarding.set(BOOT)
  $setupGuideRerun.set(false)
  $onboardingRerun.set(false)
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
      'choice_hosted:reached',
      'auth_start:reached',
      'auth_error:reached',
      'agent_ready:reached',
      'first_reply:reached'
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

    expect(funnel(sent)).toEqual(['first_exposure:reached', 'choice_local:reached'])
  })

  it('sends nothing while shared metrics are off', async () => {
    const sent = await record(() => {
      onboardingWalk({ configured: false }, { flow: { provider: NOUS, status: 'starting' } }, { configured: true })
      noteFirstReply()
    }, 'off')

    expect(sent).toEqual([])
  })
})

describe('first-use funnel entry points', () => {
  afterEach(() => {
    $setupGuideRerun.set(false)
    $desktopOnboarding.set(BOOT)
  })

  it('the redesign setup guide is a first exposure, and an agent already usable there is ready', async () => {
    $desktopOnboarding.set({ ...BOOT, configured: true })
    const sent = await record(() => setupGuideTransition('idle', 'shown'))

    expect(funnel(sent)).toEqual(['first_exposure:reached', 'agent_ready:reached'])
  })

  it('reconnect waits for exposure before delivering readiness and drops held steps on profile switch', async () => {
    const sent: string[] = []
    let release!: () => void
    const blocked = new Promise<void>(resolve => { release = resolve })
    const request: SharedMetricsRequester = async (_, params) => {
      if (params?.step) {
        sent.push(String(params.step))
      }
      if (params?.step === 'first_exposure') {
        await blocked
      }

      return undefined as never
    }

    bindDesktopMetrics(null, '|other')
    setupGuideTransition('idle', 'shown')
    bindDesktopMetrics(null)
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    await flush()
    bindDesktopMetrics(request)
    await flush()
    expect(sent).toEqual([])
    bindDesktopMetrics(null)
    $desktopOnboarding.set({ ...BOOT, configured: true })
    setupGuideTransition('idle', 'shown')
    await flush()
    bindDesktopMetrics(request)
    await flush()
    const beforeAck = [...sent]

    release()
    await flush()
    expect(beforeAck).toEqual(['first_exposure'])
    expect(sent).toEqual(['first_exposure', 'agent_ready'])
  })

  it('a Settings rerun of the setup guide is not a first exposure', async () => {
    $setupGuideRerun.set(true)

    expect(funnel(await record(() => setupGuideTransition('idle', 'shown')))).toEqual([])
  })

  it('ready on boot (unknown -> configured) counts once the attempt had a first exposure', async () => {
    const sent = await record(() => {
      setupGuideTransition('idle', 'shown')
      onboardingWalk({ configured: true })
    })

    expect(funnel(sent)).toEqual(['first_exposure:reached', 'agent_ready:reached'])
  })

  it('a manual picker opened on first run counts its choice, and an external hand-off starts the sign-in', async () => {
    const sent = await record(() =>
      onboardingWalk(
        { configured: false },
        { manual: true, targetScope: { connectionId: null, profile: null } },
        { flow: { provider: NOUS, status: 'external_pending' } as unknown as OnboardingFlow }
      )
    )

    expect(funnel(sent)).toEqual(['first_exposure:reached', 'choice_hosted:reached', 'auth_start:reached'])
  })

  it('first-use markers never open a step, so a restart reports none of them abandoned', async () => {
    await record(() => {
      onboardingWalk({ configured: false }, { configured: false, flow: { provider: NOUS, status: 'starting' } })
      onboardingWalk({ configured: false })
    })

    const stored = Array.from({ length: window.localStorage.length }, (_, index) =>
      window.localStorage.getItem(window.localStorage.key(index) ?? '')
    ).join('\n')

    expect(stored).toContain('first_exposure:reached')
    expect(stored).not.toMatch(/"open":\{[^}]*(first_exposure|choice_|auth_start)/)
  })

  it('a first-use step whose delivery failed is un-latched so it can be recorded again', async () => {
    const sent: string[] = []
    let fail = true

    const request: SharedMetricsRequester = async (_method, params) => {
      if (fail) {
        throw new Error('gateway down')
      }

      sent.push(`${params?.step}:${params?.event}`)

      return undefined as never
    }

    bindDesktopMetrics(request)
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    onboardingWalk({ configured: false })
    await flush()
    fail = false
    onboardingWalk({ configured: false })
    await flush()

    expect(funnel(sent)).toEqual(['first_exposure:reached'])
  })
})

describe('first-use review regressions (negative)', () => {
  const OTHER_PROFILE = { connectionId: null, profile: 'b' }

  it('setup before opting in is never replayed as first-use on opt-in (legacy steps still are)', async () => {
    const sent: string[] = []

    const request: SharedMetricsRequester = async (_method, params) => {
      sent.push(`${params?.step}:${params?.event}`)

      return undefined as never
    }

    bindDesktopMetrics(request)
    onboardingWalk(
      { configured: false },
      { flow: { provider: NOUS, status: 'starting' } },
      { flow: { provider: NOUS, status: 'success' } },
      { configured: true, flow: { status: 'idle' } }
    )
    noteFirstReply()
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    await flush()

    expect(funnel(sent)).toEqual([])
    expect(sent).toContain('provider_setup:reached')
  })

  it("a Settings flow for another agent is not credited to the focused agent's funnel", async () => {
    const sent = await record(() => {
      setupGuideTransition('idle', 'shown')
      onboardingWalk(
        { manual: true, targetScope: OTHER_PROFILE },
        { flow: { provider: NOUS, status: 'starting' } },
        { flow: { provider: NOUS, status: 'success' } },
        // Completion clears the target: the previous owner still applies.
        { configured: true, flow: { status: 'idle' }, manual: false, targetScope: undefined }
      )
    })

    expect(funnel(sent)).toEqual(['first_exposure:reached'])
  })

  it('two connections that both have a default profile are different agents', async () => {
    const sent = await record(() => {
      setupGuideTransition('idle', 'shown')
      onboardingWalk(
        { manual: true, targetScope: { connectionId: 'athena', profile: 'default' } },
        { flow: { provider: NOUS, status: 'starting' } }
      )
    })

    expect(funnel(sent)).toEqual(['first_exposure:reached'])
  })

  it('an explicit pick for another agent is dropped, the same pick for the bound agent counts', async () => {
    const other = await record(() => {
      setupGuideTransition('idle', 'shown')
      noteFirstUseChoice('local', OTHER_PROFILE)
      noteFirstUseChoice('other', null)
    })

    expect(funnel(other)).toEqual(['first_exposure:reached'])
    resetDesktopMetricsForTests()
    window.localStorage.clear()

    const mine = await record(() => {
      setupGuideTransition('idle', 'shown')
      noteFirstUseChoice('local', { connectionId: null, profile: null })
    })

    expect(funnel(mine)).toEqual(['first_exposure:reached', 'choice_local:reached'])
  })

  it('a step queued behind a held RPC is not delivered after withdrawal and re-opt-in', async () => {
    const sent: string[] = []
    let release = () => {}

    const request: SharedMetricsRequester = async (_method, params) => {
      sent.push(`${params?.step}:${params?.event}`)

      if (params?.step === 'first_exposure') {
        await new Promise<void>(resolve => {
          release = resolve
        })
      }

      return undefined as never
    }

    bindDesktopMetrics(request)
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    $desktopOnboarding.set({ ...BOOT, configured: true })
    setupGuideTransition('idle', 'shown')
    await flush()
    expect(funnel(sent)).toEqual(['first_exposure:reached'])

    await setMetricsGate(captureDesktopMetricsGate, 'off')
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    release()
    await flush()

    expect(funnel(sent)).toEqual(['first_exposure:reached'])
  })

  it('a failed parent drops the children queued behind it, and later steps still go out', async () => {
    const sent: string[] = []
    let fail = true

    const request: SharedMetricsRequester = async (_method, params) => {
      if (fail && params?.step === 'first_exposure') {
        await Promise.resolve()

        throw new Error('gateway down')
      }

      sent.push(`${params?.step}:${params?.event}`)

      return undefined as never
    }

    bindDesktopMetrics(request)
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    onboardingWalk({ configured: false }, { flow: { provider: NOUS, status: 'starting' } })
    await flush()
    expect(funnel(sent)).toEqual([])

    fail = false
    onboardingWalk({ configured: false })
    await flush()
    expect(funnel(sent)).toEqual(['first_exposure:reached'])
  })

  it('an automatic fall-back to the key form is not a choice; an explicit key pick is', async () => {
    const auto = await record(() => onboardingWalk({ configured: false }, { mode: 'apikey', providers: [] }))

    expect(funnel(auto)).toEqual(['first_exposure:reached'])
    resetDesktopMetricsForTests()
    window.localStorage.clear()

    const explicit = await record(() => {
      onboardingWalk({ configured: false })
      noteFirstUseChoice('other')
    })

    expect(funnel(explicit)).toEqual(['first_exposure:reached', 'choice_other:reached'])
  })

  it('cancelling a guide-opened manual sign-in records the cancel as the first outcome', async () => {
    const sent = await record(() => {
      setupGuideTransition('idle', 'shown')
      onboardingWalk(
        { configured: false, manual: true, targetScope: { connectionId: null, profile: null } },
        { flow: { provider: NOUS, status: 'starting' } },
        { flow: { status: 'idle' } },
        { flow: { provider: NOUS, status: 'starting' } },
        { flow: { provider: NOUS, status: 'success' } }
      )
    })

    expect(funnel(sent)).toEqual([
      'first_exposure:reached',
      'choice_hosted:reached',
      'auth_start:reached',
      'auth_cancel:reached'
    ])
  })

  it('a configured install that becomes unconfigured is not a first exposure', async () => {
    const sent = await record(() => onboardingTransition({ ...BOOT, configured: true }, { ...BOOT, configured: false }))

    expect(funnel(sent)).toEqual([])
    expect(sent).toContain('provider_setup:reached')
  })

  it('"Run onboarding again" (classic) is not a first exposure; a first run is', async () => {
    $onboardingRerun.set(true)
    const rerun = await record(() => guidePhaseTransition('idle', 'shown'))

    expect(funnel(rerun)).toEqual([])
    expect(rerun).toContain('guide:reached')
    resetDesktopMetricsForTests()
    window.localStorage.clear()

    $onboardingRerun.set(false)
    expect(funnel(await record(() => guidePhaseTransition('idle', 'shown')))).toEqual(['first_exposure:reached'])
  })
})