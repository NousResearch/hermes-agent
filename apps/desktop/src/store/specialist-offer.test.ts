// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'

import {
  bindDesktopMetrics,
  captureDesktopMetricsGate,
  type DesktopMetricsGate,
  resetDesktopMetricsForTests
} from './desktop-metrics'
import { immediateMetricsLocks, setMetricsGate, settleMetrics } from './desktop-metrics-test-locks'
import { $guidanceLedger, type SpecialistArm } from './guidance-ledger'
import {
  $specialistExperimentSwitch,
  $specialistOfferDue,
  noteSpecialistOfferShown,
  takeSpecialistOffer
} from './specialist-offer'
import { noteTaskFinished } from './starter-ideas'

function onboardingSends() {
  const sends: string[] = []

  const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    if (method === 'shared_metrics.desktop_onboarding') {
      sends.push(`${params?.step}:${params?.event}`)
    }

    return { ok: true, recorded: true } as never
  })

  return { request, sends }
}

/** A fresh profile: no metrics state, a newcomer before (or, with `arm`, after an earlier active
 *  period at) their first result. */
async function start(gate: DesktopMetricsGate, experiment: boolean, arm?: SpecialistArm) {
  window.localStorage.clear()
  resetDesktopMetricsForTests()
  $specialistExperimentSwitch.set(experiment)
  $guidanceLedger.set({ renameSplash: 'not_applicable', ...(arm ? { specialistArm: arm } : {}) })

  const sink = onboardingSends()

  if (gate) {
    await setMetricsGate(captureDesktopMetricsGate, gate)
  }

  bindDesktopMetrics(sink.request)

  return sink
}

/** First result, the offer taken when it shows, then a second finished task. */
async function firstAndSecondTask(roll = 0.9) {
  const random = vi.spyOn(Math, 'random').mockReturnValue(roll)

  noteTaskFinished('chat-a')
  random.mockRestore()

  const offered = $specialistOfferDue.get()

  if (offered) {
    noteSpecialistOfferShown()
    takeSpecialistOffer()
  }

  noteTaskFinished('chat-b')
  await settleMetrics()
  await settleMetrics()

  return offered
}

beforeEach(() => {
  immediateMetricsLocks()
  $apiRequestScope.set({ connectionId: null, profile: 'default' })
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
    desktopMetrics: {
      ackRendererCrashes: vi.fn(),
      setEnabled: vi.fn(async () => undefined),
      takeRendererCrashes: vi.fn(async () => null)
    }
  }
})

afterEach(() => {
  resetDesktopMetricsForTests()
  $specialistExperimentSwitch.set(false)
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('the specialist-offer comparison: internal switch AND statistics consent', () => {
  it('active: each arm reports its own second task; only the offer arm sees and reports the offer', async () => {
    for (const [roll, arm] of [
      [0.9, 'offer'],
      [0.1, 'current']
    ] as const) {
      const { sends } = await start('on', true)
      const offered = await firstAndSecondTask(roll)

      expect($guidanceLedger.get().specialistArm).toBe(arm)
      expect(offered).toBe(arm === 'offer')
      expect(sends).toEqual(
        arm === 'offer'
          ? [
              'second_task_offer:reached',
              'specialist_offer:reached',
              'specialist_offer:completed',
              'second_task_offer:completed'
            ]
          : ['second_task_current:reached', 'second_task_current:completed']
      )
    }
  })

  it('inactive: the offer always shows and nothing is assigned, sent or replayed, old arms included', async () => {
    const cases: [DesktopMetricsGate, boolean, SpecialistArm | undefined][] = [
      ['on', false, undefined], // statistics on, switch off (the default build)
      ['off', true, undefined], // switch on, statistics off
      [null, true, undefined], // switch on, statistics not answered yet
      ['on', false, 'current'], // an old `current` arm, switch now off
      ['off', true, 'current'], // an old `current` arm, statistics now off
      ['on', false, 'offer'], // an old `offer` arm, switch now off
      ['off', true, 'offer'] // an old `offer` arm, statistics now off
    ]

    for (const [gate, experiment, arm] of cases) {
      const { request, sends } = await start(gate, experiment, arm)
      const label = `gate=${gate} switch=${experiment} arm=${arm}`

      expect(await firstAndSecondTask(0.1), label).toBe(true)
      expect($guidanceLedger.get().specialistArm, label).toBe(arm)

      // Consent arriving later replays nothing from the inactive period.
      if (gate !== 'on') {
        await setMetricsGate(captureDesktopMetricsGate, 'on')
        await settleMetrics()
      }

      expect(sends, label).toEqual([])
      expect(
        request.mock.calls.filter(([method]) => method === 'shared_metrics.desktop_onboarding'),
        label
      ).toEqual([])
    }
  })
})
