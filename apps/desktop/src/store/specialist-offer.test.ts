// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'

import { bindDesktopMetrics, captureDesktopMetricsGate, resetDesktopMetricsForTests } from './desktop-metrics'
import { immediateMetricsLocks, setMetricsGate, settleMetrics } from './desktop-metrics-test-locks'
import { $guidanceLedger } from './guidance-ledger'
import {
  $specialistOfferDue,
  noteSpecialistExperimentTask,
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

beforeEach(() => {
  immediateMetricsLocks()
  window.localStorage.clear()
  $apiRequestScope.set({ connectionId: null, profile: 'default' })
  resetDesktopMetricsForTests()
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = {
    desktopMetrics: {
      ackRendererCrashes: vi.fn(),
      setEnabled: vi.fn(async () => undefined),
      takeRendererCrashes: vi.fn(async () => null)
    }
  }
  // A newcomer before their first result.
  $guidanceLedger.set({ renameSplash: 'not_applicable' })
})

afterEach(() => {
  resetDesktopMetricsForTests()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('the opted-in comparison of the specialist offer with current onboarding', () => {
  it('opted in: each arm reports its own second task; only the offer arm sees and reports the offer', async () => {
    for (const [roll, arm] of [
      [0.9, 'offer'],
      [0.1, 'current']
    ] as const) {
      window.localStorage.clear()
      resetDesktopMetricsForTests()
      $guidanceLedger.set({ renameSplash: 'not_applicable' })

      const { request, sends } = onboardingSends()

      await setMetricsGate(captureDesktopMetricsGate, 'on')
      bindDesktopMetrics(request)

      const random = vi.spyOn(Math, 'random').mockReturnValue(roll)

      noteTaskFinished('chat-a')
      random.mockRestore()

      expect($guidanceLedger.get().specialistArm).toBe(arm)
      expect($specialistOfferDue.get()).toBe(arm === 'offer')

      if ($specialistOfferDue.get()) {
        noteSpecialistOfferShown()
        takeSpecialistOffer()
      }

      noteTaskFinished('chat-b')
      await settleMetrics()
      await settleMetrics()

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

  it('opted out: no arm, the offer shows, and nothing is sent or kept', async () => {
    const { request, sends } = onboardingSends()

    await setMetricsGate(captureDesktopMetricsGate, 'off')
    bindDesktopMetrics(request)

    noteTaskFinished('chat-a')
    expect($specialistOfferDue.get()).toBe(true)
    noteSpecialistOfferShown()
    takeSpecialistOffer()
    noteTaskFinished('chat-b')
    noteSpecialistExperimentTask(1, () => 0)
    await settleMetrics()

    expect($guidanceLedger.get().specialistArm).toBeUndefined()
    expect(sends).toEqual([])
    expect(request).not.toHaveBeenCalled()
    expect(Object.keys(window.localStorage).filter(key => key.startsWith('hermes.desktop.metrics'))).toEqual([])
  })
})
