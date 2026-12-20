// @vitest-environment jsdom
import { JsonRpcGatewayError } from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { $workspaceMode } from '@/components/pane-shell/workspace-scope'
import { recordFreePlanLimitShown, recordFreePlanPlansClick } from '@/lib/free-plan-upgrade'
import { pageStorage } from '@/test/page-storage'

import {
  appearanceModeState,
  bindDesktopMetrics,
  captureDesktopMetricsGate,
  closeOnboardingStep,
  completeFlow,
  configPatchKeys,
  DESKTOP_METRICS_STATE_KEY,
  interfaceModeState,
  noteAreaClosed,
  noteBackendDrop,
  noteBackendExited,
  noteInteraction,
  noteMessageSent,
  noticeIdForToast,
  persistDesktopMetricsForTests,
  recordAction,
  recordDislike,
  recordFeatureToggle,
  recordFeatureUse,
  recordFriction,
  recordLongFrames,
  recordOnboarding,
  recordSettingsSaved,
  resetDesktopMetricsForTests,
  routeArea,
  setDesktopBotCount,
  settingsArea,
  slowFrameBucket,
  tickDesktopMetrics,
  trackArea,
  trackDesktopVisibleTime,
  trackFlow
} from './desktop-metrics'
import { immediateMetricsLocks, setMetricsGate, storedMetricsAggregate } from './desktop-metrics-test-locks'
import { $shellChoice, setPortalPreferred } from './shell-variant'

type Call = [string, Record<string, unknown>]

function requester(result: Record<string, unknown> = { ok: true }) {
  const calls: Call[] = []

  const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    calls.push([method, params ?? {}])

    return (
      method === 'shared_metrics.desktop_daily' || method === 'shared_metrics.desktop_long_frames'
        ? { recorded: true, ...result }
        : result
    ) as never
  })

  return { calls, request }
}

// The aggregate records, assembled from the per-day and metadata keys after a local flush.
const stored = () => storedMetricsAggregate() || null

const SCHEMA = { 'display.show_reasoning': {}, 'display.skin': {} }

const methods = (calls: Call[]) => calls.map(([method]) => method)

const onboardingSends = (calls: Call[]) =>
  calls.filter(([method]) => method === 'shared_metrics.desktop_onboarding').map(([, p]) => `${p.step}:${p.event}`)
const flush = () => new Promise(resolve => setTimeout(resolve, 0))

const DAY1 = Date.UTC(2026, 8, 27, 12, 0, 0)
const DAY2 = Date.UTC(2026, 8, 28, 12, 0, 0)

let bridge: {
  ackRendererCrashes: ReturnType<typeof vi.fn>
  setEnabled: ReturnType<typeof vi.fn>
  takeRendererCrashes: ReturnType<typeof vi.fn>
}

beforeEach(() => {
  immediateMetricsLocks()
  vi.useFakeTimers({ toFake: ['Date'] })
  vi.setSystemTime(DAY1)
  window.localStorage.clear()
  $apiRequestScope.set({ connectionId: null, profile: 'default' })
  resetDesktopMetricsForTests()
  $workspaceMode.set('sessions')
  bridge = {
    ackRendererCrashes: vi.fn(async () => undefined),
    setEnabled: vi.fn(async () => undefined),
    takeRendererCrashes: vi.fn(async () => null)
  }
  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = { desktopMetrics: bridge }
})

afterEach(() => {
  resetDesktopMetricsForTests()
  vi.unstubAllGlobals()
  vi.useRealTimers()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

function exerciseEverything() {
  recordFeatureUse('terminal_pane')
  trackArea('file_pane', true)
  trackArea('file_pane', false)
  recordFriction('error_toast', 'timeout')
  recordFreePlanLimitShown({ code: 'free_plan_limit', layer: 'provider', retryable: true })
  recordFreePlanPlansClick()
  recordFriction('slow_frame', '250ms_to_1s')
  recordOnboarding('provider_setup', 'reached')
  recordAction('composer.send', 'click')
  recordAction('composer.send', 'click')
  recordAction('composer.send', 'click')
  recordDislike('feature_disabled', 'tips')
  recordSettingsSaved({ display: { show_reasoning: false } }, SCHEMA)
  recordFeatureToggle('tips', true, false)
  trackFlow('command_palette', true)
  trackFlow('command_palette', false)
  noteInteraction(DAY1)
  noteInteraction(DAY1 + 60_000)
  noteMessageSent('bots')
  setDesktopBotCount(3)
  noteBackendDrop(null)
  recordLongFrames([60, 150])
  trackDesktopVisibleTime(11 * 60_000)
  vi.setSystemTime(Date.now() + 60_000)
  tickDesktopMetrics()
}

describe('consent gate', () => {
  it('collection off: nothing is persisted and nothing is sent', async () => {
    const { calls, request } = requester()

    await setMetricsGate(captureDesktopMetricsGate, 'off')
    bindDesktopMetrics(request)
    exerciseEverything()
    vi.setSystemTime(DAY2)
    tickDesktopMetrics()
    await flush()

    expect(calls).toEqual([])
    expect(stored()).toBeNull()
    expect(bridge.setEnabled).toHaveBeenCalledWith(false, expect.any(String))
    expect(bridge.takeRendererCrashes).not.toHaveBeenCalled()
  })

  it('an unknown gate (before the switch is read) records nothing either', async () => {
    const { calls, request } = requester()

    bindDesktopMetrics(request)
    exerciseEverything()
    await flush()

    expect(calls).toEqual([])
    expect(stored()).toBeNull()
  })

  it('turning collection off purges the local record and drops anything queued', async () => {
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    recordFeatureUse('projects') // queued: no gateway bound yet
    recordAction('session.new', 'shortcut')
    expect(stored()).not.toBeNull()

    await setMetricsGate(captureDesktopMetricsGate, 'off')
    expect(stored()).toBeNull()

    const { calls, request } = requester()

    bindDesktopMetrics(request)
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    await flush()

    expect(calls).toEqual([])
  })
})

describe('feature use', () => {
  it('counts each area once per UTC day', async () => {
    const { calls, request } = requester()

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    bindDesktopMetrics(request)
    recordFeatureUse('terminal_pane')
    recordFeatureUse('terminal_pane')
    recordFeatureUse('settings_config_model')
    vi.setSystemTime(DAY2)
    recordFeatureUse('terminal_pane')
    await flush()

    expect(calls.filter(([m]) => m === 'shared_metrics.desktop_feature_use').map(([, p]) => p.area)).toEqual([
      'terminal_pane',
      'settings_config_model',
      'terminal_pane'
    ])
  })

  it('maps settings views and routes onto closed area ids', () => {
    expect(settingsArea('config:model')).toBe('settings_config_model')
    expect(settingsArea('connections')).toBe('settings_gateway')
    expect(settingsArea('some-plugin:page')).toBe('settings_other')
    expect(routeArea('/capabilities')).toBe('capabilities')
    expect(routeArea('/connections')).toBe('capabilities')
    expect(routeArea('/42f1c0de')).toBeNull()
    expect(routeArea('/settings')).toBeNull()
    expect(routeArea('/my-plugin', ['/my-plugin'])).toBe('extension_page')
  })
})

describe('appearance and interface mode footprints', () => {
  it('buckets the color mode and the shell mode onto closed daily areas', () => {
    expect(appearanceModeState('system')).toBe('appearance_mode_auto')
    expect(appearanceModeState('light')).toBe('appearance_mode_light')
    expect(appearanceModeState('dark')).toBe('appearance_mode_dark')
    expect(interfaceModeState('simple')).toBe('interface_mode_simple')
    expect(interfaceModeState('advanced')).toBe('interface_mode_advanced')
  })

  it('reports each active state once per UTC day, however often the window samples it', async () => {
    const { calls, request } = requester()

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    bindDesktopMetrics(request)

    for (let index = 0; index < 20; index += 1) {
      recordFeatureUse(appearanceModeState('dark'))
      recordFeatureUse('appearance_art_custom')
      recordFeatureUse(interfaceModeState('simple'))
    }
    await flush()

    expect(calls.filter(([method]) => method === 'shared_metrics.desktop_feature_use').map(([, p]) => p.area)).toEqual([
      'appearance_mode_dark',
      'appearance_art_custom',
      'interface_mode_simple'
    ])

    vi.setSystemTime(DAY2)
    recordFeatureUse(appearanceModeState('dark'))
    recordFeatureUse('appearance_art_custom')
    recordFeatureUse(interfaceModeState('simple'))
    await flush()

    expect(calls.filter(([method]) => method === 'shared_metrics.desktop_feature_use')).toHaveLength(6)
  })

  it('reports nothing while the profile has not opted in', async () => {
    const { calls, request } = requester()

    await setMetricsGate(captureDesktopMetricsGate, 'off')
    bindDesktopMetrics(request)

    for (let index = 0; index < 20; index += 1) {
      recordFeatureUse(appearanceModeState('light'))
      recordFeatureUse('appearance_art_none')
      recordFeatureUse(interfaceModeState('advanced'))
    }
    await flush()

    expect(calls).toEqual([])
    expect(stored()).toBeNull()
  })
})

describe('friction', () => {
  it('counts one impression for the same failed turn and both portal clicks without its account URL', async () => {
    const { calls, request } = requester()

    const surface = {
      billingUrl: 'https://portal.example/manage-subscription?org_id=private',
      code: 'free_plan_limit',
      layer: 'provider' as const,
      retryable: true
    }

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    bindDesktopMetrics(request)
    recordFreePlanLimitShown(surface)
    recordFreePlanLimitShown(surface)
    recordFreePlanPlansClick()
    recordFreePlanPlansClick()
    await flush()
    vi.setSystemTime(DAY2)
    tickDesktopMetrics()
    await flush()

    expect(calls.filter(([m]) => m === 'shared_metrics.desktop_friction')).toEqual([
      ['shared_metrics.desktop_friction', { kind: 'limit_card_shown', detail: 'free_plan_limit' }]
    ])
    expect(calls.find(([m]) => m === 'shared_metrics.desktop_daily')?.[1].actions).toEqual([
      { action: 'view_plans', via: 'click', count: 2 }
    ])
  })

  it('buckets slow frames and caps them per day', async () => {
    const { calls, request } = requester()

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    bindDesktopMetrics(request)

    expect(slowFrameBucket(80)).toBeNull()
    expect(slowFrameBucket(120)).toBe('100ms_to_250ms')
    expect(slowFrameBucket(6000)).toBe('gte_5s')

    for (let i = 0; i < 50; i++) {
      recordFriction('slow_frame', '1s_to_5s')
    }

    await flush()
    expect(calls.length).toBe(5)
  })

  it('maps notification ids onto closed notice ids, never the raw id', () => {
    expect(noticeIdForToast('desktop-update-available')).toBe('update_available')
    expect(noticeIdForToast('billing-block:abc123')).toBe('billing_block')
    expect(noticeIdForToast('gateway-error:/Users/me/secret')).toBe('gateway_error')
    expect(noticeIdForToast('toast-42')).toBe('other')
  })

  it('classifies a backend drop after the settle window, and a switch cancels it', async () => {
    vi.useFakeTimers({ now: DAY1 })
    const { calls, request } = requester()

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    bindDesktopMetrics(request)

    noteBackendDrop(null)
    noteBackendExited()
    await vi.advanceTimersByTimeAsync(3500)
    noteBackendDrop('timeout')
    await vi.advanceTimersByTimeAsync(3500)

    expect(calls.filter(([m]) => m === 'shared_metrics.desktop_friction').map(([, p]) => p.detail)).toEqual([
      'backend_exit',
      'timeout'
    ])
  })

  it('reports renderer crashes main persisted, then acks the claim', async () => {
    bridge.takeRendererCrashes.mockResolvedValueOnce({ reasons: ['oom', 'crash'] })
    const { calls, request } = requester()

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    bindDesktopMetrics(request)
    await flush()
    await flush()

    expect(bridge.setEnabled).toHaveBeenCalledWith(true, expect.any(String))
    expect(calls.map(([, p]) => p.detail)).toEqual(['oom', 'crash'])
    expect(bridge.ackRendererCrashes).toHaveBeenCalledWith(true)
  })
})

describe('onboarding', () => {
  it('sends each step event once per install and calls a step left open by an earlier launch abandoned', async () => {
    const { calls, request } = requester()

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    bindDesktopMetrics(request)
    recordOnboarding('provider_setup', 'reached')
    recordOnboarding('provider_setup', 'reached')
    recordOnboarding('guide', 'reached')
    closeOnboardingStep('guide')
    await flush()
    expect(calls.map(([, p]) => `${p.step}:${p.event}`)).toEqual(['provider_setup:reached', 'guide:reached'])

    // Next launch: a fresh module (new launch id) reading the same storage.
    persistDesktopMetricsForTests()
    vi.resetModules()
    const next = await import('./desktop-metrics')
    const second = requester()

    await setMetricsGate(next.captureDesktopMetricsGate, 'on')
    next.bindDesktopMetrics(second.request)
    await flush()

    expect(second.calls.map(([, p]) => `${p.step}:${p.event}`)).toEqual(['provider_setup:abandoned'])
    next.resetDesktopMetricsForTests()
  })

  it('resends a step until the backend says its row committed, then stops', async () => {
    const calls: Call[] = []
    const replies = [
      () => Promise.reject(new Error('backend restarting')),
      () => Promise.resolve({ ok: true, recorded: false })
    ]

    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      calls.push([method, params ?? {}])

      return (
        method === 'shared_metrics.desktop_onboarding'
          ? (replies.shift()?.() ?? { ok: true, recorded: true })
          : {
              ok: true,
              recorded: true
            }
      ) as never
    })

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    bindDesktopMetrics(request)
    recordOnboarding('guide', 'reached')

    for (let tick = 0; tick < 4; tick++) {
      await flush()
      await flush()
      tickDesktopMetrics()
    }

    await flush()
    expect(onboardingSends(calls)).toEqual(['guide:reached', 'guide:reached', 'guide:reached'])
  })

  it('keeps the claim and its retry entry in one metadata record', async () => {
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    bindDesktopMetrics(vi.fn(() => new Promise<never>(() => {})))
    recordOnboarding('guide', 'reached')
    await flush()
    await flush()

    const keys = Array.from({ length: window.localStorage.length }, (_, index) => window.localStorage.key(index) ?? '')
    const metaKeys = keys.filter(key => key.endsWith(':frames:meta'))

    expect(metaKeys).toHaveLength(1)
    const onboarding = JSON.parse(window.localStorage.getItem(metaKeys[0]) ?? '{}').onboarding

    expect(onboarding.sent).toContain('guide:reached')
    expect(onboarding.pending).toEqual(['guide:reached'])
    expect(keys.some(key => key.includes('unacked'))).toBe(false)
  })

  it('ignores a late reply from before an off/on and resends in the new period', async () => {
    const calls: Call[] = []
    const replies: PromiseWithResolvers<unknown>[] = []

    const request = vi.fn((method: string, params?: Record<string, unknown>) => {
      calls.push([method, params ?? {}])

      if (method !== 'shared_metrics.desktop_onboarding') {
        return Promise.resolve({ ok: true, recorded: true }) as never
      }

      const reply = Promise.withResolvers<unknown>()

      replies.push(reply)

      return reply.promise as never
    })

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    bindDesktopMetrics(request)
    recordOnboarding('guide', 'reached')
    await flush()
    await flush()
    expect(onboardingSends(calls)).toEqual(['guide:reached'])

    await setMetricsGate(captureDesktopMetricsGate, 'off')
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    recordOnboarding('guide', 'reached')
    await flush()
    await flush()
    // The old period's in-flight send does not block the new period's copy.
    expect(onboardingSends(calls)).toEqual(['guide:reached', 'guide:reached'])

    replies[0].resolve({ ok: true, recorded: true }) // old period's reply arrives late
    await flush()
    await flush()
    replies[1].reject(new Error('backend restarting'))
    await flush()
    await flush()
    tickDesktopMetrics()
    await flush()

    // Still pending in the new period: the stale acknowledgement did not clear it.
    expect(onboardingSends(calls)).toEqual(['guide:reached', 'guide:reached', 'guide:reached'])
  })

  it('reports a first message with no earlier first-run step apart from the funnel', async () => {
    const { calls, request } = requester()

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    bindDesktopMetrics(request)
    recordOnboarding('consent', 'completed') // a late opt-in: the answer is the only step on record
    await flush()
    noteMessageSent('sessions')
    noteMessageSent('sessions')
    await flush()

    expect(onboardingSends(calls)).toEqual(['consent:completed', 'first_message_unattributed:completed'])
  })
})

describe('daily report: action use + mode use', () => {
  it('aggregates presses and mode time locally and sends one report per finished day', async () => {
    const { calls, request } = requester()

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    bindDesktopMetrics(request)

    recordAction('composer.send', 'click', DAY1)
    recordAction('composer.send', 'click', DAY1 + 5000)
    recordAction('session.new', 'shortcut')
    recordAction('session.new', 'palette')
    noteInteraction(DAY1)
    noteInteraction(DAY1 + 120_000) // 2 min active
    noteInteraction(DAY1 + 120_000 + 3_600_000) // an hour idle: not active
    $workspaceMode.set('bots')
    noteInteraction(DAY1 + 120_000 + 3_600_000 + 30_000)
    noteMessageSent()
    noteMessageSent('sessions')
    setDesktopBotCount(4)
    await flush()

    expect(methods(calls)).not.toContain('shared_metrics.desktop_daily')

    vi.setSystemTime(DAY2)
    tickDesktopMetrics()
    await flush()

    const daily = calls.filter(([m]) => m === 'shared_metrics.desktop_daily')

    expect(daily).toHaveLength(1)
    const report = daily[0]![1]

    expect(report.day).toBe('2026-09-27')
    expect(report.bot_count).toBe(4)
    expect(report.actions).toEqual(
      expect.arrayContaining([
        { action: 'composer.send', count: 2, via: 'click' },
        { action: 'session.new', count: 1, via: 'shortcut' },
        { action: 'session.new', count: 1, via: 'palette' }
      ])
    )
    expect(report.modes).toEqual(
      expect.arrayContaining([
        { active_ms: 120_000, messages_sent: 1, mode: 'sessions' },
        { active_ms: 30_000, messages_sent: 1, mode: 'bots' }
      ])
    )

    // Settled → dropped: another tick sends nothing.
    tickDesktopMetrics()
    await flush()
    expect(calls.filter(([m]) => m === 'shared_metrics.desktop_daily')).toHaveLength(1)
  })

  it('keeps a finished day the backend did not record, for a retry', async () => {
    const { calls, request } = requester({ recorded: false })

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    bindDesktopMetrics(request)
    recordAction('composer.send', 'shortcut')
    vi.setSystemTime(DAY2)
    tickDesktopMetrics()
    await flush()
    tickDesktopMetrics()
    await flush()

    expect(calls.filter(([m]) => m === 'shared_metrics.desktop_daily')).toHaveLength(2)
    expect(JSON.parse(stored()!).pending).toHaveLength(1)
  })
})

describe('long frames', () => {
  it('counts every long frame per bucket, uncapped, and reports the day once with its visible time', async () => {
    const { calls, request } = requester()

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    bindDesktopMetrics(request)
    recordLongFrames(Array.from({ length: 300 }, () => 120))
    recordLongFrames([40, 70, 300, 6000])
    trackDesktopVisibleTime(11 * 60_000)

    for (let minute = 10; minute <= 90; minute += 10) {
      vi.setSystemTime(DAY1 + minute * 60_000)
      tickDesktopMetrics()
    }

    await flush()
    expect(methods(calls)).not.toContain('shared_metrics.desktop_daily')

    vi.setSystemTime(DAY2)
    tickDesktopMetrics()
    await flush()

    const daily = calls.filter(([m]) => m === 'shared_metrics.desktop_long_frames')

    expect(daily).toHaveLength(1)
    expect(methods(calls)).not.toContain('shared_metrics.desktop_daily') // nothing for it that day
    expect(daily[0]![1].frames).toEqual([
      { bucket: '50ms_to_100ms', count: 1 },
      { bucket: '100ms_to_250ms', count: 300 },
      { bucket: '250ms_to_1s', count: 1 },
      { bucket: 'gte_5s', count: 1 }
    ])
    expect(daily[0]![1].visible_ms).toBe(90 * 60_000)
    tickDesktopMetrics()
    await flush()
    expect(calls.filter(([method]) => method === 'shared_metrics.desktop_long_frames')).toHaveLength(1)
  })

  it('an older backend without the histogram method still gets the daily report, and the day clears', async () => {
    const calls: Call[] = []

    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      calls.push([method, params ?? {}])

      if (method === 'shared_metrics.desktop_long_frames') {
        throw new JsonRpcGatewayError('unknown method', { code: -32601 })
      }

      return { recorded: true } as never
    })

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    bindDesktopMetrics(request)
    recordAction('composer.send', 'click')
    recordLongFrames([120])
    trackDesktopVisibleTime(11 * 60_000)
    vi.setSystemTime(DAY1 + 60_000)
    tickDesktopMetrics()
    vi.setSystemTime(DAY2)
    tickDesktopMetrics()
    await flush()

    const daily = calls.filter(([m]) => m === 'shared_metrics.desktop_daily')

    expect(daily).toHaveLength(1)
    expect(Object.keys(daily[0]![1]).sort()).toEqual(['actions', 'bot_count', 'day', 'modes'])
    expect(JSON.parse(stored()!).pending).toEqual([])
  })

  it('a histogram the backend does not record is retried without resending the daily report', async () => {
    let frames = 0
    const calls: Call[] = []

    const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      calls.push([method, params ?? {}])

      return { recorded: method !== 'shared_metrics.desktop_long_frames' || ++frames > 1 } as never
    })

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    bindDesktopMetrics(request)
    recordAction('composer.send', 'click')
    trackDesktopVisibleTime(11 * 60_000)
    vi.setSystemTime(DAY1 + 60_000)
    tickDesktopMetrics()
    vi.setSystemTime(DAY2)
    tickDesktopMetrics()
    await flush()
    tickDesktopMetrics()
    await flush()

    expect(methods(calls).filter(m => m.startsWith('shared_metrics.desktop_'))).toEqual([
      'shared_metrics.desktop_daily',
      'shared_metrics.desktop_long_frames',
      'shared_metrics.desktop_long_frames'
    ])
    expect(JSON.parse(stored()!).pending).toEqual([])
  })

  it.each(['not recorded', 'rejected'] as const)(
    'settles journal frames independently when daily activity is %s, without resending either settled half',
    async failure => {
      let acceptDaily = false
      const calls: Call[] = []

      const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
        calls.push([method, params ?? {}])

        if (method === 'shared_metrics.desktop_daily' && !acceptDaily) {
          if (failure === 'rejected') {
            throw new Error('daily report unavailable')
          }

          return { recorded: false } as never
        }

        return { recorded: true } as never
      })

      await setMetricsGate(captureDesktopMetricsGate, 'on')
      bindDesktopMetrics(request)
      recordAction('composer.send', 'click')
      recordLongFrames([120])
      await flush()
      vi.setSystemTime(DAY2)
      tickDesktopMetrics()
      await flush()

      const frames = calls.filter(([method]) => method === 'shared_metrics.desktop_long_frames')

      expect(frames.map(([, params]) => params)).toEqual([
        {
          day: '2026-09-27',
          visible_ms: 0,
          frames: [{ bucket: '100ms_to_250ms', count: 1 }]
        }
      ])
      expect(JSON.parse(stored()!).pending).toHaveLength(1)
      acceptDaily = true
      tickDesktopMetrics()
      await flush()
      tickDesktopMetrics()
      await flush()
      expect(calls.filter(([method]) => method === 'shared_metrics.desktop_daily').map(([, params]) => params)).toEqual(
        [
          expect.objectContaining({ actions: [{ action: 'composer.send', count: 1, via: 'click' }] }),
          expect.objectContaining({ actions: [{ action: 'composer.send', count: 1, via: 'click' }] })
        ]
      )
      expect(calls.filter(([method]) => method === 'shared_metrics.desktop_long_frames')).toEqual(frames)
      expect(JSON.parse(stored()!).pending).toEqual([])
    }
  )

  it.each([false, true])('ignores a retired requester’s daily receipt (recorded: %s)', async recorded => {
    const started = Promise.withResolvers<void>()
    const response = Promise.withResolvers<{ recorded: boolean }>()
    const oldCalls: Call[] = []

    const oldRequest = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      oldCalls.push([method, params ?? {}])

      if (method === 'shared_metrics.desktop_daily') {
        started.resolve()

        return (await response.promise) as never
      }

      return { recorded: true } as never
    })

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    bindDesktopMetrics(oldRequest)
    noteMessageSent()
    recordLongFrames([120])
    await flush()
    vi.setSystemTime(DAY2)
    tickDesktopMetrics()
    await started.promise
    const pending = JSON.parse(stored()!).pending
    const next = requester()

    bindDesktopMetrics(next.request)
    response.resolve({ recorded })
    await flush()
    expect(JSON.parse(stored()!).pending).toEqual(pending)
    expect(methods(oldCalls)).not.toContain('shared_metrics.desktop_long_frames')
    expect(next.calls).toEqual([])
    tickDesktopMetrics()
    await flush()
    expect(methods(next.calls)).toEqual(['shared_metrics.desktop_daily', 'shared_metrics.desktop_long_frames'])
    expect(JSON.parse(stored()!).pending).toEqual([])
  })

  it('collection off: no frame is counted, persisted or sent', async () => {
    const { calls, request } = requester()

    await setMetricsGate(captureDesktopMetricsGate, 'off')
    bindDesktopMetrics(request)
    recordLongFrames(Array.from({ length: 300 }, () => 120))
    trackDesktopVisibleTime(11 * 60_000)
    vi.setSystemTime(DAY1 + 60_000)
    tickDesktopMetrics()
    vi.setSystemTime(DAY2)
    tickDesktopMetrics()
    await flush()

    expect(calls).toEqual([])
    expect(stored()).toBeNull()
  })
})

describe('dislike signals', () => {
  it('rage click: three clicks on one action inside a second, once per burst', async () => {
    const { calls, request } = requester()

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    bindDesktopMetrics(request)

    for (const at of [0, 200, 400, 600, 800]) {
      recordAction('composer.send', 'click', DAY1 + at)
    }

    recordAction('composer.send', 'shortcut', DAY1 + 900)
    await flush()

    const dislikes = calls.filter(([m]) => m === 'shared_metrics.desktop_dislike').map(([, p]) => p)

    expect(dislikes).toEqual([{ signal: 'rage_click', target: 'composer.send' }])
  })

  it('quick close: an area closed within 5s of opening', async () => {
    const { calls, request } = requester()

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    bindDesktopMetrics(request)
    trackArea('terminal_pane', true, DAY1)
    trackArea('terminal_pane', false, DAY1 + 2000)
    recordFeatureUse('review_pane', DAY1)
    noteAreaClosed('review_pane', DAY1 + 60_000)
    await flush()

    expect(calls.filter(([m]) => m === 'shared_metrics.desktop_dislike').map(([, p]) => p)).toEqual([
      { signal: 'quick_close', target: 'terminal_pane' }
    ])
  })

  it('cancelled: a flow closed without completing; a completed one is not', async () => {
    const { calls, request } = requester()

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    bindDesktopMetrics(request)
    trackFlow('model_picker', true)
    completeFlow('model_picker')
    trackFlow('model_picker', false)
    trackFlow('command_palette', true)
    trackFlow('command_palette', false)
    await flush()

    expect(calls.map(([, p]) => p)).toEqual([{ signal: 'cancelled', target: 'command_palette' }])
  })

  it('settings: sends only the config keys, never the values; feature toggles only on the off edge', async () => {
    const { calls, request } = requester()

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    bindDesktopMetrics(request)
    recordSettingsSaved(
      {
        display: { show_reasoning: false, skin: 'secret-skin-name' },
        providers: { 'acme-internal': { api_key: 'k' } }
      },
      SCHEMA,
      'work'
    )
    recordFeatureToggle('tips', false, true)
    recordFeatureToggle('tips', true, false)
    await flush()

    expect(calls.map(([, p]) => p)).toEqual([
      { profile: 'work', setting: 'display.show_reasoning', signal: 'setting_off_default', target: 'setting' },
      { profile: 'work', setting: 'display.skin', signal: 'setting_off_default', target: 'setting' },
      { signal: 'feature_disabled', target: 'tips' }
    ])
    expect(JSON.stringify(calls)).not.toContain('secret-skin-name')
    expect(JSON.stringify(calls)).not.toContain('acme-internal')
    expect(configPatchKeys({ a: { b: [1, 2], c: { d: null } } })).toEqual(['a.b', 'a.c.d'])
  })

  it('caps each signal per day', async () => {
    const { calls, request } = requester()

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    bindDesktopMetrics(request)

    for (let i = 0; i < 100; i++) {
      recordDislike('undo', 'closed_tab')
    }

    await flush()
    expect(calls).toHaveLength(20)
  })
})

describe('per profile, per window', () => {
  it('does not attribute an in-flight renderer crash claim to a newly consenting owner', async () => {
    const claim = Promise.withResolvers<{ reasons: string[] }>()
    bridge.takeRendererCrashes.mockReturnValueOnce(claim.promise)
    const a = requester()
    const b = requester()

    $apiRequestScope.set({ connectionId: 'local', profile: 'alpha' })
    bindDesktopMetrics(a.request, 'local|alpha')
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    $apiRequestScope.set({ connectionId: 'local', profile: 'beta' })
    bindDesktopMetrics(b.request, 'local|beta')
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    claim.resolve({ reasons: ['oom'] })
    await claim.promise
    await Promise.resolve()

    expect(a.calls).toEqual([])
    expect(b.calls).toEqual([])
    expect(bridge.ackRendererCrashes).toHaveBeenCalledWith(false)
  })

  it('a profile switch forgets the gate: nothing of A is kept or sent under B, and A keeps its own day', async () => {
    const a = requester()
    const b = requester()

    $apiRequestScope.set({ connectionId: 'local', profile: 'alpha' })
    bindDesktopMetrics(a.request, 'local|alpha')
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    recordFeatureUse('terminal_pane')
    recordAction('view.toggleSidebar', 'shortcut')

    $apiRequestScope.set({ connectionId: 'local', profile: 'beta' })
    bindDesktopMetrics(b.request, 'local|beta') // B's switch not read yet
    vi.setSystemTime(DAY2)
    tickDesktopMetrics()
    recordFeatureUse('projects')
    await flush()
    expect(b.calls).toEqual([])

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    recordFeatureUse('terminal_pane')
    await flush()
    expect(b.calls).toEqual([['shared_metrics.desktop_feature_use', { area: 'terminal_pane' }]])

    $apiRequestScope.set({ connectionId: 'local', profile: 'alpha' })
    bindDesktopMetrics(a.request, 'local|alpha')
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    await flush()
    expect(a.calls.filter(([m]) => m === 'shared_metrics.desktop_daily').map(([, p]) => p.actions)).toEqual([
      [{ action: 'view.toggleSidebar', count: 1, via: 'shortcut' }]
    ])
  })

  it('two windows of one profile add to one day instead of overwriting each other', async () => {
    const w1 = await import('./desktop-metrics')

    w1.bindDesktopMetrics(null, '|default')
    await setMetricsGate(w1.captureDesktopMetricsGate, 'on')
    vi.resetModules()
    const w2 = await import('./desktop-metrics')

    w2.bindDesktopMetrics(null, '|default')
    await setMetricsGate(w2.captureDesktopMetricsGate, 'on')

    w1.recordAction('composer.send', 'shortcut')
    w2.recordAction('composer.send', 'shortcut')
    w2.recordAction('session.new', 'shortcut')
    w1.recordAction('composer.send', 'shortcut')

    w1.persistDesktopMetricsForTests()
    w2.persistDesktopMetricsForTests()

    expect(JSON.parse(stored()!).today.actions).toEqual({ 'composer.send|shortcut': 3, 'session.new|shortcut': 1 })
    w2.resetDesktopMetricsForTests()
  })

  it('two windows of one profile report once-per-day and capped events once, not once per window', async () => {
    const w1 = await import('./desktop-metrics')
    const { calls, request } = requester()

    w1.bindDesktopMetrics(request, '|default')
    await setMetricsGate(w1.captureDesktopMetricsGate, 'on')
    vi.resetModules() // A second window evaluates its own module copy; only a fresh import models that.
    const w2 = await import('./desktop-metrics')

    w2.bindDesktopMetrics(request, '|default')
    await setMetricsGate(w2.captureDesktopMetricsGate, 'on')

    // Buffered daily counts recorded before the metadata-gated events must survive their writes.
    w1.recordAction('composer.send', 'shortcut')
    w2.recordAction('composer.send', 'shortcut')
    w2.recordAction('session.new', 'shortcut')
    w1.recordAction('composer.send', 'shortcut')

    w1.recordFeatureUse('projects')
    w2.recordFeatureUse('projects')

    for (let attempt = 0; attempt < 25; attempt++) {
      w1.recordFriction('error_toast', 'network')
      w2.recordFriction('error_toast', 'network')
    }

    w1.recordOnboarding('first_message', 'completed')
    w2.recordOnboarding('first_message', 'completed')
    await flush()

    expect(calls.filter(([method]) => method === 'shared_metrics.desktop_feature_use')).toEqual([
      ['shared_metrics.desktop_feature_use', { area: 'projects' }]
    ])
    expect(calls.filter(([method]) => method === 'shared_metrics.desktop_friction')).toHaveLength(20)
    expect(calls.filter(([method]) => method === 'shared_metrics.desktop_onboarding')).toEqual([
      ['shared_metrics.desktop_onboarding', { event: 'completed', step: 'first_message' }]
    ])

    w1.persistDesktopMetricsForTests()
    w2.persistDesktopMetricsForTests()

    const persisted = JSON.parse(stored()!)

    expect(persisted.today.actions).toEqual({ 'composer.send|shortcut': 3, 'session.new|shortcut': 1 })
    expect(persisted.areas).toEqual(['projects'])
    expect(persisted.caps).toEqual({ 'friction:error_toast:network': 20 })
    expect(persisted.onboarding.sent).toEqual(['first_message:completed'])

    w2.resetDesktopMetricsForTests()
    w1.resetDesktopMetricsForTests()
  })

  it('never keeps a plugin action id: unknown presses and rage-click targets are `other`', async () => {
    const { calls, request } = requester()

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    bindDesktopMetrics(request)

    for (const at of [0, 100, 200]) {
      recordAction('acme-plugin.secretCommand', 'click', DAY1 + at)
    }

    await flush()
    expect(stored()).not.toContain('acme')
    expect(JSON.parse(stored()!).today.actions).toEqual({ 'other|click': 3 })
    expect(calls.map(([, p]) => p)).toEqual([{ signal: 'rage_click', target: 'other' }])
  })

  it('onboarding before the consent answer is held in memory, sent on a yes and dropped on a no', async () => {
    const { calls, request } = requester()

    bindDesktopMetrics(request)
    await setMetricsGate(captureDesktopMetricsGate, 'off', false) // first-run offer not answered yet
    recordOnboarding('guide', 'reached')
    recordOnboarding('guide', 'completed')
    recordOnboarding('provider_oauth', 'reached')
    closeOnboardingStep('provider_oauth')
    await flush()
    expect(calls).toEqual([])
    expect(stored()).toBeNull()

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    await flush()
    expect(calls.map(([, p]) => `${p.step}:${p.event}`)).toEqual([
      'guide:reached',
      'guide:completed',
      'provider_oauth:reached'
    ])
    expect(JSON.parse(stored()!).onboarding.open).toEqual({})

    await setMetricsGate(captureDesktopMetricsGate, 'off')
    resetDesktopMetricsForTests()
    const later = requester()

    bindDesktopMetrics(later.request)
    await setMetricsGate(captureDesktopMetricsGate, 'off') // a decided no
    recordOnboarding('guide', 'reached')
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    await flush()
    expect(later.calls).toEqual([])
  })
})

describe('buffered writes', () => {
  it('coalesces rapid events into one today write and never rewrites an older day', async () => {
    vi.useRealTimers()
    vi.useFakeTimers({ now: DAY1 })
    const storage = pageStorage()
    const setItem = storage.setItem
    const writes: string[] = []
    const dayKeyFor = (day: string) =>
      Array.from({ length: window.localStorage.length }, (_, index) => window.localStorage.key(index) ?? '').find(key =>
        key.endsWith(`:frames:day:${day}`)
      )

    bindDesktopMetrics(null) // No gateway: finished days stay local instead of being reported.
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    recordAction('composer.send', 'click')
    vi.setSystemTime(DAY2)
    tickDesktopMetrics()

    const closed = dayKeyFor('2026-09-27')!

    expect(closed).toBeDefined()
    const closedValue = window.localStorage.getItem(closed)
    const spy = vi.spyOn(storage, 'setItem').mockImplementation(function (this: Storage, key, value) {
      writes.push(key)
      setItem.call(this, key, value)
    })

    try {
      for (let press = 0; press < 25; press++) {
        recordAction('session.new', 'shortcut')
      }

      // Nothing is stored synchronously per event.
      expect(writes).toEqual([])

      await vi.advanceTimersByTimeAsync(1500)

      const today = dayKeyFor('2026-09-28')!

      expect(writes.filter(key => key === today)).toHaveLength(1)
      expect(writes).not.toContain(closed)
      expect(window.localStorage.getItem(closed)).toBe(closedValue)
      expect(JSON.parse(window.localStorage.getItem(today)!).actions).toEqual({ 'session.new|shortcut': 25 })
    } finally {
      spy.mockRestore()
    }
  })

  it('migrates a pre-split aggregate blob into per-day records once', async () => {
    const { calls, request } = requester()

    bindDesktopMetrics(request)
    await setMetricsGate(captureDesktopMetricsGate, 'on')

    const base = Array.from({ length: window.localStorage.length }, (_, index) => window.localStorage.key(index) ?? '')
      .find(key => key.startsWith(`${DESKTOP_METRICS_STATE_KEY}:`) && key.endsWith(':frames:meta'))!
      .replace(/:frames:meta$/, '')
    const legacyDay = `${base}:frames:day:2026-09-27`

    window.localStorage.removeItem(legacyDay)
    window.localStorage.setItem(
      base,
      JSON.stringify({
        areas: ['terminal_pane'],
        caps: { 'dislike:undo': 3 },
        onboarding: { open: {}, sent: ['consent:completed'] },
        pending: [],
        today: {
          actions: { 'composer.send|click': 2 },
          botCount: 1,
          day: '2026-09-27',
          modes: { sessions: { activeMs: 60_000, messages: 1 } }
        },
        v: 1
      })
    )

    vi.setSystemTime(DAY2)
    tickDesktopMetrics()

    expect(window.localStorage.getItem(base)).toBeNull()
    expect(window.localStorage.getItem(legacyDay)).not.toBeNull()

    await flush()

    const report = calls.find(([method]) => method === 'shared_metrics.desktop_daily')?.[1]

    expect(report?.day).toBe('2026-09-27')
    expect(report?.actions).toEqual([{ action: 'composer.send', count: 2, via: 'click' }])
    expect(report?.modes).toEqual([{ active_ms: 60_000, messages_sent: 1, mode: 'sessions' }])
    expect(JSON.parse(stored()!).onboarding.sent).toContain('consent:completed')
  })

  it('does not resurrect a peer-closed onboarding step on flush and lets a second window send first_message', async () => {
    const { calls, request } = requester()

    bindDesktopMetrics(request)
    await setMetricsGate(captureDesktopMetricsGate, 'on')
    recordOnboarding('guide', 'reached')
    await flush()

    vi.resetModules()
    const peer = await import('./desktop-metrics')

    try {
      peer.bindDesktopMetrics(request)
      await setMetricsGate(peer.captureDesktopMetricsGate, 'on')
      // Peer caches consent as open in its buffer when it records an action.
      peer.recordAction('composer.send', 'shortcut')

      // Window A completes onboarding and closes the guide (a first-run step: funnel evidence).
      recordOnboarding('guide', 'completed')
      closeOnboardingStep('guide')
      await flush()

      // Peer flushes its buffered action and sends a message: must NOT resurrect welcome as open,
      // and MUST see Window A's completed onboarding to emit first_message:completed.
      peer.noteMessageSent('sessions')
      await vi.advanceTimersByTimeAsync(1500)
      await flush()

      expect(JSON.parse(stored()!).onboarding.open).toEqual({})
      expect(
        calls.filter(
          ([method, params]) => method === 'shared_metrics.desktop_onboarding' && params.step === 'first_message'
        )
      ).toHaveLength(1)
    } finally {
      peer.resetDesktopMetricsForTests()
    }
  })
})

it('records explicit shell transitions once without an opt-in offer', async () => {
  const { calls, request } = requester()
  await setMetricsGate(captureDesktopMetricsGate, 'on')
  bindDesktopMetrics(request)
  $shellChoice.set(null)
  setPortalPreferred(false)
  setPortalPreferred(false)
  setPortalPreferred(true)
  setPortalPreferred(true)
  vi.setSystemTime(DAY2)
  tickDesktopMetrics()
  await flush()
  const report = calls.find(([method]) => method === 'shared_metrics.desktop_daily')?.[1]
  expect(report?.actions).toEqual(
    expect.arrayContaining([
      { action: 'sidebar.simplified.disable', count: 1, via: 'click' },
      { action: 'sidebar.simplified.enable_settings', count: 1, via: 'click' }
    ])
  )
  expect(
    calls.filter(
      ([method, params]) => method === 'shared_metrics.desktop_dislike' && params.signal === 'feature_disabled'
    )
  ).toEqual([['shared_metrics.desktop_dislike', { signal: 'feature_disabled', target: 'simplified_sidebar' }]])
  $shellChoice.set(null)
})
