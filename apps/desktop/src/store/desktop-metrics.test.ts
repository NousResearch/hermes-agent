import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $workspaceMode } from '@/components/pane-shell/workspace-scope'

import {
  beginReconnectEpisode,
  bindDesktopMetrics,
  closeOnboardingStep,
  completeFlow,
  configPatchKeys,
  DESKTOP_METRICS_STATE_KEY,
  ensureReconnectEpisode,
  noteAreaClosed,
  noteBackendDrop,
  noteBackendExited,
  noteInteraction,
  noteMessageSent,
  noteParkedClose,
  noteReconnectDetection,
  noteReconnectPreIpc,
  noteReconnectSocketPhases,
  noticeIdForToast,
  reconnectCloseReason,
  reconnectTotalBucket,
  recordAction,
  recordDislike,
  recordFeatureToggle,
  recordFeatureUse,
  recordFriction,
  recordOnboarding,
  recordSettingsSaved,
  resetDesktopMetricsForTests,
  routeArea,
  setDesktopBotCount,
  setDesktopMetricsGate,
  settingsArea,
  settleReconnectEpisode,
  slowFrameBucket,
  tickDesktopMetrics,
  trackArea,
  trackFlow
} from './desktop-metrics'

type Call = [string, Record<string, unknown>]

function requester(result: Record<string, unknown> = { ok: true }) {
  const calls: Call[] = []

  const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    calls.push([method, params ?? {}])

    return (method === 'shared_metrics.desktop_daily' ? { recorded: true, ...result } : result) as never
  })

  return { calls, request }
}

// One record per (connection, profile); the tests' single profile owns the only one.
const stored = () => {
  const key = Array.from({ length: window.localStorage.length }, (_, i) => window.localStorage.key(i) ?? '').find(k =>
    k.startsWith(`${DESKTOP_METRICS_STATE_KEY}:`)
  )

  return key ? window.localStorage.getItem(key) : null
}

const SCHEMA = { 'display.show_reasoning': {}, 'display.skin': {} }

const methods = (calls: Call[]) => calls.map(([method]) => method)
const flush = () => new Promise(resolve => setTimeout(resolve, 0))

const DAY1 = Date.UTC(2026, 8, 27, 12, 0, 0)
const DAY2 = Date.UTC(2026, 8, 28, 12, 0, 0)

let bridge: {
  ackRendererCrashes: ReturnType<typeof vi.fn>
  setEnabled: ReturnType<typeof vi.fn>
  takeRendererCrashes: ReturnType<typeof vi.fn>
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ['Date'] })
  vi.setSystemTime(DAY1)
  window.localStorage.clear()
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
  vi.useRealTimers()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

function exerciseEverything() {
  recordFeatureUse('terminal_pane')
  trackArea('file_pane', true)
  trackArea('file_pane', false)
  recordFriction('error_toast', 'timeout')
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
}

describe('consent gate', () => {
  it('collection off: nothing is persisted and nothing is sent', async () => {
    const { calls, request } = requester()

    setDesktopMetricsGate('off')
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
    setDesktopMetricsGate('on')
    recordFeatureUse('projects') // queued: no gateway bound yet
    recordAction('session.new', 'shortcut')
    expect(stored()).not.toBeNull()

    setDesktopMetricsGate('off')
    expect(stored()).toBeNull()

    const { calls, request } = requester()

    bindDesktopMetrics(request)
    setDesktopMetricsGate('on')
    await flush()

    expect(calls).toEqual([])
  })
})

describe('feature use', () => {
  it('counts each area once per UTC day', async () => {
    const { calls, request } = requester()

    setDesktopMetricsGate('on')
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
    expect(routeArea('/42f1c0de')).toBeNull()
    expect(routeArea('/settings')).toBeNull()
    expect(routeArea('/my-plugin', ['/my-plugin'])).toBe('extension_page')
  })
})

describe('friction', () => {
  it('buckets slow frames and caps them per day', async () => {
    const { calls, request } = requester()

    setDesktopMetricsGate('on')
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

    setDesktopMetricsGate('on')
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

    setDesktopMetricsGate('on')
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

    setDesktopMetricsGate('on')
    bindDesktopMetrics(request)
    recordOnboarding('provider_setup', 'reached')
    recordOnboarding('provider_setup', 'reached')
    recordOnboarding('guide', 'reached')
    closeOnboardingStep('guide')
    await flush()
    expect(calls.map(([, p]) => `${p.step}:${p.event}`)).toEqual(['provider_setup:reached', 'guide:reached'])

    // Next launch: a fresh module (new launch id) reading the same storage.
    vi.resetModules()
    const next = await import('./desktop-metrics')
    const second = requester()

    next.setDesktopMetricsGate('on')
    next.bindDesktopMetrics(second.request)
    await flush()

    expect(second.calls.map(([, p]) => `${p.step}:${p.event}`)).toEqual(['provider_setup:abandoned'])
    next.resetDesktopMetricsForTests()
  })
})

describe('daily report: action use + mode use', () => {
  it('aggregates presses and mode time locally and sends one report per finished day', async () => {
    const { calls, request } = requester()

    setDesktopMetricsGate('on')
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

    setDesktopMetricsGate('on')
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

describe('dislike signals', () => {
  it('rage click: three clicks on one action inside a second, once per burst', async () => {
    const { calls, request } = requester()

    setDesktopMetricsGate('on')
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

    setDesktopMetricsGate('on')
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

    setDesktopMetricsGate('on')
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

    setDesktopMetricsGate('on')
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

    setDesktopMetricsGate('on')
    bindDesktopMetrics(request)

    for (let i = 0; i < 100; i++) {
      recordDislike('undo', 'closed_tab')
    }

    await flush()
    expect(calls).toHaveLength(20)
  })
})

describe('per profile, per window', () => {
  it('a profile switch forgets the gate: nothing of A is kept or sent under B, and A keeps its own day', async () => {
    const a = requester()
    const b = requester()

    bindDesktopMetrics(a.request, 'local|alpha')
    setDesktopMetricsGate('on')
    recordFeatureUse('terminal_pane')
    recordAction('view.toggleSidebar', 'shortcut')

    bindDesktopMetrics(b.request, 'local|beta') // B's switch not read yet
    vi.setSystemTime(DAY2)
    tickDesktopMetrics()
    recordFeatureUse('projects')
    await flush()
    expect(b.calls).toEqual([])

    setDesktopMetricsGate('on')
    recordFeatureUse('terminal_pane')
    await flush()
    expect(b.calls).toEqual([['shared_metrics.desktop_feature_use', { area: 'terminal_pane' }]])

    bindDesktopMetrics(a.request, 'local|alpha')
    setDesktopMetricsGate('on')
    await flush()
    expect(a.calls.filter(([m]) => m === 'shared_metrics.desktop_daily').map(([, p]) => p.actions)).toEqual([
      [{ action: 'view.toggleSidebar', count: 1, via: 'shortcut' }]
    ])
  })

  it('two windows of one profile add to one day instead of overwriting each other', async () => {
    const w1 = await import('./desktop-metrics')

    w1.bindDesktopMetrics(null, 'local|default')
    w1.setDesktopMetricsGate('on')
    vi.resetModules()
    const w2 = await import('./desktop-metrics')

    w2.bindDesktopMetrics(null, 'local|default')
    w2.setDesktopMetricsGate('on')

    w1.recordAction('composer.send', 'shortcut')
    w2.recordAction('composer.send', 'shortcut')
    w2.recordAction('session.new', 'shortcut')
    w1.recordAction('composer.send', 'shortcut')

    expect(JSON.parse(stored()!).today.actions).toEqual({ 'composer.send|shortcut': 3, 'session.new|shortcut': 1 })
    w2.resetDesktopMetricsForTests()
  })

  it('never keeps a plugin action id: unknown presses and rage-click targets are `other`', async () => {
    const { calls, request } = requester()

    setDesktopMetricsGate('on')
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
    setDesktopMetricsGate('off', false) // first-run offer not answered yet
    recordOnboarding('guide', 'reached')
    recordOnboarding('guide', 'completed')
    recordOnboarding('provider_oauth', 'reached')
    closeOnboardingStep('provider_oauth')
    await flush()
    expect(calls).toEqual([])
    expect(stored()).toBeNull()

    setDesktopMetricsGate('on')
    await flush()
    expect(calls.map(([, p]) => `${p.step}:${p.event}`)).toEqual([
      'guide:reached',
      'guide:completed',
      'provider_oauth:reached'
    ])
    expect(JSON.parse(stored()!).onboarding.open).toEqual({})

    setDesktopMetricsGate('off')
    resetDesktopMetricsForTests()
    const later = requester()

    bindDesktopMetrics(later.request)
    setDesktopMetricsGate('off') // a decided no
    recordOnboarding('guide', 'reached')
    setDesktopMetricsGate('on')
    await flush()
    expect(later.calls).toEqual([])
  })
})

describe('reconnect episode (C1, t_c1f387b2)', () => {
  const socketPhases = (over: Partial<Record<'dial_ms' | 'ready_ms' | 'replay_barrier_ms' | 'usable_ms', number | null>> = {}) => ({
    dial_ms: 8,
    ready_ms: 14,
    replay_barrier_ms: 22,
    usable_ms: 40,
    ...over
  })

  function logLines() {
    const logLine = vi.fn()

    ;(window as unknown as { hermesDesktop: { logLine?: unknown } }).hermesDesktop.logLine = logLine

    return logLine
  }

  it('buckets around the <1 s program contract', () => {
    expect(reconnectTotalBucket(0)).toBe('lt_1s')
    expect(reconnectTotalBucket(999)).toBe('lt_1s')
    expect(reconnectTotalBucket(1000)).toBe('1s_to_3s')
    expect(reconnectTotalBucket(2999)).toBe('1s_to_3s')
    expect(reconnectTotalBucket(3000)).toBe('3s_to_10s')
    expect(reconnectTotalBucket(9050)).toBe('3s_to_10s')
    expect(reconnectTotalBucket(29_999)).toBe('10s_to_30s')
    expect(reconnectTotalBucket(30_000)).toBe('gte_30s')
  })

  it('one log line and one friction record per close→usable episode', async () => {
    const { calls, request } = requester()

    setDesktopMetricsGate('on')
    bindDesktopMetrics(request)
    const logged = logLines()

    beginReconnectEpisode({ closeReason: 'network', visibilityAtClose: 'hidden' })
    vi.setSystemTime(DAY1 + 7_900)
    noteReconnectDetection()
    vi.setSystemTime(DAY1 + 9_000)
    noteReconnectPreIpc()
    noteReconnectSocketPhases(socketPhases({ usable_ms: null })) // partial: must not settle yet
    expect(logged).not.toHaveBeenCalled()
    vi.setSystemTime(DAY1 + 9_050)
    noteReconnectSocketPhases(socketPhases()) // usable lands: episode over

    const line = String(logged.mock.calls[0]?.[0] ?? '')

    expect(line).toContain('reconnect-episode')
    expect(line).toContain('detect_ms=7900')
    expect(line).toContain('pre_ipc_ms=1100')
    expect(line).toContain('dial_ms=8')
    expect(line).toContain('ready_ms=14')
    expect(line).toContain('replay_barrier_ms=22')
    expect(line).toContain('usable_ms=40')
    expect(line).toContain('total_ms=9050')
    expect(line).toContain('outcome=usable')
    expect(line).toContain('close_reason=network')
    expect(line).toContain('visibility_at_close=hidden')
    expect(logged).toHaveBeenCalledTimes(1)

    await flush()
    expect(calls.filter(([m]) => m === 'shared_metrics.desktop_friction').map(([, p]) => [p.kind, p.detail])).toEqual([
      ['reconnect_episode', '3s_to_10s']
    ])
  })

  it('the log line lands with telemetry off; nothing is sent', async () => {
    const { calls, request } = requester()

    setDesktopMetricsGate('off')
    bindDesktopMetrics(request)
    const logged = logLines()

    beginReconnectEpisode({ closeReason: 'wake', visibilityAtClose: 'visible' })
    ensureReconnectEpisode({ closeReason: 'network', visibilityAtClose: 'hidden' }) // wake opened it; the drop must not clobber
    noteReconnectDetection()
    vi.setSystemTime(DAY1 + 5)
    settleReconnectEpisode('abandoned')

    expect(String(logged.mock.calls[0]?.[0] ?? '')).toContain('close_reason=wake')
    expect(String(logged.mock.calls[0]?.[0] ?? '')).toContain('pre_ipc_ms=n/a')
    expect(calls).toEqual([])
  })

  it('an episode replaced by a fresh close settles as retrying/failed and the clock restarts', async () => {
    const { calls, request } = requester()

    setDesktopMetricsGate('on')
    bindDesktopMetrics(request)
    const logged = logLines()

    beginReconnectEpisode({ closeReason: 'network', visibilityAtClose: 'visible' })
    vi.setSystemTime(DAY1 + 500)
    beginReconnectEpisode({ closeReason: 'network', visibilityAtClose: 'visible' }) // the redial's socket dropped too

    expect(logged).toHaveBeenCalledTimes(1)
    expect(String(logged.mock.calls[0]?.[0] ?? '')).toContain('outcome=retrying')
    expect(String(logged.mock.calls[0]?.[0] ?? '')).toContain('usable_ms=n/a')

    await flush()
    expect(calls.filter(([m]) => m === 'shared_metrics.desktop_friction').map(([, p]) => p.detail)).toEqual(['failed'])

    resetDesktopMetricsForTests()
  })

  it('tags an episode no drop edge opened with the redial trigger, not always a wake', () => {
    // C2a reads close_reason to tell a wake nudge from the user hitting Reconnect.
    expect(reconnectCloseReason(false)).toBe('wake')
    expect(reconnectCloseReason(true)).toBe('manual')
  })

  // ── the park edge (t_de06ee1e) ───────────────────────────────────────────────
  // Parked time is never inside an episode: a park ends the wait its user was in
  // the middle of (no friction — nobody waited out the redial it cancelled) and
  // the redial the RETURN does is a cold dial of a primary that died unwatched,
  // which is what QA reads parked_close for.

  it('a park settles the open episode as parked, and the return dial reports parked_close', async () => {
    const { calls, request } = requester()

    setDesktopMetricsGate('on')
    bindDesktopMetrics(request)
    const logged = logLines()

    beginReconnectEpisode({ closeReason: 'network', visibilityAtClose: 'visible' })
    vi.setSystemTime(DAY1 + 400)
    noteReconnectDetection()
    vi.setSystemTime(DAY1 + 900)
    settleReconnectEpisode('parked') // the user left before the backoff's redial

    expect(logged).toHaveBeenCalledTimes(1)

    const parked = String(logged.mock.calls[0]?.[0] ?? '')

    expect(parked).toContain('outcome=parked')
    expect(parked).toContain('detect_ms=400')
    expect(parked).toContain('total_ms=n/a')
    // The parked line describes the cancelled wait, not the return's dial.
    expect(parked).toContain('parked_close=no')

    await flush()
    expect(calls.filter(([m]) => m === 'shared_metrics.desktop_friction')).toEqual([])

    // The user comes back: the redial is a cold dial of what the park left dead.
    vi.setSystemTime(DAY1 + 600_000)
    beginReconnectEpisode({ closeReason: 'wake', visibilityAtClose: 'visible' })
    noteReconnectDetection()
    vi.setSystemTime(DAY1 + 600_030)
    noteReconnectSocketPhases(socketPhases())

    const returning = String(logged.mock.calls[1]?.[0] ?? '')

    expect(returning).toContain('outcome=usable')
    expect(returning).toContain('close_reason=wake')
    expect(returning).toContain('detect_ms=0')
    expect(returning).toContain('parked_close=yes')

    await flush()
    expect(calls.filter(([m]) => m === 'shared_metrics.desktop_friction').map(([, p]) => p.detail)).toEqual(['lt_1s'])
  })

  it('a park with nothing open writes nothing and leaves no mark on the next episode', () => {
    const logged = logLines()

    settleReconnectEpisode('parked')

    expect(logged).not.toHaveBeenCalled()

    beginReconnectEpisode({ closeReason: 'network', visibilityAtClose: 'visible' })
    settleReconnectEpisode('abandoned')

    expect(String(logged.mock.calls[0]?.[0] ?? '')).toContain('parked_close=no')
  })

  it('a close that landed while parked tags the return dial once, then is forgotten', () => {
    const logged = logLines()

    noteParkedClose() // the onState guard suppressed this close's episode
    beginReconnectEpisode({ closeReason: 'wake', visibilityAtClose: 'visible' })
    settleReconnectEpisode('abandoned')

    beginReconnectEpisode({ closeReason: 'network', visibilityAtClose: 'visible' })
    settleReconnectEpisode('abandoned')

    expect(String(logged.mock.calls[0]?.[0] ?? '')).toContain('parked_close=yes')
    expect(String(logged.mock.calls[1]?.[0] ?? '')).toContain('parked_close=no')
  })

  // #t_18ba3e61: the ~50 s of silence measured BEFORE the episode clock
  // started (t_d96e3bfc: transport died 50.07/50.99 s into a 75 s cut) is now
  // a number on the line. The stall probe exists to shrink it; this field is
  // where the cut is read.
  it('carries the blind interval through the episode and prints blind_ms', () => {
    const logged = logLines()

    beginReconnectEpisode({ blindMs: 21_000, closeReason: 'timeout', visibilityAtClose: 'visible' })
    noteReconnectDetection()
    settleReconnectEpisode('abandoned')

    expect(String(logged.mock.calls[0]?.[0] ?? '')).toMatch(/\bblind_ms=21000\b/)

    // An episode no socket close opened prints n/a, never a fake number.
    beginReconnectEpisode({ closeReason: 'wake', visibilityAtClose: 'visible' })
    settleReconnectEpisode('abandoned')

    expect(String(logged.mock.calls[1]?.[0] ?? '')).toMatch(/\bblind_ms=n\/a\b/)
  })
})
