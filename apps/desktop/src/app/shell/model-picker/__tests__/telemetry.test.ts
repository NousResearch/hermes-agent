import { beforeEach, describe, expect, it, vi } from 'vitest'

import { isBrowserHostedDesktop } from '@/lib/platform'

import { DEFAULT_MODEL_PICKER_FILTER_STATE } from '../filter-state'
import {
  configureWebTelemetry,
  MODEL_PICKER_SEARCH_DEBOUNCE_MS,
  resetWebTelemetry,
  scheduleModelPickerSearchCompleted,
  setWebTelemetryConsent,
  setWebTelemetryProviderCount,
  setWebTelemetrySink,
  trackInterfaceModeChanged,
  trackModelPickerClosed,
  trackModelPickerControlActivated,
  trackModelPickerFilterChanged,
  trackModelPickerHelpShown,
  trackModelPickerModelSelection,
  trackModelPickerOpened,
  type WebTelemetryEvent
} from '../telemetry'

vi.mock('@/lib/platform', () => ({ isBrowserHostedDesktop: vi.fn() }))

let events: WebTelemetryEvent[]

beforeEach(() => {
  resetWebTelemetry()
  events = []
  setWebTelemetrySink(event => events.push(event))
  setWebTelemetryConsent(true)
  setWebTelemetryProviderCount(2)
  configureWebTelemetry({
    analytics_account_id: 'opaque-account',
    app_version: '1.2.3',
    effective_mode: 'simple',
    mode_scope_id: 'scope-1',
    persisted_mode: 'advanced',
    ui_version: 'ui-7'
  })
  vi.mocked(isBrowserHostedDesktop).mockReturnValue(true)
  vi.useRealTimers()
})

describe('web-only telemetry gate', () => {
  it('emits nothing on the Electron desktop surface', () => {
    vi.mocked(isBrowserHostedDesktop).mockReturnValue(false)

    expect(trackModelPickerOpened({ filterState: DEFAULT_MODEL_PICKER_FILTER_STATE, pickerOpenId: 'p' })).toBe(false)
    expect(events).toEqual([])
  })

  it('emits nothing after an analytics opt-out, and never touches the sink', () => {
    setWebTelemetryConsent(false)

    trackModelPickerOpened({ filterState: DEFAULT_MODEL_PICKER_FILTER_STATE, pickerOpenId: 'p' })

    expect(events).toEqual([])
  })

  it('carries the closed, privacy-safe envelope', () => {
    trackModelPickerOpened({ filterState: DEFAULT_MODEL_PICKER_FILTER_STATE, pickerOpenId: 'p' })

    expect(events).toHaveLength(1)
    expect(events[0]).toMatchObject({
      analytics_account_id: 'opaque-account',
      app_version: '1.2.3',
      connected_provider_count_bucket: '2-3',
      effective_mode: 'simple',
      mode_scope_id: 'scope-1',
      name: 'model_picker_opened',
      persisted_mode: 'advanced',
      schema_version: 1,
      surface: 'web',
      ui_version: 'ui-7'
    })
    expect(events[0].event_id).toMatch(/\S+/)
    expect(new Date(events[0].occurred_at).toISOString()).toBe(events[0].occurred_at)
    expect(events[0].web_session_id).toMatch(/\S+/)
  })

  it('deduplicates one open, and reports the latest filter snapshot without provider ids', () => {
    trackModelPickerOpened({ filterState: DEFAULT_MODEL_PICKER_FILTER_STATE, pickerOpenId: 'p' })
    trackModelPickerOpened({ filterState: DEFAULT_MODEL_PICKER_FILTER_STATE, pickerOpenId: 'p' })
    trackModelPickerFilterChanged({
      next: { ...DEFAULT_MODEL_PICKER_FILTER_STATE, providerId: 'secret-provider', sort: 'coding' },
      pickerOpenId: 'p',
      previous: DEFAULT_MODEL_PICKER_FILTER_STATE
    })

    expect(events.filter(event => event.name === 'model_picker_opened')).toHaveLength(1)
    expect(events[1]).toMatchObject({
      changed_keys: ['provider', 'sort'],
      filter_snapshot: { favorites_only: false, provider_scope: 'specific', sort: 'coding' }
    })
    expect(JSON.stringify(events)).not.toContain('secret-provider')
  })

  it('reports a switch between two specific providers without exposing either id', () => {
    trackModelPickerFilterChanged({
      next: { ...DEFAULT_MODEL_PICKER_FILTER_STATE, providerId: 'provider-b' },
      pickerOpenId: 'p',
      previous: { ...DEFAULT_MODEL_PICKER_FILTER_STATE, providerId: 'provider-a' }
    })

    expect(events[0]).toMatchObject({
      changed_keys: ['provider'],
      filter_snapshot: { favorites_only: false, provider_scope: 'specific', sort: 'alphabetical' }
    })
    expect(JSON.stringify(events)).not.toMatch(/provider-[ab]/)
  })

  it('drops a same-value filter write', () => {
    expect(
      trackModelPickerFilterChanged({
        next: DEFAULT_MODEL_PICKER_FILTER_STATE,
        pickerOpenId: 'p',
        previous: DEFAULT_MODEL_PICKER_FILTER_STATE
      })
    ).toBe(false)
    expect(events).toEqual([])
  })
})

describe('privacy-safe model selection and close', () => {
  it('reports the selection lifecycle without a model id', () => {
    trackModelPickerModelSelection({ phase: 'attempt', pickerOpenId: 'p' })
    trackModelPickerModelSelection({ phase: 'accepted', inputMethod: 'keyboard', pickerOpenId: 'p' })
    trackModelPickerModelSelection({ phase: 'failed', pickerOpenId: 'p' })
    trackModelPickerModelSelection({ phase: 'cancelled', pickerOpenId: 'p' })

    expect(events.flatMap(event => (event.name === 'model_picker_model_selection' ? [event.phase] : []))).toEqual([
      'attempt',
      'accepted',
      'failed',
      'cancelled'
    ])
    expect(JSON.stringify(events)).not.toMatch(/gpt|claude|gemini/)
  })

  it('closes once per open with bucketed dwell time', () => {
    trackModelPickerClosed({
      durationMs: 12_000,
      filterState: DEFAULT_MODEL_PICKER_FILTER_STATE,
      hadSearch: true,
      pickerOpenId: 'p',
      via: 'escape'
    })
    trackModelPickerClosed({
      durationMs: 1_000,
      filterState: DEFAULT_MODEL_PICKER_FILTER_STATE,
      hadSearch: false,
      pickerOpenId: 'p',
      via: 'outside'
    })

    expect(events).toHaveLength(1)
    expect(events[0]).toMatchObject({ duration_ms_bucket: '5s_to30s', had_search: true, via: 'escape' })
  })
})

describe('search telemetry', () => {
  it('debounces to one completion after 500ms of quiet, carrying buckets only', () => {
    vi.useFakeTimers()

    scheduleModelPickerSearchCompleted({
      lengthBucket: '6-10',
      matchType: 'contains',
      pickerOpenId: 'p',
      resultCountBucket: '4-10'
    })
    scheduleModelPickerSearchCompleted({
      lengthBucket: '11+',
      matchType: 'none',
      pickerOpenId: 'p',
      resultCountBucket: '0'
    })

    vi.advanceTimersByTime(MODEL_PICKER_SEARCH_DEBOUNCE_MS - 1)
    expect(events).toEqual([])

    vi.advanceTimersByTime(1)

    expect(events).toHaveLength(1)
    expect(events[0]).toMatchObject({
      length_bucket: '11+',
      match_type: 'none',
      name: 'model_picker_search_completed',
      result_count_bucket: '0'
    })
    expect(JSON.stringify(events)).not.toContain('dragonfruit')
  })
})

describe('help telemetry', () => {
  it('deduplicates one help_shown per help_open_id across hover, focus and click promotion', () => {
    const first = trackModelPickerHelpShown({
      helpOpenId: 'p:help:1',
      inputMethod: 'pointer',
      pickerOpenId: 'p',
      trigger: 'hover'
    })
    const second = trackModelPickerHelpShown({
      helpOpenId: 'p:help:1',
      inputMethod: 'keyboard',
      pickerOpenId: 'p',
      trigger: 'focus'
    })
    const third = trackModelPickerHelpShown({
      helpOpenId: 'p:help:1',
      inputMethod: 'pointer',
      pickerOpenId: 'p',
      trigger: 'click'
    })

    expect(first).toBe(true)
    expect(second).toBe(false)
    expect(third).toBe(false)
    expect(events).toHaveLength(1)
  })

  it('joins the bench link activation to its help_open_id without any link text', () => {
    trackModelPickerControlActivated({
      control: 'bench_link',
      helpOpenId: 'p:help:7',
      inputMethod: 'keyboard',
      pickerOpenId: 'p'
    })

    expect(events[0]).toMatchObject({
      control: 'bench_link',
      help_open_id: 'p:help:7',
      name: 'model_picker_control_activated'
    })
    expect(JSON.stringify(events)).not.toContain('Hermes Bench')
  })
})

describe('interface mode telemetry', () => {
  it('reports real user changes only, never hydration, previews, or same-value writes', () => {
    expect(
      trackInterfaceModeChanged({ nextMode: 'simple', previousMode: 'advanced', source: 'hydration' })
    ).toBe(false)
    expect(trackInterfaceModeChanged({ nextMode: 'simple', previousMode: 'advanced', source: 'preview' })).toBe(false)
    expect(trackInterfaceModeChanged({ nextMode: 'advanced', previousMode: 'advanced', source: 'user' })).toBe(false)

    expect(trackInterfaceModeChanged({ nextMode: 'simple', previousMode: 'advanced', source: 'user' })).toBe(true)
    expect(events).toHaveLength(1)
    expect(events[0]).toMatchObject({
      changed: true,
      mode_scope_id: 'scope-1',
      name: 'interface_mode_changed',
      next_mode: 'simple',
      previous_mode: 'advanced',
      source: 'user'
    })
  })
})
