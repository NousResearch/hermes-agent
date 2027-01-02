import { beforeEach, describe, expect, it, vi } from 'vitest'

import { isBrowserHostedDesktop } from '@/lib/platform'

import { DEFAULT_MODEL_PICKER_FILTER_STATE } from '../filter-state'
import {
  resetWebTelemetry,
  setWebTelemetryConsent,
  setWebTelemetrySink,
  trackModelPickerFilterChanged,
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
  vi.mocked(isBrowserHostedDesktop).mockReturnValue(true)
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
})
