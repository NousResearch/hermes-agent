import { renderHook } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { DEFAULT_MODEL_PICKER_FILTER_STATE } from '../filter-state'
import {
  resetWebTelemetry,
  setWebTelemetryConsent,
  setWebTelemetrySink,
  trackModelPickerOpened,
  type WebTelemetryEvent
} from '../telemetry'
import { useCustomSlugProviders, useModelPickerFilterState, usePickerProviders } from '../use-model-picker-filters'

vi.mock('@/lib/platform', () => ({ isBrowserHostedDesktop: () => true }))

let events: WebTelemetryEvent[]

beforeEach(() => {
  resetWebTelemetry()
  events = []
  setWebTelemetrySink(event => events.push(event))
  setWebTelemetryConsent(true)
})

function openedIds() {
  return events.flatMap(event => (event.name === 'model_picker_opened' ? [event.picker_open_id] : []))
}

it.each([
  ['claude-opus-5-5', ['anthropic', 'nous']],
  ['anthropic/claude-opus-5.5', ['nous', 'anthropic']],
  ['qwen3-5-plus', ['nous', 'anthropic']]
])('orders custom slug targets for %s', (customSlug, expected) => {
  const { result } = renderHook(() =>
    useCustomSlugProviders({
      currentProvider: 'nous',
      customSlug,
      providers: [
        { models: ['deepseek/v4'], name: 'Nous', slug: 'nous' },
        { models: ['claude-sonnet-5-5'], name: 'Anthropic', slug: 'anthropic' }
      ]
    })
  )

  expect(result.current.map(row => row.slug)).toEqual(expected)
})

describe('portal picker telemetry wiring', () => {
  it('uses a random picker_open_id per mount and reports a search in the close event', () => {
    const first = renderHook(({ search }) => useModelPickerFilterState(true, search, 2, true), {
      initialProps: { search: '' }
    })

    first.rerender({ search: 'gemini' })
    first.rerender({ search: '' })
    first.unmount()

    const second = renderHook(() => useModelPickerFilterState(true, '', 2, true))

    expect(openedIds()).toHaveLength(2)
    expect(new Set(openedIds()).size).toBe(2)

    expect(events.find(event => event.name === 'model_picker_opened')).toMatchObject({
      connected_provider_count_bucket: '2-3'
    })

    const closed = events.find(event => event.name === 'model_picker_closed')

    expect(closed?.name).toBe('model_picker_closed')
    expect(closed?.name === 'model_picker_closed' ? closed.had_search : null).toBe(true)

    second.unmount()
  })

  it('does not count a whitespace-only query as a search', () => {
    const picker = renderHook(({ search }) => useModelPickerFilterState(true, search, 2, true), {
      initialProps: { search: '' }
    })

    picker.rerender({ search: '   ' })
    picker.unmount()

    const closed = events.find(event => event.name === 'model_picker_closed')

    expect(closed?.name).toBe('model_picker_closed')
    expect(closed?.name === 'model_picker_closed' ? closed.had_search : null).toBe(false)
  })

  it('records the connected provider count bucket from the resolved provider list', () => {
    renderHook(() =>
      usePickerProviders({
        customModels: [],
        includeMoa: false,
        localModelsShown: false,
        providers: [
          { models: ['a'], name: 'Google', slug: 'google' },
          { models: ['b'], name: 'OpenRouter', slug: 'openrouter' }
        ]
      })
    )

    trackModelPickerOpened({ filterState: DEFAULT_MODEL_PICKER_FILTER_STATE, pickerOpenId: 'count-check' })

    expect(events[0]).toMatchObject({
      connected_provider_count_bucket: '2-3',
      name: 'model_picker_opened'
    })
  })

  it('never emits model selections from the Classic shell', () => {
    const classic = renderHook(() => useModelPickerFilterState(false, '', 2, true))

    classic.result.current.trackSelection('accepted', 'keyboard')

    expect(events.filter(event => event.name === 'model_picker_model_selection')).toEqual([])

    classic.unmount()
  })
})
