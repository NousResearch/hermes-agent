// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from 'vitest'

import {
  DEFAULT_MODEL_PICKER_FILTER_STATE,
  readModelPickerFilterState,
  writeModelPickerFilterState
} from '../filter-state'

beforeEach(() => {
  localStorage.clear()
})

describe('model picker filter persistence', () => {
  it('reads the defaults when nothing was stored', () => {
    expect(readModelPickerFilterState()).toEqual(DEFAULT_MODEL_PICKER_FILTER_STATE)
  })

  it('round-trips the chosen sort, provider and favorites filter', () => {
    writeModelPickerFilterState({ favoritesOnly: true, providerId: 'openrouter', sort: 'coding' })

    expect(readModelPickerFilterState()).toEqual({
      favoritesOnly: true,
      providerId: 'openrouter',
      sort: 'coding'
    })
  })

  it('falls back per field on unreadable or unknown values', () => {
    localStorage.setItem(
      'hermes.desktop.modelPicker.filters.v1',
      JSON.stringify({ favoritesOnly: 'yes', providerId: 7, sort: 'nonsense' })
    )
    expect(readModelPickerFilterState()).toEqual(DEFAULT_MODEL_PICKER_FILTER_STATE)
  })
})
