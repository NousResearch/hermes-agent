// @vitest-environment jsdom
import { beforeEach, expect, it } from 'vitest'

import {
  DEFAULT_MODEL_PICKER_FILTER_STATE,
  initialModelPickerFilterState,
  rememberModelPickerFilters
} from '../filter-state'

beforeEach(() => {
  localStorage.clear()
})

it('starts at the defaults, then at the sort, provider and favorites filter the user chose last', () => {
  expect(initialModelPickerFilterState()).toEqual(DEFAULT_MODEL_PICKER_FILTER_STATE)

  rememberModelPickerFilters({ favoritesOnly: true, providerId: 'openrouter', sort: 'coding' })

  expect(initialModelPickerFilterState()).toEqual({ favoritesOnly: true, providerId: 'openrouter', sort: 'coding' })
})

it('falls back per field on stored values it does not know', () => {
  localStorage.setItem('hermes.desktop.modelPicker.sort.v1', 'nonsense')
  localStorage.setItem(
    'hermes.desktop.modelPicker.filters.v1',
    JSON.stringify({ favoritesOnly: 'yes', providerId: 7 })
  )

  expect(initialModelPickerFilterState()).toEqual(DEFAULT_MODEL_PICKER_FILTER_STATE)
})
