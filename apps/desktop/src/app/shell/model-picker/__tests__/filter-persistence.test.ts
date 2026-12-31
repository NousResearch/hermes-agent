// @vitest-environment jsdom
import { beforeEach, expect, it } from 'vitest'

import {
  DEFAULT_MODEL_PICKER_FILTER_STATE,
  initialModelPickerFilterState,
  rememberModelPickerSort
} from '../filter-state'

beforeEach(() => {
  localStorage.clear()
})

it('starts at the defaults, then at the sort the user chose last', () => {
  expect(initialModelPickerFilterState()).toEqual(DEFAULT_MODEL_PICKER_FILTER_STATE)

  rememberModelPickerSort('coding')

  expect(initialModelPickerFilterState()).toEqual({ ...DEFAULT_MODEL_PICKER_FILTER_STATE, sort: 'coding' })
})

it('falls back to the default on a stored value it does not know', () => {
  localStorage.setItem('hermes.desktop.modelPicker.sort.v1', 'nonsense')

  expect(initialModelPickerFilterState()).toEqual(DEFAULT_MODEL_PICKER_FILTER_STATE)
})
