import { expect, it } from 'vitest'

import { fitTwoLines } from './starter-chips'

it.each([
  ['everything on two lines', [100, 100, 100, 100], 4],
  ['room for the button on the second line', [100, 100, 100, 100, 100], 3],
  ['one too wide for a line', [100, 400, 100], 1],
  ['none', [], 0]
])('fits %s', (_what, widths, count) => {
  expect(fitTwoLines(widths, 60, 210, 8)).toBe(count)
})
