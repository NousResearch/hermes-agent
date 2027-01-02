import { expect, it } from 'vitest'

import { zoneControlsReserve } from './window-controls-reserve'

// The boxes of HADESK-1339, measured at 1920px: buttons at x 1775 to 1913, bottom 55.
const CONTROLS = { height: 48, width: 138, x: 1775, y: 7 }
const zone = (x: number, right: number, y = 7) => ({ height: 852, width: right - x, x, y })

it('stops the header of every zone the buttons reach, not only the one at the window edge', () => {
  expect(zoneControlsReserve(zone(541, 1885), CONTROLS)).toEqual({ kind: 'part', px: 118 })
  expect(zoneControlsReserve(zone(541, 1505), CONTROLS)).toBeNull()
  expect(zoneControlsReserve(zone(1505, 1913, 400), CONTROLS)).toBeNull()
})

it('starts a rail, or a zone with no room beside the buttons, below them', () => {
  expect(zoneControlsReserve(zone(1885, 1913), CONTROLS)).toEqual({ kind: 'whole', px: 48 })
  expect(zoneControlsReserve(zone(1740, 1913), CONTROLS)).toEqual({ kind: 'whole', px: 48 })
})
