import { describe, expect, it } from 'vitest'

import { modelRetirement } from './model-retirement'

describe('modelRetirement', () => {
  it('names the published calendar day and turns past only after it, in local time', () => {
    const at = (day: number, hour: number) => modelRetirement('2027-01-08', 'en', new Date(2027, 0, day, hour))

    expect(at(7, 23)).toEqual({ date: 'Jan 8, 2027', past: false })
    expect(at(8, 0)?.past).toBe(false)
    expect(at(8, 23)?.past).toBe(false)
    expect(at(9, 0)).toEqual({ date: 'Jan 8, 2027', past: true })
  })

  it('localises the day and survives a locale id Intl rejects', () => {
    expect(modelRetirement('2027-01-08', 'de')?.date).toMatch(/^8\. Jan/)
    expect(modelRetirement('2027-01-08', 'not_a_locale')?.date).toBeTruthy()
  })

  it('is null for anything but a real ISO day', () => {
    for (const day of [undefined, null, '', 'soon', '2027-02-30', '2027-1-8', '2027-01-08T00:00:00Z']) {
      expect(modelRetirement(day)).toBeNull()
    }
  })
})
