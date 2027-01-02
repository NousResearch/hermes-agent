import { expect, it } from 'vitest'

import { DAY, HOUR, MINUTE, relativeTime, SECOND } from './time'

it.each(['en', 'ja'])('formats relative times in the selected %s locale', locale => {
  const format = new Intl.RelativeTimeFormat(locale, { numeric: 'auto', style: 'short' })

  for (const [unit, size] of [
    ['second', SECOND],
    ['minute', MINUTE],
    ['hour', HOUR],
    ['day', DAY]
  ] as const) {
    for (const count of [-2, 2]) {
      expect(relativeTime(count * size, 0, locale)).toBe(format.format(count, unit))
    }
  }

  // Rounds up to a full unit: never "60 min. ago".
  expect(relativeTime(-59.6 * MINUTE, 0, locale)).toBe(format.format(-1, 'hour'))
})
