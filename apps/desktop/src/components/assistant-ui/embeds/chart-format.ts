// What every chart part shares: series colors and number formats.

// The app's chart hues (styles.css; red, green and cyan carry dark-mode
// values, the rest serve both modes). Painting with var() keeps the chart in
// step with mode and skin changes without re-rendering.
export const SERIES_COLORS = [
  'var(--ui-blue)',
  'var(--ui-green)',
  'var(--ui-orange)',
  'var(--ui-purple)',
  'var(--ui-red)',
  'var(--ui-cyan)',
  'var(--ui-yellow)'
] as const

// Formatting the shortest round-trip text (String(value)) instead of the
// number keeps every written digit: 0.00004 stays 0.00004, not 0, and 0.1
// does not grow binary noise.
const valueFormat = new Intl.NumberFormat(undefined, { maximumFractionDigits: 100 })

// Significant digits, not fraction digits: an axis of 0.001…0.005 must not
// print every tick as 0.
const tickFormat = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 3, notation: 'compact' })

/** A data value in full; a gap says so instead of pretending to be zero. */
export const formatValue = (value: number | null | undefined) =>
  value === null || value === undefined ? '—' : valueFormat.format(`${value}` as Intl.StringNumericLiteral)

export const formatTick = (tick: number) => tickFormat.format(tick)
