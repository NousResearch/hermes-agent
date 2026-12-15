// Axis math for chart-embed: "nice" round tick values and a linear map from
// data to SVG units. Pure, so it runs once per spec in a memo.

export interface LinearScale {
  at: (value: number) => number
  ticks: readonly number[]
}

function niceStep(rough: number): number {
  const magnitude = 10 ** Math.floor(Math.log10(rough))
  const residual = rough / magnitude
  const nice = residual <= 1 ? 1 : residual <= 2 ? 2 : residual <= 5 ? 5 : 10

  return nice * magnitude
}

const TICK_COUNT = 5

/** Round ticks covering [min, max]; a flat range is widened so it still has height. */
function niceTicks(min: number, max: number): number[] {
  const [lo, hi] = min === max ? [min - (Math.abs(min) || 1), max + (Math.abs(max) || 1)] : [min, max]
  const step = niceStep((hi - lo) / TICK_COUNT)
  const first = Math.floor(lo / step)
  const last = Math.ceil(hi / step)

  // toPrecision drops float noise (0.30000000000000004) at any magnitude,
  // where toFixed throws on steps below 1e-100. The precision follows how
  // many steps the largest tick is from zero, so ticks one step apart stay
  // distinct even far from zero (1700000000000 and 1700000000001).
  const span = Math.max(Math.abs(first), Math.abs(last), 1)
  const digits = Math.min(100, Math.ceil(Math.log10(span)) + 3)

  return Array.from({ length: last - first + 1 }, (_, i) => Number(((first + i) * step).toPrecision(digits)))
}

/** Maps [min, max] (widened to nice ticks) onto [from, to]. */
export function linearScale(min: number, max: number, from: number, to: number): LinearScale {
  const ticks = niceTicks(min, max)
  const lo = ticks[0]!
  const hi = ticks[ticks.length - 1]!

  return { at: value => from + ((value - lo) / (hi - lo)) * (to - from), ticks }
}
