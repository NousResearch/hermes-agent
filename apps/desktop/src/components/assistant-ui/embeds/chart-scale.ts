// Axis math for chart-embed: "nice" round tick values and a linear map from
// data to SVG units. Pure, so it runs once per spec in a memo.

export interface LinearScale {
  /** Data value → SVG coordinate. */
  at: (value: number) => number
  ticks: readonly number[]
}

function niceStep(rough: number): number {
  const magnitude = 10 ** Math.floor(Math.log10(rough))
  const residual = rough / magnitude
  const nice = residual <= 1 ? 1 : residual <= 2 ? 2 : residual <= 5 ? 5 : 10

  return nice * magnitude
}

/** Round ticks covering [min, max]; a flat range is widened so it still has height. */
export function niceTicks(min: number, max: number, count = 5): number[] {
  const [lo, hi] = min === max ? [min - (Math.abs(min) || 1), max + (Math.abs(max) || 1)] : [min, max]
  const step = niceStep((hi - lo) / count)
  const decimals = Math.max(0, -Math.floor(Math.log10(step)))
  const first = Math.floor(lo / step)
  const last = Math.ceil(hi / step)

  return Array.from({ length: last - first + 1 }, (_, i) => Number(((first + i) * step).toFixed(decimals)))
}

/** Maps [min, max] (widened to nice ticks) onto [from, to]. */
export function linearScale(min: number, max: number, from: number, to: number): LinearScale {
  const ticks = niceTicks(min, max)
  const lo = ticks[0]!
  const hi = ticks[ticks.length - 1]!

  return { at: value => from + ((value - lo) / (hi - lo)) * (to - from), ticks }
}
