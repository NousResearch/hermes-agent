const MAX_VIRTUAL_GEOMETRY = 1_000_000_000

export const safeUnsignedGeometry = (value: number, fallback = 0): number =>
  Number.isFinite(value) && value >= 0 && value <= MAX_VIRTUAL_GEOMETRY ? value : fallback

export const safeSignedGeometry = (value: number, fallback = 0): number =>
  Number.isFinite(value) && Math.abs(value) <= MAX_VIRTUAL_GEOMETRY ? value : fallback

/** First index whose value is greater than `target`. */
export const upperBound = (arr: ArrayLike<number>, target: number, length = arr.length) => {
  let lo = 0
  let hi = length

  while (lo < hi) {
    const mid = (lo + hi) >> 1

    arr[mid]! <= target ? (lo = mid + 1) : (hi = mid)
  }

  return lo
}
