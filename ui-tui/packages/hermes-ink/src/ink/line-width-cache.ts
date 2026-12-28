import { lruEvict } from './lru.js'
import { stringWidth } from './stringWidth.js'

// During streaming, text grows but completed lines are immutable.
// Caching stringWidth per-line avoids re-measuring hundreds of
// unchanged lines on every token (~50x reduction in stringWidth calls).
const cache = new Map<string, number>()

const MAX_CACHE_SIZE = 4096

// Printable ASCII: one cell per character. Cheaper to test than to look up, and a text with more
// lines than a cache holds would push every line out before it is asked for again.
const PLAIN_LINE = /^[\x20-\x7e]*$/

export const isPlainLine = (line: string): boolean => PLAIN_LINE.test(line)

export function lineWidth(line: string): number {
  if (isPlainLine(line)) {
    return line.length
  }

  // stringWidth keeps short strings itself, and more of them.
  if (line.length <= 64) {
    return stringWidth(line)
  }

  const cached = cache.get(line)

  if (cached !== undefined) {
    cache.delete(line)
    cache.set(line, cached)

    return cached
  }

  const width = stringWidth(line)

  if (cache.size >= MAX_CACHE_SIZE) {
    cache.delete(cache.keys().next().value!)
  }

  cache.set(line, width)

  return width
}

export function lineWidthCacheSize(): number {
  return cache.size
}

export function evictLineWidthCache(keepRatio = 0): void {
  lruEvict(cache, keepRatio)
}
