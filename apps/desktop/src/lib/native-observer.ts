/**
 * Detect whether browser observers (`ResizeObserver`, `IntersectionObserver`)
 * are native browser implementations rather than jsdom/Vitest stubs.
 *
 * Per W3C specs, native browser observers ALWAYS deliver an initial observation
 * callback asynchronously right after the browser's natural layout pass (before
 * first paint). Calling `getBoundingClientRect()` / `scrollHeight` synchronously
 * inside `useEffect` right before `.observe()` forces a redundant full-document
 * style recalc + layout during React 19's discrete-click commit.
 *
 * In jsdom unit tests, observers are either absent or no-op JS stubs that never
 * auto-fire, so callers fall back to an immediate synchronous measurement there.
 */
const NATIVE_CODE_RE = /\{\s*\[native code\]\s*\}/

export function hasNativeResizeObserver(): boolean {
  return typeof ResizeObserver === 'function' && NATIVE_CODE_RE.test(Function.prototype.toString.call(ResizeObserver))
}

export function hasNativeIntersectionObserver(): boolean {
  return (
    typeof IntersectionObserver === 'function' &&
    NATIVE_CODE_RE.test(Function.prototype.toString.call(IntersectionObserver))
  )
}
