import { type ComponentType, lazy } from 'react'

export interface LazyView<P extends object> {
  (props: P): React.JSX.Element
  /** Fetch + evaluate the chunk now; a later render then draws synchronously. */
  preload: () => Promise<ComponentType<P>>
}

export interface LazyViewOptions {
  /** Backoff delays before retrying a transient dynamic-import fetch failure. */
  retryDelaysMs?: readonly number[]
}

// Chromium/Electron, Vite, and WebKit messages when a lazy chunk fetch aborts mid-flight
// (e.g. brief loopback/Wi-Fi churn on wake or Linux netlink ERR_NETWORK_CHANGED).
const CHUNK_FETCH_ERROR_RE =
  /Failed to fetch dynamically imported module|error loading a dynamically imported module|Dynamically imported module .*couldn't be instantiated/u
const DEFAULT_RETRY_DELAYS_MS: readonly number[] = [200, 500]

function isTransientChunkFetchError(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? '')

  return CHUNK_FETCH_ERROR_RE.test(message)
}

function wait(ms: number): Promise<void> {
  return new Promise(resolve => {
    setTimeout(resolve, ms)
  })
}

/**
 * A code-split view that renders synchronously once its chunk is in.
 *
 * `React.lazy` suspends on its first render even when the chunk is already cached, and React
 * holds a Suspense reveal for 300ms after its fallback commits, so every first visit to a lazy
 * page sat on a blank frame for at least that long. Here a preloaded (or once-rendered) view
 * renders its component directly; only a genuinely missing chunk goes through `React.lazy`.
 */
export function lazyView<P extends object>(
  load: () => Promise<ComponentType<P>>,
  options: LazyViewOptions = {}
): LazyView<P> {
  const retryDelaysMs = options.retryDelaysMs ?? DEFAULT_RETRY_DELAYS_MS
  let loaded: ComponentType<P> | undefined
  let pending: Promise<ComponentType<P>> | undefined

  const loadWithRetry = async (): Promise<ComponentType<P>> => {
    for (let attempt = 0; ; attempt += 1) {
      try {
        return await load()
      } catch (error) {
        if (!isTransientChunkFetchError(error) || attempt >= retryDelaysMs.length) {
          throw error
        }

        await wait(retryDelaysMs[attempt]!)
      }
    }
  }

  const preload = () =>
    (pending ??= loadWithRetry().then(
      component => (loaded = component),
      (error: unknown) => {
        // A failed warm-up (offline Webapp, replaced build) must not poison the next attempt.
        pending = undefined

        throw error
      }
    ))

  // Resolves only after `preload` has set `loaded`, so a retry after the suspension renders the
  // loaded component itself: the lazy wrapper never commits, and the page never changes type
  // (which would remount it) once its chunk lands.
  const Suspending = lazy(async () => ({ default: await preload() }))

  function LazyViewComponent(props: P) {
    // `loaded` is module state the compiler cannot see change; a memoized element could pin the
    // suspending wrapper past the chunk's arrival.
    'use no memo'

    const View = loaded ?? Suspending

    return <View {...props} />
  }

  return Object.assign(LazyViewComponent, { preload })
}
