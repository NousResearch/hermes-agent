import { type Browser, type BrowserContext, type Page } from '@playwright/test'

export interface LoopbackNavigationRetryOptions {
  /** Total attempts including the initial navigation (default: 3). */
  maxAttempts?: number
  /** Delay before retry #n (0-indexed); falls back to the last entry (default: [250, 500]). */
  retryDelaysMs?: readonly number[]
  /** Overridable delay hook for fast deterministic unit tests. */
  sleep?: (ms: number) => Promise<void>
}

const DEFAULT_MAX_ATTEMPTS = 3
const DEFAULT_RETRY_DELAYS_MS: readonly number[] = [250, 500]
// Playwright reports a failed navigation as `<api>: net::ERR_<CODE> at <url>` plus a call log, so only
// the code right after the API name is the failure; the same text later is the URL or the call log.
const NETWORK_CHANGED_RE = /^(?:[\w.]+: )*net::ERR_NETWORK_CHANGED\b/
const LOOPBACK_IPV4_RE =
  /^127\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)\.(?:25[0-5]|2[0-4]\d|1?\d?\d)$/

const wrappedBrowsers = new WeakSet<object>()
const wrappedContexts = new WeakSet<object>()
const wrappedPages = new WeakSet<object>()

export function isLoopbackUrl(rawUrl: string): boolean {
  let parsed: URL

  try {
    parsed = new URL(rawUrl)
  } catch {
    return false
  }

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    return false
  }

  const host = parsed.hostname.toLowerCase()

  return host === 'localhost' || host === '[::1]' || host === '::1' || LOOPBACK_IPV4_RE.test(host)
}

export function isTransientNetworkChangedError(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error ?? '')

  return NETWORK_CHANGED_RE.test(message)
}

function defaultSleep(ms: number): Promise<void> {
  return new Promise(resolve => {
    setTimeout(resolve, ms)
  })
}

function resolveTargetUrl(url: string, baseURL?: string): string {
  if (!baseURL) {
    return url
  }

  try {
    return new URL(url, baseURL).toString()
  } catch {
    return url
  }
}

/**
 * Retry a loopback navigation when Chromium aborts it with `net::ERR_NETWORK_CHANGED`.
 *
 * On Linux CI hosts (Blacksmith / Docker runners), kernel netlink interface churn
 * fires Chromium's NetworkChangeNotifier and aborts even loopback HTTP requests mid-flight.
 * Non-loopback URLs and all other errors (e.g. `ERR_CONNECTION_REFUSED`, timeouts) fail
 * immediately without retrying so real failures are never masked.
 */
export async function withLoopbackNetworkChangedRetry<T>(
  url: string,
  navigate: () => Promise<T>,
  options: LoopbackNavigationRetryOptions = {},
  isClosed?: () => boolean
): Promise<T> {
  const maxAttempts = Math.max(1, options.maxAttempts ?? DEFAULT_MAX_ATTEMPTS)
  const retryDelaysMs = options.retryDelaysMs ?? DEFAULT_RETRY_DELAYS_MS
  const sleep = options.sleep ?? defaultSleep
  const loopback = isLoopbackUrl(url)

  for (let attempt = 1; ; attempt++) {
    try {
      return await navigate()
    } catch (error) {
      if (!loopback || attempt >= maxAttempts || !isTransientNetworkChangedError(error) || isClosed?.()) {
        throw error
      }

      const delayMs = retryDelaysMs[Math.min(attempt - 1, retryDelaysMs.length - 1)] ?? 0

      if (delayMs > 0) {
        await sleep(delayMs)
      }

      if (isClosed?.()) {
        throw error
      }
    }
  }
}

export function wrapPageLoopbackNavigation<T extends Pick<Page, 'goto' | 'isClosed' | 'reload' | 'url'>>(
  page: T,
  options: LoopbackNavigationRetryOptions = {},
  baseURL?: string
): T {
  if (wrappedPages.has(page)) {
    return page
  }

  wrappedPages.add(page)

  const originalGoto = page.goto.bind(page)
  const originalReload = page.reload.bind(page)

  page.goto = ((url: string, gotoOptions?: Parameters<Page['goto']>[1]) =>
    withLoopbackNetworkChangedRetry(
      resolveTargetUrl(url, baseURL),
      () => originalGoto(url, gotoOptions),
      options,
      () => page.isClosed()
    )) as T['goto']

  page.reload = ((reloadOptions?: Parameters<Page['reload']>[0]) =>
    withLoopbackNetworkChangedRetry(
      page.url(),
      () => originalReload(reloadOptions),
      options,
      () => page.isClosed()
    )) as T['reload']

  return page
}

function wrapContextLoopbackNavigation(
  context: BrowserContext,
  options: LoopbackNavigationRetryOptions,
  baseURL?: string
): BrowserContext {
  if (wrappedContexts.has(context)) {
    return context
  }

  wrappedContexts.add(context)

  for (const existing of context.pages()) {
    wrapPageLoopbackNavigation(existing, options, baseURL)
  }

  context.on('page', page => {
    wrapPageLoopbackNavigation(page, options, baseURL)
  })

  const originalNewPage = context.newPage.bind(context)

  context.newPage = (async (...args: Parameters<BrowserContext['newPage']>) => {
    const page = await originalNewPage(...args)

    return wrapPageLoopbackNavigation(page, options, baseURL)
  }) as BrowserContext['newPage']

  return context
}

/**
 * Instrument a Playwright Browser so every Page created from it (via `newContext().newPage()`,
 * `browser.newPage()`, or popups emitted on `context.on('page')`) retries loopback `goto` and
 * `reload` calls on transient `net::ERR_NETWORK_CHANGED`.
 */
export function installLoopbackNavigationRetry(
  browser: Browser,
  options: LoopbackNavigationRetryOptions = {}
): Browser {
  if (wrappedBrowsers.has(browser)) {
    return browser
  }

  wrappedBrowsers.add(browser)

  for (const existing of browser.contexts()) {
    wrapContextLoopbackNavigation(existing, options)
  }

  const originalNewContext = browser.newContext.bind(browser)
  const originalNewPage = browser.newPage.bind(browser)

  browser.newContext = (async (...args: Parameters<Browser['newContext']>) => {
    const context = await originalNewContext(...args)
    const baseURL = typeof args[0]?.baseURL === 'string' ? args[0].baseURL : undefined

    return wrapContextLoopbackNavigation(context, options, baseURL)
  }) as Browser['newContext']

  browser.newPage = (async (...args: Parameters<Browser['newPage']>) => {
    const page = await originalNewPage(...args)
    const baseURL = typeof args[0]?.baseURL === 'string' ? args[0].baseURL : undefined

    wrapContextLoopbackNavigation(page.context(), options, baseURL)

    return wrapPageLoopbackNavigation(page, options, baseURL)
  }) as Browser['newPage']

  return browser
}
