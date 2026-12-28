import { EventEmitter } from 'node:events'

import { type Browser, type BrowserContext, type Page, type Response } from '@playwright/test'
import { describe, expect, test, vi } from 'vitest'

import {
  installLoopbackNavigationRetry,
  isLoopbackUrl,
  isTransientNetworkChangedError,
  wrapPageLoopbackNavigation
} from './loopback-navigation'

function makeFakePage(
  gotoImpl: Page['goto'],
  options: { closed?: boolean; reloadImpl?: Page['reload']; url?: string } = {}
) {
  let closed = options.closed ?? false
  const currentUrl = options.url ?? 'about:blank'

  const page = {
    close() {
      closed = true
    },
    goto: vi.fn(gotoImpl),
    isClosed: vi.fn(() => closed),
    reload: vi.fn(options.reloadImpl ?? (async () => null)),
    url: vi.fn(() => currentUrl)
  }

  return page
}

describe('isLoopbackUrl', () => {
  test.each([
    'http://127.0.0.1:46039/?shell=classic#/',
    'http://127.0.0.1:8080/webapp/launch#ticket=abc',
    'https://127.0.0.1:8443/path',
    'http://127.0.1.2:3000/',
    'http://localhost:5174/',
    'https://LOCALHOST:8443/',
    'http://[::1]:46039/'
  ])('recognizes loopback URL %s', url => {
    expect(isLoopbackUrl(url)).toBe(true)
  })

  test.each([
    'https://example.com/',
    'http://127.0.0.1.evil.test/',
    'https://evil.test/?next=http://127.0.0.1:46039/',
    'http://192.168.1.10:8080/',
    'http://hermes-webapp.test:46039/',
    'ws://127.0.0.1:46039/api/ws',
    'about:blank',
    'file:///tmp/index.html',
    'not a url'
  ])('rejects non-loopback or non-http(s) URL %s', url => {
    expect(isLoopbackUrl(url)).toBe(false)
  })
})

describe('isTransientNetworkChangedError', () => {
  test('matches Chromium net::ERR_NETWORK_CHANGED errors only', () => {
    expect(
      isTransientNetworkChangedError(
        new Error('page.goto: net::ERR_NETWORK_CHANGED at http://127.0.0.1:46039/?shell=classic#/')
      )
    ).toBe(true)
    expect(
      isTransientNetworkChangedError(new Error('page.goto: net::ERR_CONNECTION_REFUSED at http://127.0.0.1:1/'))
    ).toBe(false)
    expect(isTransientNetworkChangedError(new Error('page.goto: Timeout 30000ms exceeded.'))).toBe(false)
    expect(isTransientNetworkChangedError(new Error('page.goto: net::ERR_ABORTED'))).toBe(false)
  })
})

describe('wrapPageLoopbackNavigation', () => {
  test('retries loopback page.goto on net::ERR_NETWORK_CHANGED and returns the successful response', async () => {
    const fakeResponse = { status: () => 200 } as unknown as Response
    const delays: number[] = []
    let calls = 0

    const page = makeFakePage(async () => {
      calls++

      if (calls < 3) {
        throw new Error('page.goto: net::ERR_NETWORK_CHANGED at http://127.0.0.1:46039/?shell=classic#/')
      }

      return fakeResponse
    })

    const originalGoto = page.goto

    wrapPageLoopbackNavigation(page as unknown as Page, {
      retryDelaysMs: [10, 20],
      sleep: async ms => {
        delays.push(ms)
      }
    })

    const response = await page.goto('http://127.0.0.1:46039/?shell=classic#/')

    expect(response).toBe(fakeResponse)
    expect(originalGoto).toHaveBeenCalledTimes(3)
    expect(delays).toEqual([10, 20])
  })

  test('fails after maxAttempts when loopback net::ERR_NETWORK_CHANGED persists', async () => {
    const delays: number[] = []
    const err = new Error('page.goto: net::ERR_NETWORK_CHANGED at http://127.0.0.1:46039/')
    const page = makeFakePage(async () => {
      throw err
    })
    const originalGoto = page.goto

    wrapPageLoopbackNavigation(page as unknown as Page, {
      maxAttempts: 3,
      retryDelaysMs: [5, 10],
      sleep: async ms => {
        delays.push(ms)
      }
    })

    await expect(page.goto('http://127.0.0.1:46039/')).rejects.toThrow(err)
    expect(originalGoto).toHaveBeenCalledTimes(3)
    expect(delays).toEqual([5, 10])
  })

  test('does not retry non-loopback URLs on net::ERR_NETWORK_CHANGED', async () => {
    const sleep = vi.fn(async () => undefined)
    const err = new Error('page.goto: net::ERR_NETWORK_CHANGED at https://example.com/')
    const page = makeFakePage(async () => {
      throw err
    })
    const originalGoto = page.goto

    wrapPageLoopbackNavigation(page as unknown as Page, { sleep })

    await expect(page.goto('https://example.com/')).rejects.toThrow(err)
    expect(originalGoto).toHaveBeenCalledTimes(1)
    expect(sleep).not.toHaveBeenCalled()
  })

  test.each([
    'page.goto: net::ERR_CONNECTION_REFUSED at http://127.0.0.1:46039/',
    'page.goto: Timeout 30000ms exceeded.',
    'page.goto: net::ERR_ABORTED at http://127.0.0.1:46039/',
    // Playwright's real text for a refused URL that names the code: the code is in the URL and call log.
    'page.goto: net::ERR_CONNECTION_REFUSED at http://127.0.0.1:46039/net::ERR_NETWORK_CHANGED\nCall log:\n  - navigating to "http://127.0.0.1:46039/net::ERR_NETWORK_CHANGED", waiting until "load"\n',
    'page.goto: Navigation to "http://127.0.0.1:46039/?next=net::ERR_NETWORK_CHANGED" is interrupted by another navigation to "chrome-error://chromewebdata/"'
  ])('does not retry loopback page.goto on non-transient error: %s', async message => {
    const sleep = vi.fn(async () => undefined)
    const err = new Error(message)
    const page = makeFakePage(async () => {
      throw err
    })
    const originalGoto = page.goto

    wrapPageLoopbackNavigation(page as unknown as Page, { sleep })

    await expect(page.goto('http://127.0.0.1:46039/')).rejects.toThrow(err)
    expect(originalGoto).toHaveBeenCalledTimes(1)
    expect(sleep).not.toHaveBeenCalled()
  })

  test('does not retry when the page closes before retry', async () => {
    const sleep = vi.fn(async () => undefined)
    const err = new Error('page.goto: net::ERR_NETWORK_CHANGED at http://127.0.0.1:46039/')
    const page = makeFakePage(async () => {
      page.close()
      throw err
    })
    const originalGoto = page.goto

    wrapPageLoopbackNavigation(page as unknown as Page, { sleep })

    await expect(page.goto('http://127.0.0.1:46039/')).rejects.toThrow(err)
    expect(originalGoto).toHaveBeenCalledTimes(1)
    expect(sleep).not.toHaveBeenCalled()
  })

  test('retries loopback page.reload on net::ERR_NETWORK_CHANGED and fails fast on non-loopback or ERR_CONNECTION_REFUSED', async () => {
    const fakeResponse = { status: () => 200 } as unknown as Response
    let attempts = 0
    const loopbackPage = makeFakePage(async () => null, {
      reloadImpl: async () => {
        attempts++

        if (attempts === 1) {
          throw new Error('page.reload: net::ERR_NETWORK_CHANGED at http://127.0.0.1:46039/')
        }

        return fakeResponse
      },
      url: 'http://127.0.0.1:46039/?shell=classic#/'
    })
    const originalReload = loopbackPage.reload

    wrapPageLoopbackNavigation(loopbackPage as unknown as Page, { retryDelaysMs: [0] })
    expect(await loopbackPage.reload()).toBe(fakeResponse)
    expect(originalReload).toHaveBeenCalledTimes(2)

    const externalPage = makeFakePage(async () => null, {
      reloadImpl: async () => {
        throw new Error('page.reload: net::ERR_NETWORK_CHANGED at https://example.com/')
      },
      url: 'https://example.com/'
    })
    const originalExternalReload = externalPage.reload

    wrapPageLoopbackNavigation(externalPage as unknown as Page, { retryDelaysMs: [0] })
    await expect(externalPage.reload()).rejects.toThrow('ERR_NETWORK_CHANGED')
    expect(originalExternalReload).toHaveBeenCalledTimes(1)
  })
})

describe('installLoopbackNavigationRetry', () => {
  test('wraps pages from newContext().newPage(), browser.newPage(), and context page events idempotently', async () => {
    const fakeResponse = { status: () => 200 } as unknown as Response

    const createContext = () => {
      const emitter = new EventEmitter()
      const pages: ReturnType<typeof makeFakePage>[] = []

      const context = Object.assign(emitter, {
        newPage: vi.fn(async () => {
          let calls = 0
          const page = makeFakePage(async () => {
            calls++

            if (calls === 1) {
              throw new Error('page.goto: net::ERR_NETWORK_CHANGED at http://127.0.0.1:46039/')
            }

            return fakeResponse
          })

          pages.push(page)

          return page
        }),
        pages: vi.fn(() => pages)
      })

      return context
    }

    const browser = {
      contexts: vi.fn(() => []),
      newContext: vi.fn(async () => createContext()),
      newPage: vi.fn(async () => {
        const ctx = createContext()
        const page = await ctx.newPage()

        return Object.assign(page, { context: () => ctx })
      })
    } as unknown as Browser

    // Calling install twice must not nest retries.
    installLoopbackNavigationRetry(browser, { maxAttempts: 2, retryDelaysMs: [0] })
    installLoopbackNavigationRetry(browser, { maxAttempts: 2, retryDelaysMs: [0] })

    const context = (await browser.newContext({ baseURL: 'http://127.0.0.1:46039' })) as unknown as BrowserContext &
      EventEmitter
    const pageFromContext = await context.newPage()

    expect(await pageFromContext.goto('/?shell=classic#/')).toBe(fakeResponse)

    // Popup emitted via context 'page' event also gets wrapped.
    let popupCalls = 0
    const popup = makeFakePage(async () => {
      popupCalls++

      if (popupCalls === 1) {
        throw new Error('page.goto: net::ERR_NETWORK_CHANGED at http://localhost:46039/')
      }

      return fakeResponse
    })

    context.emit('page', popup)
    expect(await (popup as unknown as Page).goto('http://localhost:46039/')).toBe(fakeResponse)
    expect(popupCalls).toBe(2)

    // Direct browser.newPage() also gets wrapped.
    const directPage = await browser.newPage()

    expect(await directPage.goto('http://127.0.0.1:46039/')).toBe(fakeResponse)
  })
})
