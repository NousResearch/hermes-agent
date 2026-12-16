/**
 * Behavioural Playwright tests for `waitForChatReady` discovery-splash settlement (#162294).
 *
 * Serves minimal HTML over loopback so `localStorage`, `content-visibility: hidden`, `inert`,
 * `elementFromPoint`, and real `Escape` keyboard events run in headless Chromium without requiring
 * an X11 display or full Electron boot.
 */

import * as http from 'node:http'

import { type Browser, chromium, type ElectronApplication, expect, test } from '@playwright/test'

import { type DismissibleDiscoverySplash, waitForChatReady } from '../../../../tests-js/scripts/desktop-chat-smoke'

import { waitForInteractive } from './harness'

const COMPOSER_STYLE = `
  body { margin: 0; }
  [data-route-covered="true"] { content-visibility: hidden; }
  [data-slot="composer-root"] { width: 400px; height: 60px; }
  [data-slot="composer-root"] [contenteditable="true"] { display: block; width: 400px; height: 60px; }
  [data-slot="discovery-splash-layer"] { position: fixed; inset: 0; background: #111; z-index: 50; }
`

function launchHeadlessBrowser(): Promise<Browser> {
  return chromium.launch({ executablePath: process.env.HERMES_E2E_CHROMIUM || undefined })
}

async function withHtmlPage(
  html: string,
  run: (url: string, browser: Browser) => Promise<void>
): Promise<void> {
  const server = http.createServer((_req, res) => {
    res.writeHead(200, { 'content-type': 'text/html; charset=utf-8' })
    res.end(html)
  })

  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', () => resolve()))
  const address = server.address()
  const port = typeof address === 'object' && address ? address.port : 0
  const browser = await launchHeadlessBrowser()

  try {
    await run(`http://127.0.0.1:${port}/`, browser)
  } finally {
    await browser.close()
    await new Promise<void>(resolve => server.close(() => resolve()))
  }
}

test.describe('waitForChatReady discovery-splash contract', () => {
  test('blank document -> Portal composer attached -> delayed first-time splash dismisses once via Escape', async () => {
    await withHtmlPage(
      `<!doctype html><html><head><style>${COMPOSER_STYLE}</style></head><body></body></html>`,
      async (url, browser) => {
        const page = await browser.newPage()
        await page.goto(url)

        // Step 1 (150ms): Portal boots and mounts composer while $sessions is still loading.
        // Step 2 (350ms): $sessions settles as fresh, covering the composer with FirstTimeSplash.
        await page.evaluate(() => {
          const w = window as unknown as { __escapeCount: number }
          w.__escapeCount = 0

          setTimeout(() => {
            document.documentElement.dataset.shell = 'portal'
            document.body.innerHTML =
              '<div id="chat-cover"><form data-slot="composer-root"><div contenteditable="true"></div></form></div>'
          }, 150)

          setTimeout(() => {
            localStorage.setItem('hermes.desktop.guidance.v1', JSON.stringify({ renameSplash: 'not_applicable' }))
            const cover = document.getElementById('chat-cover')!
            cover.setAttribute('data-route-covered', 'true')
            cover.setAttribute('inert', '')

            const layer = document.createElement('div')
            layer.setAttribute('data-slot', 'discovery-splash-layer')
            layer.innerHTML = '<section data-slot="discovery-splash" data-splash="first-time">Welcome to Hermes</section>'
            document.body.appendChild(layer)

            const onKeyDown = (event: KeyboardEvent) => {
              if (event.key !== 'Escape') {
                return
              }

              w.__escapeCount += 1
              localStorage.setItem(
                'hermes.desktop.guidance.v1',
                JSON.stringify({ firstTimeSplash: 'seen', renameSplash: 'not_applicable' })
              )
              document.documentElement.removeAttribute('data-discovery-splash')
              layer.remove()
              cover.removeAttribute('data-route-covered')
              cover.removeAttribute('inert')
              window.removeEventListener('keydown', onKeyDown)
            }

            window.addEventListener('keydown', onKeyDown)
            // What the app's useRootAttribute('data-discovery-splash', true) writes: the bare attribute.
            document.documentElement.setAttribute('data-discovery-splash', '')
          }, 350)
        })

        const dismissed: DismissibleDiscoverySplash[] = []

        const editor = await waitForChatReady(page, 10_000, {
          discoverySplash: 'dismiss',
          onDiscoverySplashDismissed: kind => dismissed.push(kind)
        })

        await expect(editor).toBeVisible()
        expect(dismissed).toEqual(['first-time'])
        expect(await page.evaluate(() => (window as unknown as { __escapeCount: number }).__escapeCount)).toBe(1)
      }
    )
  })

  test('Portal rename splash that misses the first Escape closes on the retry and reports rename once seen', async () => {
    await withHtmlPage(
      `<!doctype html><html data-shell="portal"><head><style>${COMPOSER_STYLE}</style></head><body>
        <div id="chat-cover"><form data-slot="composer-root"><div contenteditable="true"></div></form></div>
      </body></html>`,
      async (url, browser) => {
        const page = await browser.newPage()
        await page.goto(url)

        await page.evaluate(() => {
          const w = window as unknown as { __escapeCount: number; __seenAt: number }
          w.__escapeCount = 0
          w.__seenAt = 0

          setTimeout(() => {
            localStorage.setItem('hermes.desktop.guidance.v1', JSON.stringify({ firstTimeSplash: 'not_applicable' }))
            const cover = document.getElementById('chat-cover')!
            cover.setAttribute('data-route-covered', 'true')
            cover.setAttribute('inert', '')

            const layer = document.createElement('div')
            layer.setAttribute('data-slot', 'discovery-splash-layer')
            layer.innerHTML = '<section data-slot="discovery-splash" data-splash="rename">Hermes got a new look</section>'
            document.body.appendChild(layer)

            const onKeyDown = (event: KeyboardEvent) => {
              if (event.key !== 'Escape') {
                return
              }

              w.__escapeCount += 1

              // The first press arrives before the splash is listening; only the retry closes it.
              if (w.__escapeCount < 2) {
                return
              }

              document.documentElement.removeAttribute('data-discovery-splash')
              layer.remove()
              cover.removeAttribute('data-route-covered')
              cover.removeAttribute('inert')
              window.removeEventListener('keydown', onKeyDown)

              // The ledger mark lands after the layer has gone.
              setTimeout(() => {
                localStorage.setItem(
                  'hermes.desktop.guidance.v1',
                  JSON.stringify({ firstTimeSplash: 'not_applicable', renameSplash: 'seen' })
                )
                w.__seenAt = Date.now()
              }, 300)
            }

            window.addEventListener('keydown', onKeyDown)
            document.documentElement.setAttribute('data-discovery-splash', '')
          }, 200)
        })

        const dismissed: { kind: DismissibleDiscoverySplash; at: number }[] = []
        await waitForChatReady(page, 10_000, {
          discoverySplash: 'dismiss',
          onDiscoverySplashDismissed: kind => dismissed.push({ kind, at: Date.now() })
        })

        const fixture = await page.evaluate(() => {
          const w = window as unknown as { __escapeCount: number; __seenAt: number }

          return { escapes: w.__escapeCount, seenAt: w.__seenAt }
        })

        expect(dismissed.map(d => d.kind)).toEqual(['rename'])
        expect(fixture.escapes).toBe(2)
        expect(fixture.seenAt).toBeGreaterThan(0)
        expect(dismissed[0].at).toBeGreaterThanOrEqual(fixture.seenAt)
      }
    )
  })

  test('SignInRecovery (data-splash="recovery") fails immediately without pressing Escape', async () => {
    await withHtmlPage(
      `<!doctype html><html data-shell="portal" data-discovery-splash><head><style>${COMPOSER_STYLE}</style></head><body>
        <div data-route-covered="true" inert><form data-slot="composer-root"><div contenteditable="true"></div></form></div>
        <div data-slot="discovery-splash-layer"><section data-slot="discovery-splash" data-splash="recovery">Try signing in again</section></div>
      </body></html>`,
      async (url, browser) => {
        const page = await browser.newPage()
        await page.goto(url)
        await page.evaluate(() => {
          const w = window as unknown as { __escapeCount: number }
          w.__escapeCount = 0
          window.addEventListener('keydown', e => {
            if (e.key === 'Escape') {
              w.__escapeCount += 1
            }
          })
        })

        await expect(waitForChatReady(page, 10_000, { discoverySplash: 'dismiss' })).rejects.toThrow(/SignInRecovery/)
        expect(await page.evaluate(() => (window as unknown as { __escapeCount: number }).__escapeCount)).toBe(0)
      }
    )
  })

  test('Classic/legacy shell passes without guidance ledger and relaunch forbids any splash before Escape', async () => {
    await withHtmlPage(
      `<!doctype html><html><head><style>${COMPOSER_STYLE}</style></head><body>
        <form data-slot="composer-root"><div contenteditable="true"></div></form>
      </body></html>`,
      async (url, browser) => {
        const classicPage = await browser.newPage()
        await classicPage.goto(url)
        await expect(waitForChatReady(classicPage, 5_000, { discoverySplash: 'forbid' })).resolves.toBeTruthy()
        await classicPage.close()
      }
    )

    await withHtmlPage(
      `<!doctype html><html data-shell="portal"><head><style>${COMPOSER_STYLE}</style></head><body>
        <form data-slot="composer-root"><div contenteditable="true"></div></form>
      </body></html>`,
      async (url, browser) => {
        const relaunchOk = await browser.newPage()
        await relaunchOk.goto(url)
        await relaunchOk.evaluate(() => {
          localStorage.setItem(
            'hermes.desktop.guidance.v1',
            JSON.stringify({ firstTimeSplash: 'seen', renameSplash: 'not_applicable' })
          )
        })
        await expect(waitForChatReady(relaunchOk, 5_000, { discoverySplash: 'forbid' })).resolves.toBeTruthy()
        await relaunchOk.close()
      }
    )

    await withHtmlPage(
      `<!doctype html><html data-shell="portal" data-discovery-splash><head><style>${COMPOSER_STYLE}</style></head><body>
        <div data-route-covered="true" inert><form data-slot="composer-root"><div contenteditable="true"></div></form></div>
        <div data-slot="discovery-splash-layer"><section data-slot="discovery-splash" data-splash="first-time">Welcome</section></div>
      </body></html>`,
      async (url, browser) => {
        const relaunchRegressed = await browser.newPage()
        await relaunchRegressed.goto(url)
        await relaunchRegressed.evaluate(() => {
          const w = window as unknown as { __escapeCount: number }
          w.__escapeCount = 0
          window.addEventListener('keydown', e => {
            if (e.key === 'Escape') {
              w.__escapeCount += 1
            }
          })
        })
        await expect(waitForChatReady(relaunchRegressed, 5_000, { discoverySplash: 'forbid' })).rejects.toThrow(
          /discoverySplash is "forbid"/
        )
        expect(
          await relaunchRegressed.evaluate(() => (window as unknown as { __escapeCount: number }).__escapeCount)
        ).toBe(0)
        await relaunchRegressed.close()
      }
    )
  })
})

test.describe('waitForInteractive after discovery settles', () => {
  // Only the window-visibility poll reaches the Electron app; the page carries everything else.
  const visibleApp = { evaluate: async () => true } as unknown as ElectronApplication
  const SETTLED = JSON.stringify({ firstTimeSplash: 'seen', renameSplash: 'not_applicable' })

  const PAGE = `<!doctype html><html data-shell="portal"><head><style>
    body { margin: 0; }
    [data-slot="composer-root"] { position: relative; width: 400px; height: 60px; }
    [data-slot="composer-root"] [contenteditable="true"] { display: block; width: 400px; height: 60px; }
    #cover { position: absolute; inset: 0; background: #111; }
  </style></head><body>
    <div id="chat"><form data-slot="composer-root"><div contenteditable="true"></div></form></div>
  </body></html>`

  test('reports ready once chat is reachable', async () => {
    await withHtmlPage(PAGE, async (url, browser) => {
      const page = await browser.newPage()
      await page.goto(url)
      await page.evaluate(ledger => localStorage.setItem('hermes.desktop.guidance.v1', ledger), SETTLED)

      await expect(waitForInteractive(visibleApp, page, 10_000)).resolves.toBeUndefined()
    })
  })

  test('keeps waiting while a covered route leaves chat inert', async () => {
    await withHtmlPage(PAGE, async (url, browser) => {
      const page = await browser.newPage()
      await page.goto(url)
      await page.evaluate(ledger => {
        localStorage.setItem('hermes.desktop.guidance.v1', ledger)
        const chat = document.getElementById('chat')!
        chat.setAttribute('data-route-covered', 'true')
        chat.setAttribute('inert', '')
        const cover = document.createElement('div')
        cover.id = 'cover'
        document.querySelector('[data-slot="composer-root"]')!.appendChild(cover)
      }, SETTLED)

      await expect(waitForInteractive(visibleApp, page, 3_000)).rejects.toThrow(/app never became interactive/)
    })
  })

  test('keeps waiting while something outside chat sits on the composer', async () => {
    await withHtmlPage(PAGE, async (url, browser) => {
      const page = await browser.newPage()
      await page.goto(url)
      await page.evaluate(ledger => {
        localStorage.setItem('hermes.desktop.guidance.v1', ledger)
        const cover = document.createElement('div')
        cover.id = 'cover'
        cover.style.cssText = 'position: absolute; left: 0; top: 0; width: 400px; height: 60px;'
        document.body.appendChild(cover)
      }, SETTLED)

      await expect(waitForInteractive(visibleApp, page, 3_000)).rejects.toThrow(/app never became interactive/)
    })
  })
})
