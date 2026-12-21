import { fileURLToPath } from 'node:url'

import { type Browser, chromium, expect, type Page, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

// The window-drag regions of a redesign page, read from Chromium's own cascade over the app's
// stylesheets: `-webkit-app-region` is what Electron turns into the OS drag area.
const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))

test.describe.configure({ timeout: 60_000 })

let server: ViteDevServer
let browser: Browser
let url: string

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/portal-page-drag`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false },
    plugins: [
      {
        name: 'portal-page-drag-fixture',
        configureServer(vite) {
          vite.middlewares.use('/portal-page-drag-test', async (_request, response, next) => {
            try {
              response.setHeader('Content-Type', 'text/html')
              response.end(
                await vite.transformIndexHtml(
                  '/portal-page-drag-test',
                  `<!doctype html>
<html lang="en" style="height:100%">
<head><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="margin:0;height:100%"><div id="root" style="height:100%"></div>
<script type="module" src="/src/test/portal-page-drag.fixture.tsx"></script></body></html>`
                )
              )
            } catch (error) {
              next(error)
            }
          })
        }
      }
    ]
  })
  await server.listen()
  url = `${server.resolvedUrls!.local[0]}portal-page-drag-test`
  browser = await chromium.launch({ executablePath: process.env.HERMES_E2E_CHROMIUM || undefined })
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
})

interface Strip {
  /** The strip's right edge, in viewport px. */
  end: number
  height: number
  region: string
}

const CARD = '[data-overlay-surface][data-page-surface] [data-glass-raised]'

async function strip(page: Page, selector: string): Promise<Strip> {
  return page.evaluate(sel => {
    const host = document.querySelector(sel)!
    const style = getComputedStyle(host, '::before')

    return {
      end: host.getBoundingClientRect().right - (Number.parseFloat(style.right) || 0),
      height: Number.parseFloat(style.blockSize) || 0,
      region: style.getPropertyValue('-webkit-app-region')
    }
  }, selector)
}

async function region(page: Page, selector: string): Promise<string> {
  return page.evaluate(
    sel => getComputedStyle(document.querySelector(sel)!).getPropertyValue('-webkit-app-region'),
    selector
  )
}

test('a redesign page drags the window across its top band, clear of its controls and the - □ ×', async () => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, reducedMotion: 'reduce' })

  try {
    await page.goto(url)
    await expect(page.locator('html')).toHaveAttribute('data-shell', 'portal')
    await expect(page.getByRole('button', { name: 'Create agent' })).toBeVisible()

    const card = await strip(page, CARD)
    const controlsStart = await page
      .locator('[data-window-controls]')
      .evaluate(element => element.getBoundingClientRect().left)

    // The full-page card: the chat bar's 48px band drags, and stops where the - □ × begin (the
    // card follows them in document order, so its strip would otherwise take their clicks).
    expect(card.region).toBe('drag')
    expect(card.height).toBe(48)
    expect(card.end).toBeLessThanOrEqual(controlsStart)
    expect(card.end).toBeGreaterThan(controlsStart - 8)
    // Content scrolls up under the band, so a control in it stays a click target.
    expect(await region(page, `${CARD} button`)).toBe('no-drag')

    // A workspace page zone with no tab strip drags the same band; one with a strip (which
    // already drags) adds none, and a link in the zone stays clickable.
    expect((await strip(page, '[data-testid="stripless-zone"]')).region).toBe('drag')
    expect(await region(page, '[data-testid="stripless-zone"] a')).toBe('no-drag')
    // A plugin page's SandboxedFrame: the buttons inside it are not in this document, so the
    // frame itself must take the clicks in the band.
    expect(await region(page, '[data-testid="stripless-zone"] iframe')).toBe('no-drag')
    expect((await strip(page, '[data-testid="strip-zone"]')).region).not.toBe('drag')
  } finally {
    await page.close()
  }
})
