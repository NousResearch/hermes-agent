import { mkdirSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

import { type Browser, chromium, expect, type Page, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

// The chat tab strip keeps one width per tab whichever tab is selected (#166873). The portal
// stylesheet sized tabs off `[data-zone-pane='workspace']`, which follows the ACTIVE pane, so
// selecting a session tab collapsed the whole strip to title-sized tabs. Layout is only real in a
// browser, so this drives the real tree + stylesheet in Chromium at a fixed viewport.
//
// WTW_SHOTS=<dir> also writes a crop of just the tab strip after each selection (PR evidence).

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))
const TABS = ['Butter', 'Mint', 'Refactor the nightly export job to stream rows']

test.describe.configure({ timeout: 60_000 })

let server: ViteDevServer
let browser: Browser
let url: string

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/workspace-tab-width`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false },
    plugins: [
      {
        name: 'workspace-tab-width-fixture',
        configureServer(vite) {
          vite.middlewares.use('/workspace-tab-width-test', async (_request, response, next) => {
            try {
              response.setHeader('Content-Type', 'text/html')
              response.end(
                await vite.transformIndexHtml(
                  '/workspace-tab-width-test',
                  `<!doctype html>
<html lang="en" style="height:100%">
<head><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="margin:0;height:100%"><div id="root" style="height:100%"></div>
<script type="module" src="/src/test/workspace-tab-width.fixture.tsx"></script></body></html>`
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
  url = `${server.resolvedUrls!.local[0]}workspace-tab-width-test`
  browser = await chromium.launch({ executablePath: process.env.HERMES_E2E_CHROMIUM || undefined })
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
})

const tab = (page: Page, label: string) => page.getByRole('tab', { name: label })

const widths = (page: Page) =>
  Promise.all(TABS.map(async label => Math.round((await tab(page, label).boundingBox())!.width)))

async function open(width: number) {
  const page = await browser.newPage({ viewport: { height: 600, width } })
  await page.goto(url)
  await expect(tab(page, TABS[0])).toBeVisible()

  return page
}

async function settle(page: Page) {
  await page.evaluate(
    () => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))
  )
}

test('every chat tab keeps its width while the selection moves between tabs', async () => {
  const page = await open(1100)
  const shots = process.env.WTW_SHOTS

  if (shots) {
    mkdirSync(shots, { recursive: true })
  }

  const before = await widths(page)

  // Tabs are uniform: the short titles are not sized by their text.
  expect(before[0]).toBe(before[1])

  let step = 0

  for (const label of [...TABS, TABS[0], TABS[1]]) {
    await tab(page, label).click()
    await settle(page)

    if (shots) {
      const strip = page.locator('[data-zone-tabstrip]')
      const box = (await strip.boundingBox())!

      await page.screenshot({
        clip: { height: box.height + 8, width: box.width, x: box.x, y: Math.max(0, box.y - 4) },
        path: `${shots}/${process.env.WTW_LABEL ?? 'run'}-${++step}-${label.slice(0, 6).trim()}.png`
      })
    }

    expect.soft(await widths(page), `after selecting "${label}"`).toEqual(before)
  }

  await page.close()
})

test('a narrower window still shrinks the tabs and keeps the strip scrollable', async () => {
  const wide = await open(1100)
  const [full] = await widths(wide)
  await wide.close()

  const page = await open(520)
  const squeezed = await widths(page)

  expect(Math.max(...squeezed)).toBeLessThan(full)

  // Whether they fit or overflow into the scroller, every tab stays reachable.
  for (const label of TABS) {
    await tab(page, label).scrollIntoViewIfNeeded()
    await expect(tab(page, label)).toBeVisible()
  }

  await page.close()
})
