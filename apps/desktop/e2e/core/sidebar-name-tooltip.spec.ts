import { fileURLToPath } from 'node:url'

import { type Browser, expect, type Page, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

import { launchCoreChromium } from './harness'

// Where a cut-off sidebar name's tooltip lands, and which tooltip answers the pointer, are only real in a
// browser: the real rows and stylesheets, with made-up chats (src/test/sidebar-name-tooltip.fixture.tsx).
const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))

test.describe.configure({ timeout: 120_000 })

let server: ViteDevServer
let browser: Browser
let url: string

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/sidebar-name-tooltip`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false },
    plugins: [
      {
        name: 'sidebar-name-tooltip-fixture',
        configureServer(vite) {
          vite.middlewares.use('/sidebar-name-tooltip-test', async (_request, response, next) => {
            try {
              response.setHeader('Content-Type', 'text/html')
              response.end(
                await vite.transformIndexHtml(
                  '/sidebar-name-tooltip-test',
                  `<!doctype html>
<html lang="en" style="height:100%">
<head><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="margin:0;height:100%"><div id="root" style="height:100%"></div>
<script type="module" src="/src/test/sidebar-name-tooltip.fixture.tsx"></script></body></html>`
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
  url = `${server.resolvedUrls!.local[0]}sidebar-name-tooltip-test`
  browser = await launchCoreChromium()
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
})

async function open(dir: string, edge: string): Promise<Page> {
  const page = await browser.newPage({ reducedMotion: 'reduce', viewport: { height: 600, width: 1000 } })
  // A network change on the host drops the page's modules (ERR_NETWORK_CHANGED): load it again.
  await expect(async () => {
    await page.goto(`${url}?dir=${dir}&edge=${edge}`)
    await expect(page.locator('.portal-session-title')).toHaveCount(2, { timeout: 15_000 })
  }).toPass()
  const list = (await page.locator('.portal-sidebar').boundingBox())!
  expect(edge === 'right' ? list.x + list.width : 1000 - list.x).toBe(1000)
  await page.evaluate(() => document.fonts.ready)

  return page
}

const ROWS = {
  agent: { button: '.portal-agent-new', name: '.portal-agent-name', row: "[data-slot='agent-heading']" },
  chat: { button: '.portal-row-action', name: '.portal-session-title', row: '.portal-session-item' }
}

const tip = (page: Page) => page.locator('[data-slot="tooltip-content"]')

/** Rest the pointer on a row's cut-off name until its tooltip shows. */
async function showName(page: Page, { name, row }: { name: string; row: string }) {
  const line = page.locator(row).last()
  const text = (await line.locator(name).boundingBox())!
  await page.mouse.move(500, 500, { steps: 8 })
  await expect(tip(page)).toHaveCount(0)
  await page.mouse.move(text.x + text.width / 2, text.y + text.height / 2, { steps: 4 })
  await expect(tip(page)).toHaveText((await line.locator(name).textContent())!)

  return line
}

for (const [dir, edge] of [
  ['ltr', 'left'],
  ['ltr', 'right'],
  ['rtl', 'right'],
  ['rtl', 'left']
] as const) {
  test(`a cut-off name opens right beside its row (${dir}, sidebar at the ${edge})`, async () => {
    const page = await open(dir, edge)

    for (const [kind, row] of Object.entries(ROWS)) {
      const line = await showName(page, row)
      const [box, bubble] = [(await line.boundingBox())!, (await tip(page).boundingBox())!]
      const gap = edge === 'right' ? box.x - (bubble.x + bubble.width) : bubble.x - (box.x + box.width)

      expect(gap, kind).toBeGreaterThanOrEqual(0)
      expect(gap, kind).toBeLessThan(12)
      // The pointer can reach it.
      await page.mouse.move(bubble.x + bubble.width / 2, bubble.y + bubble.height / 2, { steps: 6 })
      await expect(tip(page), kind).toBeVisible()
    }

    await page.close()
  })
}

test("moving from an open name to the row's button shows the button's own hint alone", async () => {
  for (const [dir, edge] of [
    ['ltr', 'left'],
    ['rtl', 'right']
  ] as const) {
    const page = await open(dir, edge)

    for (const { button, ...row } of Object.values(ROWS)) {
      const line = await showName(page, row)
      const name = await line.locator(row.name).textContent()
      const target = (await line.locator(button).boundingBox())!
      await page.mouse.move(target.x + target.width / 2, target.y + target.height / 2, { steps: 8 })

      await expect(tip(page), `${dir} ${button}`).toHaveCount(1)
      await expect(tip(page), `${dir} ${button}`).not.toHaveText(name!)
    }

    await page.close()
  }
})
