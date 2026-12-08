import { fileURLToPath } from 'node:url'

import { type Browser, chromium, expect, type Page, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

/**
 * The composer model menu uses the height the window actually has.
 *
 * Real Chromium against the real `ModelPill` + `ModelCatalogMenu` fixture
 * (`src/test/model-menu-height.fixture.tsx`), no gateway. The list used to be
 * capped at `30dvh`, so a tall window showed a third of its height in rows and
 * left the rest empty; the contract here is that the list takes the space left
 * after the search/filter row and the footer, and that the chrome stays put
 * while the list scrolls.
 *
 * Both shells are exercised because the classic menu and the Portal picker
 * share the catalog but not their CSS.
 */

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))
const SHELLS = ['classic', 'portal'] as const

let server: ViteDevServer
let browser: Browser
let baseUrl: string

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/model-menu-height`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false },
    plugins: [
      {
        name: 'model-menu-height-fixture',
        configureServer(vite) {
          vite.middlewares.use('/model-menu-height-test', async (request, response, next) => {
            try {
              response.setHeader('Content-Type', 'text/html')
              response.end(
                await vite.transformIndexHtml(
                  request.url || '/model-menu-height-test',
                  `<!doctype html>
<html lang="en" style="height:100%">
<head><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="margin:0;min-height:100%"><div id="root"></div>
<script type="module" src="/src/test/model-menu-height.fixture.tsx"></script></body></html>`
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
  baseUrl = `${server.resolvedUrls!.local[0]}model-menu-height-test`
  browser = await chromium.launch({ executablePath: process.env.HERMES_E2E_CHROMIUM || undefined })
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
})

interface MenuMetrics {
  /** Space between the viewport top and the trigger, less Radix's 8px side offset. */
  available: number
  chrome: number
  contentBottom: number
  contentH: number
  contentTop: number
  listClientH: number
  listH: number
  listScrollH: number
  rows: number
  searchTop: number
  visibleRows: number
  viewportH: number
}

async function openMenu(page: Page, shell: (typeof SHELLS)[number], rows: number): Promise<void> {
  await page.goto(`${baseUrl}?shell=${shell}&rows=${rows}`)
  await page.waitForSelector('[data-testid="model-pill"]')
  await page.click('[data-testid="model-pill"]')
  await page.waitForSelector('[data-slot="model-catalog-menu"]')
  await page.waitForFunction(() => (document.querySelector('[data-slot="model-catalog-menu"]')?.clientHeight ?? 0) > 0)
  // Radix positions the content and publishes its available height only after
  // its first measurement; read the geometry after that, not mid-placement.
  await page.waitForFunction(() => {
    const content = document.querySelector('[data-slot="dropdown-menu-content"]')

    return Boolean(
      content && getComputedStyle(content).getPropertyValue('--radix-dropdown-menu-content-available-height').trim()
    )
  })
  await page.evaluate(
    () =>
      new Promise<void>(resolve => {
        requestAnimationFrame(() => requestAnimationFrame(() => resolve()))
      })
  )
}

async function readMenu(page: Page): Promise<MenuMetrics> {
  return page.evaluate(() => {
    const trigger = document.querySelector('[data-testid="model-pill"]')
    const content = document.querySelector('[data-slot="dropdown-menu-content"]')
    const list = document.querySelector('[data-slot="model-catalog-menu"]')

    if (!trigger || !content || !list) {
      throw new Error('model menu did not render')
    }

    const listEl = list as HTMLElement
    const contentBox = content.getBoundingClientRect()
    const listBox = listEl.getBoundingClientRect()
    const triggerBox = trigger.getBoundingClientRect()
    const chrome = [...content.children]
      .filter(child => child !== list)
      .reduce((total, child) => total + child.getBoundingClientRect().height, 0)
    const rowEls = [
      ...list.querySelectorAll('[role="menuitem"],[role="menuitemradio"],[data-slot="dropdown-menu-sub-trigger"]')
    ]
    const visibleRows = rowEls.filter(row => {
      const box = row.getBoundingClientRect()

      return box.top >= listBox.top - 0.5 && box.bottom <= listBox.bottom + 0.5
    }).length
    const search = content.querySelector('[data-slot="dropdown-menu-search"], [data-slot="model-picker-filter-bar"]')

    return {
      available: triggerBox.top - 8,
      chrome,
      contentBottom: contentBox.bottom,
      contentH: contentBox.height,
      contentTop: contentBox.top,
      listClientH: listEl.clientHeight,
      listH: listBox.height,
      listScrollH: listEl.scrollHeight,
      rows: rowEls.length,
      searchTop: search ? search.getBoundingClientRect().top : -1,
      visibleRows,
      viewportH: window.innerHeight
    }
  })
}

function expectFillsAvailable(metrics: MenuMetrics): void {
  const flexibleSpace = metrics.available - metrics.chrome

  if (metrics.listScrollH > metrics.listH + 1) {
    expect(metrics.listH).toBeGreaterThanOrEqual(flexibleSpace * 0.85)
  } else {
    // The catalog fits: the menu is content-height, not stretched.
    expect(metrics.listH).toBeCloseTo(metrics.listScrollH, 0)
  }

  expect(metrics.visibleRows).toBeGreaterThan(10)
}

for (const shell of SHELLS) {
  test.describe(`${shell} shell`, () => {
    test('a long catalog fills the available height and keeps its chrome', async () => {
      const context = await browser.newContext({ viewport: { height: 1872, width: 1056 } })
      const page = await context.newPage()

      try {
        await openMenu(page, shell, 120)
        const metrics = await readMenu(page)

        // Opt-in artifact for a PR body; never written in CI or a normal run.
        if (process.env.MODEL_MENU_SHOTS) {
          await page.screenshot({ path: `${process.env.MODEL_MENU_SHOTS}/${shell}-1872.png` })
        }

        // The flexible middle: everything left after the real chrome. The
        // content's own max-height is available - 1rem in the Portal shell, so
        // the helper allows a small tolerance rather than pinning a pixel count.
        if (process.env.MODEL_MENU_METRICS) {
          console.log('TALL', shell, JSON.stringify(metrics))
        }
        expectFillsAvailable(metrics)

        // The whole menu stays inside the window, with the search row and the
        // footer reachable.
        expect(metrics.contentTop).toBeGreaterThanOrEqual(0)
        expect(metrics.contentBottom).toBeLessThanOrEqual(metrics.viewportH)
        expect(metrics.searchTop).toBeGreaterThanOrEqual(metrics.contentTop)

        // Scrolling the list to its end must not move the chrome.
        const before = metrics.searchTop
        const scrolled = await page.evaluate(() => {
          const list = document.querySelector('[data-slot="model-catalog-menu"]') as HTMLElement
          list.scrollTop = list.scrollHeight

          return {
            listBottom: list.getBoundingClientRect().bottom,
            lastRowBottom:
              [
                ...list.querySelectorAll(
                  '[role="menuitem"],[role="menuitemradio"],[data-slot="dropdown-menu-sub-trigger"]'
                )
              ]
                .at(-1)
                ?.getBoundingClientRect().bottom ?? -1,
            searchTop:
              document
                .querySelector('[data-slot="dropdown-menu-search"], [data-slot="model-picker-filter-bar"]')
                ?.getBoundingClientRect().top ?? -1
          }
        })

        expect(scrolled.lastRowBottom).toBeLessThanOrEqual(scrolled.listBottom + 0.5)
        expect(scrolled.searchTop).toBeCloseTo(before, 1)
      } finally {
        await context.close()
      }
    })

    test('an ordinary laptop window uses the space it has', async () => {
      const context = await browser.newContext({ viewport: { height: 982, width: 1512 } })
      const page = await context.newPage()

      try {
        await openMenu(page, shell, 120)
        const metrics = await readMenu(page)

        if (process.env.MODEL_MENU_METRICS) {
          console.log('ORDINARY', shell, JSON.stringify(metrics))
        }

        expectFillsAvailable(metrics)
        expect(metrics.contentTop).toBeGreaterThanOrEqual(0)
        expect(metrics.contentBottom).toBeLessThanOrEqual(metrics.viewportH)
      } finally {
        await context.close()
      }
    })

    test('a short window still fits, and the list scrolls', async () => {
      const context = await browser.newContext({ viewport: { height: 620, width: 900 } })
      const page = await context.newPage()

      try {
        await openMenu(page, shell, 120)
        const metrics = await readMenu(page)

        if (process.env.MODEL_MENU_METRICS) {
          console.log('SHORT', shell, JSON.stringify(metrics))
        }

        expect(metrics.contentTop).toBeGreaterThanOrEqual(0)
        expect(metrics.contentBottom).toBeLessThanOrEqual(metrics.viewportH)
        expect(metrics.searchTop).toBeGreaterThanOrEqual(metrics.contentTop)
        expect(metrics.listClientH).toBeGreaterThan(0)
        expect(metrics.listScrollH).toBeGreaterThan(metrics.listClientH)
      } finally {
        await context.close()
      }
    })

    test('a small catalog stays compact instead of stretching to the window', async () => {
      const context = await browser.newContext({ viewport: { height: 1872, width: 1056 } })
      const page = await context.newPage()

      try {
        await openMenu(page, shell, 6)
        const metrics = await readMenu(page)

        expect(metrics.contentH).toBeLessThanOrEqual(metrics.available * 0.6)
        expect(metrics.rows).toBeGreaterThanOrEqual(6)
      } finally {
        await context.close()
      }
    })
  })
}
