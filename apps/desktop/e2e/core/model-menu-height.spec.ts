import { fileURLToPath } from 'node:url'

import { type Browser, chromium, expect, type Page, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

/**
 * The composer's model menu scrolls its list only once the menu has used the height it is allowed.
 *
 * The menu's content is capped to the room Radix measures above the composer. The list inside it
 * used to carry its own, smaller cap (30% of the window), so on a tall window the list scrolled
 * while most of the allowed height stayed empty. The contract, in both shells:
 *
 *  - a list that overflows means the menu is at its allowed height;
 *  - only the list scrolls: the search row and the footer rows stay where they are;
 *  - the menu stays inside the window, above its trigger, at every window size and UI scale;
 *  - a catalog that fits is not stretched.
 *
 * Real Chromium against the real `ModelPill` + `ModelCatalogMenu`
 * (`src/test/model-menu-height.fixture.tsx`), no gateway: the geometry is read off the painted layout.
 */

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))

const SHELLS = ['classic', 'portal'] as const
type Shell = (typeof SHELLS)[number]

/** The list never collapses below this, whatever the chrome above and below it costs: it is the
 *  150px floor the old cap carried, so a short window keeps showing rows instead of one. */
const LIST_FLOOR = 150

/** Enough rows to overflow every window below, in either shell. */
const LONG_CATALOG = { models: 50, providers: 2 }
const SHORT_CATALOG = { models: 6, providers: 1 }

const WINDOWS = [
  { height: 1872, name: 'a tall window', width: 1056 },
  { height: 982, name: 'a laptop window', width: 1512 },
  { height: 620, name: 'a short window', width: 900 },
  { height: 420, name: 'a very short window', width: 900 }
]

let server: ViteDevServer
let browser: Browser
let url: string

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
          vite.middlewares.use('/model-menu-height-test', async (_request, response, next) => {
            try {
              response.setHeader('Content-Type', 'text/html')
              response.end(
                await vite.transformIndexHtml(
                  '/model-menu-height-test',
                  `<!doctype html>
<html lang="en" data-hermes-desktop-host="browser" style="height:100%">
<head><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="margin:0;height:100%;overflow:hidden"><div id="root" style="height:100%"></div>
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
  url = `${server.resolvedUrls!.local[0]}model-menu-height-test`
  browser = await chromium.launch({ executablePath: process.env.HERMES_E2E_CHROMIUM || undefined })
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
})

const CONTENT = '[data-slot="dropdown-menu-content"]'
const LIST = '[data-slot="model-catalog-menu"]'
const SEARCH = '[data-slot="dropdown-menu-search"]'
/** The menu's last child is its pinned footer, whatever rows it holds. */
const FOOTER = `${CONTENT} > :last-child`
/** Every selectable row in the list, whichever row kind the catalog renders. */
const ROWS = `${LIST} [role="menuitem"], ${LIST} [role="menuitemradio"]`

async function openMenu(
  page: Page,
  shell: Shell,
  catalog: { models: number; providers: number },
  scalePercent = 100
): Promise<void> {
  await page.goto(`${url}?shell=${shell}&providers=${catalog.providers}&models=${catalog.models}`)
  await expect(page.getByTestId('model-pill')).toBeVisible()

  await page.evaluate(async percent => {
    ;(window as unknown as { setTestZoom: (percent: number) => void }).setTestZoom(percent)
    await new Promise<void>(resolve => {
      requestAnimationFrame(() => requestAnimationFrame(() => resolve()))
    })
  }, scalePercent)

  await page.getByTestId('model-pill').click()
  await expect(page.locator(LIST)).toBeVisible()
  await expect(page.locator(FOOTER)).toBeVisible()
}

/** The menu's own layout, in CSS pixels (unaffected by the web app's UI scale). */
interface MenuLayout {
  /** The content is itself a scroll container: it scrolls only when the chrome plus the list's
   *  floor exceed the room the window offers. */
  contentOverflow: number
  height: number
  listHeight: number
  listOverflow: number
  maxHeight: number
}

function readLayout(page: Page): Promise<MenuLayout> {
  return page.evaluate(
    ([contentSelector, listSelector]) => {
      const content = document.querySelector<HTMLElement>(contentSelector!)!
      const list = document.querySelector<HTMLElement>(listSelector!)!

      return {
        contentOverflow: content.scrollHeight - content.clientHeight,
        height: content.offsetHeight,
        listHeight: list.offsetHeight,
        listOverflow: list.scrollHeight - list.clientHeight,
        maxHeight: Number.parseFloat(getComputedStyle(content).maxHeight)
      }
    },
    [CONTENT, LIST]
  )
}

/** The search row and the last footer row are painted inside the menu, and the menu inside the
 *  window above its trigger. Boxes are in screen pixels, so this holds at any UI scale. */
async function expectChromeInPlace(page: Page): Promise<void> {
  const viewport = page.viewportSize()!
  const content = (await page.locator(CONTENT).boundingBox())!
  const trigger = (await page.getByTestId('model-pill').boundingBox())!
  const search = (await page.locator(`${CONTENT} ${SEARCH}`).boundingBox())!
  const footer = (await page.locator(FOOTER).boundingBox())!

  expect(content.y, 'menu top is inside the window').toBeGreaterThanOrEqual(-1)
  expect(content.x, 'menu left is inside the window').toBeGreaterThanOrEqual(-1)
  expect(content.x + content.width, 'menu right is inside the window').toBeLessThanOrEqual(viewport.width + 1)
  expect(content.y + content.height, 'menu sits above its trigger').toBeLessThanOrEqual(trigger.y + 1)

  expect(search.y, 'search row is inside the menu').toBeGreaterThanOrEqual(content.y - 1)
  expect(search.y, 'search row is inside the menu').toBeLessThanOrEqual(content.y + content.height + 1)

  // The footer is only on screen when the menu is not scrolling past it; its top must still be
  // below the search row, never above it.
  expect(footer.y, 'footer sits below the search row').toBeGreaterThan(search.y)
}

/** Radix places the menu a frame or two after it mounts, so the opening read retries until the
 *  placement has settled; a layout that never satisfies the contract still fails. */
const SETTLE = { timeout: 5000 }

async function expectListScrollsAlone(page: Page): Promise<void> {
  await expect(async () => {
    const layout = await readLayout(page)

    expect(layout.listOverflow, 'the catalog is longer than the list can show').toBeGreaterThan(1)
    expect(layout.height, 'a scrolling list means the menu is at its allowed height').toBeGreaterThanOrEqual(
      layout.maxHeight - 1
    )

    // Two honest outcomes, never a collapsed list: the menu takes the whole allowed height, or —
    // when the chrome plus the floor already fill it — the list holds its floor and the menu scrolls.
    if (layout.contentOverflow > 1) {
      expect(layout.listHeight, 'the list holds its floor while the menu scrolls').toBeGreaterThanOrEqual(
        LIST_FLOOR - 1
      )
    } else {
      expect(layout.maxHeight - layout.height, 'the menu uses all of its allowed height').toBeLessThanOrEqual(1)
    }

    expect(layout.listHeight, 'the list is never squeezed below its floor').toBeGreaterThanOrEqual(LIST_FLOOR - 1)
    await expectChromeInPlace(page)
  }).toPass(SETTLE)

  const searchBefore = (await page.locator(`${CONTENT} ${SEARCH}`).boundingBox())!

  // A real wheel gesture over the list, not a programmatic scrollTop, so overflow:hidden would fail.
  const box = (await page.locator(LIST).boundingBox())!

  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2)
  await expect(async () => {
    await page.mouse.wheel(0, 100000)
    expect(await page.locator(LIST).evaluate(list => list.scrollTop + list.clientHeight >= list.scrollHeight - 1)).toBe(
      true
    )
  }).toPass(SETTLE)

  const list = (await page.locator(LIST).boundingBox())!
  const lastModel = (await page.locator(ROWS).last().boundingBox())!
  const searchAfter = (await page.locator(`${CONTENT} ${SEARCH}`).boundingBox())!

  expect(lastModel.y + lastModel.height, 'the last model is reachable').toBeLessThanOrEqual(list.y + list.height + 1)
  expect(Math.abs(searchAfter.y - searchBefore.y), 'scrolling the list leaves the search row put').toBeLessThanOrEqual(
    1
  )

  await expectChromeInPlace(page)
}

for (const shell of SHELLS) {
  test.describe(`${shell} shell`, () => {
    for (const { height, name, width } of WINDOWS) {
      test(`${name}: a long catalog fills the allowed height and only the list scrolls`, async () => {
        const page = await browser.newPage({ reducedMotion: 'reduce', viewport: { height, width } })

        try {
          await openMenu(page, shell, LONG_CATALOG)
          await expectListScrollsAlone(page)
        } finally {
          await page.close()
        }
      })
    }

    for (const percent of [125, 150]) {
      test(`a web app scaled to ${percent}% keeps the same contract`, async () => {
        const page = await browser.newPage({ reducedMotion: 'reduce', viewport: { height: 700, width: 1200 } })

        try {
          await openMenu(page, shell, LONG_CATALOG, percent)
          await expectListScrollsAlone(page)
        } finally {
          await page.close()
        }
      })
    }

    test('a catalog that fits is not stretched', async () => {
      const page = await browser.newPage({ reducedMotion: 'reduce', viewport: { height: 1872, width: 1056 } })

      try {
        await openMenu(page, shell, SHORT_CATALOG)

        await expect(async () => {
          const layout = await readLayout(page)

          expect(layout.listOverflow, 'every model is shown').toBeLessThanOrEqual(1)
          expect(layout.height, 'the menu is only as tall as its rows').toBeLessThan(layout.maxHeight / 2)

          // Not stretched: the list ends where its last row ends (plus its own padding).
          const list = (await page.locator(LIST).boundingBox())!
          const lastRow = (await page.locator(ROWS).last().boundingBox())!

          expect(
            list.y + list.height - (lastRow.y + lastRow.height),
            'no empty space under the last row'
          ).toBeLessThanOrEqual(8)
          await expectChromeInPlace(page)
        }).toPass(SETTLE)
      } finally {
        await page.close()
      }
    })
  })
}
