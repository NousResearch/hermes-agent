import { fileURLToPath } from 'node:url'

import { type Browser, type BrowserContextOptions, expect, type Page, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

import { launchCoreChromium } from './harness'

// Tab widths and what sits under the pointer are only real in a browser: the real strip, header and
// stylesheet, with made-up tabs (src/test/webapp-chat-tab-width.fixture.tsx).

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))
const FRONT = 'session-tile:chat-1'
const PLUGIN = 'plugin-workspace:scribe'

let server: ViteDevServer
let browser: Browser
let url: string

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/webapp-chat-tab-width`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false },
    plugins: [
      {
        name: 'webapp-chat-tab-width-fixture',
        configureServer(vite) {
          vite.middlewares.use('/webapp-chat-tab-width-test', async (_request, response, next) => {
            try {
              response.setHeader('Content-Type', 'text/html')
              response.end(
                await vite.transformIndexHtml(
                  '/webapp-chat-tab-width-test',
                  `<!doctype html>
<html lang="en" style="height:100%">
<head><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="margin:0;height:100%"><div id="root" style="height:100%"></div>
<script type="module" src="/src/test/webapp-chat-tab-width.fixture.tsx"></script></body></html>`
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
  url = `${server.resolvedUrls!.local[0]}webapp-chat-tab-width-test`
  browser = await launchCoreChromium()
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
})

const settle = (page: Page) =>
  page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))))

async function open(width: number, query: Record<string, number | string>, options?: BrowserContextOptions) {
  const page = await browser.newPage({ reducedMotion: 'reduce', viewport: { height: 600, width }, ...options })
  const search = new URLSearchParams(Object.entries(query).map(([key, value]) => [key, String(value)]))
  // A network change on the host drops the page's modules (ERR_NETWORK_CHANGED): load it again.
  await expect(async () => {
    await page.goto(`${url}?${search}`)
    await expect(page.locator('[data-tree-tab]').first()).toBeAttached({ timeout: 15_000 })
  }).toPass()
  await page.evaluate(() => document.fonts.ready)
  await settle(page)

  return page
}

const tab = (page: Page, id: string) => page.locator(`[data-tree-tab="${id}"]`)

/** Id → width of every tab in the row. */
const widths = (page: Page) =>
  page.evaluate(() =>
    Object.fromEntries(
      [...document.querySelectorAll<HTMLElement>('[data-tree-tab]')].map(el => [
        el.dataset.treeTab!,
        Math.round(el.getBoundingClientRect().width)
      ])
    )
  )

/** How many characters of a tab's title are fully opaque: clear of the label's edge, the fade of a cut
 *  title, and (with the pointer on the tab) the fade under the close button. */
const readable = (page: Page, id: string) =>
  tab(page, id).evaluate(el => {
    const text = el.querySelector<HTMLElement>('[data-slot="pane-tab-label"] > span')!
    const content = el.querySelector<HTMLElement>('.pane-tab-content')!
    const box = text.getBoundingClientRect()
    const underClose = getComputedStyle(content).maskImage === 'none' ? 0 : 40
    const end = Math.min(
      box.right - (text.dataset.truncated ? 14 : 0),
      content.getBoundingClientRect().right - underClose
    )
    const node = text.firstChild!
    const range = document.createRange()
    let count = 0

    while (count < node.textContent!.length) {
      range.setStart(node, count)
      range.setEnd(node, count + 1)

      if (range.getBoundingClientRect().right > end + 0.5) {
        break
      }

      count += 1
    }

    return count
  })

for (const mode of ['advanced', 'simple']) {
  test(`a chat tab has one width whichever tab of the row is in front (${mode})`, async () => {
    for (const width of [1080, 1280, 1500]) {
      const page = await open(width, { chats: 4, extra: 'plugin,browser,terminal', mode, side: 310 })
      const before = await widths(page)

      for (const id of [FRONT, PLUGIN, 'session-tile:chat-2', 'preview-tile:site', 'terminal', 'workspace']) {
        await tab(page, id).focus()
        await page.keyboard.press('Enter')
        await settle(page)
        await expect(tab(page, id)).toHaveAttribute('aria-selected', 'true')
        expect(await widths(page), `with ${id} in front at ${width}`).toEqual(before)
      }

      await page.close()
    }
  })
}

test('a second press at the same spot on a plugin tab keeps it and closes no tab', async () => {
  for (const [width, front] of [
    // Cut off at 1100: the first press scrolls it into view.
    [1100, FRONT],
    [1160, FRONT],
    [1180, FRONT],
    [1160, 'session-tile:chat-2'],
    [1180, 'session-tile:chat-2']
  ] as const) {
    const page = await open(width, { chats: 3, extra: 'plugin', front, side: 310 })
    const box = (await tab(page, PLUGIN).boundingBox())!
    const strip = (await page.locator('[data-zone-tabstrip] [role="tablist"]').boundingBox())!
    const start = Math.max(box.x, strip.x)
    const end = Math.min(box.x + box.width, strip.x + strip.width)
    const ids = Object.keys(await widths(page))

    expect(end - start, `the plugin tab shows at ${width}`).toBeGreaterThan(12)
    await page.mouse.dblclick((start + end) / 2, box.y + box.height / 2, { delay: 60 })
    await settle(page)

    expect(Object.keys(await widths(page)), `no tab closed at ${width}`).toEqual(ids)
    await expect(tab(page, PLUGIN)).toHaveAttribute('aria-selected', 'true')
    await page.close()
  }
})

test('the close button of a tool or plugin tab keeps its side and never covers the name', async () => {
  for (const [chats, front] of [
    [0, 'files'],
    [0, 'scribe:pane'],
    [2, 'scribe:pane'],
    [2, 'terminal']
  ] as const) {
    const page = await open(900, { chats, extra: 'files,extension,terminal', front })

    for (const id of ['files', 'scribe:pane']) {
      const where = `${id} with ${front} in front, ${chats} chats`
      await tab(page, id).hover()
      await settle(page)
      const close = (await tab(page, id).locator('[data-slot="pane-tab-close"]').boundingBox())!
      const name = (await tab(page, id).locator('[data-slot="pane-tab-label"] > span').boundingBox())!
      expect(close.x + close.width, where).toBeLessThanOrEqual(name.x + 1)
    }

    const ids = Object.keys(await widths(page))
    const name = (await tab(page, 'scribe:pane').locator('[data-slot="pane-tab-label"] > span').boundingBox())!

    for (const x of [name.x + 2, name.x + name.width - 2]) {
      await page.mouse.dblclick(x, name.y + name.height / 2, { delay: 60 })
      await settle(page)
      expect(Object.keys(await widths(page)), `no tab closed, ${front} in front`).toEqual(ids)
    }

    await tab(page, 'scribe:pane').locator('[data-slot="pane-tab-close"] button').click()
    await expect(tab(page, 'scribe:pane')).toHaveCount(0)
    await page.close()
  }
})

test('a page and Logs have no plugin icon and close at the end, beside a plugin tab', async () => {
  for (const [chats, front] of [
    [0, 'route-tile:/artifacts'],
    [0, 'logs'],
    [2, 'scribe:pane'],
    [2, 'workspace']
  ] as const) {
    const page = await open(1200, { chats, extra: 'page,logs,extension', front })

    for (const id of ['route-tile:/artifacts', 'logs']) {
      const where = `${id} with ${front} in front, ${chats} chats`
      await tab(page, id).hover()
      await settle(page)
      const box = (await tab(page, id).boundingBox())!
      const close = (await tab(page, id).locator('[data-slot="pane-tab-close"]').boundingBox())!
      expect(close.x - box.x, where).toBeGreaterThan(box.width / 2)
      await expect(tab(page, id).locator('.pane-tab-content .codicon'), where).toHaveCount(0)
    }

    await expect(tab(page, 'scribe:pane').locator('.pane-tab-content .codicon-extensions')).toHaveCount(1)
    await page.close()
  }
})

test('a crowded row keeps every title readable, with a status mark and the close button showing', async () => {
  const page = await open(1280, { chats: 8, extra: 'browser,file,terminal,plugin', front: FRONT, marks: 1, side: 310 })

  for (const id of Object.keys(await widths(page))) {
    await tab(page, id).focus()
    await page.keyboard.press('Enter')
    await page.mouse.move(640, 400)
    await settle(page)

    const title = (await tab(page, id).getAttribute('aria-label'))!
    const least = Math.min(8, title.length)
    expect(await readable(page, id), `${title}, selected`).toBeGreaterThanOrEqual(least)

    if (id === 'workspace' || id.startsWith('session-tile:')) {
      await tab(page, id).hover()
      await settle(page)
      expect(await readable(page, id), `${title}, close button showing`).toBeGreaterThanOrEqual(least)
    }
  }

  await page.close()
})

test('a zone without the main chat keeps tabs as wide as their titles', async () => {
  const page = await open(1500, { beside: 'end', chats: 2 })
  const now = await widths(page)

  expect(now.workspace).toBe(now[FRONT])
  expect(now['session-tile:beside']).toBeLessThan(100)
  await page.close()
})

/** Every window control on screen, by name, with the zone that draws it. A hidden one counts as `hidden`. */
const controls = (page: Page) =>
  page.evaluate(() =>
    [...document.querySelectorAll<HTMLElement>('[data-panel-header] button')]
      .filter(el => !el.closest('[data-zone-tabstrip]'))
      .map(el => {
        const zone = el.closest<HTMLElement>('[data-tree-group]')!.dataset.treeGroup
        const shown = getComputedStyle(el).visibility === 'visible' ? '' : ' hidden'

        return `${zone}: ${el.getAttribute('aria-label')}${shown}`
      })
      .filter(name => !name.includes('Close'))
      .sort()
  )

for (const mode of ['advanced', 'simple']) {
  test(`every window control is drawn once, and none is hidden, with a plugin tab in front (${mode})`, async () => {
    for (const width of [600, 1280]) {
      for (const beside of ['start', 'end']) {
        const page = await open(width, { beside, chats: 1, extra: 'plugin', front: PLUGIN, mode })
        const now = await controls(page)
        const names = now.map(control => control.split(': ')[1])

        expect(now.join(), `${beside} at ${width}`).not.toContain('hidden')
        expect(new Set(names).size, `${beside} at ${width}: ${now.join()}`).toBe(names.length)
        // The navigation button stands at the leading edge, whichever tab is in front there.
        expect(
          now.filter(control => width === 600 && control.endsWith('Show chats')),
          `${beside} at ${width}: ${now.join()}`
        ).toEqual(width === 600 ? [`${beside === 'start' ? 'side' : 'main'}-zone: Show chats`] : [])

        await page.close()
      }
    }
  })
}

test('a tour offers no control that is not on screen while a plugin tab is in front', async () => {
  const page = await open(1280, { chats: 2, extra: 'plugin' })

  const offered = () =>
    page.evaluate(async () => {
      const source = '/src/lib/tour/collect-targets.ts'
      const { collectTourTargets } = await import(source)

      return (collectTourTargets(document, 150) as { label: string }[]).map(target => target.label)
    })

  expect(await offered()).toEqual(expect.arrayContaining(['Terminal', 'View']))
  await tab(page, PLUGIN).click()
  await settle(page)

  const labels = await offered()
  expect(labels).toContain('Scribe')
  expect(labels).not.toContain('Terminal')
  expect(labels).not.toContain('View')
  await page.close()
})

test('no tab of a split row moves when a plugin tab is picked', async () => {
  for (const mode of ['advanced', 'simple']) {
    for (const beside of ['start', 'end']) {
      const page = await open(1500, { beside, chats: 2, extra: 'plugin', mode })

      const places = () =>
        page.evaluate(() =>
          [...document.querySelectorAll('[data-tree-group="main-zone"] [data-tree-tab]')].map(el => {
            const box = el.getBoundingClientRect()

            return [Math.round(box.left), Math.round(box.width)]
          })
        )

      const before = await places()

      await tab(page, PLUGIN).focus()
      await page.keyboard.press('Enter')
      await settle(page)
      await expect(tab(page, PLUGIN)).toHaveAttribute('aria-selected', 'true')
      expect(await places(), `${mode}, the other zone at the ${beside}`).toEqual(before)
      await page.close()
    }
  }
})

/** Scrolls the row until `shown` pixels of the tab show at its far end. Answers what showed before. */
const showPart = (page: Page, id: string, shown: number, behavior: ScrollBehavior = 'instant') =>
  tab(page, id).evaluate(
    (el, wanted) => {
      const strip = el.closest('[role="tablist"]')!
      const [box, view] = [el.getBoundingClientRect(), strip.getBoundingClientRect()]
      const rtl = getComputedStyle(strip).direction === 'rtl'
      const now = rtl ? box.right - view.left : view.right - box.left
      strip.scrollBy({ behavior: wanted.behavior, left: (wanted.shown - now) * (rtl ? -1 : 1) })

      return Math.round(now)
    },
    { behavior, shown }
  )

/** Notes the tab under every press and click from here on in `data-hits` on the body: `none` beside the tabs,
 *  and a `*` behind a tab that is selected by then. `data-pressed` is when the last press came, `data-gap` how
 *  long after the one before. */
const noteHits = (page: Page) =>
  page.evaluate(() => {
    const note = ({ target, timeStamp, type }: Event) => {
      const hit = (target as Element).closest('[data-tree-tab]')
      const id = hit ? `${hit.getAttribute('data-tree-tab')}${hit.matches('[aria-selected="true"]') ? '*' : ''}` : 'none'
      document.body.dataset.hits = [document.body.dataset.hits, id].filter(Boolean).join(' ')

      if (type === 'pointerdown') {
        document.body.dataset.gap = `${timeStamp - Number(document.body.dataset.pressed)}`
        document.body.dataset.pressed = `${timeStamp}`
      }
    }

    window.addEventListener('pointerdown', note, true)
    window.addEventListener('click', note, true)
  })

/** Presses twice, and once more from the start if a slow machine took longer than a double-click may. */
const pressTwice = (page: Page, presses: () => Promise<void>) =>
  expect(async () => {
    await tab(page, FRONT).focus()
    await page.keyboard.press('Enter')
    await expect(tab(page, FRONT)).toHaveAttribute('aria-selected', 'true')
    await page.evaluate(() => delete document.body.dataset.hits)
    await presses()
    expect(Number(await page.locator('body').getAttribute('data-gap')), 'ms between the presses').toBeLessThan(450)
  }).toPass()

for (const [locale, dir] of [
  ['en', 'ltr'],
  ['ar', 'rtl']
]) {
  test(`both presses of a double-click land on a cut-off tab, and then the row shows all of it (${dir})`, async () => {
    const query = { chats: 3, extra: 'plugin', front: FRONT, locale, side: 310 }

    for (const press of ['tap', 'click']) {
      // A touchscreen turns off what only shows under a mouse, such as a tab's close button.
      const page = await open(1000, query, { hasTouch: press === 'tap' })
      await expect(page.locator('html')).toHaveAttribute('dir', dir)
      await noteHits(page)

      for (const shown of [24, 48]) {
        const where = `${press}, ${shown}px showing`

        await pressTwice(page, async () => {
          await expect.poll(() => showPart(page, PLUGIN, shown), where).toBe(shown)
          const strip = (await page.locator('[data-zone-tabstrip] [role="tablist"]').boundingBox())!
          const x = dir === 'rtl' ? strip.x + shown / 2 : strip.x + strip.width - shown / 2
          const y = strip.y + strip.height / 2

          // The row used to move under the click that ends a tap, so the first tap already opened a chat.
          if (press === 'tap') {
            await page.touchscreen.tap(x, y)
            await page.touchscreen.tap(x, y)
          } else {
            await page.mouse.dblclick(x, y, { delay: 60 })
            await page.mouse.move(x, 400)
          }
        })

        const hits = `${PLUGIN} ${PLUGIN}* ${PLUGIN}* ${PLUGIN}*`
        await expect(page.locator('body'), where).toHaveAttribute('data-hits', hits)
        await expect(tab(page, PLUGIN), where).toHaveAttribute('aria-selected', 'true')
        await expect(tab(page, PLUGIN), where).toBeInViewport({ ratio: 1 })
      }

      await page.close()
    }
  })
}

test('a trackpad that trembles between two presses does not move the row', async () => {
  const page = await open(1140, { chats: 6, front: FRONT, side: 310 })
  const id = 'session-tile:chat-3'
  const row = page.locator('[data-zone-tabstrip] [role="tablist"]')
  await noteHits(page)

  await pressTwice(page, async () => {
    await row.evaluate(el => (el.scrollLeft = 0))
    await expect(page.locator('[data-slot="pane-tab-scroll-left"]')).toBeHidden()
    const strip = (await row.boundingBox())!
    const [x, y] = [strip.x + strip.width - 12, strip.y + strip.height / 2]

    await page.mouse.click(x, y)
    // Enough to bring up the scroll arrow, which would push the close button of the tab before under the pointer.
    await page.mouse.wheel(0, 3)
    await settle(page)
    await page.mouse.click(x, y)
    await page.mouse.move(x, 400)
  })

  await expect(page.locator('body')).toHaveAttribute('data-hits', `${id} ${id}* ${id}* ${id}*`)
  await expect(page.locator('[data-tree-tab]')).toHaveCount(6)
  await expect(tab(page, id)).toBeInViewport({ ratio: 1 })
  await page.close()
})

test('the row does not move while the pointer rests on another tab or a scroll arrow after a click', async () => {
  const page = await open(1000, { chats: 6, front: FRONT, side: 310 })
  const [opened, next] = ['session-tile:chat-3', 'session-tile:chat-2']

  for (const rest of [tab(page, next), page.locator('[data-slot="pane-tab-scroll-right"]')]) {
    await tab(page, FRONT).focus()
    await page.keyboard.press('Enter')
    await expect.poll(() => showPart(page, opened, 40)).toBe(40)
    const strip = (await page.locator('[data-zone-tabstrip] [role="tablist"]').boundingBox())!
    await page.mouse.click(strip.x + strip.width - 20, strip.y + strip.height / 2)
    await expect(tab(page, opened)).toHaveAttribute('aria-selected', 'true')
    const before = await tab(page, opened).boundingBox()
    await rest.hover()
    await page.waitForTimeout(1200)
    expect(await tab(page, opened).boundingBox()).toEqual(before)

    await page.mouse.move(strip.x, 400)
    await expect(tab(page, opened)).toBeInViewport({ ratio: 1 })
  }

  await page.close()
})

test('a double-click while the row still scrolls stays on one tab, which ends up whole', async () => {
  const page = await open(1000, { chats: 6, front: FRONT, side: 310 }, { reducedMotion: 'no-preference' })
  const id = 'session-tile:chat-4'
  await expect.poll(() => showPart(page, id, 140)).toBe(140)
  const row = page.locator('[data-zone-tabstrip] [role="tablist"]')
  const strip = (await row.boundingBox())!
  await noteHits(page)

  // As a press on a scroll arrow does: the tab is on its way out of the row. Once more if a slow
  // machine let the row come to rest before the press.
  await expect(async () => {
    await tab(page, FRONT).focus()
    await page.keyboard.press('Enter')
    await expect.poll(() => showPart(page, id, 140)).toBe(140)
    await row.evaluate(el => {
      const end = Math.min(el.scrollLeft + 340, el.scrollWidth - el.clientWidth)
      delete document.body.dataset.hits
      el.addEventListener('pointerdown', () => (document.body.dataset.left = `${end - el.scrollLeft}`), { once: true })
    })
    await showPart(page, id, -200, 'smooth')
    await page.mouse.dblclick(strip.x + strip.width - 10, strip.y + strip.height / 2, { delay: 120 })
    expect(Number(await page.locator('body').getAttribute('data-left')), 'pixels left to scroll').toBeGreaterThan(5)
  }).toPass()

  await page.mouse.move(strip.x, 400)
  const [first, ...later] = (await page.locator('body').getAttribute('data-hits'))!.split(' ')
  expect(later).toEqual([`${first}*`, `${first}*`, `${first}*`])
  await expect(tab(page, first)).toHaveAttribute('aria-selected', 'true')
  await expect(tab(page, first)).toBeInViewport({ ratio: 1 })
  await page.close()
})
