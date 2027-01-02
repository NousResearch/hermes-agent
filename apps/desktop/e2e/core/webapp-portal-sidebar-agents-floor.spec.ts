/**
 * Pinned and Group chats cannot squeeze the Agents list of the redesigned sidebar (#166608).
 *
 * Real Chromium and the real stylesheets, no gateway: only the layout is under test, and jsdom has
 * none. The stock split runs on a bare copy of the three sections, everything about the drag strip and
 * long lists on the real Pinned section.
 */

import { fileURLToPath } from 'node:url'

import { type Browser, expect, type Page, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

import { launchCoreChromium } from './harness'

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))
/** Three rows' worth: enough to pick an agent or a chat without scrolling a one-line slot. */
const USABLE_PX = 108
const ROW_PX = 36

let server: ViteDevServer
let browser: Browser
let url: string

const section = (slot: string, rows: number, extra = '') => `
  <section class="portal-section" data-open="true" data-slot="${slot}" ${rows > 2 ? 'data-many' : ''} ${extra}>
    <div style="flex:none;height:34px"></div>
    <div class="portal-section-scroll overflow-y-auto"><div class="portal-session-list">
      ${`<div class="portal-session-item" style="height:${ROW_PX}px">Chat</div>`.repeat(rows)}
    </div></div>
  </section>`

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/portal-sidebar-agents-floor`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false },
    plugins: [
      {
        name: 'portal-sidebar-agents-floor-fixture',
        configureServer(vite) {
          vite.middlewares.use('/portal-pinned-resize-test', async (_request, response, next) => {
            try {
              response.setHeader('Content-Type', 'text/html')
              response.end(
                await vite.transformIndexHtml(
                  '/portal-pinned-resize-test',
                  `<!doctype html><html lang="en" data-shell="portal"><body style="margin:0">
<div class="portal-sidebar" id="root" style="display:flex;flex-direction:column;height:100vh;width:280px;padding-block:0"></div>
<script type="module" src="/src/test/portal-pinned-resize.fixture.tsx"></script></body></html>`
                )
              )
            } catch (error) {
              next(error)
            }
          })
          vite.middlewares.use('/portal-sidebar-agents-floor-test', (_request, response) => {
            response.setHeader('Content-Type', 'text/html')
            response.end(`<!doctype html><html lang="en" data-shell="portal"><body style="margin:0">
<div class="portal-sidebar" style="display:flex;flex-direction:column;height:100vh;width:280px;padding-block:0">
<div class="portal-sidebar-sections" id="column"></div></div>
<script type="module">
  import '/src/app/redesign/tokens/index.css'
  import '/src/styles.css'
  import '/src/app/chat/sidebar/portal/portal-sidebar.css'
  document.body.dataset.ready = ''
</script></body></html>`)
          })
        }
      }
    ]
  })
  await server.listen()
  url = `${server.resolvedUrls!.local[0]}portal-sidebar-agents-floor-test`
  browser = await launchCoreChromium()
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
})

/** Section heights with `pins` pinned chats, five group chats and a long Agents list. */
async function layout(page: Page, pins: number, dragged?: number) {
  const html =
    section('pinned-section', pins, dragged ? `data-resized style="max-height:${dragged}px"` : '') +
    section('group-chats-section', 5) +
    section('agent-section', 40)

  return page.evaluate(markup => {
    const column = document.getElementById('column')!
    column.innerHTML = markup

    const of = (slot: string) => {
      const box = column.querySelector<HTMLElement>(`[data-slot='${slot}']`)!

      return { height: box.offsetHeight, view: box.querySelector<HTMLElement>('.portal-section-scroll')!.clientHeight }
    }

    return {
      agents: of('agent-section'),
      column: column.clientHeight,
      groups: of('group-chats-section'),
      overflow: column.scrollHeight - column.clientHeight,
      pinned: of('pinned-section'),
      scrolls: getComputedStyle(column).overflowY === 'auto'
    }
  }, html)
}

test('the Agents list keeps a usable height; Pinned and Group chats scroll in the rest', async () => {
  test.setTimeout(180_000)
  const page = await browser.newPage()

  try {
    await page.goto(url)
    await expect(page.locator('body[data-ready]')).toBeAttached({ timeout: 120_000 })

    for (const height of [410, 530, 710, 890]) {
      await page.setViewportSize({ height, width: 900 })

      for (const pins of [1, 3, 40]) {
        const at = await layout(page, pins)
        const note = `${pins} pinned: ${JSON.stringify(at)}`

        expect(at.column, note).toBe(height)
        expect(at.agents.view, note).toBeGreaterThanOrEqual(USABLE_PX)
        expect(at.pinned.view, note).toBeGreaterThanOrEqual(ROW_PX)
        expect(at.groups.view, note).toBeGreaterThanOrEqual(ROW_PX)
        expect(at.agents.height + at.groups.height + at.pinned.height, note).toBeLessThanOrEqual(height)
      }
    }

    // A height the user dragged is the user's: Agents gives way to it, as before.
    await page.setViewportSize({ height: 710, width: 900 })
    expect((await layout(page, 40, 400)).pinned.height).toBe(400)

    // Too low for three lists: each still shows a row, and the column scrolls to what is left over.
    await page.setViewportSize({ height: 240, width: 900 })

    for (const dragged of [undefined, 400]) {
      const low = await layout(page, 40, dragged)
      const note = `dragged ${dragged}: ${JSON.stringify(low)}`

      expect(low.pinned.view, note).toBeGreaterThanOrEqual(ROW_PX)
      expect(low.groups.view, note).toBeGreaterThanOrEqual(ROW_PX)
      expect(low.scrolls || low.overflow <= 0, note).toBe(true)
    }
  } finally {
    await page.close()
  }
})

const STRIP = '[data-testid="portal-pinned-resize"]'
const GROUPS_STRIP = '[data-testid="portal-group-chats-resize"]'

/** The three heights of the real sidebar sections, two frames after whatever was just done. */
function heights(page: Page) {
  return page.evaluate(async () => {
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))

    const of = (slot: string) =>
      document.querySelector(`#column > [data-slot='${slot}']`)?.getBoundingClientRect().height ?? 0

    return {
      agents: of('agent-section'),
      groups: of('group-chats-section'),
      pinned: of('pinned-section'),
      saved: (window as unknown as { savedPinnedHeight: () => null | number }).savedPinnedHeight()
    }
  })
}

type Heights = Awaited<ReturnType<typeof heights>>

const expectSame = (at: Heights, want: Heights, note: string) => {
  for (const key of ['agents', 'groups', 'pinned'] as const) {
    expect(Math.abs(at[key] - want[key]), `${note}: ${key} ${JSON.stringify({ at, want })}`).toBeLessThanOrEqual(1)
  }
}

/** The real sidebar with `pins` pinned chats: its heights before anyone sized it, and before Pinned came. */
async function realSidebar(page: Page, pins: number, height: number) {
  await page.setViewportSize({ height, width: 900 })
  // Hundreds of modules: Chromium drops them all when the host's network changes under it, so load again.
  await expect(async () => {
    await page.goto(url.replace('portal-sidebar-agents-floor-test', 'portal-pinned-resize-test'))
    await expect(page.locator('body[data-ready]')).toBeAttached({ timeout: 40_000 })
  }).toPass({ timeout: 150_000 })
  const without = await heights(page)
  await setPins(page, pins)
  await expect(page.locator(STRIP)).toBeVisible()

  return { before: await heights(page), without }
}

const setPins = (page: Page, pins: number) =>
  page.evaluate(count => (window as unknown as { setPins: (count: number) => void }).setPins(count), pins)

/** Presses the strip and says where the pointer is. */
async function press(page: Page) {
  const strip = (await page.locator(STRIP).boundingBox())!
  const at = { x: strip.x + strip.width / 2, y: strip.y + strip.height / 2 }

  await page.mouse.move(at.x, at.y)
  await page.mouse.down()

  return at
}

for (const [pins, height, pointer] of [
  [40, 323, 'mouse'],
  [40, 473, 'mouse'],
  [3, 340, 'mouse'],
  [2, 340, 'mouse'],
  [40, 473, 'touch'],
  [3, 473, 'touch'],
  [2, 420, 'touch']
] as const) {
  test(`the room Agents gives up goes to Pinned, not to Group chats (${pins} pinned, ${height}px, ${pointer})`, async () => {
    test.setTimeout(240_000)
    const context = await browser.newContext({ hasTouch: pointer === 'touch', isMobile: pointer === 'touch' })

    try {
      const page = await context.newPage()
      const { before } = await realSidebar(page, pins, height)
      const note = `${pins} pinned at ${height}px`
      const at = await press(page)

      expectSame({ ...(await heights(page)), agents: before.agents }, before, `${note}, pressed`)

      await page.mouse.move(at.x, at.y + 600, { steps: 4 })
      const dragged = await heights(page)

      expect(dragged.pinned, `${note}: ${JSON.stringify({ before, dragged })}`).toBeGreaterThan(before.pinned + 5)
      expect(Math.abs(dragged.groups - before.groups), `${note}: ${JSON.stringify({ before, dragged })}`).toBeLessThanOrEqual(1)

      // What was dragged is what is saved, and what stays on screen.
      await page.mouse.up()
      const released = await heights(page)

      expect(Math.abs(released.pinned - dragged.pinned), JSON.stringify({ dragged, released })).toBeLessThanOrEqual(1)
      expect(Math.abs(released.saved! - released.pinned), JSON.stringify(released)).toBeLessThanOrEqual(1)

      // Two short steps by keyboard: the first must not hand the rest of the room to Group chats.
      await page.locator(STRIP).focus()
      await page.keyboard.press('Delete')
      const stock = await heights(page)

      expectSame(stock, before, `${note}, reset`)
      await page.keyboard.press('ArrowDown')
      const one = await heights(page)
      // What the separator reports as its maximum is the stop End and a drag reach: the number a
      // screen reader hears is the one the clamp uses.
      expect(
        Math.abs(Number(await page.locator(STRIP).getAttribute('aria-valuemax')) - dragged.pinned),
        `${note}: ${JSON.stringify({ dragged, one })}`
      ).toBeLessThanOrEqual(5)

      await page.keyboard.press('ArrowDown')
      const two = await heights(page)
      const steps = `${note}: ${JSON.stringify({ dragged, one, stock, two })}`

      expect(Math.abs(one.pinned - Math.min(stock.pinned + 16, dragged.pinned)), steps).toBeLessThanOrEqual(1)
      expect(Math.abs(two.pinned - Math.min(stock.pinned + 32, dragged.pinned)), steps).toBeLessThanOrEqual(1)

      await page.keyboard.press('End')
      // Once Pinned is sized, Group chats may be a few pixels taller than the tight stock split left it.
      expect(Math.abs((await heights(page)).pinned - dragged.pinned), steps).toBeLessThanOrEqual(5)
    } finally {
      await context.close()
    }
  })
}

test('every way out of a drag lets Group chats go', async () => {
  test.setTimeout(180_000)
  const page = await browser.newPage()

  const waysOut: Record<string, (at: { x: number; y: number }) => Promise<unknown>> = {
    Escape: () => page.keyboard.press('Escape'),
    blur: () => page.evaluate(() => window.dispatchEvent(new Event('blur'))),
    cancel: () => page.evaluate(() => window.dispatchEvent(new PointerEvent('pointercancel', { pointerId: 1 }))),
    // The browser reports a capture, and its loss, with the next pointer event; one lost before it
    // was reported is never reported at all.
    'lost capture': async at => {
      await page.mouse.move(at.x, at.y)
      await page.locator(STRIP).evaluate(strip => strip.releasePointerCapture(1))
      await page.mouse.move(at.x, at.y)
    },
    'pointer up': () => page.mouse.up(),
    'pointer up after a shaky click': async at => {
      await page.mouse.move(at.x + 1, at.y)
      await page.mouse.up()
    },
    'pointer up back at the start': async at => {
      await page.mouse.move(at.x, at.y + 20)
      await page.mouse.move(at.x, at.y)
      await page.mouse.up()
    },
    unmount: () => setPins(page, 0)
  }

  try {
    for (const pins of [2, 40]) {
      const { before, without } = await realSidebar(page, pins, 340)

      for (const [name, leave] of Object.entries(waysOut)) {
        await setPins(page, pins)
        expectSame(await heights(page), before, `${pins} pinned, before ${name}`)
        await leave(await press(page))
        const after = await heights(page)
        await expect(page.locator('[data-resizing]'), `${pins} pinned, ${name}: the drag is over`).toHaveCount(0)
        await page.mouse.up()

        // The edge is where it was, so nothing was sized: the lists are back as they were.
        expect(after.saved, `${pins} pinned, ${name}`).toBeNull()
        expectSame(after, name === 'unmount' ? without : before, `${pins} pinned, ${name}`)
        await setPins(page, 0)
        expectSame(await heights(page), without, `${pins} pinned, after ${name}`)
      }
    }
  } finally {
    await page.close()
  }
})

/** The same column with the real Group chats section: `?groups` swaps the plain rows for it. */
async function realGroupChats(page: Page, pins: number, height: number) {
  await page.setViewportSize({ height, width: 900 })
  await expect(async () => {
    await page.goto(`${url.replace('portal-sidebar-agents-floor-test', 'portal-pinned-resize-test')}?groups`)
    await expect(page.locator('body[data-ready]')).toBeAttached({ timeout: 40_000 })
  }).toPass({ timeout: 150_000 })
  await setPins(page, pins)
  await expect(page.locator(GROUPS_STRIP)).toBeVisible()

  return heights(page)
}

test('Group chats stays under the pointer beside a long Pinned list', async () => {
  test.setTimeout(180_000)
  const page = await browser.newPage()

  try {
    // A short window with a long Pinned list: the stock split leaves Group chats at its share, and
    // Pinned is the section that would otherwise give the room up first.
    const before = await realGroupChats(page, 40, 473)
    const strip = (await page.locator(GROUPS_STRIP).boundingBox())!
    const at = { x: strip.x + strip.width / 2, y: strip.y + strip.height / 2 }

    await page.mouse.move(at.x, at.y)
    await page.mouse.down()

    // A press alone sizes nothing: neither section moves before the pointer does.
    expectSame(await heights(page), before, 'Group chats, pressed')

    await page.mouse.move(at.x, at.y + 50, { steps: 5 })
    const dragged = await heights(page)
    const note = `Group chats 50px down: ${JSON.stringify({ before, dragged })}`

    expect(Math.abs(dragged.groups - (before.groups + 50)), note).toBeLessThanOrEqual(1)
    expect(Math.abs(dragged.pinned - before.pinned), note).toBeLessThanOrEqual(1)

    await page.mouse.up()
    await page.locator(GROUPS_STRIP).focus()
    await page.keyboard.press('Delete')

    // Delete hands Group chats back to the stock split, and Pinned back to its own share.
    expectSame(await heights(page), before, 'Group chats, reset')
  } finally {
    await page.close()
  }
})

test('a hand-sized Group chats follows the pointer up after a reload, with Pinned steady', async () => {
  test.setTimeout(180_000)
  const page = await browser.newPage()

  try {
    await realGroupChats(page, 40, 473)
    const dragBy = async (dy: number) => {
      const strip = (await page.locator(GROUPS_STRIP).boundingBox())!
      const at = { x: strip.x + strip.width / 2, y: strip.y + strip.height / 2 }

      await page.mouse.move(at.x, at.y)
      await page.mouse.down()
      await page.mouse.move(at.x, at.y + dy, { steps: 5 })
      await page.mouse.up()

      return heights(page)
    }

    const saved = await dragBy(60)
    const stored = await page.evaluate(() =>
      window.localStorage.getItem('hermes.desktop.portalSidebar.groupChatsHeight.global.v1')
    )

    expect(stored, JSON.stringify(saved)).not.toBeNull()

    // The height comes back from storage, and a press on it still holds Pinned where it is: the
    // hold is written by the gesture, not only by a first, unsized drag.
    await page.reload()
    await expect(page.locator('body[data-ready]')).toBeAttached({ timeout: 40_000 })
    // A fresh page draws no Pinned at all until it is given chats again.
    await setPins(page, 40)
    await expect(page.locator(STRIP)).toBeVisible()
    await expect(page.locator(GROUPS_STRIP)).toBeVisible()

    const reloaded = await heights(page)

    expect(reloaded.pinned, JSON.stringify(reloaded)).toBeGreaterThan(0)
    expect(Math.abs(reloaded.groups - saved.groups), JSON.stringify({ reloaded, saved })).toBeLessThanOrEqual(1)

    const up = await dragBy(-40)
    const note = `Group chats up 40px: ${JSON.stringify({ reloaded, saved, up })}`

    expect(Math.abs(up.groups - (reloaded.groups - 40)), note).toBeLessThanOrEqual(1)
    expect(Math.abs(up.pinned - reloaded.pinned), note).toBeLessThanOrEqual(1)
  } finally {
    await page.close()
  }
})

for (const pins of [0, 40]) {
  test(`the sash never covers the row above it on touch (${pins} pinned)`, async () => {
    test.setTimeout(180_000)
    const context = await browser.newContext({ hasTouch: true, isMobile: true })

    try {
      const page = await context.newPage()

      await realGroupChats(page, pins, 473)

      const covered = await page.evaluate(() => {
        const section = document.querySelector("#column > [data-slot='group-chats-section']")!
        const scroll = section.querySelector('.portal-section-scroll')!
        const strip = document.querySelector(`[data-testid="portal-group-chats-resize"]`)!
        const scrollBox = scroll.getBoundingClientRect()
        const stripBox = strip.getBoundingClientRect()
        const at = { x: scrollBox.left + scrollBox.width / 2, y: scrollBox.bottom - 3 }
        const under = document.elementFromPoint(at.x, at.y)

        return {
          clientHeight: scroll.clientHeight,
          hit: Boolean(under?.closest('.portal-session-item')),
          stripTop: stripBox.top,
          scrollBottom: scrollBox.bottom
        }
      })

      // A touch target's worth of rows stays inside the scroller, and the last visible row takes the
      // pointer: the sash's own 44px strip is reserved below it, never over it.
      expect(covered.clientHeight, JSON.stringify(covered)).toBeGreaterThanOrEqual(44)
      expect(covered.hit, JSON.stringify(covered)).toBe(true)
      expect(covered.stripTop, JSON.stringify(covered)).toBeGreaterThanOrEqual(covered.scrollBottom - 0.5)
    } finally {
      await context.close()
    }
  })
}

test('Group chats keeps to its share when Pinned is long enough to draw only the rows in view', async () => {
  test.setTimeout(180_000)
  const page = await browser.newPage()

  try {
    const { before: few } = await realSidebar(page, 60, 710)
    expect(few.groups).toBeLessThanOrEqual(0.3 * 710 + 1)

    for (const pins of [61, 80]) {
      await setPins(page, pins)
      expectSame(await heights(page), few, `${pins} pinned`)
    }
  } finally {
    await page.close()
  }
})
