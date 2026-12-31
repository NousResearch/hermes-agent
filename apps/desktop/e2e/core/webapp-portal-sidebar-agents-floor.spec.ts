/**
 * Pinned and Group chats cannot squeeze the Agents list of the redesigned sidebar (#166608).
 *
 * Real Chromium and the real stylesheets around a bare copy of the sidebar's three sections, no
 * gateway: only the layout is under test, and jsdom has none.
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
  <section class="portal-section" data-open="true" data-slot="${slot}" ${extra}>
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
