import { fileURLToPath } from 'node:url'

import { type Browser, expect, type Page, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

import { launchCoreChromium } from './harness'

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))
const FIXTURE = '/scroll-fade-mask-test'

/** The FadeScroll utility on its own, and the sidebar's agent list, which replaces its gradient. */
const SCROLLERS = ['utility', 'sidebar'] as const

let server: ViteDevServer
let browser: Browser

const list = (id: string) =>
  `<div id="${id}" class="scroll-fade-y portal-section-scroll" style="height:100px;overflow-y:auto"><div></div></div>`

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/scroll-fade-mask`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false },
    plugins: [
      {
        name: 'scroll-fade-mask-fixture',
        configureServer(vite) {
          vite.middlewares.use(FIXTURE, (_request, response) => {
            response.setHeader('Content-Type', 'text/html')
            response.end(`<!doctype html><html lang="en" data-shell="portal"><body>
${list('utility')}
<div class="portal-sidebar"><div data-slot="agent-section">${list('sidebar')}</div></div>
<script type="module">
  import '/src/styles.css'
  import '/src/app/redesign/tokens/raw.css'
  import '/src/app/chat/sidebar/portal/portal-sidebar.css'
  document.body.dataset.ready = ''
</script></body></html>`)
          })
        }
      }
    ]
  })
  await server.listen()
  browser = await launchCoreChromium()
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
})

/** Give the list `content` px of rows, scroll it, and read its mask once the timeline has caught up. */
const maskOf = (page: Page, id: string, content: number, scrollTop: number) =>
  page.evaluate(
    async ([id, content, scrollTop]) => {
      const scroller = document.getElementById(id)!
      const rows = scroller.firstElementChild as HTMLElement
      rows.style.height = `${content}px`
      scroller.scrollTop = scrollTop

      for (let frame = 0; frame < 4; frame++) {
        await new Promise(requestAnimationFrame)
      }

      return getComputedStyle(scroller).maskImage
    },
    [id, content, scrollTop] as const
  )

for (const id of SCROLLERS) {
  test(`the ${id} fade masks a list only while it overflows`, async () => {
    const page = await browser.newPage()

    try {
      await page.goto(new URL(FIXTURE, server.resolvedUrls!.local[0]).href)
      await expect(page.locator('body[data-ready]')).toBeAttached()

      expect(await maskOf(page, id, 40, 0), 'fits').toBe('none')

      for (const scrollTop of [0, 150, 9999]) {
        expect(await maskOf(page, id, 400, scrollTop), `overflows, scrolled to ${scrollTop}`).toContain('gradient')
      }

      // Rows collapsing under a list scrolled to its end.
      expect(await maskOf(page, id, 40, 0), 'shrank to fit').toBe('none')
      expect(await maskOf(page, id, 400, 0), 'overflows again').toContain('gradient')
    } finally {
      await page.close()
    }
  })
}
