import { readFile, writeFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'

import { type Browser, chromium, expect, type Page, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))
let server: ViteDevServer
let browser: Browser
let url: string

// Optional external plugin proof uses the supplied bundle verbatim through the real SDK.
const pluginPath = process.env.PORTAL_FIXTURE_PLUGIN
const evidence = process.env.PORTAL_FIXTURE_EVIDENCE

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/portal-main-chats`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, hmr: false },
    plugins: [
      {
        name: 'portal-main-chats-fixture',
        resolveId(id) {
          return id === '/sidebar-proof-plugin.js' ? '\0sidebar-proof-plugin' : undefined
        },
        async load(id) {
          if (id === '\0sidebar-proof-plugin') {
            return pluginPath ? readFile(pluginPath, 'utf8') : 'export default null'
          }
        },
        configureServer(vite) {
          vite.middlewares.use('/portal-main-chats-test', async (_request, response, next) => {
            try {
              response.setHeader('Content-Type', 'text/html')
              response.end(
                await vite.transformIndexHtml(
                  '/portal-main-chats-test',
                  `<!doctype html>
<html lang="en" style="height:100%"><head><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="margin:0;height:100%;overflow:hidden"><div id="root" style="height:100%"></div>
<script type="module" src="/src/test/portal-main-chats.fixture.tsx"></script></body></html>`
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
  url = `${server.resolvedUrls!.local[0]}portal-main-chats-test`
  browser = await chromium.launch({ executablePath: process.env.HERMES_E2E_CHROMIUM || undefined })
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
})

async function openMenu(page: Page) {
  await page.locator('[data-slot="portal-sidebar-filter-toggle"]').click()
}

async function scrollMainToEnd(page: Page) {
  await page.locator('[data-slot="main-chat-section"] .portal-section-scroll').evaluate(element => {
    // The plugin permits a shared scroller below the virtualization threshold.
    for (let node: HTMLElement | null = element as HTMLElement; node; node = node.parentElement) {
      if (['auto', 'scroll'].includes(getComputedStyle(node).overflowY)) {
        node.scrollTop = node.scrollHeight
        break
      }
    }
  })
}

for (const height of [1000, 480]) {
  test(`flat main chats reach all three pages at ${height}px`, async () => {
    const page = await browser.newPage({ viewport: { width: 1100, height }, reducedMotion: 'reduce' })
    const errors: string[] = []
    page.on('pageerror', error => {
      errors.push(error.message)
      console.error(error.message)
    })
    await page.route(
      url => url.pathname.startsWith('/api/') || url.hostname.endsWith('.invalid'),
      route => route.fulfill({ status: 200, contentType: 'application/json', body: '{}' })
    )
    await page.goto(url)
    await expect(page.locator('.portal-sidebar')).toBeVisible()
    await expect(page.locator('[data-slot="main-chat-section"]')).toHaveCount(0)
    if (evidence) {
      await page.screenshot({ path: `${evidence}/off-${height}.png` })
    }
    const filterToggle = page.locator('[data-slot="portal-sidebar-filter-toggle"]')
    await filterToggle.focus()
    await filterToggle.press('Enter')
    const optIn = page.getByRole('menuitemcheckbox', { name: 'Use active agent as main' })
    await expect(optIn).toHaveAttribute('aria-checked', 'false')
    await optIn.focus()
    await optIn.press('Enter')
    const main = page.getByRole('region', { name: 'Main chats' })
    await expect(main).toBeVisible()
    await expect(main.getByText('Cached project-only chat')).toBeVisible()
    await expect(main.locator('.portal-session-item')).toHaveCount(41)
    await expect(main.getByText(/Show (more|fewer)/)).toHaveCount(0)
    await scrollMainToEnd(page)
    await main.getByRole('button', { name: 'Load more', exact: true }).click()
    await expect(main.locator('[data-slot="windowed-rows"]')).toHaveCount(1)
    await scrollMainToEnd(page)
    await expect(async () => {
      await scrollMainToEnd(page)
      await expect(main.getByRole('button', { name: 'Load more', exact: true })).toBeInViewport({ timeout: 500 })
    }).toPass({ timeout: 5000 })
    await expect(main.getByRole('button', { name: /^Main chat 080/ })).toBeInViewport()
    if (evidence) {
      await page.screenshot({ path: `${evidence}/load-more-${height}.png` })
    }
    await main.getByRole('button', { name: 'Load more', exact: true }).click()
    await scrollMainToEnd(page)
    await expect(async () => {
      await scrollMainToEnd(page)
      await expect(main.getByRole('button', { name: /^Main chat 113/ })).toBeInViewport({ timeout: 500 })
    }).toPass({ timeout: 5000 })
    await expect(main.getByRole('button', { name: 'Load more', exact: true })).toHaveCount(0)
    const keys = await main
      .locator('[data-session-key]')
      .evaluateAll(rows => rows.map(row => row.getAttribute('data-session-key')))
    expect(new Set(keys).size).toBe(keys.length)
    if (evidence) {
      await page.screenshot({ path: `${evidence}/last-row-${height}.png` })
    }
    const geometry = await main.locator('.portal-section-scroll').evaluate(async element => {
      const scroller = element as HTMLElement
      const seen = new Map<number, string>()
      scroller.scrollTop = 0
      for (let step = 0; step < 100; step++) {
        await new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())))
        for (const row of scroller.querySelectorAll<HTMLElement>('[data-index]')) {
          seen.set(Number(row.dataset.index), row.querySelector('.portal-session-title')?.textContent ?? '')
        }
        if (scroller.scrollTop + scroller.clientHeight >= scroller.scrollHeight - 1) {
          break
        }
        scroller.scrollTop += scroller.clientHeight * 0.6
      }
      const rail = document.querySelector('[data-slot="global-nav"]')
      const title = scroller.querySelector('.portal-session-title')
      const result = {
        clientHeight: scroller.clientHeight,
        scrollHeight: scroller.scrollHeight,
        overflow: getComputedStyle(scroller).overflowY,
        rows: [...seen].sort(([a], [b]) => a - b).map(([, title]) => title),
        railWidth: rail?.getBoundingClientRect().width,
        whiteSpace: title && getComputedStyle(title).whiteSpace,
        textOverflow: title && getComputedStyle(title).textOverflow
      }
      scroller.scrollTop = 0
      return result
    })
    expect(geometry.overflow).toBe('auto')
    expect(geometry.clientHeight).toBeGreaterThan(0)
    expect(geometry.clientHeight).toBeLessThan(height)
    expect(geometry.rows).toHaveLength(114)
    expect(geometry.rows[0]).toBe('Cached project-only chat')
    for (let index = 1; index <= 113; index++) {
      expect(geometry.rows[index]).toBe(
        `Main chat ${String(index).padStart(3, '0')} with a long descriptive conversation title`
      )
    }
    if (pluginPath) {
      expect(geometry.whiteSpace).toBe('nowrap')
      expect(geometry.textOverflow).toBe('ellipsis')
      expect(geometry.railWidth).toBe(52)
    }
    if (evidence) {
      await writeFile(`${evidence}/geometry-${height}.json`, JSON.stringify(geometry, null, 2))
    }
    await expect(main.getByText('Cached project-only chat')).toBeVisible()
    if (evidence) {
      await page.screenshot({ path: `${evidence}/on-${height}.png` })
    }
    await page.locator('[data-slot="agent-section"] .portal-section-title').click()
    for (const machine of ['This device', 'Main remote', 'Other remote']) {
      await page.locator(`[data-slot="gateway-heading"][aria-label="${machine}"] .portal-machine-row`).click()
    }
    const agentLabels = await page
      .locator('[data-slot="agent-section"] [data-slot="agent-group"]')
      .evaluateAll(groups => groups.map(group => group.getAttribute('aria-label')))
    expect(agentLabels).toEqual(
      expect.arrayContaining([
        'Hermes · This device',
        'Hermes · Other remote',
        ...Array.from({ length: 5 }, (_, index) => `Bot ${index + 1} · Main remote`)
      ])
    )
    expect(agentLabels).toHaveLength(7)
    if (evidence) {
      await page.screenshot({ path: `${evidence}/agents-${height}.png` })
    }
    await page.reload()
    await expect(page.getByRole('region', { name: 'Main chats' })).toBeVisible()
    await openMenu(page)
    await expect(page.getByRole('menuitemcheckbox', { name: 'Use active agent as main' })).toHaveAttribute(
      'aria-checked',
      'true'
    )
    await page.getByRole('menu').press('Escape')
    await expect(filterToggle).toBeFocused()
    await openMenu(page)
    await page.getByRole('menuitemcheckbox', { name: 'Use active agent as main' }).click()
    await expect(page.locator('[data-slot="main-chat-section"]')).toHaveCount(0)
    expect(errors).toEqual([])
    await page.close()
  })
}
