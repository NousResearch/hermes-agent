import { fileURLToPath } from 'node:url'

import { type Browser, chromium, expect, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))
let server: ViteDevServer
let browser: Browser

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/discovery-splash-toasts`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false },
    plugins: [
      {
        name: 'discovery-splash-toasts-fixture',
        configureServer(vite) {
          vite.middlewares.use('/splash-test', async (_request, response, next) => {
            try {
              response.setHeader('Content-Type', 'text/html')
              response.end(
                await vite.transformIndexHtml(
                  '/splash-test',
                  `<!doctype html><html lang="en"><body><div id="root"></div>
<script type="module" src="/src/test/discovery-splash-toasts.fixture.tsx"></script></body></html>`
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
  browser = await chromium.launch({ executablePath: process.env.HERMES_E2E_CHROMIUM || undefined })
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
})

// The login service may fail after setup. Both steps must work without dismissing its persistent alert.
for (const viewport of [
  { width: 1280, height: 860 },
  { width: 390, height: 640 }
]) {
  test(`a background-start error leaves the welcome actions reachable at ${viewport.width}`, async () => {
    const page = await browser.newPage({ viewport })
    try {
      await page.goto(`${server.resolvedUrls!.local[0]}splash-test`)
      const alert = page.getByRole('alert')
      await expect(alert).toContainText('running in the background')
      await page.evaluate(() => document.fonts.ready)
      const splash = page.locator('[data-splash="first-time"]')
      for (const name of [/^Make it yours$/, /^(Let['’]s get to work|Look around)$/]) {
        const action = splash.getByRole('button', { name })
        await action.scrollIntoViewIfNeeded()
        await expect(alert).toBeInViewport()
        const hit = await action.evaluate(button => {
          const rect = button.getBoundingClientRect()
          const target = document.elementFromPoint(rect.x + rect.width / 2, rect.y + rect.height / 2)
          return button.contains(target) ? 'button' : target?.closest('[role]')?.getAttribute('role')
        })
        expect(hit, `${name} receives the click`).toBe('button')
        await action.click()
      }
      await expect(splash).toHaveCount(0)
      await expect(page.getByText('Chat', { exact: true })).toBeVisible()
      await alert.getByRole('button', { name: 'Dismiss notification' }).click()
      await expect(alert).toHaveCount(0)
    } finally {
      await page.close()
    }
  })
}

test('an expanded stack keeps older notices and the welcome action reachable', async () => {
  const page = await browser.newPage({ viewport: { width: 390, height: 520 } })
  try {
    await page.goto(`${server.resolvedUrls!.local[0]}splash-test?stack`)
    await page.getByRole('button', { name: /Show .*more notifications/ }).click()
    const oldest = page.getByRole('alert')
    await oldest.getByRole('button', { name: 'Dismiss notification' }).click()
    await expect(oldest).toHaveCount(0)
    await page.getByRole('button', { name: 'Make it yours', exact: true }).click()
    await expect(page.locator('[data-splash="first-time"][data-step="style"]')).toBeVisible()
    await page.getByRole('button', { name: 'Clear all' }).click()
    await expect(page.getByText(/Additional notification/)).toHaveCount(0)
  } finally {
    await page.close()
  }
})
