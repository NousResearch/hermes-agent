import { fileURLToPath } from 'node:url'

import { expect, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))
const fixturePath = '/portal-project-disclosure-test'
let server: ViteDevServer
let url: URL

test.use({
  launchOptions: { executablePath: process.env.HERMES_E2E_CHROMIUM || undefined },
  reducedMotion: 'reduce',
  viewport: { width: 1100, height: 710 }
})

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/portal-project-disclosure`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, hmr: false },
    plugins: [
      {
        name: 'portal-project-disclosure-fixture',
        configureServer(vite) {
          vite.middlewares.use(fixturePath, async (_request, response, next) => {
            try {
              response.setHeader('Content-Type', 'text/html')
              response.end(
                await vite.transformIndexHtml(
                  fixturePath,
                  `<!doctype html>
<html lang="en" class="dark" data-shell="portal" data-hermes-desktop-host="browser">
<head><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body><div id="root"></div>
<script type="module" src="/src/test/portal-project-disclosure.fixture.tsx"></script></body></html>`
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
  url = new URL(fixturePath, server.resolvedUrls!.local[0])
})

test.afterAll(async () => {
  await server?.close()
})

test('the sidebar project chevron stays clickable when hover reveals the project menu (#166733)', async ({ page }) => {
  await page.route('**/*', route =>
    new URL(route.request().url()).origin === url.origin ? route.continue() : route.abort()
  )
  await page.goto(url.href)

  const row = page.locator('[data-slot="portal-project-row"]')
  const chevron = row.locator('.portal-project-chevron')
  const menuButton = page.getByRole('button', { name: 'Project actions: Release planning' })
  const renameItem = page.getByRole('menuitem', { name: /rename/i })
  const chat = page.getByText('Release checklist', { exact: true })
  await page.mouse.move(0, 0)
  await expect(row).toHaveAttribute('aria-expanded', 'false')
  await expect(chat).toBeHidden()
  await expect(chevron).toBeVisible()

  // Aim where the chevron was before hover. Clicking the row's centre would miss the menu overlap.
  const before = await chevron.boundingBox()
  expect(before).not.toBeNull()
  const x = before!.x + before!.width / 2
  const y = before!.y + before!.height / 2
  await page.mouse.move(x, y)
  await expect(page.locator('.portal-project-actions')).toHaveCSS('opacity', '1')
  const hovered = await chevron.boundingBox()
  const opacity = await chevron.evaluate(element => getComputedStyle(element).opacity)
  await page.mouse.click(x, y)

  await expect
    .poll(
      async () => ({ expanded: await row.getAttribute('aria-expanded'), menuOpened: await renameItem.isVisible() }),
      {
        message: 'Clicking the pre-hover chevron position should expand the project, not open its menu',
        timeout: 3000
      }
    )
    .toEqual({ expanded: 'true', menuOpened: false })
  await expect(chat).toBeVisible()
  expect(hovered).toEqual(before)
  expect(opacity).toBe('1')

  await menuButton.click()
  await expect(renameItem).toBeVisible()
  await expect(row).toHaveAttribute('aria-expanded', 'true')
})
