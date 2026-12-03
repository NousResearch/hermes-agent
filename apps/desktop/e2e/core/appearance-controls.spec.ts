import { fileURLToPath } from 'node:url'

import { chromium, expect, test } from '@playwright/test'
import { createServer } from 'vite'

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))

test('redesign Appearance keeps text size, artwork and theme accent preferences', async () => {
  const server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.vite/appearance-controls-test`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0 },
    plugins: [{
      name: 'appearance-controls-test',
      configureServer(vite) {
        vite.middlewares.use('/appearance-controls-test', async (_request, response, next) => {
          try {
            response.setHeader('Content-Type', 'text/html')
            response.end(await vite.transformIndexHtml('/appearance-controls-test', `<!doctype html>
<html lang="en"><meta name="viewport" content="width=device-width, initial-scale=1"><div id="root"></div>
<script type="module" src="/src/test/appearance-controls.fixture.tsx"></script></html>`))
          } catch (error) {
            next(error)
          }
        })
      }
    }]
  })

  try {
    await server.listen()
    const url = `${server.resolvedUrls!.local[0]}appearance-controls-test`
    const browser = await chromium.launch({ executablePath: process.env.HERMES_E2E_CHROMIUM || undefined })

    try {
      const page = await browser.newPage({ colorScheme: 'dark', viewport: { width: 1280, height: 900 }, reducedMotion: 'reduce' })
      const errors: string[] = []
      page.on('pageerror', error => errors.push(error.message))
      // No real backend or third-party traffic can be reached by this regression test.
      await page.route('**/*', route => new URL(route.request().url()).origin === new URL(url).origin ? route.continue() : route.abort())
      await page.addInitScript(() => {
        if (!localStorage.getItem('appearance-controls-seeded')) {
          localStorage.setItem('hermes.desktop.chat-text-scale.v1', '175')
          localStorage.setItem('appearance-controls-seeded', 'true')
        }
      })
      await page.goto(url)
      const control = page.getByRole('combobox', { name: 'Text size', exact: true })
      await expect(control).toHaveText('175%', { timeout: 20_000 })
      const column = page.getByTestId('appearance-column')
      const row = page.locator('[id="setting-field-appearance.chat-text-scale"]')

      for (const width of [320, 480, 840]) {
        await column.evaluate((element, value) => { element.style.width = `${value}px` }, width)
        await expect.poll(() => row.evaluate(element => {
          const bounds = element.getBoundingClientRect()
          const box = element.querySelector('[role="combobox"]')!.getBoundingClientRect()

          return {
            contained: box.left >= bounds.left && box.right <= bounds.right,
            overflows: element.scrollWidth > element.clientWidth
          }
        }), { message: `${width}px: text-size picker must fit its row` }).toEqual({ contained: true, overflows: false })
      }

      await column.evaluate(element => { element.style.width = '320px' })
      await control.focus()
      await page.keyboard.press('ArrowDown')
      await expect(page.getByRole('option')).toHaveText(['90%', '100%', '110%', '125%', '150%', '175%'])
      const selectedSize = page.getByRole('option', { name: '175%', exact: true })
      await expect(selectedSize).toHaveAttribute('aria-selected', 'true')
      await expect(selectedSize).toBeFocused({ timeout: 5_000 })
      await page.keyboard.press('Home')
      await expect(page.getByRole('option', { name: '90%', exact: true })).toBeFocused({ timeout: 5_000 })
      await page.keyboard.press('Enter')
      await expect(control).toHaveText('90%', { timeout: 5_000 })
      await page.reload()
      await expect(control).toHaveText('90%')

      await page.getByRole('radio', { name: 'No background', exact: true }).focus()
      await page.keyboard.press('ArrowRight')
      await expect(page.getByRole('radio', { name: 'Ascend', exact: true })).toBeChecked({ timeout: 3_000 })
      await page.keyboard.press('ArrowRight')
      await expect(page.getByRole('radio', { name: 'Cathedral', exact: true })).toBeChecked({ timeout: 3_000 })
      await page.reload()
      await expect(page.getByRole('radio', { name: 'Cathedral', exact: true })).toBeChecked()
      await expect(page.locator('.discovery-artworks').getByRole('radio').first()).toHaveAccessibleName('No background')

      for (const [locale, label] of [['fr', 'Sans arrière-plan'], ['ar', 'بدون خلفية']]) {
        await page.goto(`${url}?locale=${locale}`)
        const radio = page.getByRole('radio', { name: label, exact: true })
        const tile = page.locator('[data-artwork="none"]')
        await expect(tile.locator('.discovery-artwork-none-label')).toHaveText(label)
        await page.locator('label[data-artwork]:not([data-artwork="none"])').first().click()
        await expect(radio).not.toBeChecked()
        await radio.check({ force: true })
        await expect(radio).toBeChecked()
        expect(await page.evaluate(() => localStorage.getItem('hermes.desktop.portalArtwork.v1'))).toBe('none')
        await page.reload()
        await expect(radio).toBeChecked()
      }

      const arabicArtworkTrack = page.locator('.discovery-artworks-track')
      await expect(page.locator('html')).toHaveAttribute('dir', 'rtl')
      await arabicArtworkTrack.hover()
      await page.mouse.wheel(0, 500)
      await expect.poll(() => arabicArtworkTrack.evaluate(element => element.scrollLeft)).toBeLessThan(0)
      await expect(page.getByRole('button', { name: 'الخلفيات السابقة' })).toBeEnabled()

      await page.evaluate(() => {
        localStorage.setItem('hermes-desktop-theme-v2', 'classic')
        localStorage.setItem('hermes-desktop-mode-v1', 'dark')
      })
      await page.goto(url)

      const darkMode = page.getByRole('radio', { name: 'Dark', exact: true }).locator('..')
      const themeAccent = page.getByRole('radio', { name: 'Theme accent', exact: true })
      await expect(darkMode).toHaveCSS('background-color', 'rgb(0, 0, 242)')
      await themeAccent.locator('..').click({ timeout: 5_000 })
      await expect(themeAccent).toBeChecked()
      await expect(darkMode).toHaveCSS('background-color', 'rgb(255, 191, 0)')
      await page.reload()
      await expect(themeAccent).toBeChecked()
      await expect(darkMode).toHaveCSS('background-color', 'rgb(255, 191, 0)')
      await page.getByRole('radio', { name: 'Blue', exact: true }).locator('..').click()
      await expect(darkMode).toHaveCSS('background-color', 'rgb(0, 0, 242)')

      await page.goto(`${url}?font=Atkinson+Hyperlegible`)
      await expect(page.getByText('Connected', { exact: true })).toHaveCSS('font-family', /^"?Atkinson Hyperlegible"?\s*,/, { timeout: 5_000 })

      await page.evaluate(() => localStorage.setItem('hermes-desktop-theme-v2', 'catppuccin'))
      await page.reload()
      await expect(page.locator('html')).toHaveAttribute('data-hermes-theme', 'catppuccin')
      await themeAccent.locator('..').click()
      await expect(darkMode).toHaveCSS('background-color', 'rgb(203, 166, 247)')
      await expect(darkMode).toHaveCSS('color', 'rgb(0, 0, 0)')

      await page.evaluate(() => localStorage.setItem('hermes-desktop-theme-v2', 'noir'))
      await page.reload()

      const openAgentFill = await page.evaluate(() => {
        const sample = document.createElement('span')
        sample.style.backgroundColor = 'var(--portal-sidebar-agent-fill-open)'
        document.body.append(sample)
        const canvas = document.createElement('canvas')
        canvas.width = canvas.height = 1
        const context = canvas.getContext('2d')!
        context.fillStyle = getComputedStyle(sample).backgroundColor
        context.fillRect(0, 0, 1, 1)

        return [...context.getImageData(0, 0, 1, 1).data].slice(0, 3)
      })

      expect(new Set(openAgentFill).size).toBe(1)

      expect(errors).toEqual([])
    } finally {
      await browser.close()
    }
  } finally {
    await server.close()
  }
})
