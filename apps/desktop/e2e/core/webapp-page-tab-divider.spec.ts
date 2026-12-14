import { expect, type Page, test } from '@playwright/test'

import { seedUiPreferences } from '../ui-preferences-seed'

import { composer, webappLaunchLink, withWebapp } from './harness'

const GUIDANCE = {
  checkIn: 'dismissed',
  firstTimeSplash: 'seen',
  renameSplash: 'not_applicable',
  usageStatsOffer: 'cleared'
} as const

const PAGES = ['Connections', 'Hermes Market', 'Library'] as const
const VIEWPORT = { height: 1000, width: 1600 }

type Scrollbars = 'classic' | 'overlay'

interface PageGeometry {
  /** The painted extent of the hairline under the tab bar, from a pixel scan of its row. */
  divider: { left: number; right: number }
  /** Where the page's H1 (its content column) starts. */
  columnLeft: number
}

/** The hairline's painted extent: the pixels of its row that differ from the bar fill two rows up,
 *  scanned across the page surface (the nav rail beside it is not the page's). */
async function scanDivider(page: Page): Promise<{ left: number; right: number }> {
  const { surfaceLeft, y } = await page.evaluate(() => {
    const surface = document.querySelector<HTMLElement>('[data-page-surface]')!
    const bar = surface.querySelector<HTMLElement>('.portal-page-sticky-bar')!
    const row = bar.matches('[data-secondary]') ? bar.querySelector<HTMLElement>('.portal-page-sticky-row')! : bar

    return {
      surfaceLeft: Math.ceil(surface.getBoundingClientRect().left),
      y: Math.round(row.getBoundingClientRect().bottom) - 1
    }
  })

  const clip = { height: 3, width: VIEWPORT.width - surfaceLeft, x: surfaceLeft, y: y - 2 }
  const strip = await page.screenshot({ clip })

  return page
    .evaluate(async base64 => {
      const image = new Image()
      image.src = `data:image/png;base64,${base64}`
      await image.decode()
      const canvas = document.createElement('canvas')
      canvas.width = image.width
      canvas.height = image.height
      const context = canvas.getContext('2d')!
      context.drawImage(image, 0, 0)
      const fill = context.getImageData(0, 0, image.width, 1).data
      const line = context.getImageData(0, 2, image.width, 1).data
      let left = -1
      let right = -1

      for (let x = 0; x < image.width; x++) {
        const i = x * 4
        const delta =
          Math.abs(fill[i]! - line[i]!) + Math.abs(fill[i + 1]! - line[i + 1]!) + Math.abs(fill[i + 2]! - line[i + 2]!)

        if (delta > 6) {
          left = left < 0 ? x : left
          right = x + 1
        }
      }

      return { left, right }
    }, strip.toString('base64'))
    .then(({ left, right }) => (left < 0 ? { left, right } : { left: left + clip.x, right: right + clip.x }))
}

async function openPage(page: Page, label: string) {
  await page.locator('[data-slot="global-nav"]').getByText(label, { exact: true }).first().click()
  await expect(page.locator('[data-page-surface] .portal-page-sticky-bar').first()).toBeVisible({ timeout: 20_000 })
  await expect(page.locator('[data-page-surface] h1').first()).toBeVisible()
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))))
}

async function measure(page: Page): Promise<PageGeometry> {
  const columnLeft = await page.evaluate(() =>
    Math.round(document.querySelector('[data-page-surface] h1')!.getBoundingClientRect().left)
  )

  return { columnLeft, divider: await scanDivider(page) }
}

test('HADESK-732/733: page tab dividers and columns match on every page, and the status bar clears only the gutter the browser reserves', async () => {
  await withWebapp('webapp-page-tab-divider', async (sandbox, _provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, { 'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE) })
    const toggleInset: Partial<Record<Scrollbars, number>> = {}
    const gutters: Partial<Record<Scrollbars, number>> = {}

    for (const scrollbars of ['classic', 'overlay'] as const) {
      const context = await browser.newContext({ colorScheme: 'dark', reducedMotion: 'reduce', viewport: VIEWPORT })
      await context.addInitScript(() => {
        localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
      })

      if (scrollbars === 'overlay') {
        // Overlay scrollbars (macOS "when scrolling") reserve no gutter; zero-width scrollbars stand in
        // for them, in place before the boot probe lays out.
        await context.addInitScript(() => {
          const add = () => {
            const style = document.createElement('style')
            style.textContent = '::-webkit-scrollbar { width: 0 !important; height: 0 !important; }'
            document.documentElement.append(style)
          }

          if (document.documentElement) {
            add()
          } else {
            document.addEventListener('DOMContentLoaded', add)
          }
        })
      }

      const page = await context.newPage()
      page.setDefaultTimeout(20_000)
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(page.locator('html')).toHaveAttribute('data-shell', 'portal')
      await expect(page.locator('[data-slot="global-nav"]')).toBeVisible()

      gutters[scrollbars] = await page.evaluate(() =>
        parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--portal-page-scrollbar-gutter'))
      )

      // Collapsed, the status bar's toggle floats in the frame's end corner, clear of the page scrollbar.
      await page.getByRole('button', { name: 'Collapse status bar' }).click()
      const toggle = page.locator('[data-slot="portal-status-bar"]')
      await expect(toggle).not.toHaveAttribute('data-open', /.*/)
      toggleInset[scrollbars] = await toggle.evaluate(el =>
        Math.round(window.innerWidth - el.getBoundingClientRect().right)
      )

      const geometry: Record<string, PageGeometry> = {}

      for (const label of PAGES) {
        await openPage(page, label)
        geometry[label] = await measure(page)
      }

      test.info().annotations.push({ description: JSON.stringify(geometry), type: `${scrollbars} geometry` })
      const connections = geometry.Connections!

      for (const label of PAGES) {
        const { columnLeft, divider } = geometry[label]!
        const where = `${label} (${scrollbars} scrollbars): ${JSON.stringify(geometry)}`

        // HADESK-732: one divider width on every page, never just the column or the text block.
        // A missing divider scans as -1; a painted one spans most of the page, not a sliver.
        expect(divider.left, where).toBeGreaterThanOrEqual(0)
        expect(divider.right - divider.left, where).toBeGreaterThan(VIEWPORT.width / 2)
        expect(Math.abs(divider.left - connections.divider.left), where).toBeLessThanOrEqual(1)
        expect(Math.abs(divider.right - connections.divider.right), where).toBeLessThanOrEqual(1)
        // HADESK-733: the content column starts at the same x on every page.
        expect(Math.abs(columnLeft - connections.columnLeft), where).toBeLessThanOrEqual(1)
      }

      await context.close()
    }

    // The probe measures what the browser reserves: Chromium's styled 14px page scrollbar, none for
    // overlay scrollbars. The status bar toggle moves in by exactly that difference.
    const measured = JSON.stringify({ gutters, toggleInset })
    test.info().annotations.push({ description: measured, type: 'status bar toggle inset' })
    expect(gutters.classic, measured).toBe(14)
    expect(gutters.overlay, measured).toBe(0)
    expect(toggleInset.classic! - toggleInset.overlay!, measured).toBe(gutters.classic! - gutters.overlay!)
  })
})
