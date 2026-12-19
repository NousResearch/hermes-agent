/**
 * HADESK-609 / GH #167911: plugin side sheets stay on a phone or tablet screen when the Webapp UI
 * scale is above 100%. A plugin's left sheet (outside the Chats zone) and its right sheet keep the
 * width they declare up to the room a sheet may take, measured in screen px, so the sheet's trailing
 * content and the dismiss scrim stay inside the viewport. Unscaled medium-desktop sheets keep the
 * widths they had.
 */

import fs from 'node:fs'
import path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import { seedUiPreferences } from '../ui-preferences-seed'

import { composer, webappLaunchLink, withWebapp } from './harness'

const PLUGIN_ID = 'sheet-scale-probe'
// The left sheet leaves a 56px strip of scrim to tap (`--portal-sheet-panel-max-width`).
const LEFT_SCRIM_PX = 56

function writeSheetPlugin(hermesHome: string): void {
  const dir = path.join(hermesHome, 'desktop-plugins', PLUGIN_ID)
  fs.mkdirSync(dir, { recursive: true })
  fs.writeFileSync(
    path.join(dir, 'plugin.js'),
    `import { jsx } from 'react/jsx-runtime'
const body = side => jsx('div', {
  style: { display: 'flex', justifyContent: 'space-between', padding: 16 },
  children: [jsx('span', { children: side + ' sheet' }), jsx('span', { 'data-sheet-trailing': side, children: 'End' })]
})
export default {
  id: '${PLUGIN_ID}',
  name: 'Sheet scale probe',
  register(ctx) {
    ctx.registerMany([
      {
        id: 'left',
        area: 'panes',
        title: 'Wide left',
        // Its own zone under the Chats one, so the sheet is the plugin's, not the chat sidebar's.
        data: { placement: 'left', width: '640px', collapsible: true, dock: { pane: 'sessions', pos: 'bottom' } },
        render: () => body('left')
      },
      { id: 'right', area: 'panes', title: 'Wide right', data: { placement: 'right', width: '640px', collapsible: true }, render: () => body('right') }
    ])
  }
}
`
  )
}

interface SheetGeometry {
  innerWidth: number
  left: number
  right: number
  side: null | string
  trailingRight: number
  width: number
}

async function setUiScale(page: Page, percent: number): Promise<void> {
  const applied = await page.evaluate(async value => {
    const zoom = (window as unknown as { hermesDesktop?: { zoom?: { setPercent?: (p: number) => void } } })
      .hermesDesktop?.zoom

    if (typeof zoom?.setPercent !== 'function') {
      throw new Error('window.hermesDesktop.zoom.setPercent is unavailable')
    }

    zoom.setPercent(value)
    await new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())))

    return Number.parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--browser-ui-scale') || '1')
  }, percent)

  expect(applied, `--browser-ui-scale matches ${percent}%`).toBeCloseTo(percent / 100, 3)
}

async function openSheet(page: Page, side: 'left' | 'right'): Promise<SheetGeometry> {
  const id = `${PLUGIN_ID}:${side}`

  const sheet = page.locator(`[data-narrow-overlay="${id}"]`)

  // Disk plugins load after the shell paints; `open` is idempotent, so ask until the pane answers.
  await expect
    .poll(
      async () => {
        await page.evaluate(paneId => {
          window.dispatchEvent(new CustomEvent('hermes:pane-toggle-reveal', { detail: { id: paneId, mode: 'open' } }))
        }, id)

        return sheet.isVisible()
      },
      { timeout: 60_000 }
    )
    .toBe(true)

  // The sheet settles once its width stops changing between frames.
  let previous = -1
  await expect
    .poll(async () => {
      const width = await sheet.evaluate(el => Math.round(el.getBoundingClientRect().width))
      const settled = width === previous
      previous = width

      return settled
    })
    .toBe(true)

  return sheet.evaluate(el => {
    const rect = el.getBoundingClientRect()

    return {
      innerWidth: window.innerWidth,
      left: Math.round(rect.left),
      right: Math.round(rect.right),
      side: el.getAttribute('data-narrow-overlay-side'),
      trailingRight: Math.round(el.querySelector('[data-sheet-trailing]')!.getBoundingClientRect().right),
      width: Math.round(rect.width)
    }
  })
}

async function closeSheet(page: Page): Promise<void> {
  await page.keyboard.press('Escape')
  await expect(page.locator('[data-narrow-overlay]')).toHaveCount(0)
}

const VIEWPORTS = [
  { height: 915, label: 'phone', touch: true, width: 412 },
  { height: 900, label: 'medium', touch: false, width: 800 }
] as const

test('plugin side sheets stay on screen under Webapp UI scale without shrinking unscaled medium sheets', async () => {
  test.setTimeout(300_000)

  await withWebapp('webapp-plugin-sheets-ui-scale', async (sandbox, _provider, browser) => {
    writeSheetPlugin(sandbox.hermesHome)
    seedUiPreferences(sandbox.hermesHome, {
      'hermes.desktop.guidance.v1': JSON.stringify({
        checkIn: 'dismissed',
        firstTimeSplash: 'seen',
        renameSplash: 'not_applicable',
        usageStatsOffer: 'cleared'
      })
    })

    const unscaled: Record<string, SheetGeometry> = {}

    for (const viewport of VIEWPORTS) {
      const context = await browser.newContext({
        colorScheme: 'dark',
        hasTouch: viewport.touch,
        isMobile: viewport.touch,
        reducedMotion: 'reduce',
        viewport: { height: viewport.height, width: viewport.width }
      })
      await context.addInitScript(() => {
        localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
      })

      const page = await context.newPage()
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(page.locator('html')).toHaveAttribute('data-shell', 'portal')

      for (const scale of [100, 125]) {
        await setUiScale(page, scale)

        for (const side of ['left', 'right'] as const) {
          const sheet = await openSheet(page, side)
          const where = `${viewport.label} ${viewport.width}px at ${scale}%, ${side} sheet`

          expect(sheet.side, where).toBe(side)
          expect(sheet.left, `${where}: starts on screen`).toBeGreaterThanOrEqual(0)
          expect(sheet.right, `${where}: ends on screen`).toBeLessThanOrEqual(sheet.innerWidth)
          expect(sheet.trailingRight, `${where}: trailing content on screen`).toBeLessThanOrEqual(sheet.innerWidth)

          if (side === 'left') {
            expect(sheet.innerWidth - sheet.right, `${where}: dismiss scrim`).toBeGreaterThanOrEqual(LEFT_SCRIM_PX - 1)
          } else {
            expect(sheet.left, `${where}: dismiss scrim`).toBeGreaterThan(0)
          }

          if (scale === 100) {
            unscaled[`${viewport.label}-${side}`] = sheet
          } else if (viewport.label === 'medium') {
            // A scaled sheet never grows past the room the unscaled one had.
            expect(sheet.right, `${where}: edge matches 100%`).toBeLessThanOrEqual(
              unscaled[`${viewport.label}-${side}`].right + 1
            )
          }

          await closeSheet(page)
        }
      }

      // Unscaled medium sheets keep their pre-fix widths: the left one up to the 56px scrim, the
      // right one at its declared 640px.
      if (viewport.label === 'medium') {
        expect(viewport.width - unscaled['medium-left'].right).toBe(LEFT_SCRIM_PX)
        expect(unscaled['medium-right'].width).toBe(640)
      }

      await context.close()
    }
  })
})
