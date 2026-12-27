/**
 * HADESK-369 / HADESK-378: Portal's simplified single-row composer replaces the
 * retired compact controls sheet on narrow viewports (< 640px), folds model and
 * voice options into the narrow `…` menu without dropping draft text across
 * keyboard resize, and restores inline desktop controls on wide viewports.
 */

import { expect, test } from '@playwright/test'

import { seedUiPreferences } from '../ui-preferences-seed'

import { composer, webappLaunchLink, withWebapp } from './harness'

const GUIDANCE_SEEN = {
  checkIn: 'dismissed',
  firstTimeSplash: 'seen',
  renameSplash: 'not_applicable',
  usageStatsOffer: 'cleared'
} as const

test('Portal shell replaces the compact sheet with the simplified single-row composer', async () => {
  test.setTimeout(180_000)

  await withWebapp('webapp-portal-mobile-composer', async (sandbox, _provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, {
      'hermes.desktop.agentShell.v1': 'true',
      'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE_SEEN),
      'hermes.desktop.interfaceMode.v1': 'advanced'
    })

    const context = await browser.newContext({
      colorScheme: 'dark',
      hasTouch: true,
      isMobile: true,
      viewport: { height: 844, width: 390 }
    })

    await context.addInitScript(() => {
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    })

    const page = await context.newPage()

    await page.goto(webappLaunchLink(sandbox))
    const input = composer(page)

    await expect(input).toBeVisible({ timeout: 120_000 })

    // The Portal card owns the mobile composer: no folded compact sheet, no classic model row.
    const portalRoot = page.locator('[data-portal-composer]')

    await expect(portalRoot).toHaveCount(1)
    await expect(page.locator('[data-slot="composer-dock"]')).not.toHaveAttribute('data-compact-composer', /.*/)
    await expect(page.getByTestId('composer-compact-controls-trigger')).toHaveCount(0)
    await expect(page.locator('[data-slot="composer-model-row"]')).toHaveCount(0)

    // The narrow toolbar folds model + voice options into the one `…` menu.
    const moreOptions = page.getByRole('button', { name: 'More options', exact: true })

    await expect(moreOptions).toBeVisible()

    // Draft and layout survive the keyboard viewport collapse.
    await input.click()
    await page.keyboard.type('portal draft survives the keyboard')
    await page.setViewportSize({ height: 540, width: 390 })

    await expect(input).toContainText('portal draft survives the keyboard')
    await expect(input).toBeFocused()

    // The short-phone cap keeps the card compact instead of growing with the transcript's room.
    await expect(async () => {
      const box = await page.locator('[data-slot="composer-surface"]').first().boundingBox({ timeout: 5_000 })

      expect(box, 'composer surface is visible with a bounding box').not.toBeNull()
      expect(box!.height).toBeGreaterThan(0)
      expect(box!.height).toBeLessThanOrEqual(240)
    }).toPass({ timeout: 60_000 })

    // Resizing to wide desktop restores the inline model pill and hides the narrow overflow menu.
    await page.setViewportSize({ height: 900, width: 1200 })
    await expect(page.getByTestId('model-pill')).toBeVisible()
    await expect(moreOptions).toBeHidden()
    await expect(input).toContainText('portal draft survives the keyboard')

    await context.close()
  })
})
