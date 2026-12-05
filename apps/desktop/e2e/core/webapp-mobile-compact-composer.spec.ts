/**
 * HADESK-369: Compact Engineer composer (< 640px) folds the 4 nowrap pills into
 * one slim summary trigger + touch-friendly bottom sheet, surfaces non-default
 * approval mode at rest and on the keyboard-open 1-tap settings icon, preserves
 * draft text across sheet open/close, and leaves wide desktop layouts untouched.
 */

import { expect, test } from '@playwright/test'

import { CLASSIC_SHELL, seedUiPreferences } from '../ui-preferences-seed'

import { composer, webappLaunchLink, withWebapp } from './harness'

const GUIDANCE_SEEN = {
  checkIn: 'dismissed',
  firstTimeSplash: 'seen',
  renameSplash: 'not_applicable',
  usageStatsOffer: 'cleared'
} as const

test('compact Engineer composer folds pills into bottom sheet, signals non-default approvals, and preserves wide desktop', async () => {
  test.setTimeout(180_000)

  await withWebapp('webapp-mobile-compact-composer', async (sandbox, _provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, {
      ...CLASSIC_SHELL,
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

    // Compact resting state: 4 inline pills folded into one summary trigger; keyboard-only icon hidden.
    const summaryTrigger = page.getByTestId('composer-compact-controls-trigger')
    const keyboardButton = page.getByTestId('composer-compact-settings-button')

    await expect(summaryTrigger).toBeVisible()
    await expect(keyboardButton).toBeHidden()
    await expect(page.getByTestId('model-pill')).toHaveCount(0)
    await expect(page.getByTestId('composer-approval-pill')).toHaveCount(0)

    const summaryBox = await summaryTrigger.boundingBox()

    expect(summaryBox?.width ?? 0).toBeLessThanOrEqual(390)

    // Open the bottom sheet and switch Approval mode to Off inside its nested dropdown.
    await summaryTrigger.click()
    const sheet = page.locator('[data-slot="composer-controls-sheet"]')

    await expect(sheet).toBeVisible()

    const rows = sheet.locator('[data-slot="composer-controls-row"]')
    const rowCount = await rows.count()

    expect(rowCount).toBeGreaterThanOrEqual(2)

    for (let i = 0; i < rowCount; i += 1) {
      const box = await rows.nth(i).boundingBox()

      expect(box?.height ?? 0, `sheet row ${i} is touch-sized (>= 44px)`).toBeGreaterThanOrEqual(44)
    }

    await sheet.getByTestId('composer-approval-pill').click()
    await page.getByRole('menuitemradio', { name: /Off/i }).click()

    // Sheet stays open after interacting with nested dropdown; close it explicitly.
    await expect(sheet).toBeVisible()
    await sheet.getByRole('button', { name: 'Close' }).click()
    await expect(sheet).toBeHidden()

    // Non-default approval mode is prominently surfaced on the resting summary trigger.
    await expect(summaryTrigger).toHaveAttribute('data-non-default-approval', '')
    await expect(page.getByTestId('composer-compact-approval-badge')).toContainText(/Off/i)

    // Type a draft, then enter short viewport (keyboard up): summary row collapses,
    // 1-tap keyboard settings button + non-default approval dot appear, and draft stays intact.
    await input.click()
    await page.keyboard.type('keep draft across sheet')
    await page.setViewportSize({ height: 420, width: 390 })

    await expect(summaryTrigger).toBeHidden()
    await expect(keyboardButton).toBeVisible()
    await expect(page.getByTestId('composer-approval-alert-dot')).toBeVisible()

    await keyboardButton.click()
    await expect(sheet).toBeVisible()
    await sheet.getByRole('button', { name: 'Close' }).click()
    await expect(sheet).toBeHidden()
    await expect(input).toContainText('keep draft across sheet')

    // Resize to wide desktop (1200x900): inline desktop pills return untouched.
    await page.setViewportSize({ height: 900, width: 1200 })
    await expect(summaryTrigger).toHaveCount(0)
    await expect(page.getByTestId('model-pill')).toBeVisible()
    await expect(page.getByTestId('composer-approval-pill')).toBeVisible()

    await context.close()
  })
})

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
    await expect(page.getByRole('button', { name: 'More options' })).toBeVisible()

    // Draft and layout survive the keyboard viewport collapse.
    await input.click()
    await page.keyboard.type('portal draft survives the keyboard')
    await page.setViewportSize({ height: 540, width: 390 })

    await expect(input).toContainText('portal draft survives the keyboard')
    await expect(input).toBeFocused()

    const surfaceHeight = (await page.locator('[data-slot="composer-surface"]').first().boundingBox())?.height ?? 0

    // The short-phone cap keeps the card compact instead of growing with the transcript's room.
    expect(surfaceHeight).toBeLessThanOrEqual(240)

    await context.close()
  })
})
