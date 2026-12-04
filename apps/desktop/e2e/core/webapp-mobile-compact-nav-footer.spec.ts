/**
 * HADESK-366: Compact (<640px) global nav forces the 80px icon rail; footer
 * controls (Notifications and Settings) must collapse to icon-only buttons
 * within the rail bounds without mutating desktop's expanded preference.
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

test('compact nav footer collapses Notifications and Settings inside the 80px rail without mutating desktop preference', async () => {
  test.setTimeout(180_000)

  await withWebapp('webapp-mobile-nav-footer', async (sandbox, _provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, {
      'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE_SEEN),
      'hermes.desktop.interfaceMode.v1': 'advanced'
    })

    const context = await browser.newContext({
      colorScheme: 'dark',
      hasTouch: true,
      isMobile: true,
      viewport: { height: 844, width: 360 }
    })

    await context.addInitScript(() => {
      localStorage.setItem('hermes.desktop.globalNavCollapsed.v1', 'false')
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    })

    const page = await context.newPage()

    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })

    for (const width of [360, 390, 412]) {
      await page.setViewportSize({ height: 844, width })

      const menuToggle = page
        .locator('[data-slot="portal-compact-nav-toggle"], [data-slot="portal-sidebar-toggle"]')
        .first()

      await expect(menuToggle).toBeVisible()
      await menuToggle.click()
      await expect(page.locator('html')).toHaveAttribute('data-portal-sheet', 'sessions')

      const metrics = await page.evaluate(() => {
        const nav = document.querySelector<HTMLElement>('[data-slot="global-nav"]')
        const notifications = document.querySelector<HTMLElement>('[data-nav-spot="notifications"]')
        const settings = document.querySelector<HTMLElement>('[data-slot="global-nav-settings"]')
        const navRect = nav?.getBoundingClientRect()
        const notifRect = notifications?.getBoundingClientRect()
        const settingsRect = settings?.getBoundingClientRect()

        return {
          navCollapsed: nav?.getAttribute('data-collapsed'),
          navWidth: navRect ? Math.round(navRect.width) : null,
          notifIsIcon: notifications?.classList.contains('portal-chrome-button') ?? false,
          notifIsRow: notifications?.classList.contains('portal-nav-row') ?? false,
          notifOverflow:
            navRect && notifRect ? Math.max(0, notifRect.right - navRect.right, navRect.left - notifRect.left) : null,
          settingsIsIcon: settings?.classList.contains('portal-chrome-button') ?? false,
          settingsIsRow: settings?.classList.contains('portal-nav-row') ?? false,
          settingsOverflow:
            navRect && settingsRect
              ? Math.max(0, settingsRect.right - navRect.right, navRect.left - settingsRect.left)
              : null,
          storedCollapsed: localStorage.getItem('hermes.desktop.globalNavCollapsed.v1')
        }
      })

      expect(metrics.navCollapsed, `${width}px collapsed attr`).toBe('true')
      expect(metrics.navWidth, `${width}px rail width`).toBe(80)
      expect(metrics.notifIsIcon, `${width}px Notifications icon-only`).toBe(true)
      expect(metrics.notifIsRow, `${width}px Notifications not row`).toBe(false)
      expect(metrics.settingsIsIcon, `${width}px Settings icon-only`).toBe(true)
      expect(metrics.settingsIsRow, `${width}px Settings not row`).toBe(false)
      expect(metrics.notifOverflow, `${width}px Notifications rail overflow`).toBeLessThanOrEqual(1)
      expect(metrics.settingsOverflow, `${width}px Settings rail overflow`).toBeLessThanOrEqual(1)
      expect(metrics.storedCollapsed, `${width}px desktop pref unchanged`).toBe('false')

      await page.mouse.click(width - 8, 200)
      await expect(page.locator('html')).not.toHaveAttribute('data-portal-sheet', /.+/)
    }

    // Crossing back to wide restores expanded footer rows with the persisted desktop preference intact.
    await page.setViewportSize({ height: 900, width: 1280 })
    await expect(page.locator('[data-slot="global-nav"]')).toHaveAttribute('data-collapsed', 'false')
    await expect(page.locator('[data-nav-spot="notifications"]')).toHaveClass(/portal-nav-row/)
    await expect(page.locator('[data-slot="global-nav-settings"]')).toHaveClass(/portal-nav-row/)

    await context.close()
  })
})
