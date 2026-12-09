/**
 * HADESK-367 / GH #163341: Compact (<640px) Portal headers put the Menu trigger
 * on the leading left edge in Engineer chat, expose a leading Menu trigger on
 * full workspace pages without PageStickyBar (such as /kanban) without
 * duplicating PageStickyBar's toggle, hide Layout editor on compact, and keep
 * medium (>=640px) and wide (>=1024px) desktop chrome unchanged.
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

test('compact Engineer header puts Menu on the left and /kanban exposes navigation back to Chats', async () => {
  test.setTimeout(180_000)

  await withWebapp('webapp-mobile-compact-header', async (sandbox, _provider, browser) => {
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
      localStorage.setItem('hermes.desktop.pluginDecisions.v2', JSON.stringify({ kanban: true }))
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    })

    const page = await context.newPage()

    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })

    for (const width of [360, 390, 412]) {
      await page.setViewportSize({ height: 844, width })
      await page.evaluate(() => {
        window.location.hash = '#/'
      })

      const leading = page.locator('[data-slot="portal-compact-nav-toggle"]')

      await expect(leading).toBeVisible()
      await expect(page.locator('[data-slot="portal-chat-bar-tools"] [data-slot="portal-sidebar-toggle"]')).toHaveCount(0)

      const headerLayout = await page.evaluate(() => {
        const menu = document.querySelector<HTMLElement>('[data-slot="portal-compact-nav-toggle"]')
        const strip = document.querySelector<HTMLElement>('[data-zone-tabstrip]')
        const tools = document.querySelector<HTMLElement>('[data-slot="portal-chat-bar-tools"]')
        const m = menu?.getBoundingClientRect()
        const s = strip?.getBoundingClientRect()
        const t = tools?.getBoundingClientRect()

        return {
          menuHeight: m ? Math.round(m.height) : 0,
          menuRight: m ? Math.round(m.right) : -1,
          menuWidth: m ? Math.round(m.width) : 0,
          stripLeft: s ? Math.round(s.left) : -1,
          stripRight: s ? Math.round(s.right) : -1,
          toolsLeft: t ? Math.round(t.left) : -1
        }
      })

      expect(headerLayout.menuWidth, `${width}px touch target width`).toBeGreaterThanOrEqual(44)
      expect(headerLayout.menuHeight, `${width}px touch target height`).toBeGreaterThanOrEqual(44)
      expect(headerLayout.menuRight, `${width}px Menu left of tabstrip`).toBeLessThanOrEqual(headerLayout.stripLeft + 2)
      expect(headerLayout.stripRight, `${width}px tabstrip left of tools`).toBeLessThanOrEqual(headerLayout.toolsLeft + 2)

      // View menu omits desktop-only Layout editor on compact.
      await page.getByRole('button', { name: 'View' }).click()
      await expect(page.getByRole('menuitem', { name: 'Settings' })).toBeVisible()
      await expect(page.getByRole('menuitem', { name: 'Layout editor' })).toHaveCount(0)
      await page.keyboard.press('Escape')

      // Leading Menu opens the sessions sheet.
      await leading.click()
      await expect(page.locator('html')).toHaveAttribute('data-portal-sheet', 'sessions')
      await page.mouse.click(width - 8, 200)
      await expect(page.locator('html')).not.toHaveAttribute('data-portal-sheet', /.+/)

      // Full workspace page without PageStickyBar (/kanban, GH #163341): Menu opens the nav sheet.
      await page.evaluate(() => {
        window.location.hash = '#/kanban'
      })
      const kanbanToggle = page.locator('[data-slot="portal-workspace-page-nav-toggle"]')

      await expect(kanbanToggle).toBeVisible({ timeout: 30_000 })
      await kanbanToggle.click()
      await expect(page.locator('html')).toHaveAttribute('data-portal-sheet', 'nav')
      await page.mouse.click(width - 8, 200)
      await expect(page.locator('html')).not.toHaveAttribute('data-portal-sheet', /.+/)

      // Workspace page with PageStickyBar (/capabilities): no duplicate toggle.
      await page.evaluate(() => {
        window.location.hash = '#/capabilities'
      })
      await expect(page.locator('[data-slot="page-nav-toggle"]')).toBeVisible({ timeout: 30_000 })
      await expect(page.locator('[data-slot="portal-workspace-page-nav-toggle"]')).toHaveCount(0)
    }

    // Breakpoint transitions: 639 -> 640 (medium) and 1024 (wide) keep desktop chrome intact.
    await page.evaluate(() => {
      window.location.hash = '#/'
    })
    await page.setViewportSize({ height: 844, width: 639 })
    await expect(page.locator('[data-slot="portal-compact-nav-toggle"]')).toBeVisible()

    await page.setViewportSize({ height: 844, width: 640 })
    await expect(page.locator('[data-slot="portal-compact-nav-toggle"]')).toHaveCount(0)
    await expect(page.locator('[data-slot="portal-chat-bar-tools"] [data-slot="portal-sidebar-toggle"]')).toBeVisible()

    await page.setViewportSize({ height: 900, width: 1024 })
    await expect(page.locator('[data-slot="portal-compact-nav-toggle"]')).toHaveCount(0)
    await expect(page.locator('[data-slot="portal-chat-bar-tools"]')).toBeVisible()

    await context.close()
  })
})
