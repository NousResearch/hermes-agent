/**
 * HADESK-314 / HADESK-600: the New agent and Edit agent dialogs open at a fixed 48rem width
 * bounded to 85vh height, and keep their on-screen width when Advanced opens inside the
 * scrolling dialog body. The disclosure used to swap in a 48rem / 95vw cap, so on a wide
 * window the dialog jumped to nearly the whole window the moment Advanced expanded.
 */

import * as path from 'node:path'

import { expect, type Locator, type Page, test } from '@playwright/test'

import { seedUiPreferences } from '../ui-preferences-seed'

import { composer, webappLaunchLink, withWebapp, writeProviderHome } from './harness'

const GUIDANCE_SEEN = {
  checkIn: 'dismissed',
  firstTimeSplash: 'seen',
  renameSplash: 'not_applicable',
  usageStatsOffer: 'cleared'
} as const

/** The dialog's rendered width, once its open animation has settled. */
async function settledWidth(dialog: Locator): Promise<number> {
  let last = -1

  await expect
    .poll(
      async () => {
        const width = (await dialog.boundingBox())?.width ?? 0
        const steady = Math.abs(width - last) < 0.5
        last = width

        return steady && width > 0
      },
      { intervals: [120], timeout: 10_000 }
    )
    .toBe(true)

  return last
}

/** Scrollable content height inside the dialog shell (the outer shell itself is capped at 85vh). */
async function dialogContentHeight(dialog: Locator): Promise<number> {
  return dialog.evaluate(el => {
    const body = el.querySelector<HTMLElement>(':scope > div')

    return Math.max(el.scrollHeight, body?.scrollHeight ?? 0)
  })
}

/** Width with Advanced closed, then open: the two must match on a window much wider than the dialog. */
async function widthsAroundAdvanced(page: Page, label: string) {
  const dialog = page.getByRole('dialog')
  const advancedFrame = dialog.locator('[data-slot="advanced-profile-frame"]')
  await expect(dialog, label).toBeVisible()
  await expect(advancedFrame, `${label}: Advanced starts collapsed`).toHaveCount(0)

  const closed = await settledWidth(dialog)
  const closedContentHeight = await dialogContentHeight(dialog)
  await dialog.getByRole('button', { name: /advanced/i }).click()

  // Advanced really opened: its settings panel mounts and adds scrollable rows inside the 85vh-capped dialog.
  await expect(advancedFrame, `${label}: Advanced panel mounted`).toHaveCount(1)
  await advancedFrame.scrollIntoViewIfNeeded()
  await expect(advancedFrame, `${label}: Advanced settings are reachable`).toBeVisible()
  await expect
    .poll(() => dialogContentHeight(dialog), {
      intervals: [120],
      message: `${label}: Advanced added its settings`,
      timeout: 10_000
    })
    .toBeGreaterThan(closedContentHeight + 40)

  const opened = await settledWidth(dialog)

  return { closed, opened }
}

test('New agent and Edit agent keep their width when Advanced opens', async () => {
  test.setTimeout(240_000)

  await withWebapp('webapp-agent-dialog-width', async (sandbox, provider, browser) => {
    writeProviderHome(path.join(sandbox.hermesHome, 'profiles', 'analyst'), provider.url)
    seedUiPreferences(sandbox.hermesHome, {
      'hermes.desktop.agentShell.v1': 'true',
      'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE_SEEN),
      'hermes.desktop.interfaceMode.v1': 'advanced'
    })

    const context = await browser.newContext({ viewport: { height: 900, width: 1600 } })

    try {
      const page = await context.newPage()
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(page.locator('html[data-shell="portal"]')).toHaveCount(1)
      await expect(page.locator('[data-slot="global-nav"]')).toHaveCount(1)

      // New agent, from the sidebar's "+" beside the agent list.
      await page.getByRole('button', { name: /^New agent/ }).first().click()
      await expect(page.getByRole('dialog').getByPlaceholder('inbox-triage')).toBeVisible()
      const created = await widthsAroundAdvanced(page, 'New agent')

      expect(created.closed, 'New agent starts as a dialog, not a full-window sheet').toBeLessThan(900)
      expect(Math.abs(created.opened - created.closed), JSON.stringify(created)).toBeLessThanOrEqual(1)

      await page.keyboard.press('Escape')
      await expect(page.getByRole('dialog')).toHaveCount(0)

      // Edit agent, from an agent's sidebar menu.
      const analyst = page
        .locator('[data-slot="agent-group"]', { has: page.locator('.portal-agent-name', { hasText: /^analyst$/ }) })
        .locator('[data-slot="agent-heading"]')

      await expect(analyst).toBeVisible({ timeout: 60_000 })
      await analyst.click({ button: 'right' })
      await page.getByRole('menuitem', { name: /^Edit/ }).click()
      await expect(page.getByRole('dialog')).toContainText('Edit agent')
      const edited = await widthsAroundAdvanced(page, 'Edit agent')

      expect(edited.closed, 'Edit agent starts as a dialog, not a full-window sheet').toBeLessThan(900)
      expect(Math.abs(edited.opened - edited.closed), JSON.stringify(edited)).toBeLessThanOrEqual(1)
    } finally {
      await context.close()
    }
  })
})
