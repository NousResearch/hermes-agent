import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, test } from '@playwright/test'

import { composer, webappLaunchLink, withWebapp, writeProviderHome } from './harness'

test('HADESK-257: agent Pin to top reorders the Portal sidebar immediately and persists across reload', async () => {
  await withWebapp('agent-pin-order', async (sandbox, provider, browser) => {
    const analystHome = path.join(sandbox.hermesHome, 'profiles', 'analyst')
    const writerHome = path.join(sandbox.hermesHome, 'profiles', 'writer')
    writeProviderHome(analystHome, provider.url)
    writeProviderHome(writerHome, provider.url)
    fs.writeFileSync(path.join(sandbox.hermesHome, 'SOUL.md'), 'General helper for routine tasks.\n')
    fs.writeFileSync(path.join(analystHome, 'SOUL.md'), 'Focused analyst profile for release audits.\n')
    fs.writeFileSync(path.join(writerHome, 'SOUL.md'), 'Drafting profile for release notes.\n')

    const context = await browser.newContext({ colorScheme: 'dark', viewport: { width: 1280, height: 860 } })
    await context.addInitScript(() => {
      localStorage.setItem(
        'hermes.desktop.guidance.v1',
        JSON.stringify({ firstTimeSplash: 'seen', renameSplash: 'not_applicable' })
      )
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    })

    try {
      const page = await context.newPage()
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })

      const agentNames = page.locator('[data-slot="agent-group"] .portal-agent-name')
      const initialOrder = ['analyst', 'Hermes', 'writer']
      const pinnedOrder = ['writer', 'analyst', 'Hermes']

      await expect(agentNames).toHaveText(initialOrder, { timeout: 60_000 })

      const writerHeading = page
        .locator('[data-slot="agent-group"]', { has: page.locator('.portal-agent-name', { hasText: /^writer$/ }) })
        .locator('[data-slot="agent-heading"]')

      await writerHeading.click({ button: 'right' })
      await page.getByRole('menuitem', { name: 'Pin to top', exact: true }).click()

      await expect(page.getByText('writer pinned to top')).toBeVisible({ timeout: 15_000 })
      await expect(agentNames).toHaveText(pinnedOrder, { timeout: 15_000 })

      // Persist across a full reload so the reorder is backed by saved bot metadata, not transient state.
      await page.reload()
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(agentNames).toHaveText(pinnedOrder, { timeout: 60_000 })

      await writerHeading.click({ button: 'right' })
      await page.getByRole('menuitem', { name: 'Unpin', exact: true }).click()

      await expect(page.getByText('writer unpinned')).toBeVisible({ timeout: 15_000 })
      await expect(agentNames).toHaveText(initialOrder, { timeout: 15_000 })

      await page.reload()
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(agentNames).toHaveText(initialOrder, { timeout: 60_000 })
    } finally {
      await context.close()
    }
  })
})
