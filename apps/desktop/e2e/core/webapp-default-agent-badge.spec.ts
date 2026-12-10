import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, test } from '@playwright/test'

import { webappLaunchLink, withWebapp, writeProviderHome } from './harness'

test('Agents DEFAULT marker and header role follow the saved default agent across reload', async () => {
  await withWebapp('default-agent-badge', async (sandbox, provider, browser) => {
    const analystHome = path.join(sandbox.hermesHome, 'profiles', 'analyst')
    writeProviderHome(analystHome, provider.url)
    fs.writeFileSync(path.join(sandbox.hermesHome, 'SOUL.md'), 'General helper for routine tasks.\n')
    fs.writeFileSync(path.join(analystHome, 'SOUL.md'), 'Focused analyst profile for release audits.\n')

    const context = await browser.newContext({ viewport: { width: 1280, height: 860 } })

    try {
      const page = await context.newPage()
      await page.goto(webappLaunchLink(sandbox))

      const nav = page.getByRole('navigation', { name: 'Hermes', exact: true })
      const agentsButton = nav.getByRole('button', { name: 'Agents', exact: true })
      await expect(agentsButton).toBeVisible({ timeout: 120_000 })
      await agentsButton.click()

      // The Portal Agents destination is a full-page card grid; the default agent reads
      // "Default · <machine>" under its name. (The default profile is shown as "Hermes".)
      const defaultCard = page.getByRole('button', { name: /^(hermes|default) · /i })
      const analystCard = page.getByRole('button', { name: /^analyst · / })
      const defaultCardMeta = defaultCard.locator('.agent-directory-card-meta')
      const analystCardMeta = analystCard.locator('.agent-directory-card-meta')
      const headerRole = page.locator('.agent-management-role')

      await expect(defaultCard).toBeVisible({ timeout: 150_000 })
      await expect(analystCard).toBeVisible()
      await expect(defaultCardMeta).toContainText('Default')
      await expect(analystCardMeta).not.toContainText('Default')
      await expect(page.getByRole('heading', { name: 'Agents', exact: true }).first()).toBeVisible()

      // Opening an agent shows its own page; the header names the default one.
      await analystCard.click()
      await expect(page.getByRole('heading', { name: 'analyst', exact: true }).first()).toBeVisible()
      await expect(headerRole).toHaveCount(0)

      await page.getByRole('button', { name: 'Agent actions', exact: true }).click()
      await page.getByRole('menuitem', { name: 'Set as default agent', exact: true }).click()
      await expect(headerRole).toHaveText('Default agent')

      // Once this agent is the default, its own menu offers the disabled state, never a re-set.
      await page.getByRole('button', { name: 'Agent actions', exact: true }).click()
      await expect(page.getByRole('menuitem', { name: 'Default agent', exact: true })).toHaveAttribute(
        'aria-disabled',
        'true'
      )
      await page.keyboard.press('Escape')

      // The grid reads the same saved default: the marker moved from Hermes to analyst.
      await agentsButton.click()
      await expect(analystCardMeta).toContainText('Default')
      await expect(defaultCardMeta).not.toContainText('Default')

      await nav.getByRole('button', { name: 'Chats', exact: true }).click()
      await page.reload()
      await expect(agentsButton).toBeVisible({ timeout: 60_000 })
      await agentsButton.click()

      await expect(defaultCard).toBeVisible({ timeout: 30_000 })
      await expect(analystCardMeta).toContainText('Default')
      await expect(defaultCardMeta).not.toContainText('Default')

      await analystCard.click()
      await expect(page.getByRole('heading', { name: 'analyst', exact: true }).first()).toBeVisible({
        timeout: 30_000
      })
      await expect(headerRole).toHaveText('Default agent')
    } finally {
      await context.close()
    }
  })
})
