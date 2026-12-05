import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, test } from '@playwright/test'

import { webappLaunchLink, withWebapp, writeProviderHome } from './harness'

test('Agents sidebar DEFAULT chip and header role follow the saved default agent across reload', async () => {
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

      const sidebar = page.getByRole('complementary', { name: 'Agents', exact: true })
      const defaultRow = sidebar.getByRole('button', { name: /^default ·/ })
      const analystRow = sidebar.getByRole('button', { name: /^analyst ·/ })
      const headerRole = page.locator('.agent-management-role')

      await expect(defaultRow).toBeVisible({ timeout: 30_000 })
      await expect(analystRow).toBeVisible()
      await expect(defaultRow.locator('.agent-management-default')).toBeVisible()
      await expect(analystRow.locator('.agent-management-default')).toHaveCount(0)
      await expect(headerRole).toHaveText('Default agent')

      await analystRow.click()
      await expect(page.getByRole('heading', { name: 'analyst', exact: true })).toBeVisible()
      await expect(headerRole).toHaveCount(0)

      await page.getByRole('button', { name: 'Agent actions', exact: true }).click()
      await page.getByRole('menuitem', { name: 'Set as default agent', exact: true }).click()

      await expect(analystRow.locator('.agent-management-default')).toBeVisible()
      await expect(defaultRow.locator('.agent-management-default')).toHaveCount(0)
      await expect(headerRole).toHaveText('Default agent')

      await page.getByRole('button', { name: 'Agent actions', exact: true }).click()
      await expect(page.getByRole('menuitem', { name: 'Default agent', exact: true })).toHaveAttribute(
        'aria-disabled',
        'true'
      )
      await page.keyboard.press('Escape')

      await defaultRow.click()
      await expect(page.getByRole('heading', { name: 'default', exact: true })).toBeVisible()
      await expect(headerRole).toHaveCount(0)

      await nav.getByRole('button', { name: 'Chats', exact: true }).click()
      await page.reload()
      await expect(agentsButton).toBeVisible({ timeout: 60_000 })
      await agentsButton.click()

      await expect(page.getByRole('heading', { name: 'analyst', exact: true })).toBeVisible({ timeout: 30_000 })
      await expect(analystRow.locator('.agent-management-default')).toBeVisible()
      await expect(defaultRow.locator('.agent-management-default')).toHaveCount(0)
      await expect(headerRole).toHaveText('Default agent')
    } finally {
      await context.close()
    }
  })
})
