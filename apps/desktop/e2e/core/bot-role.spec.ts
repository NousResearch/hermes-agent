import fs from 'node:fs'
import path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import { CLASSIC_SHELL, seedUiPreferences } from '../ui-preferences-seed'

import { coreAppEnv, createCoreSandbox, launchCoreApp, waitForInteractive, writeProviderHome } from './harness'
import { startScriptedProvider } from './provider'

// Bot role: Edit profile gains a Role field. Saving it writes
// `ui_meta.hermes-bots.role` through the REAL gateway (the assertion reads it back
// off the profile.yaml on disk) and the roster row shows it beside the name.

// BOT_ROLE_SCREENSHOT_DIR=<dir> saves full-window captures at each state.
async function capture(page: Page, name: string): Promise<void> {
  const dir = process.env.BOT_ROLE_SCREENSHOT_DIR

  if (!dir) {
    return
  }

  fs.mkdirSync(dir, { recursive: true })
  await page.screenshot({ path: path.join(dir, `${name}.png`) })
}

const roster = (page: Page) => page.locator('[data-slot="bots-roster"]')
const botRow = (page: Page, name: string) => roster(page).locator(`[data-roster-key="local::${name}"]`)

test('Edit profile → Role writes ui_meta.hermes-bots.role through the gateway', async () => {
  test.setTimeout(300_000)
  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox('bot-role')
  const { hermesHome } = sandbox

  try {
    writeProviderHome(hermesHome, provider.url)
    // The Bots roster belongs to the classic shell.
    seedUiPreferences(hermesHome, CLASSIC_SHELL)

    for (const name of ['scout', 'researcher']) {
      writeProviderHome(path.join(hermesHome, 'profiles', name), provider.url)
    }

    const { app, page } = await launchCoreApp(coreAppEnv(sandbox))

    try {
      await waitForInteractive(app, page)
      const tab = page
        .getByRole('button', { name: 'Bots', exact: true })
        .or(page.getByRole('tab', { name: 'Bots', exact: true }))
        .first()

      await tab.click()
      await expect(botRow(page, 'scout')).toBeVisible({ timeout: 30_000 })
      await expect(botRow(page, 'scout').locator('[data-slot="bot-role"]')).toHaveCount(0)

      // Right-click scout → Edit… → the Edit profile dialog with the new Role field.
      await botRow(page, 'scout').click({ button: 'right' })
      await page.getByRole('menuitem', { name: /^Edit/ }).click()
      const dialog = page.getByRole('dialog')
      await expect(dialog.getByText('Edit profile')).toBeVisible()
      const roleField = dialog.getByPlaceholder('e.g. Deep Research')
      await expect(roleField).toBeVisible()
      await capture(page, '1-edit-dialog-role-field')

      await roleField.fill('Deep Research')
      await capture(page, '2-role-filled')
      await dialog.getByRole('button', { name: 'Save' }).click()

      // End-to-end proof: the REAL gateway persisted the role into the profile's ui_meta.
      const profileYaml = path.join(hermesHome, 'profiles', 'scout', 'profile.yaml')
      await expect
        .poll(() => (fs.existsSync(profileYaml) ? fs.readFileSync(profileYaml, 'utf8') : ''), { timeout: 15_000 })
        .toMatch(/hermes-bots:[\s\S]*role: Deep Research/)

      // The roster shows the role beside the name once the write lands, and the other bot is untouched.
      await expect(botRow(page, 'scout').locator('[data-slot="bot-role"]')).toHaveText('Deep Research', { timeout: 15_000 })
      await expect(botRow(page, 'researcher').locator('[data-slot="bot-role"]')).toHaveCount(0)
      await capture(page, '3-roster-with-role')
    } finally {
      await app.close().catch(() => undefined)
    }
  } finally {
    await provider.close()
    sandbox.cleanup()
  }
})
