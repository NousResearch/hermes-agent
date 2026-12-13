import { appendFileSync } from 'node:fs'

import { chromium, expect, test } from '@playwright/test'

import { DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import { composer, createCoreSandbox, freePort, send, webappLaunchLink, writeProviderHome } from './harness'
import { startScriptedProvider } from './provider'

test('navigation remains reachable with Chats and the status bar folded', async () => {
  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox('hidden-nav')
  provider.script('U1-notes', [{ text: ['Notes ready.'] }])
  writeProviderHome(sandbox.hermesHome, provider.url)
  appendFileSync(
    sandbox.hermesHome + '/config.yaml',
    '\nwebapp:\n  enabled: true\n  port: ' + (await freePort()) + '\n'
  )
  seedUiPreferences(sandbox.hermesHome, DISCOVERY_SPLASHES_SEEN)
  const browser = await chromium.launch({ executablePath: process.env.HERMES_E2E_CHROMIUM })

  try {
    const page = await browser.newPage({ viewport: { width: 1170, height: 770 }, reducedMotion: 'reduce' })
    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })
    const rail = page.locator('[data-slot="global-nav"]')
    const status = page.locator('[data-slot="portal-status-bar-toggle"]')
    const trigger = page.getByRole('button', { name: 'Open navigation' })
    const chats = page.locator('.portal-sidebar')
    const current = await status.getAttribute('aria-expanded')

    await page.getByRole('button', { name: 'Hide navigation' }).click()
    await expect(rail).toBeHidden()
    await expect(chats.getByRole('button', { name: 'Open navigation' })).toBeVisible()
    await expect(status).toHaveAttribute('aria-expanded', current!)
    await trigger.click()
    await page.keyboard.press('Escape')
    await expect(trigger).toBeFocused()
    await page.keyboard.press('ControlOrMeta+b')
    await expect(trigger).toBeVisible()

    // An active conversation docks the composer at the bottom, unlike a new chat.
    await send(page, 'U1-notes Summarize my notes.')
    await expect(page.getByText('Notes ready.', { exact: false }).first()).toBeVisible()
    await page.setViewportSize({ width: 640, height: 720 })
    await status.click()
    await expect(status).toHaveAttribute('aria-expanded', String(current !== 'true'))
    await expect
      .poll(async () => {
        const editor = await composer(page).boundingBox()
        const control = await trigger.boundingBox()
        const toggle = await status.boundingBox()
        return Boolean(
          editor &&
          control &&
          toggle &&
          editor.y + editor.height <= control.y &&
          control.y === toggle.y &&
          control.height === toggle.height
        )
      })
      .toBe(true)

    await page.setViewportSize({ width: 390, height: 740 })
    await page.locator('[data-slot="portal-compact-nav-toggle"]').click()
    await expect(rail).toBeVisible()
    await page.keyboard.press('Escape')
    await page.setViewportSize({ width: 1170, height: 770 })
    await trigger.click()
    await page.getByRole('button', { name: 'Pin navigation' }).click()
    await expect(rail).toBeVisible()
    await expect(status).toHaveAttribute('aria-expanded', String(current !== 'true'))
  } finally {
    await browser.close()
    sandbox.cleanup()
    await provider.close()
  }
})
