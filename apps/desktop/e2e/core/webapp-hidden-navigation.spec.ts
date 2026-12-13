import { appendFileSync } from 'node:fs'

import { chromium, expect, type Page, test } from '@playwright/test'

import { DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import { composer, createCoreSandbox, freePort, send, webappLaunchLink, writeProviderHome } from './harness'
import { startScriptedProvider } from './provider'

async function dragRail(page: Page, delta: number) {
  const handle = page.locator('[data-slot="global-nav-resize-handle"]')
  const bounds = await handle.boundingBox()
  if (!bounds) {
    throw new Error('The navigation divider is missing')
  }
  const x = bounds.x + bounds.width / 2
  const y = bounds.y + bounds.height / 2
  await page.mouse.move(x, y)
  await page.mouse.down()
  await page.mouse.move(x + delta, y, { steps: 12 })
  await page.mouse.up()
}

async function checkRailWidths(page: Page) {
  const rail = page.locator('[data-slot="global-nav"]')
  const trigger = page.locator('[data-slot="navigation-toggle"]')
  const settings = rail.locator('[data-slot="global-nav-settings"] .portal-nav-row-icon')
  const width = async () => (await rail.boundingBox())?.width
  const editor = composer(page)
  await editor.fill('Next draft')

  for (const [delta, expected] of [
    [-120, 80],
    [138, 218]
  ]) {
    await dragRail(page, delta)
    await expect.poll(width).toBe(expected)
    const box = await trigger.boundingBox()
    const icon = await settings.boundingBox()
    expect(box!.x + box!.width / 2).toBeCloseTo(icon!.x + icon!.width / 2, 0)
    await expect(trigger).toHaveAccessibleName('Hide navigation')
    await trigger.click()
    await expect(rail).toBeHidden()
    await expect(trigger).toHaveAccessibleName('Show navigation')
    await expect.poll(() => trigger.boundingBox()).toEqual(box)
    await trigger.press('Enter')
    await expect.poll(width).toBe(expected)
    await expect(trigger).toBeFocused()
    await expect(editor).toContainText('Next draft')
  }
  await editor.fill('')
}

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
    const trigger = page.locator('[data-slot="navigation-toggle"]')
    const chats = page.locator('.portal-sidebar')
    await trigger.click({ trial: true })
    await expect(status).toHaveAttribute('aria-expanded', 'true')
    await checkRailWidths(page)
    await trigger.click()
    await expect(rail).toBeHidden()
    await expect(chats).toBeVisible()
    await expect(status).toHaveAttribute('aria-expanded', 'true')
    await page.keyboard.press('ControlOrMeta+b')
    await expect(chats).toBeHidden()
    await expect(trigger).toBeVisible()

    // An active conversation docks the composer at the bottom, unlike a new chat.
    await send(page, 'U1-notes Summarize my notes.')
    await expect(page.getByText('Notes ready.', { exact: false }).first()).toBeVisible()
    await page.setViewportSize({ width: 640, height: 720 })
    const anchor = await trigger.boundingBox()
    const frame = page.locator('[data-slot="layout-cover"]')
    const height = (await frame.boundingBox())!.height
    await status.click()
    await expect.poll(() => trigger.boundingBox()).toEqual(anchor)
    await expect.poll(async () => (await frame.boundingBox())?.height).toBeGreaterThan(height)
    await expect(status).toHaveAttribute('aria-expanded', 'false')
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
    await expect(trigger).toBeHidden()
    await page.locator('[data-slot="portal-compact-nav-toggle"]').click()
    await expect(rail).toBeVisible()
    await page.keyboard.press('Escape')
    await page.setViewportSize({ width: 1170, height: 770 })
    await trigger.click()
    await expect.poll(async () => (await rail.boundingBox())?.width).toBe(218)
    await expect(rail).toBeVisible()
    await expect(status).toHaveAttribute('aria-expanded', 'false')
  } finally {
    await browser.close()
    sandbox.cleanup()
    await provider.close()
  }
})
