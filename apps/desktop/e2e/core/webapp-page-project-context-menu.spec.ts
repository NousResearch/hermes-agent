/**
 * HADESK-331 / #163615: Real built-Webapp Chromium coverage for Portal full-page
 * window-fallback menus (omitting dead "Toggle tabs"), Portal sidebar project-row
 * right-click menus (matching the row's ⋯ actions instead of falling through to
 * the zone/shell menu), and Classic tab-strip context-menu preservation.
 */

import { expect, type Page, test } from '@playwright/test'

import { DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import { composer, webappLaunchLink, withWebapp } from './harness'

// The shortcut follows the label with no space ("Hide tabsCtrl+Alt+T"), so the match ends at the label.
const TAB_TOGGLE_RE = /\b(toggle|show|hide)\s+tabs/i

async function dismissContextMenu(page: Page) {
  await page.keyboard.press('Escape')
  await expect(page.getByRole('menu')).toHaveCount(0, { timeout: 10_000 })
}

async function rightClickAndReadMenu(
  page: Page,
  target: ReturnType<Page['locator']>,
  position?: { x: number; y: number }
): Promise<string[]> {
  await expect(target).toBeVisible({ timeout: 30_000 })
  await target.click({ button: 'right', ...(position ? { position } : {}) })

  const menu = page.getByRole('menu').last()
  await expect(menu).toBeVisible({ timeout: 10_000 })

  const rows = menu.getByRole('menuitem')
  await expect(rows.first()).toBeVisible({ timeout: 10_000 })

  return menu.evaluate(node =>
    [...node.querySelectorAll<HTMLElement>('[role="menuitem"]')].map(el =>
      (el.textContent ?? '').replace(/\s+/g, ' ').trim()
    )
  )
}

async function verifyPortalOverlayPage(page: Page, navLabel: string) {
  await page.locator('[data-slot="global-nav"]').getByRole('button', { name: navLabel, exact: true }).click()

  const surface = page.locator('[data-overlay-surface]').first()
  await expect(surface).toBeVisible({ timeout: 30_000 })
  const box = await surface.boundingBox()
  expect(box).not.toBeNull()

  const items = await rightClickAndReadMenu(page, surface, {
    x: Math.floor(box!.width * 0.72),
    y: Math.floor(box!.height * 0.55)
  })

  expect(items.some(label => /^Settings/i.test(label))).toBe(true)
  expect(items.filter(label => TAB_TOGGLE_RE.test(label))).toEqual([])
  await dismissContextMenu(page)
}

async function verifyPortalWorkspacePage(page: Page, navLabel: string) {
  await page.locator('[data-slot="global-nav"]').getByRole('button', { name: navLabel, exact: true }).click()

  const zoneBody = page.locator('[data-tree-group][data-zone-page] [data-zone-body] > div').first()
  await expect(zoneBody).toBeVisible({ timeout: 30_000 })
  const bodyBox = await zoneBody.boundingBox()
  expect(bodyBox).not.toBeNull()

  const bodyItems = await rightClickAndReadMenu(page, zoneBody, {
    x: Math.floor(bodyBox!.width * 0.72),
    y: Math.floor(bodyBox!.height * 0.55)
  })

  expect(bodyItems.some(label => /^Settings/i.test(label))).toBe(true)
  expect(bodyItems.filter(label => TAB_TOGGLE_RE.test(label))).toEqual([])
  await dismissContextMenu(page)

  // Bare shell chrome outside `[data-zone-body]` (empty middle gap of the left nav rail)
  // opens `AppContextMenu` -> `ShellMenuItems`: it must also omit "Toggle tabs" on full pages.
  const nav = page.locator('[data-slot="global-nav"]').first()
  await expect(nav).toBeVisible({ timeout: 15_000 })
  const navBox = await nav.boundingBox()
  expect(navBox).not.toBeNull()

  const railItems = await rightClickAndReadMenu(page, nav, {
    x: Math.floor(navBox!.width / 2),
    y: Math.floor(navBox!.height * 0.65)
  })

  expect(railItems.some(label => /^Settings/i.test(label))).toBe(true)
  expect(railItems.filter(label => TAB_TOGGLE_RE.test(label))).toEqual([])
  await dismissContextMenu(page)
}

async function verifyPortalProjectRowContextMenu(page: Page) {
  await page.locator('[data-slot="global-nav"]').getByRole('button', { name: 'Chats', exact: true }).click()
  await expect(composer(page)).toBeVisible({ timeout: 60_000 })

  // On Portal Chat home (only fixed stripless zones), bare nav rail chrome also omits "Toggle tabs".
  const nav = page.locator('[data-slot="global-nav"]').first()
  const navBox = await nav.boundingBox()
  expect(navBox).not.toBeNull()
  const railItems = await rightClickAndReadMenu(page, nav, {
    x: Math.floor(navBox!.width / 2),
    y: Math.floor(navBox!.height * 0.65)
  })
  expect(railItems.filter(label => TAB_TOGGLE_RE.test(label))).toEqual([])
  await dismissContextMenu(page)

  const agentHeading = page.locator('[data-slot="agent-heading"]').first()
  await expect(agentHeading).toBeVisible({ timeout: 30_000 })
  await agentHeading.click({ button: 'right' })
  await page.getByRole('menuitem', { name: 'New project', exact: true }).click()

  const dialog = page.locator('[data-slot="portal-create-project-dialog"]')
  await expect(dialog).toBeVisible({ timeout: 15_000 })
  await dialog.getByRole('textbox').fill('Orbit Launch')
  await dialog.getByRole('button', { name: 'Create project', exact: true }).click()
  await expect(dialog).toHaveCount(0, { timeout: 15_000 })

  const projectItem = page.locator('[data-slot="portal-project-item"]', { hasText: 'Orbit Launch' }).first()
  const items = await rightClickAndReadMenu(page, projectItem)

  expect(items).toContain('New chat')
  expect(items).toContain('Attach folder…')
  expect(items).toContain('Appearance')
  expect(items).toContain('Rename…')
  expect(items).toContain('Delete project')
  expect(items.filter(label => TAB_TOGGLE_RE.test(label))).toEqual([])
  expect(items.some(label => /^(reload|minimize|hide chats)/i.test(label))).toBe(false)

  await page.getByRole('menuitem', { name: 'Rename…', exact: true }).click()

  const renameInput = page.getByRole('textbox', { name: 'Rename Orbit Launch' })
  await expect(renameInput).toBeVisible({ timeout: 10_000 })
  await expect(renameInput).toBeFocused({ timeout: 10_000 })
  await renameInput.fill('Orbit Shipped')
  await renameInput.press('Enter')

  await expect(page.locator('[data-slot="portal-project-item"]', { hasText: 'Orbit Shipped' })).toBeVisible({
    timeout: 15_000
  })
}

async function verifyClassicTabStripMenuPreserved(page: Page, origin: string) {
  await page.goto(`${origin}/?shell=classic#/`)
  await expect(page.locator('html')).not.toHaveAttribute('data-shell', 'portal', { timeout: 60_000 })
  await expect(composer(page)).toBeVisible({ timeout: 60_000 })

  const readZoneMenu = async (zoneBody: ReturnType<Page['locator']>, y: number) => {
    await expect(zoneBody).toBeVisible({ timeout: 15_000 })
    const box = await zoneBody.boundingBox()
    expect(box).not.toBeNull()

    return rightClickAndReadMenu(page, zoneBody, { x: Math.floor(box!.width * 0.72), y: Math.floor(box!.height * y) })
  }

  // A lone chat's tab row never hides (it is the last way to reach the chat), so nothing is offered.
  const chatZoneBody = page.locator('[data-zone-body] > div').filter({ has: composer(page) }).first()
  expect((await readZoneMenu(chatZoneBody, 0.25)).filter(label => TAB_TOGGLE_RE.test(label))).toEqual([])
  await dismissContextMenu(page)

  // The sidebar's zone holds two tabs, Sessions and Bots.
  const sidebarZone = page.locator('[data-tree-group]').filter({ has: page.getByRole('tab', { name: 'Bots' }) })
  const sidebarItems = await readZoneMenu(sidebarZone.locator('[data-zone-body] > div').first(), 0.75)
  expect(sidebarItems.some(label => /^(show|hide)\s+tabs/i.test(label))).toBe(true)
  await dismissContextMenu(page)

  // Bare shell fallback menu in Classic (e.g. Settings overlay) still keeps "Toggle tabs".
  await page.goto(`${origin}/?shell=classic#/settings`)
  const surface = page.locator('[data-overlay-surface]').first()
  await expect(surface).toBeVisible({ timeout: 30_000 })
  const surfaceBox = await surface.boundingBox()
  expect(surfaceBox).not.toBeNull()

  const shellItems = await rightClickAndReadMenu(page, surface, {
    x: Math.floor(surfaceBox!.width * 0.72),
    y: Math.floor(surfaceBox!.height * 0.55)
  })

  expect(shellItems.some(label => /^Toggle tabs/i.test(label))).toBe(true)
  await dismissContextMenu(page)
}

test('HADESK-331: Portal full pages omit Toggle tabs, project rows open project menu, Classic keeps tab toggle', async () => {
  await withWebapp('page-project-context-menu', async (sandbox, _provider, browser) => {
    seedUiPreferences(
      sandbox.hermesHome,
      {
        ...DISCOVERY_SPLASHES_SEEN,
        'hermes.desktop.guidance.v1': JSON.stringify({
          firstTimeSplash: 'seen',
          renameSplash: 'not_applicable',
          usageStatsOffer: 'cleared'
        })
      },
      { overwrite: true }
    )

    const context = await browser.newContext({
      colorScheme: 'dark',
      reducedMotion: 'reduce',
      viewport: { width: 1280, height: 860 }
    })

    await context.addInitScript(() => {
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    })

    try {
      const page = await context.newPage()
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(page.locator('html')).toHaveAttribute('data-shell', 'portal', { timeout: 60_000 })

      const origin = new URL(page.url()).origin

      await verifyPortalOverlayPage(page, 'Agents')
      await verifyPortalOverlayPage(page, 'Routines')
      await verifyPortalOverlayPage(page, 'Settings')
      await verifyPortalWorkspacePage(page, 'Connections')
      await verifyPortalWorkspacePage(page, 'Hermes Market')
      await verifyPortalWorkspacePage(page, 'Library')
      await verifyPortalProjectRowContextMenu(page)
      await verifyClassicTabStripMenuPreserved(page, origin)
    } finally {
      await context.close()
    }
  })
})
