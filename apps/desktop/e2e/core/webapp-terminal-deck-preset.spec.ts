import { expect, type Page, test } from '@playwright/test'

import { DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import { composer, webappLaunchLink, withWebapp } from './harness'

interface PaneRect {
  bottom: number
  height: number
  left: number
  right: number
  top: number
  width: number
}

interface DeckGeometry {
  overview: null | PaneRect
  sessions: null | PaneRect
  terminal: null | PaneRect
  workspace: null | PaneRect
}

async function readDeckGeometry(page: Page): Promise<DeckGeometry> {
  return page.evaluate(() => {
    const findZone = (pane: string): HTMLElement | null => {
      const portalZone = document.querySelector<HTMLElement>(
        `[data-tree-group][data-zone-pane="${pane}"]:not([data-pane-host])`
      )

      if (portalZone) {
        return portalZone
      }

      const tab = document.querySelector<HTMLElement>(`[data-tree-tab="${pane}"]`)

      return tab?.closest<HTMLElement>('[data-tree-group]:not([data-pane-host])') ?? null
    }

    const measure = (pane: string): null | PaneRect => {
      const el = findZone(pane)

      if (!el) {
        return null
      }

      const rect = el.getBoundingClientRect()

      if (rect.width <= 0 || rect.height <= 0) {
        return null
      }

      return {
        bottom: Math.round(rect.bottom),
        height: Math.round(rect.height),
        left: Math.round(rect.left),
        right: Math.round(rect.right),
        top: Math.round(rect.top),
        width: Math.round(rect.width)
      }
    }

    return {
      overview: measure('portal-overview'),
      sessions: measure('sessions'),
      terminal: measure('terminal'),
      workspace: measure('workspace')
    }
  })
}

async function readPortalLayoutSnapshot(page: Page): Promise<{ activePreset: null | string; sessionsPanes: string[] }> {
  return page.evaluate(() => {
    const activePreset = window.localStorage.getItem('hermes.desktop.layoutPreset.active.portal')
    const rawTree = window.localStorage.getItem('hermes.desktop.layoutTree.v2.portal')
    const sessionsPanes: string[] = []

    const walk = (node: unknown) => {
      if (!node || typeof node !== 'object') {
        return
      }

      const record = node as { children?: unknown[]; panes?: unknown[]; type?: string }

      if (record.type === 'group' && Array.isArray(record.panes) && record.panes.includes('sessions')) {
        sessionsPanes.push(...record.panes.filter((p): p is string => typeof p === 'string'))

        return
      }

      if (record.type === 'split' && Array.isArray(record.children)) {
        record.children.forEach(walk)
      }
    }

    if (rawTree) {
      try {
        walk(JSON.parse(rawTree))
      } catch {
        return { activePreset, sessionsPanes }
      }
    }

    return { activePreset, sessionsPanes }
  })
}

async function selectTerminalDeckAndFinish(page: Page): Promise<void> {
  const editCard = page.locator('[data-slot="layout-edit-card"]')
  await expect(editCard).toBeVisible({ timeout: 15_000 })
  await editCard.getByRole('button', { exact: true, name: 'Terminal deck' }).click()
  await editCard.getByRole('button', { exact: true, name: 'Done' }).click()
  await expect(editCard).toHaveCount(0)
}

async function assertTerminalOpenAtBottom(page: Page, label: string): Promise<DeckGeometry> {
  await expect
    .poll(
      async () => {
        const g = await readDeckGeometry(page)

        return Boolean(
          g.workspace &&
            g.terminal &&
            g.terminal.height >= 80 &&
            g.terminal.top >= g.workspace.bottom - 4 &&
            g.terminal.width >= g.workspace.width
        )
      },
      { message: `${label}: expected open full-width terminal below workspace`, timeout: 15_000 }
    )
    .toBe(true)

  return readDeckGeometry(page)
}

async function verifyPortalTerminalDeck(page: Page): Promise<void> {
  await page.getByRole('button', { exact: true, name: 'View' }).click()
  await page.getByRole('menuitem', { exact: true, name: 'Layout editor' }).click()
  await selectTerminalDeckAndFinish(page)

  await assertTerminalOpenAtBottom(page, 'Portal after Done')

  const afterDoneSnapshot = await readPortalLayoutSnapshot(page)
  expect(afterDoneSnapshot.activePreset).toBe('terminal-deck')
  expect(afterDoneSnapshot.sessionsPanes).not.toContain('portal-overview')

  await page.keyboard.press('Control+Backquote')
  await expect
    .poll(
      async () => {
        const g = await readDeckGeometry(page)

        return Boolean(
          g.workspace &&
            g.terminal &&
            g.terminal.height >= 20 &&
            g.terminal.height <= 48 &&
            g.terminal.top >= g.workspace.bottom - 4
        )
      },
      { message: 'Portal Ctrl+` close should keep a visible bottom restore rail', timeout: 10_000 }
    )
    .toBe(true)

  await page.keyboard.press('Control+Backquote')
  await assertTerminalOpenAtBottom(page, 'Portal after Ctrl+` reopen')
  expect((await readPortalLayoutSnapshot(page)).activePreset).toBe('terminal-deck')

  const rightToggle = page.locator('[data-slot="portal-side-panel-toggle"]')
  await expect(rightToggle).toHaveAttribute('aria-pressed', 'false')
  await rightToggle.click()

  await expect
    .poll(
      async () => {
        const g = await readDeckGeometry(page)

        return Boolean(
          g.workspace &&
            g.overview &&
            g.terminal &&
            g.overview.width >= 150 &&
            g.overview.left >= g.workspace.right - 4 &&
            g.terminal.height >= 80 &&
            g.terminal.top >= g.workspace.bottom - 4 &&
            g.terminal.top >= g.overview.bottom - 4
        )
      },
      { message: 'Opening right sidebar must keep Terminal in the bottom deck', timeout: 15_000 }
    )
    .toBe(true)
  expect((await readPortalLayoutSnapshot(page)).activePreset).toBe('terminal-deck')

  await rightToggle.click()
  await expect.poll(async () => (await readDeckGeometry(page)).overview, { timeout: 10_000 }).toBeNull()
  await assertTerminalOpenAtBottom(page, 'Portal after closing right sidebar')
}

async function verifyClassicTerminalDeck(page: Page): Promise<void> {
  const origin = new URL(page.url()).origin
  await page.goto(`${origin}/?shell=classic#/`)
  await expect(composer(page)).toBeVisible({ timeout: 60_000 })
  await expect
    .poll(async () => page.evaluate(() => document.documentElement.getAttribute('data-shell')))
    .not.toBe('portal')

  await page.getByRole('button', { exact: true, name: 'Layout editor' }).click()
  await selectTerminalDeckAndFinish(page)
  await assertTerminalOpenAtBottom(page, 'Classic after Done')
}

test('Terminal deck opens and preserves the bottom terminal in Redesigned UI and Classic (HADESK-461)', async () => {
  await withWebapp('terminal-deck-preset', async (sandbox, _provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, {
      ...DISCOVERY_SPLASHES_SEEN,
      'hermes-desktop-mode-v1': 'dark',
      'hermes-desktop-tips-enabled-v1': 'false',
      'hermes.desktop.agentShell.v1': 'true',
      'hermes.desktop.interfaceMode.v1': 'advanced'
    })

    const context = await browser.newContext({
      reducedMotion: 'reduce',
      viewport: { height: 860, width: 1280 }
    })

    try {
      const page = await context.newPage()
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect
        .poll(async () => page.evaluate(() => document.documentElement.getAttribute('data-shell')))
        .toBe('portal')

      await verifyPortalTerminalDeck(page)
      await verifyClassicTerminalDeck(page)
    } finally {
      await context.close()
    }
  })
})
