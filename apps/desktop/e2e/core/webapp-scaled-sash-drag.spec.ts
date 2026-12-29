import { expect, type Page, test } from '@playwright/test'

import { seedUiPreferences } from '../ui-preferences-seed'

import { composer, webappLaunchLink, withWebapp } from './harness'

const GUIDANCE = {
  checkIn: 'dismissed',
  firstTimeSplash: 'seen',
  renameSplash: 'not_applicable',
  usageStatsOffer: 'cleared'
} as const

interface RowSnapshot {
  containerWidth: number
  devToolWidth: string
  innerWidth: number
  overview: { left: number; right: number; width: number }
  overviewSash: { height: number; width: number; x: number; y: number }
  scale: number
  sessions: { left: number; right: number; width: number }
  sessionsSash: { height: number; width: number; x: number; y: number } | null
  sidebarVar: string
  supportsWorkspaceAnchor: boolean
  toastRegion: { left: number; right: number; width: number } | null
  workspace: { left: number; right: number; width: number }
  workspaceAnchorName: string
  workspaceLeftVar: string
  workspaceRightVar: string
}

async function settleFrames(page: Page): Promise<void> {
  await page.evaluate(
    () =>
      new Promise<void>(resolve => {
        window.requestAnimationFrame(() => window.requestAnimationFrame(() => resolve()))
      })
  )
}

async function setUiScale(page: Page, percent: number): Promise<void> {
  await page.evaluate(value => {
    const win = window as unknown as { hermesDesktop?: { zoom?: { setPercent?: (n: number) => void } } }
    const setPercent = win.hermesDesktop?.zoom?.setPercent

    if (typeof setPercent !== 'function') {
      throw new Error('Missing window.hermesDesktop.zoom.setPercent bridge')
    }

    setPercent(value)
  }, percent)
  await settleFrames(page)
}

async function readRow(page: Page): Promise<RowSnapshot> {
  return page.evaluate(() => {
    const root = window.document.documentElement
    const split = window.document.querySelector<HTMLElement>('[data-tree-split]')
    const workspaceAnchor = window.document.querySelector<HTMLElement>('[data-session-anchor="workspace"]')
    const overviewRegion = window.document.querySelector<HTMLElement>('[aria-label="Overview"]')
    const sessionsSidebar = window.document.querySelector<HTMLElement>('.portal-sidebar')

    if (!split || !workspaceAnchor || !overviewRegion || !sessionsSidebar) {
      throw new Error(
        `Missing pane DOM: split=${Boolean(split)} workspace=${Boolean(workspaceAnchor)} overview=${Boolean(overviewRegion)} sessions=${Boolean(sessionsSidebar)}`
      )
    }

    const trackOf = (el: HTMLElement) => {
      let cur: HTMLElement | null = el

      while (cur && cur.parentElement !== split) {
        cur = cur.parentElement
      }

      if (!cur) {
        throw new Error('Could not find split track wrapper')
      }

      return cur
    }

    const sessionsTrack = trackOf(sessionsSidebar)
    const workspaceTrack = trackOf(workspaceAnchor)
    const overviewTrack = trackOf(overviewRegion)
    const overviewSashEl = overviewTrack.querySelector<HTMLElement>(':scope > [role="separator"]')
    const sessionsSashEl = workspaceTrack.querySelector<HTMLElement>(':scope > [role="separator"]')

    if (!overviewSashEl) {
      throw new Error('Missing overview sash separator')
    }

    const box = (el: HTMLElement) => {
      const r = el.getBoundingClientRect()

      return { left: r.left, right: r.right, width: r.width }
    }

    const sashBox = (el: HTMLElement) => {
      const r = el.getBoundingClientRect()

      return { height: r.height, width: r.width, x: r.x, y: r.y }
    }

    const scale =
      ('currentCSSZoom' in split && typeof (split as { currentCSSZoom?: number }).currentCSSZoom === 'number'
        ? (split as { currentCSSZoom?: number }).currentCSSZoom!
        : Number(root.style.getPropertyValue('--browser-ui-scale'))) || 1

    const supportsWorkspaceAnchor =
      typeof CSS !== 'undefined' &&
      typeof CSS.supports === 'function' &&
      CSS.supports('right', 'anchor(--a right, 0px)') &&
      CSS.supports('width', 'anchor-size(--a width, 0px)')
    const toastRegionEl = window.document.querySelector<HTMLElement>('.hermes-toast-region')

    return {
      containerWidth: split.getBoundingClientRect().width,
      devToolWidth: root.style.getPropertyValue('--developer-tool-panel-width').trim(),
      innerWidth: window.innerWidth,
      overview: box(overviewTrack),
      overviewSash: sashBox(overviewSashEl),
      scale,
      sessions: box(sessionsTrack),
      sessionsSash: sessionsSashEl ? sashBox(sessionsSashEl) : null,
      sidebarVar: root.style.getPropertyValue('--portal-sidebar-width').trim(),
      supportsWorkspaceAnchor,
      toastRegion: toastRegionEl ? box(toastRegionEl) : null,
      workspace: box(workspaceTrack),
      workspaceAnchorName: getComputedStyle(workspaceAnchor).getPropertyValue('anchor-name').trim(),
      workspaceLeftVar: root.style.getPropertyValue('--workspace-left').trim(),
      workspaceRightVar: root.style.getPropertyValue('--workspace-right').trim()
    }
  })
}

async function waitForOverviewVisible(page: Page): Promise<void> {
  const overview = page.getByRole('region', { name: 'Overview' })

  if (!(await overview.isVisible())) {
    const toggle = page.locator('[data-slot="portal-side-panel-toggle"]').first()
    await expect(toggle).toBeVisible({ timeout: 30_000 })
    await toggle.click()
  }

  await expect(overview).toBeVisible({ timeout: 30_000 })
  await settleFrames(page)
}

test('main-window pane dividers track the pointer 1:1 without snapping across Webapp UI scales', async () => {
  await withWebapp('scaled-sash-drag', async (sandbox, _provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, {
      'hermes-desktop-mode-v1': 'dark',
      'hermes-desktop-tips-enabled-v1': 'false',
      'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE)
    })

    const context = await browser.newContext({ viewport: { height: 860, width: 1680 } })

    try {
      const page = await context.newPage()
      await context.addInitScript(guidance => {
        window.localStorage.setItem('hermes.desktop.guidance.v1', guidance)
      }, JSON.stringify(GUIDANCE))

      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(page.locator('.onboarding-v2')).toHaveCount(0, { timeout: 30_000 })
      await waitForOverviewVisible(page)

      for (const percent of [125, 110, 80, 90, 100]) {
        await setUiScale(page, percent)
        const initial = await readRow(page)
        expect(initial.scale).toBeCloseTo(percent / 100, 3)
        const dragY = initial.overviewSash.y + Math.min(240, initial.overviewSash.height / 2)
        const startX = initial.overviewSash.x + 2

        // 1. Widen Overview by dragging left (-60 screen px).
        await page.mouse.move(startX, dragY)
        await page.mouse.down()
        await page.mouse.move(startX - 60, dragY, { steps: 6 })
        await settleFrames(page)
        const midWiden = await readRow(page)

        // Mid-drag tracks the pointer 1:1 and leaves no dead gap between tracks.
        expect(Math.abs(midWiden.overview.width - (initial.overview.width + 60))).toBeLessThanOrEqual(3)
        expect(Math.abs(midWiden.overview.left - midWiden.workspace.right)).toBeLessThanOrEqual(2)
        expect(
          Math.abs(midWiden.sessions.width + midWiden.workspace.width + midWiden.overview.width - midWiden.containerWidth)
        ).toBeLessThanOrEqual(3)

        await page.mouse.up()
        await settleFrames(page)
        const afterWiden = await readRow(page)

        // Release settles at the exact mid-drag width with zero snap/jump.
        expect(Math.abs(afterWiden.overview.width - midWiden.overview.width)).toBeLessThanOrEqual(3)
        expect(Math.abs(afterWiden.overview.width - (initial.overview.width + 60))).toBeLessThanOrEqual(3)

        // 2. Shrink Overview by dragging right (+40 screen px).
        const shrinkStartX = afterWiden.overviewSash.x + 2
        await page.mouse.move(shrinkStartX, dragY)
        await page.mouse.down()
        await page.mouse.move(shrinkStartX + 40, dragY, { steps: 6 })
        await settleFrames(page)
        const midShrink = await readRow(page)

        expect(Math.abs(midShrink.overview.width - (afterWiden.overview.width - 40))).toBeLessThanOrEqual(3)

        await page.mouse.up()
        await settleFrames(page)
        const afterShrink = await readRow(page)

        expect(Math.abs(afterShrink.overview.width - midShrink.overview.width)).toBeLessThanOrEqual(3)
        expect(afterShrink.overview.width).toBeLessThan(afterWiden.overview.width - 30)

        // 3. Where CSS anchor positioning is supported, the workspace tracks its own
        // anchor without writing --workspace-left/right to :root. Otherwise assert the
        // fallback root vars stay in layout CSS px rather than screen px.
        if (afterShrink.supportsWorkspaceAnchor) {
          expect(afterShrink.workspaceAnchorName).toContain('--portal-workspace')
          expect(afterShrink.workspaceLeftVar).toBe('')
          expect(afterShrink.workspaceRightVar).toBe('')

          if (afterShrink.toastRegion) {
            expect(afterShrink.toastRegion.right).toBeLessThanOrEqual(afterShrink.workspace.right + 2)
          }
        } else {
          const expectedLeft = Math.round(afterShrink.workspace.left / afterShrink.scale)
          const expectedRight = Math.round((afterShrink.innerWidth - afterShrink.workspace.right) / afterShrink.scale)
          expect(Math.abs(Number.parseFloat(afterShrink.workspaceLeftVar) - expectedLeft)).toBeLessThanOrEqual(2)
          expect(Math.abs(Number.parseFloat(afterShrink.workspaceRightVar) - expectedRight)).toBeLessThanOrEqual(2)
        }

        // 4. Double-clicking the sash resets --developer-tool-panel-width back to default.
        await page.mouse.dblclick(afterShrink.overviewSash.x + 2, dragY)
        await settleFrames(page)
        const afterReset = await readRow(page)

        expect(afterReset.devToolWidth).toBe('')
        expect(Math.abs(afterReset.overview.width - initial.overview.width)).toBeLessThanOrEqual(3)
      }

      // 5. Left chat sidebar sash also tracks 1:1 at 125% scale and resets on double-click.
      await setUiScale(page, 125)
      const beforeSidebar = await readRow(page)
      expect(beforeSidebar.scale).toBeCloseTo(1.25, 3)
      expect(beforeSidebar.sessionsSash).not.toBeNull()
      const sideX = beforeSidebar.sessionsSash!.x + 2
      const sideY = beforeSidebar.sessionsSash!.y + Math.min(240, beforeSidebar.sessionsSash!.height / 2)

      await page.mouse.move(sideX, sideY)
      await page.mouse.down()
      await page.mouse.move(sideX - 40, sideY, { steps: 5 })
      await settleFrames(page)
      const midSide = await readRow(page)
      await page.mouse.up()
      await settleFrames(page)
      const afterSide = await readRow(page)

      expect(Math.abs(midSide.sessions.width - (beforeSidebar.sessions.width - 40))).toBeLessThanOrEqual(3)
      expect(Math.abs(afterSide.sessions.width - midSide.sessions.width)).toBeLessThanOrEqual(3)

      await page.mouse.dblclick(afterSide.sessionsSash!.x + 2, sideY)
      await settleFrames(page)
      const resetSide = await readRow(page)

      expect(resetSide.sidebarVar).toBe('')
      expect(Math.abs(resetSide.sessions.width - beforeSidebar.sessions.width)).toBeLessThanOrEqual(3)
    } finally {
      await context.close()
    }
  })
})
