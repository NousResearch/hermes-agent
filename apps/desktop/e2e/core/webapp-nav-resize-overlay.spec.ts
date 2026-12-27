import { expect, type Page, test } from '@playwright/test'

import { seedUiPreferences } from '../ui-preferences-seed'

import { composer, webappLaunchLink, withWebapp } from './harness'

const GUIDANCE = {
  checkIn: 'dismissed',
  firstTimeSplash: 'seen',
  renameSplash: 'not_applicable',
  usageStatsOffer: 'cleared'
} as const

interface StripHitReport {
  hits: Array<{ hitSlot: string | null; isHandle: boolean; offset: number }>
  handleWidth: number
  railEdge: number
  railWidth: number
}

async function probeHandleStrip(page: Page, y: number, rtl: boolean): Promise<StripHitReport> {
  return page.evaluate(
    ({ isRtl, sampleY }) => {
      const rail = document.querySelector<HTMLElement>('[data-slot="global-nav"]')
      const handle = document.querySelector<HTMLElement>('[data-slot="global-nav-resize-handle"]')
      if (!rail || !handle) {
        throw new Error(`Missing rail=${Boolean(rail)} handle=${Boolean(handle)}`)
      }
      const railRect = rail.getBoundingClientRect()
      const handleRect = handle.getBoundingClientRect()
      const railEdge = isRtl ? railRect.left : railRect.right
      const offsets = [-2, -1, 0, 1, 2]
      const hits = offsets.map(offset => {
        const x = isRtl ? railEdge - offset : railEdge + offset
        const hit = document.elementFromPoint(x, sampleY)
        const slotEl = hit instanceof Element ? hit.closest('[data-slot]') : null
        return {
          hitSlot: slotEl?.getAttribute('data-slot') ?? hit?.tagName.toLowerCase() ?? null,
          isHandle: hit === handle || handle.contains(hit),
          offset
        }
      })
      return {
        handleWidth: handleRect.width,
        hits,
        railEdge,
        railWidth: railRect.width
      }
    },
    { isRtl: rtl, sampleY: y }
  )
}

async function assertFullStripHittable(page: Page, y: number, rtl: boolean, label: string): Promise<StripHitReport> {
  const report = await probeHandleStrip(page, y, rtl)
  expect(report.handleWidth, `${label}: 6px handle width`).toBeGreaterThanOrEqual(5)
  for (const sample of report.hits) {
    expect(sample.isHandle, `${label}: offset ${sample.offset}px from trailing edge hit ${sample.hitSlot}`).toBe(true)
  }
  return report
}

async function assertStripBlockedByOverlay(page: Page, y: number, rtl: boolean, label: string): Promise<void> {
  const report = await probeHandleStrip(page, y, rtl)
  for (const sample of report.hits) {
    expect(sample.isHandle, `${label}: offset ${sample.offset}px should be covered, not hit resize handle`).toBe(false)
  }
}

async function waitForRailSettled(page: Page, expectedWidth?: number): Promise<void> {
  await expect
    .poll(async () =>
      page.evaluate(target => {
        const nav = document.querySelector<HTMLElement>('[data-slot="global-nav"]')
        if (!nav) {
          return false
        }
        const styleWidth = Number.parseFloat(nav.style.width)
        const rectWidth = Math.round(nav.getBoundingClientRect().width)
        if (!Number.isFinite(styleWidth) || rectWidth !== Math.round(styleWidth)) {
          return false
        }
        return target === undefined || rectWidth === target
      }, expectedWidth)
    )
    .toBe(true)
}

async function expandRailIfCollapsed(page: Page): Promise<void> {
  const nav = page.locator('[data-slot="global-nav"]')
  if ((await nav.getAttribute('data-collapsed')) === 'true') {
    await page.locator('[data-slot="global-nav-resize-handle"]').click()
    await expect(nav).toHaveAttribute('data-expanded', 'true')
  }
  await waitForRailSettled(page)
}

async function dragFromOuterHalf(page: Page, y: number, deltaTowardEnd: number, rtl: boolean): Promise<void> {
  const report = await probeHandleStrip(page, y, rtl)
  const startX = rtl ? report.railEdge - 2 : report.railEdge + 2
  const endX = rtl ? startX - deltaTowardEnd : startX + deltaTowardEnd
  await page.mouse.move(startX, y)
  await page.mouse.down()
  await page.mouse.move(endX, y, { steps: 6 })
}

async function verifyOuterHalfResizeAndCollapse(page: Page, rtl: boolean, label: string): Promise<void> {
  const nav = page.locator('[data-slot="global-nav"]')
  await expandRailIfCollapsed(page)
  const initial = await assertFullStripHittable(page, 300, rtl, `${label} expanded`)

  // Drag starting strictly on the outer half (+2px over the overlay surface): widen if below 220px,
  // otherwise narrow toward 200px so both widen and narrow drags stay inside the 200..240px clamp.
  const resizeDelta = initial.railWidth < 220 ? 28 : -24
  await dragFromOuterHalf(page, 300, resizeDelta, rtl)
  await page.mouse.up()
  await waitForRailSettled(page)
  if (resizeDelta > 0) {
    await expect.poll(async () => (await nav.boundingBox())?.width ?? 0).toBeGreaterThan(initial.railWidth + 16)
  } else {
    await expect.poll(async () => (await nav.boundingBox())?.width ?? 0).toBeLessThan(initial.railWidth - 16)
  }

  // Drag narrower past the collapse threshold starting on the outer half.
  await dragFromOuterHalf(page, 300, -110, rtl)
  await expect(page.locator('[data-slot="global-nav-drag-pill"]')).toBeVisible()
  await page.mouse.up()
  await expect(nav).toHaveAttribute('data-collapsed', 'true')
  await waitForRailSettled(page, 80)

  // While collapsed (80px) on the overlay, the outer half stays grabbable and click-to-expand works.
  const collapsed = await assertFullStripHittable(page, 300, rtl, `${label} collapsed`)
  const clickX = rtl ? collapsed.railEdge - 2 : collapsed.railEdge + 2
  await page.mouse.click(clickX, 300)
  await expect(nav).toHaveAttribute('data-collapsed', 'false')
  await waitForRailSettled(page)
}

async function verifyRoutineSheetAndDialogAboveHandle(page: Page): Promise<void> {
  await page.evaluate(() => {
    window.location.hash = '#/cron'
  })
  await expect(page.locator('[data-overlay-surface][data-page-surface]')).toBeVisible()
  await assertFullStripHittable(page, 300, false, 'Routines overlay')

  const newRoutine = page.getByRole('button', { exact: true, name: 'New routine' }).first()
  await expect(newRoutine).toBeVisible({ timeout: 20_000 })
  await newRoutine.click()
  const sheetOverlay = page.locator('[data-slot="sheet-overlay"]')
  await expect(sheetOverlay).toBeVisible()

  // Generic Sheet overlay runs at z-50 on both Webapp and Electron; handle must sit beneath it.
  const zOrder = await page.evaluate(() => {
    const handle = document.querySelector<HTMLElement>('[data-slot="global-nav-resize-handle"]')
    const overlay = document.querySelector<HTMLElement>('[data-slot="sheet-overlay"]')
    return {
      handleZ: handle ? Number.parseInt(getComputedStyle(handle).zIndex, 10) : Number.NaN,
      overlayZ: overlay ? Number.parseInt(getComputedStyle(overlay).zIndex, 10) : Number.NaN
    }
  })
  expect(zOrder.handleZ).toBeLessThan(zOrder.overlayZ)
  await assertStripBlockedByOverlay(page, 300, false, 'RoutineSheet overlay')

  await page.keyboard.press('Escape')
  await expect(sheetOverlay).toHaveCount(0)

  // Modal Dialog (New agent on Agents route): z-(--z-modal-backdrop) = 120 must intercept above handle.
  await page.evaluate(() => {
    window.location.hash = '#/profiles'
  })
  await expect(page.locator('[data-overlay-surface][data-page-surface]')).toBeVisible()
  const newAgent = page.getByRole('button', { exact: true, name: 'Create agent' }).first()
  await expect(newAgent).toBeVisible({ timeout: 20_000 })
  await newAgent.click()
  const dialogOverlay = page.locator('[data-slot="dialog-overlay"]')
  await expect(dialogOverlay).toBeVisible()
  await assertStripBlockedByOverlay(page, 300, false, 'New agent dialog')

  await page.keyboard.press('Escape')
  await expect(dialogOverlay).toHaveCount(0)
}

async function verifyPopoversAndMenusAboveHandle(page: Page): Promise<void> {
  await page.evaluate(() => {
    window.location.hash = '#/settings?tab=config:appearance'
  })
  await expect(page.locator('[data-overlay-surface][data-page-surface]')).toBeVisible()

  // Notifications rail popover (Settings moved to a full-page home in #164762):
  // its own z-index (z-50 on Electron, inside z-60 host on Webapp) exceeds handle.
  await page.locator('[data-slot="global-nav"] [data-nav-spot="notifications"]').click()
  const notificationsTray = page.locator('[data-slot="notification-tray"]')
  await expect(notificationsTray).toBeVisible()
  const popoverOrder = await page.evaluate(() => {
    const handle = document.querySelector<HTMLElement>('[data-slot="global-nav-resize-handle"]')
    const menu = document.querySelector<HTMLElement>('[data-slot="notification-tray"]')
    return {
      handleZ: handle ? Number.parseInt(getComputedStyle(handle).zIndex, 10) : Number.NaN,
      menuZ: menu ? Number.parseInt(getComputedStyle(menu).zIndex, 10) : Number.NaN
    }
  })
  expect(popoverOrder.handleZ).toBeLessThan(popoverOrder.menuZ)
  await page.keyboard.press('Escape')
  await expect(notificationsTray).toHaveCount(0)

  // Right-click on a rail item near the trailing edge opens no menu at all (6f413e178dca dropped the
  // rail's "Open in split" menu, dce10cd89eee its fall-through to the app-wide menu and the browser's
  // own), so nothing lands across the seam and the handle beside the button stays grabbable.
  const agentsButton = page.locator('[data-slot="global-nav"] [data-nav-spot="profiles"]')
  const agentsBox = await agentsButton.boundingBox()
  if (!agentsBox) {
    throw new Error('Missing Agents nav button')
  }
  await page.evaluate(() => {
    const state = window as unknown as { __railContextMenu?: { defaultPrevented: boolean } }
    delete state.__railContextMenu
    window.addEventListener(
      'contextmenu',
      event => {
        state.__railContextMenu = { defaultPrevented: event.defaultPrevented }
      },
      { once: true }
    )
  })
  const railY = Math.round(agentsBox.y + agentsBox.height / 2)
  await page.mouse.click(agentsBox.x + agentsBox.width - 4, railY, { button: 'right' })
  const rightClick = await page.evaluate(async () => {
    // Two frames: a menu opened by the right-click would have mounted by now.
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))
    const state = window as unknown as { __railContextMenu?: { defaultPrevented: boolean } }
    return {
      event: state.__railContextMenu ?? null,
      menus: document.querySelectorAll('[role="menu"], [data-slot="context-menu-content"]').length
    }
  })
  expect(rightClick.event, 'right-click reached the rail button').not.toBeNull()
  expect(rightClick.event?.defaultPrevented, 'rail button keeps the browser menu off').toBe(true)
  expect(rightClick.menus, 'right-click on a rail button opens no menu').toBe(0)
  await assertFullStripHittable(page, railY, false, 'Rail right-click')
}

async function verifyShortViewportOverlay(page: Page): Promise<void> {
  // Short viewport (<= 30rem): .portal-rail scrolls (overflow-y: auto); fixed handle stays unclipped.
  await page.setViewportSize({ height: 420, width: 960 })
  await page.evaluate(() => {
    window.location.hash = '#/settings?tab=config:appearance'
  })
  await expect(page.locator('[data-overlay-surface][data-page-surface]')).toBeVisible()
  await assertFullStripHittable(page, 200, false, 'Short viewport Settings')
}

async function verifyMediumSheetAndCompactDrawer(page: Page): Promise<void> {
  // Medium (800px) on Chat: opening the Sessions sheet scrim covers the rail; handle must not poke through.
  await page.setViewportSize({ height: 860, width: 800 })
  await page.evaluate(() => {
    window.location.hash = '#/'
  })
  await expect(composer(page)).toBeVisible()
  await page.locator('[data-slot="global-nav"] [data-nav-spot="chat"]').click()
  await expect(page.locator('[data-narrow-overlay="sessions"]')).toBeVisible()
  await assertStripBlockedByOverlay(page, 300, false, 'Medium Sessions sheet')
  await page.mouse.click(792, 200)
  await expect(page.locator('[data-narrow-overlay="sessions"]')).toHaveCount(0)

  // Compact (< 640px) on Settings: handle is hidden both when drawer is closed and while open.
  await page.setViewportSize({ height: 860, width: 430 })
  await page.evaluate(() => {
    window.location.hash = '#/settings?tab=config:appearance'
  })
  await expect(page.locator('[data-overlay-surface][data-page-surface]')).toBeVisible()
  await expect(page.locator('[data-slot="global-nav-resize-handle"]')).toBeHidden()

  const navToggle = page.locator('[data-slot="overlay-chrome-compact"] [data-slot="compact-nav-toggle"]')
  await expect(navToggle).toBeVisible()
  const back = page.locator('[data-slot="overlay-chrome-compact"]').getByRole('button', { name: 'Back' })
  const heading = page.locator('[data-slot="overlay-main"] .portal-page-header')
  await expect(back).toBeVisible()
  await expect(heading).toBeVisible()
  const [toggleBox, backBox, headerBox] = await Promise.all([navToggle.boundingBox(), back.boundingBox(), heading.boundingBox()])
  expect(toggleBox!.x + toggleBox!.width).toBeLessThanOrEqual(backBox!.x)
  expect(Math.min(toggleBox!.width, toggleBox!.height)).toBeGreaterThanOrEqual(44)
  for (const box of [toggleBox!, backBox!]) {
    expect(box.y + box.height).toBeLessThanOrEqual(headerBox!.y)
  }
  await navToggle.click()
  await expect(page.locator('[data-slot="global-nav"]')).toBeVisible()
  await expect(page.locator('[data-slot="global-nav-resize-handle"]')).toBeHidden()
}

test('global nav resize handle stays grabbable across full 6px width over route overlays without bleeding above sheets, menus, or dialogs', async () => {
  await withWebapp('nav-resize-overlay', async (sandbox, _provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, {
      'hermes-desktop-mode-v1': 'dark',
      'hermes-desktop-tips-enabled-v1': 'false',
      'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE)
    })
    const context = await browser.newContext({
      reducedMotion: 'reduce',
      viewport: { height: 860, width: 1280 }
    })
    try {
      const page = await context.newPage()
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(page.locator('[data-slot="global-nav"]')).toBeVisible()
      // Wait for the boot overlay to finish clearing before sampling pointer hits.
      await expect
        .poll(async () => (await probeHandleStrip(page, 300, false)).hits.every(sample => sample.isHandle), {
          timeout: 30_000
        })
        .toBe(true)

      // Chat baseline: full 6px strip hittable.
      await assertFullStripHittable(page, 300, false, 'Chat baseline')

      // Settings overlay (LTR): full 6px hit-test + outer-half drag resize/collapse/expand.
      await page.evaluate(() => {
        window.location.hash = '#/settings?tab=config:appearance'
      })
      await expect(page.locator('[data-overlay-surface][data-page-surface]')).toBeVisible()
      await verifyOuterHalfResizeAndCollapse(page, false, 'Settings LTR')

      // Settings overlay (RTL): full 6px hit-test + outer-half drag resize/collapse/expand.
      await page.evaluate(() => {
        document.documentElement.setAttribute('dir', 'rtl')
      })
      await verifyOuterHalfResizeAndCollapse(page, true, 'Settings RTL')
      await page.evaluate(() => {
        document.documentElement.setAttribute('dir', 'ltr')
      })

      await verifyRoutineSheetAndDialogAboveHandle(page)
      await verifyPopoversAndMenusAboveHandle(page)
      await verifyShortViewportOverlay(page)
      await verifyMediumSheetAndCompactDrawer(page)
    } finally {
      await context.close()
    }
  })
})

test('global nav resize handle opts out of browser touch gestures so a finger drag reaches collapse instead of pointercancel', async () => {
  await withWebapp('nav-resize-touch-action', async (sandbox, _provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, {
      'hermes-desktop-mode-v1': 'dark',
      'hermes-desktop-tips-enabled-v1': 'false',
      'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE)
    })
    const context = await browser.newContext({
      reducedMotion: 'reduce',
      viewport: { height: 860, width: 1280 }
    })
    try {
      const page = await context.newPage()
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(page.locator('[data-slot="global-nav-resize-handle"]')).toBeVisible()
      // Without `touch-action: none` the browser claims a moving finger as a scroll gesture and
      // fires pointercancel mid-drag, so resize/collapse dies a few pixels in on touch devices.
      // Mouse drags never scroll from the strip, which is why this went unnoticed on desktop.
      const touchAction = await page.evaluate(() => {
        const el = document.querySelector('[data-slot="global-nav-resize-handle"]')
        return el ? getComputedStyle(el).touchAction : 'missing'
      })
      expect(touchAction).toBe('none')
    } finally {
      await context.close()
    }
  })
})
