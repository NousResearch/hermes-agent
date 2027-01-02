import { expect, type Page, test } from '@playwright/test'

import { seedUiPreferences } from '../ui-preferences-seed'

import { composer, webappLaunchLink, withWebapp } from './harness'

const GUIDANCE = {
  checkIn: 'dismissed',
  firstTimeSplash: 'seen',
  renameSplash: 'not_applicable',
  usageStatsOffer: 'cleared'
} as const

interface Box {
  height: number
  width: number
  x: number
  y: number
}

interface PillGeometry {
  pill: Box
  pointerEvents: string
  rail: Box
  text: string
}

async function readPillGeometry(page: Page): Promise<PillGeometry> {
  return page.evaluate(() => {
    const rail = document.querySelector<HTMLElement>('[data-slot="global-nav"]')
    const pill = document.querySelector<HTMLElement>('[data-slot="global-nav-drag-pill"]')
    if (!rail || !pill) {
      throw new Error(`Missing rail=${Boolean(rail)} pill=${Boolean(pill)}`)
    }
    const r = rail.getBoundingClientRect()
    const p = pill.getBoundingClientRect()
    const style = getComputedStyle(pill)
    return {
      pill: { height: p.height, width: p.width, x: p.x, y: p.y },
      pointerEvents: style.pointerEvents,
      rail: { height: r.height, width: r.width, x: r.x, y: r.y },
      text: pill.textContent?.trim() ?? ''
    }
  })
}

/** Rects and the pill's own z-index still pass when an ancestor clips the pill or a higher
 *  stacking context covers it, so compare its on-screen pixels with the pill hidden. */
async function expectPillPainted(page: Page): Promise<void> {
  const pill = page.locator('[data-slot="global-nav-drag-pill"]')
  const clip = await pill.boundingBox()
  if (!clip) {
    throw new Error('Drag pill has no bounding box')
  }
  const shot = () => page.screenshot({ animations: 'disabled', clip })
  const shown = await shot()
  await pill.evaluate(el => {
    el.style.visibility = 'hidden'
  })
  const hidden = await shot()
  await pill.evaluate(el => {
    el.style.removeProperty('visibility')
  })
  expect(hidden.equals(shown), 'hiding the pill changes its on-screen pixels').toBe(false)
  expect((await shot()).equals(shown), 'nothing but the pill changes inside its box').toBe(true)
}

async function startHandleDrag(page: Page, startY: number, rtl = false): Promise<Box> {
  const handle = page.locator('[data-slot="global-nav-resize-handle"]')
  await expect(handle).toBeVisible()
  const box = await handle.boundingBox()
  if (!box) {
    throw new Error('Resize handle has no bounding box')
  }
  const startX = rtl ? box.x + box.width - 1 : box.x + 1
  await page.mouse.move(startX, startY)
  await page.mouse.down()
  return box
}

function assertTrailingEdge(geo: PillGeometry, rtl: boolean): void {
  expect(geo.text).toBe('Release to collapse')
  expect(geo.pointerEvents).toBe('none')
  expect(geo.pill.width).toBeGreaterThan(70)
  if (rtl) {
    const gap = geo.rail.x - (geo.pill.x + geo.pill.width)
    expect(gap).toBeGreaterThanOrEqual(4)
    expect(gap).toBeLessThanOrEqual(16)
    return
  }
  const gap = geo.pill.x - (geo.rail.x + geo.rail.width)
  expect(gap).toBeGreaterThanOrEqual(4)
  expect(gap).toBeLessThanOrEqual(16)
}

function assertClampedInRail(geo: PillGeometry): void {
  expect(geo.pill.y).toBeGreaterThanOrEqual(geo.rail.y)
  expect(geo.pill.y + geo.pill.height).toBeLessThanOrEqual(geo.rail.y + geo.rail.height)
}

function centerY(box: Box): number {
  return box.y + box.height / 2
}

async function expandRailIfCollapsed(page: Page): Promise<void> {
  const nav = page.locator('[data-slot="global-nav"]')
  if ((await nav.getAttribute('data-collapsed')) === 'true') {
    await page.locator('[data-slot="global-nav-resize-handle"]').click()
    await expect(nav).toHaveAttribute('data-expanded', 'true')
  }
}

async function verifyLtrTracking(page: Page): Promise<void> {
  await expandRailIfCollapsed(page)
  const handleBox = await startHandleDrag(page, 180)
  const collapseX = handleBox.x - 80

  await page.mouse.move(collapseX, 180, { steps: 6 })
  const pill = page.locator('[data-slot="global-nav-drag-pill"]')
  await expect(pill).toBeVisible()

  const upper = await readPillGeometry(page)
  assertTrailingEdge(upper, false)
  assertClampedInRail(upper)
  expect(Math.abs(centerY(upper.pill) - 180)).toBeLessThanOrEqual(4)

  await page.mouse.move(collapseX, 460, { steps: 6 })
  const middle = await readPillGeometry(page)
  assertTrailingEdge(middle, false)
  assertClampedInRail(middle)
  expect(Math.abs(centerY(middle.pill) - 460)).toBeLessThanOrEqual(4)
  expect(centerY(middle.pill) - centerY(upper.pill)).toBeGreaterThan(240)

  await page.mouse.move(collapseX, 855, { steps: 6 })
  const bottom = await readPillGeometry(page)
  assertTrailingEdge(bottom, false)
  assertClampedInRail(bottom)
  expect(centerY(bottom.pill)).toBeGreaterThan(centerY(middle.pill) + 200)

  await page.mouse.move(collapseX, 2, { steps: 6 })
  const top = await readPillGeometry(page)
  assertTrailingEdge(top, false)
  assertClampedInRail(top)
  expect(centerY(top.pill)).toBeLessThan(80)

  await page.mouse.up()
  await expect(pill).toHaveCount(0)
  await expect(page.locator('[data-slot="global-nav"]')).toHaveAttribute('data-collapsed', 'true')
}

async function verifyAboveSettingsOverlay(page: Page): Promise<void> {
  await expandRailIfCollapsed(page)
  await page.evaluate(() => {
    location.hash = '/settings?tab=config:appearance'
  })
  await expect(page.locator('[data-overlay-surface][data-page-surface]')).toBeVisible()

  const handleBox = await startHandleDrag(page, 300)
  await page.mouse.move(handleBox.x - 80, 300, { steps: 6 })
  await expect(page.locator('[data-slot="global-nav-drag-pill"]')).toBeVisible()

  const geo = await readPillGeometry(page)
  assertTrailingEdge(geo, false)
  expect(Math.abs(centerY(geo.pill) - 300)).toBeLessThanOrEqual(4)
  await expectPillPainted(page)

  await page.mouse.move(handleBox.x, 300, { steps: 4 })
  await page.mouse.up()
  await expect(page.locator('[data-slot="global-nav-drag-pill"]')).toHaveCount(0)
}

async function verifyShortViewportUnclipped(page: Page): Promise<void> {
  await page.setViewportSize({ height: 420, width: 960 })
  await page.evaluate(() => {
    location.hash = '/'
  })
  await expandRailIfCollapsed(page)

  const handleBox = await startHandleDrag(page, 180)
  await page.mouse.move(handleBox.x - 80, 180, { steps: 6 })
  await expect(page.locator('[data-slot="global-nav-drag-pill"]')).toBeVisible()

  const geo = await readPillGeometry(page)
  assertTrailingEdge(geo, false)
  assertClampedInRail(geo)
  expect(Math.abs(centerY(geo.pill) - 180)).toBeLessThanOrEqual(4)
  await expectPillPainted(page)

  await page.mouse.move(handleBox.x, 180, { steps: 4 })
  await page.mouse.up()
  await expect(page.locator('[data-slot="global-nav-drag-pill"]')).toHaveCount(0)
}

async function verifyRtlTrailingEdge(page: Page): Promise<void> {
  await page.setViewportSize({ height: 860, width: 1280 })
  await page.evaluate(() => {
    document.documentElement.setAttribute('dir', 'rtl')
  })
  await expandRailIfCollapsed(page)

  const handleBox = await startHandleDrag(page, 260, true)
  // In RTL the rail is on the right edge; dragging rightward shrinks it.
  await page.mouse.move(handleBox.x + 80, 260, { steps: 6 })
  await expect(page.locator('[data-slot="global-nav-drag-pill"]')).toBeVisible()

  const geo = await readPillGeometry(page)
  assertTrailingEdge(geo, true)
  assertClampedInRail(geo)
  expect(Math.abs(centerY(geo.pill) - 260)).toBeLessThanOrEqual(4)

  await page.mouse.move(handleBox.x, 260, { steps: 4 })
  await page.mouse.up()
  await page.evaluate(() => {
    document.documentElement.setAttribute('dir', 'ltr')
  })
}

test('global nav Release to collapse pill tracks pointer Y beside the dragged rail edge', async () => {
  await withWebapp('nav-drag-pill', async (sandbox, _provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, {
      'hermes-desktop-mode-v1': 'dark',
      'hermes-desktop-tips-enabled-v1': 'false',
      'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE)
    })
    const context = await browser.newContext({ viewport: { height: 860, width: 1280 } })
    try {
      const page = await context.newPage()
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(page.locator('[data-slot="global-nav"]')).toBeVisible()
      await expect
        .poll(async () =>
          page.evaluate(() => {
            const handle = document.querySelector<HTMLElement>('[data-slot="global-nav-resize-handle"]')
            if (!handle) {
              return false
            }
            const box = handle.getBoundingClientRect()
            const hit = document.elementFromPoint(box.left + box.width / 2, 180)
            return hit === handle || handle.contains(hit)
          })
        )
        .toBe(true)

      await verifyLtrTracking(page)
      await verifyAboveSettingsOverlay(page)
      await verifyShortViewportUnclipped(page)
      await verifyRtlTrailingEdge(page)
    } finally {
      await context.close()
    }
  })
})
