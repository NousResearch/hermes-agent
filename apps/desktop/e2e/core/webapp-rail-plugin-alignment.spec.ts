/**
 * HADESK-438 / GH #164719: Plugin destinations in the redesigned global nav rail
 * stay aligned with core destinations and the divider across collapsed (centered
 * icons/pills) and expanded (matching start/end edges) widths, overflowing and
 * non-overflowing lists, classic/thin/overlay scrollbar widths, LTR and RTL,
 * short viewports, compact nav sheets, and browser zoom — while preserving
 * independent plugin scrolling, edge scroll-fade, focus-ring clearance, and the
 * full 6px resize-handle hit strip.
 */

import fs from 'node:fs'
import path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import { DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import { composer, webappLaunchLink, withWebapp } from './harness'

const PLUGIN_ID = 'rail-align-probe'
const ALIGN_TOLERANCE_PX = 0.5

interface RectBox {
  cx: number
  height: number
  left: number
  right: number
  width: number
}

interface RailGeometry {
  collapsed: string | null
  coreBtn: RectBox
  coreIcon: RectBox
  deltaBtnCx: number
  deltaBtnHeight: number
  deltaBtnLeft: number
  deltaBtnRight: number
  deltaBtnWidth: number
  deltaDividerCx: number
  deltaIconCx: number
  divider: RectBox
  pluginBtn: RectBox
  pluginIcon: RectBox
  pluginsClientHeight: number
  pluginsClientWidth: number
  pluginsMaskImage: string
  pluginsRect: RectBox
  pluginsScrollHeight: number
  pluginsScrollLeft: number
  pluginsScrollWidth: number
}

function writeSyntheticRailPlugin(hermesHome: string, count: number): void {
  const dir = path.join(hermesHome, 'desktop-plugins', PLUGIN_ID)
  fs.mkdirSync(dir, { recursive: true })
  const items = Array.from({ length: count }, (_, idx) => {
    const n = idx + 1

    return `{ id: 'route-${n}', area: ROUTES_AREA, data: { path: '/${PLUGIN_ID}-${n}' }, render: () => jsx('div', { children: 'Sample page ${n}' }) },
      { id: 'nav-${n}', area: SIDEBAR_NAV_AREA, data: { path: '/${PLUGIN_ID}-${n}', label: 'Sample ${n}', codicon: 'beaker' } }`
  }).join(',\n      ')

  fs.writeFileSync(
    path.join(dir, 'plugin.js'),
    `import { ROUTES_AREA, SIDEBAR_NAV_AREA } from '@hermes/plugin-sdk'
import { jsx } from 'react/jsx-runtime'
export default {
  id: '${PLUGIN_ID}',
  name: 'Sample plugin',
  register(ctx) {
    ctx.registerMany([
      ${items}
    ])
  }
}
`
  )
}

async function waitForRailWidth(page: Page, expectedWidth?: number): Promise<void> {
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

async function waitForLayoutFrame(page: Page): Promise<void> {
  await page.evaluate(
    () =>
      new Promise<void>(resolve => {
        requestAnimationFrame(() => requestAnimationFrame(() => resolve()))
      })
  )
}

async function setRailCollapsed(page: Page, wantCollapsed: boolean): Promise<void> {
  const nav = page.locator('[data-slot="global-nav"]')
  const wantAttr = wantCollapsed ? 'true' : 'false'

  if ((await nav.getAttribute('data-collapsed')) !== wantAttr) {
    await page.locator('[data-slot="global-nav-resize-handle"]').click()
    await expect(nav).toHaveAttribute('data-collapsed', wantAttr)
  }

  await waitForRailWidth(page, wantCollapsed ? 80 : undefined)
  await waitForLayoutFrame(page)
}

async function measureRailGeometry(page: Page): Promise<RailGeometry> {
  return page.evaluate(() => {
    const nav = document.querySelector<HTMLElement>('[data-slot="global-nav"]')
    const core = document.querySelector<HTMLElement>('[data-slot="rail-core"]')
    const divider = document.querySelector<HTMLElement>('[data-slot="rail-divider"]')
    const plugins = document.querySelector<HTMLElement>('[data-slot="rail-plugins"]')
    const coreBtn = core?.querySelector<HTMLElement>('button.portal-nav-row') ?? null
    const coreIcon = coreBtn?.querySelector<HTMLElement>('.portal-nav-row-icon') ?? null
    const pluginBtn = plugins?.querySelector<HTMLElement>('button.portal-nav-row') ?? null
    const pluginIcon = pluginBtn?.querySelector<HTMLElement>('.portal-nav-row-icon') ?? null

    if (!nav || !core || !divider || !plugins || !coreBtn || !coreIcon || !pluginBtn || !pluginIcon) {
      throw new Error('Missing expected global-nav rail slots for geometry probe')
    }

    const toBox = (el: HTMLElement): RectBox => {
      const r = el.getBoundingClientRect()

      return {
        cx: r.left + r.width / 2,
        height: r.height,
        left: r.left,
        right: r.right,
        width: r.width
      }
    }

    const cb = toBox(coreBtn)
    const ci = toBox(coreIcon)
    const dv = toBox(divider)
    const pb = toBox(pluginBtn)
    const pi = toBox(pluginIcon)
    const cs = getComputedStyle(plugins)

    return {
      collapsed: nav.getAttribute('data-collapsed'),
      coreBtn: cb,
      coreIcon: ci,
      deltaBtnCx: pb.cx - cb.cx,
      deltaBtnHeight: pb.height - cb.height,
      deltaBtnLeft: pb.left - cb.left,
      deltaBtnRight: pb.right - cb.right,
      deltaBtnWidth: pb.width - cb.width,
      deltaDividerCx: dv.cx - cb.cx,
      deltaIconCx: pi.cx - ci.cx,
      divider: dv,
      pluginBtn: pb,
      pluginIcon: pi,
      pluginsClientHeight: plugins.clientHeight,
      pluginsClientWidth: plugins.clientWidth,
      pluginsMaskImage: cs.maskImage || cs.webkitMaskImage || 'none',
      pluginsRect: toBox(plugins),
      pluginsScrollHeight: plugins.scrollHeight,
      pluginsScrollLeft: plugins.scrollLeft,
      pluginsScrollWidth: plugins.scrollWidth
    }
  })
}

function assertCollapsedAligned(g: RailGeometry, label: string): void {
  expect(Math.abs(g.deltaIconCx), `${label}: plugin icon center-X delta (${g.deltaIconCx}px)`).toBeLessThanOrEqual(
    ALIGN_TOLERANCE_PX
  )
  expect(Math.abs(g.deltaBtnCx), `${label}: plugin button center-X delta (${g.deltaBtnCx}px)`).toBeLessThanOrEqual(
    ALIGN_TOLERANCE_PX
  )
  expect(Math.abs(g.deltaBtnWidth), `${label}: plugin button width delta (${g.deltaBtnWidth}px)`).toBeLessThanOrEqual(
    ALIGN_TOLERANCE_PX
  )
  expect(
    Math.abs(g.deltaBtnHeight),
    `${label}: plugin button height delta (${g.deltaBtnHeight}px)`
  ).toBeLessThanOrEqual(ALIGN_TOLERANCE_PX)
  expect(Math.abs(g.deltaDividerCx), `${label}: divider center-X delta (${g.deltaDividerCx}px)`).toBeLessThanOrEqual(
    ALIGN_TOLERANCE_PX
  )
}

function assertExpandedAligned(g: RailGeometry, label: string): void {
  expect(Math.abs(g.deltaBtnLeft), `${label}: plugin left-edge delta (${g.deltaBtnLeft}px)`).toBeLessThanOrEqual(
    ALIGN_TOLERANCE_PX
  )
  expect(Math.abs(g.deltaBtnRight), `${label}: plugin right-edge delta (${g.deltaBtnRight}px)`).toBeLessThanOrEqual(
    ALIGN_TOLERANCE_PX
  )
  expect(
    Math.abs(g.deltaBtnHeight),
    `${label}: plugin button height delta (${g.deltaBtnHeight}px)`
  ).toBeLessThanOrEqual(ALIGN_TOLERANCE_PX)
  expect(Math.abs(g.deltaIconCx), `${label}: plugin icon center-X delta (${g.deltaIconCx}px)`).toBeLessThanOrEqual(
    ALIGN_TOLERANCE_PX
  )
}

async function withScrollbarMode(page: Page, css: string | null, fn: () => Promise<void>): Promise<void> {
  const styleId = 'hadesk-438-scrollbar-probe'
  await page.evaluate(
    ({ id, rules }) => {
      document.getElementById(id)?.remove()

      if (rules) {
        const style = document.createElement('style')
        style.id = id
        style.textContent = rules
        document.head.append(style)
      }
    },
    { id: styleId, rules: css }
  )
  await waitForLayoutFrame(page)

  try {
    await fn()
  } finally {
    await page.evaluate(id => document.getElementById(id)?.remove(), styleId)
    await waitForLayoutFrame(page)
  }
}

async function verifyIndependentScrollAndFade(page: Page, label: string): Promise<void> {
  const before = await page.evaluate(() => {
    const core = document.querySelector<HTMLElement>('[data-slot="rail-core"]')!
    const plugins = document.querySelector<HTMLElement>('[data-slot="rail-plugins"]')!
    const r = plugins.getBoundingClientRect()

    return {
      coreTop: core.getBoundingClientRect().top,
      cx: r.left + r.width / 2,
      cy: r.top + r.height / 2,
      scrollHeight: plugins.scrollHeight,
      clientHeight: plugins.clientHeight,
      scrollTop: plugins.scrollTop
    }
  })

  expect(before.scrollHeight, `${label}: plugin list overflows vertically`).toBeGreaterThan(before.clientHeight)
  await page.mouse.move(before.cx, before.cy)
  await page.mouse.wheel(0, 120)

  await expect
    .poll(async () =>
      page.evaluate(() => document.querySelector<HTMLElement>('[data-slot="rail-plugins"]')?.scrollTop ?? 0)
    )
    .toBeGreaterThan(0)

  const after = await page.evaluate(() => {
    const core = document.querySelector<HTMLElement>('[data-slot="rail-core"]')!
    const plugins = document.querySelector<HTMLElement>('[data-slot="rail-plugins"]')!
    const cs = getComputedStyle(plugins)

    return {
      coreTop: core.getBoundingClientRect().top,
      maskImage: cs.maskImage || cs.webkitMaskImage || 'none',
      scrollTop: plugins.scrollTop
    }
  })

  expect(after.coreTop, `${label}: core rail stayed pinned while plugins scrolled`).toBe(before.coreTop)
  expect(after.maskImage, `${label}: scroll-fade-y mask remains active`).not.toBe('none')

  // Reset scrollTop so subsequent rect probes measure the first plugin row in view.
  await page.evaluate(() => {
    const plugins = document.querySelector<HTMLElement>('[data-slot="rail-plugins"]')

    if (plugins) {
      plugins.scrollTop = 0
    }
  })
  await waitForLayoutFrame(page)
}

async function verifyCollapsedModes(page: Page, themeLabel: string): Promise<void> {
  await setRailCollapsed(page, true)

  // A center click misses the transparent brand overlapping the right edge.
  const wing = page.locator('button[data-slot="global-nav-badge"]')
  const hits = await wing.evaluate(button => {
    const { left, right, top, height } = button.getBoundingClientRect()

    return [left - 2, left + 2, right - 2, right + 2].map(x =>
      document.elementFromPoint(x, top + height / 2)?.closest('button') === button
    )
  })

  expect(hits).toEqual([false, true, true, false])

  // Overflowing classic scrollbar (680h)
  await page.setViewportSize({ height: 680, width: 1280 })
  await waitForLayoutFrame(page)
  const overflowClassic = await measureRailGeometry(page)
  expect(overflowClassic.pluginsScrollHeight).toBeGreaterThan(overflowClassic.pluginsClientHeight)
  assertCollapsedAligned(overflowClassic, `${themeLabel} collapsed overflow classic LTR`)
  await verifyIndependentScrollAndFade(page, `${themeLabel} collapsed`)

  // Non-overflowing classic scrollbar (1400h)
  await page.setViewportSize({ height: 1400, width: 1280 })
  await waitForLayoutFrame(page)
  const fitClassic = await measureRailGeometry(page)
  expect(fitClassic.pluginsScrollHeight).toBeLessThanOrEqual(fitClassic.pluginsClientHeight + 1)
  assertCollapsedAligned(fitClassic, `${themeLabel} collapsed non-overflow classic LTR`)

  // Simulated overlay scrollbar (0px gutter — macOS/Safari/Firefox overlay/mobile) & thin scrollbar (10px gutter)
  await page.setViewportSize({ height: 680, width: 1280 })
  await waitForLayoutFrame(page)
  await withScrollbarMode(page, "[data-slot='rail-plugins'] { scrollbar-width: none !important; }", async () => {
    assertCollapsedAligned(await measureRailGeometry(page), `${themeLabel} collapsed overflow 0px-gutter/overlay LTR`)
  })
  await withScrollbarMode(page, "[data-slot='rail-plugins'] { scrollbar-width: thin !important; }", async () => {
    assertCollapsedAligned(await measureRailGeometry(page), `${themeLabel} collapsed overflow thin-scrollbar LTR`)
  })

  // RTL collapsed overflowing + overlay
  await page.evaluate(() => document.documentElement.setAttribute('dir', 'rtl'))
  await waitForLayoutFrame(page)
  assertCollapsedAligned(await measureRailGeometry(page), `${themeLabel} collapsed overflow classic RTL`)
  await withScrollbarMode(page, "[data-slot='rail-plugins'] { scrollbar-width: none !important; }", async () => {
    assertCollapsedAligned(await measureRailGeometry(page), `${themeLabel} collapsed overflow 0px-gutter/overlay RTL`)
  })
  await page.evaluate(() => document.documentElement.setAttribute('dir', 'ltr'))

  // Short viewport (<= 30rem -> whole rail scrolls, plugins overflow: visible) LTR & RTL
  await page.setViewportSize({ height: 420, width: 960 })
  await waitForLayoutFrame(page)
  assertCollapsedAligned(await measureRailGeometry(page), `${themeLabel} collapsed short-viewport LTR`)
  await page.evaluate(() => document.documentElement.setAttribute('dir', 'rtl'))
  await waitForLayoutFrame(page)
  assertCollapsedAligned(await measureRailGeometry(page), `${themeLabel} collapsed short-viewport RTL`)
  await page.evaluate(() => document.documentElement.setAttribute('dir', 'ltr'))

  // Browser zoom (80%)
  await page.setViewportSize({ height: 680, width: 1280 })
  await page.evaluate(() => {
    document.documentElement.style.zoom = '0.8'
  })
  await waitForLayoutFrame(page)
  assertCollapsedAligned(await measureRailGeometry(page), `${themeLabel} collapsed 80% zoom LTR`)
  await page.evaluate(() => {
    document.documentElement.style.zoom = ''
  })
  await waitForLayoutFrame(page)
}

async function verifyExpandedModes(page: Page, themeLabel: string): Promise<void> {
  await page.setViewportSize({ height: 680, width: 1280 })
  await setRailCollapsed(page, false)

  // Expanded overflowing (classic 8px)
  const expOverflow = await measureRailGeometry(page)
  assertExpandedAligned(expOverflow, `${themeLabel} expanded overflow classic LTR`)

  // Focus ring room inside scrollport on both inline edges when expanded + overflowing
  const focusRoom = await page.evaluate(() => {
    const plugins = document.querySelector<HTMLElement>('[data-slot="rail-plugins"]')!
    const btn = plugins.querySelector<HTMLElement>('button.portal-nav-row')!
    const pr = plugins.getBoundingClientRect()
    const br = btn.getBoundingClientRect()
    // Scrollport right edge = pr.left + plugins.clientWidth (excludes classic scrollbar track on right in LTR)
    const scrollportRight = pr.left + plugins.clientWidth

    return {
      leftGap: br.left - pr.left,
      rightGap: scrollportRight - br.right
    }
  })
  expect(focusRoom.leftGap, `${themeLabel} expanded focus-ring start clearance`).toBeGreaterThanOrEqual(2.5)
  expect(focusRoom.rightGap, `${themeLabel} expanded focus-ring end clearance`).toBeGreaterThanOrEqual(2.5)

  // Expanded non-overflowing
  await page.setViewportSize({ height: 1400, width: 1280 })
  await waitForLayoutFrame(page)
  assertExpandedAligned(await measureRailGeometry(page), `${themeLabel} expanded non-overflow classic LTR`)

  // Expanded overlay (0px gutter) & thin scrollbar
  await page.setViewportSize({ height: 680, width: 1280 })
  await waitForLayoutFrame(page)
  await withScrollbarMode(page, "[data-slot='rail-plugins'] { scrollbar-width: none !important; }", async () => {
    assertExpandedAligned(await measureRailGeometry(page), `${themeLabel} expanded overflow 0px-gutter/overlay LTR`)
  })
  await withScrollbarMode(page, "[data-slot='rail-plugins'] { scrollbar-width: thin !important; }", async () => {
    assertExpandedAligned(await measureRailGeometry(page), `${themeLabel} expanded overflow thin-scrollbar LTR`)
  })

  // Expanded RTL
  await page.evaluate(() => document.documentElement.setAttribute('dir', 'rtl'))
  await waitForLayoutFrame(page)
  assertExpandedAligned(await measureRailGeometry(page), `${themeLabel} expanded overflow classic RTL`)
  await withScrollbarMode(page, "[data-slot='rail-plugins'] { scrollbar-width: none !important; }", async () => {
    assertExpandedAligned(await measureRailGeometry(page), `${themeLabel} expanded overflow 0px-gutter/overlay RTL`)
  })
  await page.evaluate(() => document.documentElement.setAttribute('dir', 'ltr'))

  // Expanded short viewport
  await page.setViewportSize({ height: 420, width: 960 })
  await waitForLayoutFrame(page)
  assertExpandedAligned(await measureRailGeometry(page), `${themeLabel} expanded short-viewport LTR`)

  // Resize handle still wins the full 6px strip beside the plugin scroller.
  await page.setViewportSize({ height: 680, width: 1280 })
  await waitForLayoutFrame(page)
  const handleHits = await page.evaluate(() => {
    const nav = document.querySelector<HTMLElement>('[data-slot="global-nav"]')!
    const handle = document.querySelector<HTMLElement>('[data-slot="global-nav-resize-handle"]')!
    const plugins = document.querySelector<HTMLElement>('[data-slot="rail-plugins"]')!
    const edge = nav.getBoundingClientRect().right
    const pr = plugins.getBoundingClientRect()
    const y = Math.round(pr.top + pr.height / 2)

    return [-2, -1, 0, 1, 2].map(offset => {
      const hit = document.elementFromPoint(edge + offset, y)

      return hit === handle || handle.contains(hit)
    })
  })
  expect(handleHits, `${themeLabel} resize handle owns full 6px strip beside plugin scroller`).toEqual([
    true,
    true,
    true,
    true,
    true
  ])
}

test('rail plugin icons stay on the core axis across scrollbar modes, overflow, direction, theme, and viewport height', async () => {
  test.setTimeout(180_000)

  await withWebapp('rail-plugin-alignment', async (sandbox, _provider, browser) => {
    writeSyntheticRailPlugin(sandbox.hermesHome, 10)
    seedUiPreferences(
      sandbox.hermesHome,
      {
        ...DISCOVERY_SPLASHES_SEEN,
        'hermes-desktop-mode-v1': 'light',
        'hermes-desktop-tips-enabled-v1': 'false'
      },
      { overwrite: true }
    )

    const context = await browser.newContext({
      reducedMotion: 'reduce',
      viewport: { height: 680, width: 1280 }
    })

    try {
      const page = await context.newPage()
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(page.locator('[data-slot="rail-plugins"] button.portal-nav-row').first()).toBeVisible({
        timeout: 30_000
      })

      // Light theme
      await verifyCollapsedModes(page, 'light')
      await verifyExpandedModes(page, 'light')

      // Dark theme
      await page.evaluate(() => document.documentElement.classList.add('dark'))
      await waitForLayoutFrame(page)
      await verifyCollapsedModes(page, 'dark')
      await verifyExpandedModes(page, 'dark')

      // Compact (<640px) nav sheet
      await page.setViewportSize({ height: 700, width: 430 })
      await waitForLayoutFrame(page)
      const compactToggle = page.locator('[data-slot="portal-compact-nav-toggle"]').first()
      await expect(compactToggle).toBeVisible()
      await compactToggle.click()
      await expect(page.locator('[data-slot="global-nav"]')).toBeVisible()
      await waitForLayoutFrame(page)
      assertCollapsedAligned(await measureRailGeometry(page), 'dark compact nav sheet')
    } finally {
      await context.close()
    }
  })
})
