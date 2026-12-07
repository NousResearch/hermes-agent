import { fileURLToPath } from 'node:url'

import { type Browser, chromium, expect, type Page, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

interface FixtureState {
  band?: boolean
  mode?: 'advanced' | 'simple'
  panelOpen?: boolean
  wcoWidth?: number
  macStart?: number
  nativeTop?: number
  shell?: 'classic' | 'portal'
  showWcoGuide?: boolean
  theme?: 'dark' | 'light'
}

interface ToggleGeometry {
  captionBand: boolean
  viewportWidth: number
  nativeTop: number
  windowEnd: string | null
  windowTop: string | null
  workspaceRight: number
  workspaceTop: number
  headerPaddingRight: number
  toggleLeft: number
  toggleRight: number
  toolsRight: number
  gapToWorkspaceRight: number
  gapToWcoLeft: number
  floatingToolsInsetEnd: string | null
  floatingToolsParent: string | null
  floatingToolsRight: number | null
  sideHeaderPaddingRight: number | null
  sideTrailingRight: number | null
  sideGapToWcoLeft: number | null
}

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))
let server: ViteDevServer
let browser: Browser
let url: string

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/portal-wco-toggle`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false },
    plugins: [
      {
        name: 'portal-wco-right-panel-toggle-fixture',
        configureServer(vite) {
          vite.middlewares.use('/portal-wco-toggle-test', async (_request, response, next) => {
            try {
              response.setHeader('Content-Type', 'text/html')
              response.end(
                await vite.transformIndexHtml(
                  '/portal-wco-toggle-test',
                  `<!doctype html>
<html lang="en" style="height:100%">
<head><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="margin:0;height:100%"><div id="root" style="height:100%"></div>
<script type="module" src="/src/test/portal-wco-right-panel-toggle.fixture.tsx"></script></body></html>`
                )
              )
            } catch (error) {
              next(error)
            }
          })
        }
      }
    ]
  })
  await server.listen()
  url = `${server.resolvedUrls!.local[0]}portal-wco-toggle-test`
  browser = await chromium.launch({ executablePath: process.env.HERMES_E2E_CHROMIUM || undefined })
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
})

async function setState(page: Page, state: FixtureState) {
  await page.evaluate(next => {
    ;(window as unknown as { setHadesk401State: (value: FixtureState) => void }).setHadesk401State(next)
  }, state)
  await page.evaluate(async () => {
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))
    await Promise.all(document.getAnimations().map(animation => animation.finished.catch(() => undefined)))
    await new Promise(resolve => requestAnimationFrame(resolve))
  })
}

async function measureGeometry(page: Page, mode: 'advanced' | 'simple', wcoWidth: number): Promise<ToggleGeometry> {
  return page.evaluate(
    ({ activeMode, overlayWidth }) => {
      const mainZone = document.querySelector<HTMLElement>('[data-tree-group="main-zone"]')!
      const sideZone = document.querySelector<HTMLElement>('[data-tree-group="side-zone"]')
      const workspaceRect = mainZone.getBoundingClientRect()
      const header =
        activeMode === 'advanced'
          ? mainZone.querySelector<HTMLElement>(':scope > [data-panel-header]')!
          : mainZone.querySelector<HTMLElement>(':scope > [data-slot="portal-simple-panel-toggle"]')!
      const toggle =
        activeMode === 'advanced'
          ? mainZone.querySelector<HTMLElement>('[data-slot="portal-side-panel-toggle"]')!
          : mainZone.querySelector<HTMLElement>('.portal-simple-panel-toggle:not(.portal-simple-panel-toggle-left)')!
      const tools =
        activeMode === 'advanced' ? mainZone.querySelector<HTMLElement>('[data-slot="portal-chat-bar-tools"]')! : toggle
      const toggleRect = toggle.getBoundingClientRect()
      const toolsRect = tools.getBoundingClientRect()
      const headerPaddingRight = Number.parseFloat(getComputedStyle(header).paddingRight) || 0
      const wcoLeft = window.innerWidth - overlayWidth
      const nativeTop =
        Number.parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--window-native-top')) || 0

      const sideHeader = sideZone?.querySelector<HTMLElement>(':scope > [data-panel-header]') ?? null
      const floatingTools = document.querySelector<HTMLElement>('.portal-panel-floating-tools')
      const floatingToolsRight = floatingTools ? Math.round(floatingTools.getBoundingClientRect().right) : null
      const floatingToolsInsetEnd = floatingTools ? getComputedStyle(floatingTools).insetInlineEnd : null
      const floatingToolsParent = floatingTools?.parentElement
        ? `${floatingTools.parentElement.tagName}[${floatingTools.parentElement.getAttribute('data-tree-group') ?? ''}]`
        : null
      const sideTrailingBtn =
        sideHeader?.querySelector<HTMLElement>('.portal-panel-more-tool, [data-slot="zone-minimize"]') ?? null
      const sideTrailingRight = sideTrailingBtn ? sideTrailingBtn.getBoundingClientRect().right : null

      return {
        captionBand: document.documentElement.hasAttribute('data-window-controls-bar'),
        gapToWcoLeft: Math.round(wcoLeft - toolsRect.right),
        floatingToolsInsetEnd,
        floatingToolsParent,
        floatingToolsRight,
        gapToWorkspaceRight: Math.round(workspaceRect.right - toolsRect.right),
        headerPaddingRight: Math.round(headerPaddingRight),
        nativeTop: Math.round(nativeTop),
        sideGapToWcoLeft: sideTrailingRight === null ? null : Math.round(wcoLeft - sideTrailingRight),
        sideHeaderPaddingRight: sideHeader
          ? Math.round(Number.parseFloat(getComputedStyle(sideHeader).paddingRight) || 0)
          : null,
        sideTrailingRight: sideTrailingRight === null ? null : Math.round(sideTrailingRight),
        toggleLeft: Math.round(toggleRect.left),
        toggleRight: Math.round(toggleRect.right),
        toolsRight: Math.round(toolsRect.right),
        viewportWidth: window.innerWidth,
        windowEnd: mainZone.getAttribute('data-window-end'),
        windowTop: mainZone.getAttribute('data-window-top'),
        workspaceRight: Math.round(workspaceRect.right),
        workspaceTop: Math.round(workspaceRect.top)
      }
    },
    { activeMode: mode, overlayWidth: wcoWidth }
  )
}

test('Engineer mode keeps right-panel toggle anchored near the right edge in open and closed states across Windows WCO, macOS, and Webapp', async () => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, reducedMotion: 'reduce' })

  try {
    await page.goto(url)
    await expect(page.locator('[data-slot="portal-side-panel-toggle"]')).toBeVisible()

    // Windows 138-192px WCO with the 34px caption band: the frame starts below the native
    // buttons, so the header keeps its plain end inset instead of reserving their width twice.
    for (const wcoWidth of [138, 144, 192]) {
      await setState(page, { mode: 'advanced', panelOpen: false, showWcoGuide: wcoWidth === 138, wcoWidth })
      const closed = await measureGeometry(page, 'advanced', wcoWidth)

      expect(closed.captionBand, `wco=${wcoWidth} must reserve the caption band`).toBe(true)
      expect(closed.windowTop).toBe('true')
      expect(closed.windowEnd).toBe('true')
      expect(closed.workspaceTop, `wco=${wcoWidth} must clear the 34px band`).toBeGreaterThanOrEqual(34)
      expect(closed.workspaceTop, `wco=${wcoWidth} must clear the physical overlay top`).toBeGreaterThanOrEqual(
        closed.nativeTop
      )
      expect(closed.headerPaddingRight, `wco=${wcoWidth} keeps the plain header inset`).toBeGreaterThanOrEqual(4)
      expect(closed.headerPaddingRight, `wco=${wcoWidth} must not reserve the footprint again`).toBeLessThanOrEqual(12)
      expect(closed.gapToWorkspaceRight, `wco=${wcoWidth} stays anchored at the frame edge`).toBeGreaterThanOrEqual(4)
      expect(closed.gapToWorkspaceRight, `wco=${wcoWidth} must not double-offset inboard`).toBeLessThanOrEqual(16)
    }

    // Windows 138px WCO: panel open -> workspace toggle sits at the workspace edge; the side-panel
    // header keeps the same single inset under the band.
    await setState(page, { mode: 'advanced', panelOpen: true, showWcoGuide: true, wcoWidth: 138 })
    const openWin = await measureGeometry(page, 'advanced', 138)
    expect(openWin.captionBand).toBe(true)
    expect(openWin.windowEnd).toBeNull()
    expect(openWin.gapToWorkspaceRight).toBeGreaterThanOrEqual(4)
    expect(openWin.gapToWorkspaceRight).toBeLessThanOrEqual(16)
    expect(openWin.sideHeaderPaddingRight).not.toBeNull()
    expect(openWin.sideHeaderPaddingRight!).toBeGreaterThanOrEqual(4)
    expect(openWin.sideHeaderPaddingRight!).toBeLessThanOrEqual(12)
    expect(openWin.sideTrailingRight!).toBeLessThanOrEqual(openWin.viewportWidth)

    // macOS (0px right WCO, 77px left traffic lights) & Webapp (0px): both open and closed stay at 8px inset.
    for (const { macStart, panelOpen } of [
      { macStart: 77, panelOpen: false },
      { macStart: 77, panelOpen: true },
      { macStart: 0, panelOpen: false },
      { macStart: 0, panelOpen: true }
    ]) {
      await setState(page, { macStart, mode: 'advanced', panelOpen, wcoWidth: 0 })
      const measured = await measureGeometry(page, 'advanced', 0)
      expect(measured.captionBand).toBe(false)
      expect(measured.gapToWorkspaceRight).toBeGreaterThanOrEqual(4)
      expect(measured.gapToWorkspaceRight).toBeLessThanOrEqual(16)
    }
  } finally {
    await page.close()
  }
})

test('Simple mode seats the toggle and floating tools below the Windows caption band and hugs the divider when open', async () => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, reducedMotion: 'reduce' })

  try {
    await page.goto(url)

    // With the 34px band the toggle row sits below the native buttons and keeps its plain inset.
    await setState(page, { mode: 'simple', panelOpen: false, showWcoGuide: true, wcoWidth: 138 })
    await expect(page.locator('.portal-simple-panel-toggle')).toBeVisible()
    const closedWin = await measureGeometry(page, 'simple', 138)
    expect(closedWin.captionBand).toBe(true)
    expect(closedWin.workspaceTop).toBeGreaterThanOrEqual(34)
    expect(closedWin.gapToWorkspaceRight).toBeGreaterThanOrEqual(8)
    expect(closedWin.gapToWorkspaceRight).toBeLessThanOrEqual(20)

    await setState(page, { mode: 'simple', panelOpen: true, showWcoGuide: true, wcoWidth: 138 })
    const openWin = await measureGeometry(page, 'simple', 138)
    expect(openWin.captionBand).toBe(true)
    expect(openWin.windowEnd).toBeNull()
    expect(openWin.gapToWorkspaceRight).toBeGreaterThanOrEqual(8)
    expect(openWin.gapToWorkspaceRight).toBeLessThanOrEqual(20)
    // The Simple Overview "+" keeps its plain 0.75rem inset: the band already clears the buttons.
    expect(openWin.floatingToolsRight).not.toBeNull()
    expect(openWin.viewportWidth - openWin.floatingToolsRight!).toBeLessThanOrEqual(24)
    expect(openWin.floatingToolsInsetEnd).toBe('12px')

    for (const panelOpen of [false, true]) {
      await setState(page, { mode: 'simple', panelOpen, wcoWidth: 0 })
      const zero = await measureGeometry(page, 'simple', 0)
      expect(zero.captionBand).toBe(false)
      expect(zero.gapToWorkspaceRight).toBeGreaterThanOrEqual(8)
      expect(zero.gapToWorkspaceRight).toBeLessThanOrEqual(20)
    }
  } finally {
    await page.close()
  }
})

test('Medium (800px) and Compact (500px) Windows layouts and Classic shell preserve right-edge geometry', async () => {
  const page = await browser.newPage({ viewport: { width: 800, height: 800 }, reducedMotion: 'reduce' })

  try {
    await page.goto(url)

    // Medium (640..1023px): the band seats the header below the native buttons; it keeps the
    // plain inset rather than reserving their width in the same row.
    await setState(page, { mode: 'advanced', panelOpen: false, wcoWidth: 138 })
    const mediumAdv = await measureGeometry(page, 'advanced', 138)
    expect(mediumAdv.captionBand).toBe(true)
    expect(mediumAdv.workspaceTop).toBeGreaterThanOrEqual(34)
    expect(mediumAdv.headerPaddingRight).toBeGreaterThanOrEqual(4)
    expect(mediumAdv.headerPaddingRight).toBeLessThanOrEqual(12)
    expect(mediumAdv.gapToWorkspaceRight).toBeGreaterThanOrEqual(4)
    expect(mediumAdv.gapToWorkspaceRight).toBeLessThanOrEqual(16)

    // Compact (<640px): frame starts below --window-native-top (60px), so no right WCO dead space.
    await page.setViewportSize({ width: 500, height: 800 })
    await setState(page, { mode: 'advanced', nativeTop: 60, panelOpen: false, wcoWidth: 138 })
    const compactAdv = await measureGeometry(page, 'advanced', 138)
    expect(compactAdv.captionBand).toBe(true)
    expect(compactAdv.workspaceTop).toBeGreaterThanOrEqual(60)
    expect(compactAdv.gapToWorkspaceRight).toBeGreaterThanOrEqual(4)
    expect(compactAdv.gapToWorkspaceRight).toBeLessThanOrEqual(16)

    await setState(page, { mode: 'simple', nativeTop: 60, panelOpen: false, wcoWidth: 138 })
    const compactSimple = await measureGeometry(page, 'simple', 138)
    expect(compactSimple.captionBand).toBe(true)
    expect(compactSimple.workspaceTop).toBeGreaterThanOrEqual(60)
    expect(compactSimple.gapToWorkspaceRight).toBeGreaterThanOrEqual(8)
    expect(compactSimple.gapToWorkspaceRight).toBeLessThanOrEqual(20)

    // Wide low zoom: Electron clamps the physical overlay taller than 34 CSS px, and the frame
    // must follow the taller native top instead of overhanging it.
    await page.setViewportSize({ width: 1280, height: 800 })
    await setState(page, { mode: 'advanced', nativeTop: 60, panelOpen: false, wcoWidth: 138 })
    const lowZoom = await measureGeometry(page, 'advanced', 138)
    expect(lowZoom.captionBand).toBe(true)
    expect(lowZoom.workspaceTop).toBeGreaterThanOrEqual(60)
    expect(lowZoom.workspaceTop).toBeGreaterThanOrEqual(lowZoom.nativeTop)

    // Without the caption band the shell still reports the native footprint, so the header and the
    // toggle row clear it inline exactly as #163110 landed.
    await setState(page, { band: false, mode: 'advanced', nativeTop: 60, panelOpen: false, wcoWidth: 138 })
    const fallbackAdv = await measureGeometry(page, 'advanced', 138)
    expect(fallbackAdv.captionBand).toBe(false)
    expect(fallbackAdv.workspaceTop).toBeLessThan(60)
    expect(fallbackAdv.headerPaddingRight).toBeGreaterThanOrEqual(138)
    expect(fallbackAdv.gapToWcoLeft).toBeGreaterThanOrEqual(0)
    expect(fallbackAdv.gapToWcoLeft).toBeLessThanOrEqual(24)

    await setState(page, { band: false, mode: 'simple', nativeTop: 60, panelOpen: false, wcoWidth: 138 })
    const fallbackSimple = await measureGeometry(page, 'simple', 138)
    expect(fallbackSimple.captionBand).toBe(false)
    expect(fallbackSimple.gapToWcoLeft).toBeGreaterThanOrEqual(0)
    expect(fallbackSimple.gapToWcoLeft).toBeLessThanOrEqual(24)

    // The Overview pane itself must keep the same clearance inline without the band.
    await setState(page, { band: false, mode: 'simple', nativeTop: 60, panelOpen: true, wcoWidth: 138 })
    const fallbackFloating = await measureGeometry(page, 'simple', 138)
    expect(fallbackFloating.floatingToolsParent).toBe('DIV[side-zone]')
    expect(fallbackFloating.floatingToolsInsetEnd).toBe('146px')

    // Classic shell keeps data-shell unset, renders ClassicTitlebarTrailing, and applies no Portal WCO padding.
    await page.setViewportSize({ width: 1280, height: 800 })
    await setState(page, { mode: 'advanced', panelOpen: false, shell: 'classic', wcoWidth: 138 })
    await expect(page.locator('html')).not.toHaveAttribute('data-shell', /.*/)
    await expect(page.locator('[data-tree-group="main-zone"] [data-window-drag-handle]')).toBeAttached()
    await expect(page.locator('[data-slot="portal-chat-bar-tools"]')).toHaveCount(0)
    const classicPadRight = await page
      .locator('[data-tree-group="main-zone"] > [data-panel-header]')
      .evaluate(el => getComputedStyle(el).paddingRight)
    expect(classicPadRight).toBe('0px')
  } finally {
    await page.close()
  }
})
