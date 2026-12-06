import { fileURLToPath } from 'node:url'

import { type Browser, chromium, expect, type Page, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

interface FixtureState {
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
  viewportWidth: number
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

      const sideHeader = sideZone?.querySelector<HTMLElement>(':scope > [data-panel-header]') ?? null
      const sideTrailingBtn =
        sideHeader?.querySelector<HTMLElement>('.portal-panel-more-tool, [data-slot="zone-minimize"]') ?? null
      const sideTrailingRight = sideTrailingBtn ? sideTrailingBtn.getBoundingClientRect().right : null

      return {
        gapToWcoLeft: Math.round(wcoLeft - toolsRect.right),
        gapToWorkspaceRight: Math.round(workspaceRect.right - toolsRect.right),
        headerPaddingRight: Math.round(headerPaddingRight),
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

    // Windows 138px WCO: panel closed -> single WCO clearance (no double-spacer inboard drift).
    for (const wcoWidth of [138, 144, 192]) {
      await setState(page, { mode: 'advanced', panelOpen: false, showWcoGuide: wcoWidth === 138, wcoWidth })
      const closed = await measureGeometry(page, 'advanced', wcoWidth)

      expect(closed.windowTop).toBe('true')
      expect(closed.windowEnd).toBe('true')
      expect(closed.toolsRight, `wco=${wcoWidth} must not overlap WCO`).toBeLessThanOrEqual(
        closed.viewportWidth - wcoWidth
      )
      expect(closed.gapToWcoLeft, `wco=${wcoWidth} must stay anchored near WCO edge`).toBeGreaterThanOrEqual(0)
      expect(closed.gapToWcoLeft, `wco=${wcoWidth} must not double-offset inboard`).toBeLessThanOrEqual(24)
    }

    // Windows 138px WCO: panel open -> workspace toggle sits at workspace edge; side-panel header has single WCO clearance.
    await setState(page, { mode: 'advanced', panelOpen: true, showWcoGuide: true, wcoWidth: 138 })
    const openWin = await measureGeometry(page, 'advanced', 138)
    expect(openWin.windowEnd).toBeNull()
    expect(openWin.gapToWorkspaceRight).toBeGreaterThanOrEqual(4)
    expect(openWin.gapToWorkspaceRight).toBeLessThanOrEqual(16)
    expect(openWin.sideGapToWcoLeft).not.toBeNull()
    expect(openWin.sideGapToWcoLeft!).toBeGreaterThanOrEqual(0)
    expect(openWin.sideGapToWcoLeft!).toBeLessThanOrEqual(24)

    // macOS (0px right WCO, 77px left traffic lights) & Webapp (0px): both open and closed stay at 8px inset.
    for (const { macStart, panelOpen } of [
      { macStart: 77, panelOpen: false },
      { macStart: 77, panelOpen: true },
      { macStart: 0, panelOpen: false },
      { macStart: 0, panelOpen: true }
    ]) {
      await setState(page, { macStart, mode: 'advanced', panelOpen, wcoWidth: 0 })
      const measured = await measureGeometry(page, 'advanced', 0)
      expect(measured.gapToWorkspaceRight).toBeGreaterThanOrEqual(4)
      expect(measured.gapToWorkspaceRight).toBeLessThanOrEqual(16)
    }
  } finally {
    await page.close()
  }
})

test('Simple mode clears Windows WCO when right panel is closed and hugs the divider when open', async () => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, reducedMotion: 'reduce' })

  try {
    await page.goto(url)

    await setState(page, { mode: 'simple', panelOpen: false, showWcoGuide: true, wcoWidth: 138 })
    await expect(page.locator('.portal-simple-panel-toggle')).toBeVisible()
    const closedWin = await measureGeometry(page, 'simple', 138)
    expect(closedWin.toolsRight).toBeLessThanOrEqual(closedWin.viewportWidth - 138)
    expect(closedWin.gapToWcoLeft).toBeGreaterThanOrEqual(0)
    expect(closedWin.gapToWcoLeft).toBeLessThanOrEqual(24)

    await setState(page, { mode: 'simple', panelOpen: true, showWcoGuide: true, wcoWidth: 138 })
    const openWin = await measureGeometry(page, 'simple', 138)
    expect(openWin.windowEnd).toBeNull()
    expect(openWin.gapToWorkspaceRight).toBeGreaterThanOrEqual(8)
    expect(openWin.gapToWorkspaceRight).toBeLessThanOrEqual(20)

    for (const panelOpen of [false, true]) {
      await setState(page, { mode: 'simple', panelOpen, wcoWidth: 0 })
      const zero = await measureGeometry(page, 'simple', 0)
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

    // Medium (640..1023px): header shares top row with WCO -> single WCO clearance.
    await setState(page, { mode: 'advanced', panelOpen: false, wcoWidth: 138 })
    const mediumAdv = await measureGeometry(page, 'advanced', 138)
    expect(mediumAdv.toolsRight).toBeLessThanOrEqual(mediumAdv.viewportWidth - 138)
    expect(mediumAdv.gapToWcoLeft).toBeGreaterThanOrEqual(0)
    expect(mediumAdv.gapToWcoLeft).toBeLessThanOrEqual(24)

    // Compact (<640px): frame starts below --window-native-top (60px), so no right WCO dead space.
    await page.setViewportSize({ width: 500, height: 800 })
    await setState(page, { mode: 'advanced', nativeTop: 60, panelOpen: false, wcoWidth: 138 })
    const compactAdv = await measureGeometry(page, 'advanced', 138)
    expect(compactAdv.workspaceTop).toBeGreaterThanOrEqual(60)
    expect(compactAdv.gapToWorkspaceRight).toBeGreaterThanOrEqual(4)
    expect(compactAdv.gapToWorkspaceRight).toBeLessThanOrEqual(16)

    await setState(page, { mode: 'simple', nativeTop: 60, panelOpen: false, wcoWidth: 138 })
    const compactSimple = await measureGeometry(page, 'simple', 138)
    expect(compactSimple.workspaceTop).toBeGreaterThanOrEqual(60)
    expect(compactSimple.gapToWorkspaceRight).toBeGreaterThanOrEqual(8)
    expect(compactSimple.gapToWorkspaceRight).toBeLessThanOrEqual(20)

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
