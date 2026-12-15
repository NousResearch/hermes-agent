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
  surface?: 'browser-popout' | 'classic-overlay' | 'secondary-strip' | null
  showWcoGuide?: boolean
  theme?: 'dark' | 'light'
  customWindowControls?: boolean
  fullscreen?: boolean
  maximized?: boolean
  modal?: 'dialog' | 'sheet' | null
  rootFontSize?: number
  stackedChats?: boolean
}

interface Box {
  bottom: number
  centerY: number
  height: number
  left: number
  right: number
  top: number
  width: number
}

interface FixtureGeometry {
  bodyPointerEvents: string
  cluster: Box | null
  controlsEnd: boolean
  floatingTools: Box | null
  header: Box | null
  reserve: string
  rootFontPx: number
  sheetClose: Box | null
  sideControlsEnd: boolean
  toggle: Box | null
  tools: Box | null
  toolsRight: number
  viewportWidth: number
  windowEnd: string | null
  windowTop: string | null
  workspaceRight: number
  workspaceTop: number
}

type FixtureWindow = Window & {
  __controlClicks: string[]
  __modalDismissals: string[]
  setHadesk401State: (state: FixtureState) => void
}

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))

// A fixture-only run: every test is one page and a few measurements. A stall is a
// result, not something to wait out.
test.describe.configure({ timeout: 60_000 })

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
  await page.evaluate(next => (window as unknown as FixtureWindow).setHadesk401State(next), state)
  await page.evaluate(async () => {
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))
    await Promise.all(document.getAnimations().map(animation => animation.finished.catch(() => undefined)))
    await new Promise(resolve => requestAnimationFrame(resolve))
    // Radix's DismissableLayer installs its outside pointerdown listener in setTimeout(..., 0).
    await new Promise(resolve => setTimeout(resolve, 50))
  })
}

// `stacked` is Simple mode with several chats in the column: it renders the 48px bar like Engineer
// mode, with Simple's own trailing tools slot.
async function measure(page: Page, mode: 'advanced' | 'simple' | 'stacked'): Promise<FixtureGeometry> {
  return page.evaluate(activeMode => {
    const box = (element: Element | null): Box | null => {
      if (!element) {
        return null
      }

      const rect = element.getBoundingClientRect()

      return {
        bottom: Math.round(rect.bottom),
        centerY: Math.round(rect.top + rect.height / 2),
        height: Math.round(rect.height),
        left: Math.round(rect.left),
        right: Math.round(rect.right),
        top: Math.round(rect.top),
        width: Math.round(rect.width)
      }
    }

    const mainZone = document.querySelector<HTMLElement>('[data-tree-group="main-zone"]')!
    const sideZone = document.querySelector<HTMLElement>('[data-tree-group="side-zone"]')
    const workspaceRect = mainZone.getBoundingClientRect()
    const bar = activeMode !== 'simple'
    const header = bar
      ? mainZone.querySelector<HTMLElement>(':scope > [data-panel-header]')
      : mainZone.querySelector<HTMLElement>(':scope > .portal-simple-panel-toggle-wrap')
    const toggle = bar
      ? mainZone.querySelector<HTMLElement>('[data-slot="portal-side-panel-toggle"]')
      : mainZone.querySelector<HTMLElement>('.portal-simple-panel-toggle:not(.portal-simple-panel-toggle-left)')
    const toolsSlot = activeMode === 'stacked' ? 'portal-simple-stacked-tools' : 'portal-chat-bar-tools'
    const tools = bar ? mainZone.querySelector<HTMLElement>(`[data-slot="${toolsSlot}"]`) : toggle
    const floatingTools = sideZone?.querySelector<HTMLElement>('.portal-panel-floating-tools') ?? null
    const cluster = document.querySelector<HTMLElement>('[data-window-controls]')
    const toolsRect = tools?.getBoundingClientRect()

    return {
      bodyPointerEvents: document.body.style.pointerEvents,
      cluster: box(cluster),
      controlsEnd: document.documentElement.hasAttribute('data-window-controls-end'),
      floatingTools: box(floatingTools),
      header: box(header),
      reserve: document.documentElement.style.getPropertyValue('--window-controls-right'),
      rootFontPx: Number.parseFloat(getComputedStyle(document.documentElement).fontSize),
      sheetClose: box(document.querySelector('.sheet-close-button')),
      sideControlsEnd: sideZone?.getAttribute('data-window-end') === 'true',
      toggle: box(toggle),
      tools: box(tools),
      toolsRight: Math.round(toolsRect?.right ?? 0),
      viewportWidth: window.innerWidth,
      windowEnd: mainZone.getAttribute('data-window-end'),
      windowTop: mainZone.getAttribute('data-window-top'),
      workspaceRight: Math.round(workspaceRect.right),
      workspaceTop: Math.round(workspaceRect.top)
    }
  }, mode)
}

function expectNear(actual: number, expected: number, tolerance = 1) {
  expect(Math.abs(actual - expected), `${actual} should be within ${tolerance}px of ${expected}`).toBeLessThanOrEqual(
    tolerance
  )
}

function expectClearOfCluster(geometry: FixtureGeometry, label: string, edgeRight: number) {
  expect(geometry.cluster, `${label}: a renderer-drawn cluster must be present`).not.toBeNull()
  const gap = geometry.cluster!.left - edgeRight

  expect(gap, `${label}: tools must not overlap the cluster`).toBeGreaterThanOrEqual(0)
  expect(gap, `${label}: tools must not drift inboard`).toBeLessThanOrEqual(24)
}

async function controlClicks(page: Page) {
  return page.evaluate(() => (window as unknown as FixtureWindow).__controlClicks)
}

async function modalDismissals(page: Page) {
  return page.evaluate(() => (window as unknown as FixtureWindow).__modalDismissals)
}

async function controlCenter(page: Page, label: string) {
  return page.evaluate(name => {
    const rect = document.querySelector<HTMLElement>(`[aria-label="${name}"]`)?.getBoundingClientRect()

    return rect ? { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 } : null
  }, label)
}

test('Engineer mode keeps right-panel toggle anchored near the right edge in open and closed states across Windows WCO, macOS, and Webapp', async () => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, reducedMotion: 'reduce' })

  try {
    await page.goto(url)
    await expect(page.locator('[data-slot="portal-side-panel-toggle"]')).toBeVisible()

    // Windows/Linux/WSLg renderer cluster: a fixed rem footprint at every root font size.
    for (const rootFontSize of [16, 20]) {
      await setState(page, { mode: 'advanced', panelOpen: false, rootFontSize, showWcoGuide: true, wcoWidth: 144 })
      const closed = await measure(page, 'advanced')

      expect(closed.windowTop).toBe('true')
      expect(closed.windowEnd).toBe('true')
      expect(closed.controlsEnd).toBe(true)
      expectClearOfCluster(closed, `advanced root=${rootFontSize}px`, closed.toolsRight)
      // Concentric seat: the chat bar's zone starts on the frame stroke's inner edge, so the
      // cluster's top-right corner lands exactly on the zone's (6px inset + 1px stroke), with
      // its 14px radius wrapping inside the card's 15px one.
      expect(closed.cluster!.top).toBe(closed.workspaceTop)
      expect(closed.cluster!.right).toBe(closed.workspaceRight)

      // 3 × 2.875rem buttons; 3rem chat bar in portal desktop. Rem scales with the root font.
      expectNear(closed.cluster!.width, 8.625 * rootFontSize)
      expectNear(closed.cluster!.height, 3 * rootFontSize)
      // Vertical centreline matches the header row's controls and the side-panel toggle.
      expectNear(closed.cluster!.centerY, closed.tools!.centerY)
      expectNear(closed.cluster!.centerY, closed.toggle!.centerY)
    }

    // Right panel open: the workspace toggle parks at the workspace edge, just inside it.
    await setState(page, { mode: 'advanced', panelOpen: true, rootFontSize: 16, showWcoGuide: true, wcoWidth: 144 })
    const openWin = await measure(page, 'advanced')

    expect(openWin.windowEnd).toBeNull()
    expect(openWin.workspaceRight - openWin.toolsRight).toBeGreaterThanOrEqual(4)
    expect(openWin.workspaceRight - openWin.toolsRight).toBeLessThanOrEqual(16)
    // The side zone is the frame at the window end; its header clears the cluster too.
    expect(openWin.sideControlsEnd).toBe(true)
    expect(openWin.header).not.toBeNull()

    // Legacy native overlay (no renderer cluster): the CSS-px reservation still clears it.
    await setState(page, {
      customWindowControls: false,
      mode: 'advanced',
      panelOpen: false,
      rootFontSize: 16,
      showWcoGuide: true,
      wcoWidth: 192
    })
    const nativeOverlay = await measure(page, 'advanced')

    expect(nativeOverlay.cluster).toBeNull()
    expect(nativeOverlay.controlsEnd).toBe(true)
    expect(nativeOverlay.reserve).toBe('192px')
    expect(nativeOverlay.toolsRight).toBeLessThanOrEqual(nativeOverlay.viewportWidth - 192)

    // macOS (0px right reservation, 77px left traffic lights) and Webapp (0px).
    for (const { macStart, panelOpen } of [
      { macStart: 77, panelOpen: false },
      { macStart: 77, panelOpen: true },
      { macStart: 0, panelOpen: false },
      { macStart: 0, panelOpen: true }
    ]) {
      await setState(page, { macStart, mode: 'advanced', panelOpen, wcoWidth: 0 })
      const measured = await measure(page, 'advanced')

      expect(measured.cluster).toBeNull()
      expect(measured.controlsEnd).toBe(false)
      expect(measured.workspaceRight - measured.toolsRight).toBeGreaterThanOrEqual(4)
      expect(measured.workspaceRight - measured.toolsRight).toBeLessThanOrEqual(16)
    }
  } finally {
    await page.close()
  }
})

test('Simple mode clears the cluster when the panel is closed and keeps the floating Overview + on the row', async () => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, reducedMotion: 'reduce' })

  try {
    await page.goto(url)

    for (const rootFontSize of [16, 20]) {
      await setState(page, { mode: 'simple', panelOpen: false, rootFontSize, showWcoGuide: true, wcoWidth: 144 })
      await expect(page.locator('.portal-simple-panel-toggle:not(.portal-simple-panel-toggle-left)')).toBeVisible()
      const closedWin = await measure(page, 'simple')

      expectClearOfCluster(closedWin, `simple root=${rootFontSize}px`, closedWin.toolsRight)
      expectNear(closedWin.cluster!.centerY, closedWin.toggle!.centerY)

      // Stacked Simple chats trade the floating toggle for a 48px tab bar (#165125); its
      // trailing chats + side-panel toggles clear the cluster the same way.
      await setState(page, {
        mode: 'simple',
        panelOpen: false,
        rootFontSize,
        showWcoGuide: true,
        stackedChats: true,
        wcoWidth: 144
      })
      await expect(page.locator('[data-slot="portal-simple-stacked-tools"]')).toBeVisible()
      await expect(page.locator('.portal-simple-panel-toggle')).toHaveCount(0)
      const stacked = await measure(page, 'stacked')

      expect(stacked.toggle).not.toBeNull()
      expectClearOfCluster(stacked, `simple stacked root=${rootFontSize}px`, stacked.toolsRight)

      // The side panel's floating "+" only exists while the panel is open.
      await setState(page, { mode: 'simple', panelOpen: true, rootFontSize, wcoWidth: 144 })
      const openWin = await measure(page, 'simple')

      expect(openWin.windowEnd).toBeNull()
      expect(openWin.floatingTools).not.toBeNull()
      expectClearOfCluster(openWin, `simple floating + root=${rootFontSize}px`, openWin.floatingTools!.right)
      expectNear(openWin.cluster!.centerY, openWin.floatingTools!.centerY)
    }

    for (const panelOpen of [false, true]) {
      await setState(page, { mode: 'simple', panelOpen, wcoWidth: 0 })
      const zero = await measure(page, 'simple')

      expect(zero.cluster).toBeNull()
      expect(zero.workspaceRight - zero.toolsRight).toBeGreaterThanOrEqual(8)
      expect(zero.workspaceRight - zero.toolsRight).toBeLessThanOrEqual(20)
    }
  } finally {
    await page.close()
  }
})

test('Medium (900px), Compact (500px) and Ultrawide (2560px) layouts and Classic shell preserve right-edge geometry', async () => {
  const page = await browser.newPage({ viewport: { width: 900, height: 800 }, reducedMotion: 'reduce' })

  try {
    await page.goto(url)

    // Medium (640..1023px): header shares the top row with the cluster.
    await setState(page, { mode: 'advanced', panelOpen: false, wcoWidth: 144 })
    const mediumAdv = await measure(page, 'advanced')

    expectClearOfCluster(mediumAdv, 'medium advanced', mediumAdv.toolsRight)
    expectNear(mediumAdv.cluster!.centerY, mediumAdv.tools!.centerY)

    // Compact (<640px): frame starts below the 34px band, cluster is flush at the window's corner.
    await page.setViewportSize({ width: 500, height: 800 })
    await setState(page, { mode: 'advanced', nativeTop: 34, panelOpen: false, wcoWidth: 144 })
    const compactAdv = await measure(page, 'advanced')

    expect(compactAdv.workspaceTop).toBeGreaterThanOrEqual(34)
    expect(compactAdv.cluster!.top).toBe(0)
    expect(compactAdv.cluster!.right).toBe(compactAdv.viewportWidth)
    expect(compactAdv.cluster!.height).toBe(34)
    expect(compactAdv.workspaceRight - compactAdv.toolsRight).toBeGreaterThanOrEqual(4)
    expect(compactAdv.workspaceRight - compactAdv.toolsRight).toBeLessThanOrEqual(16)

    // Classic shell: the cluster keeps the 34px band and no Portal 6px/48px rule leaks.
    await page.setViewportSize({ width: 1280, height: 800 })
    await setState(page, { mode: 'advanced', panelOpen: false, shell: 'classic', wcoWidth: 144 })
    await expect(page.locator('html')).not.toHaveAttribute('data-shell', /.*/)
    const classic = await measure(page, 'advanced')

    expect(classic.cluster!.top).toBe(0)
    expect(classic.cluster!.right).toBe(classic.viewportWidth)
    expect(classic.cluster!.height).toBe(34)
    expect(classic.cluster!.width).toBe(138)
    const classicPadRight = await page
      .locator('[data-tree-group="main-zone"] > [data-panel-header]')
      .evaluate(element => getComputedStyle(element).paddingRight)
    expect(classicPadRight).toBe('0px')

    // Ultrawide: no stretching, the cluster stays pinned to the window end.
    await page.setViewportSize({ width: 2560, height: 1200 })
    await setState(page, { mode: 'advanced', panelOpen: false, wcoWidth: 144 })
    const ultrawide = await measure(page, 'advanced')

    expectNear(ultrawide.cluster!.width, 138)
    expect(ultrawide.cluster!.right).toBe(ultrawide.viewportWidth - 7)
  } finally {
    await page.close()
  }
})

test('caption buttons stay clickable over a real modal Sheet and Dialog after the Radix timeout flush', async () => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, reducedMotion: 'reduce' })

  try {
    await page.goto(url)

    for (const modal of ['sheet', 'dialog'] as const) {
      await setState(page, { mode: 'advanced', modal, panelOpen: false, wcoWidth: 144 })
      const geometry = await measure(page, 'advanced')

      // Radix's modal layer owns body pointer events, but not the cluster's corner.
      expect(geometry.bodyPointerEvents, `${modal} must install its modal pointer block`).toBe('none')
      expect(geometry.cluster).not.toBeNull()

      for (const label of ['Minimize window', 'Maximize window', 'Close window']) {
        const center = await controlCenter(page, label)

        expect(center, `${modal}: ${label} must exist`).not.toBeNull()
        const hit = await page.evaluate(
          ({ x, y }) => Boolean(document.elementFromPoint(x, y)?.closest('[data-window-controls]')),
          center!
        )

        expect(hit, `${modal}: ${label} must be the topmost hit target`).toBe(true)
        await page.mouse.click(center!.x, center!.y)
      }

      expect(await modalDismissals(page), `${modal} must not be dismissed by a caption press`).toEqual([])
      expect(await controlClicks(page), `${modal} must receive every caption action`).toEqual([
        'minimize',
        'toggleMaximize',
        'close'
      ])

      // A double-click is a second press, never a window-drag maximize.
      await setState(page, { mode: 'advanced', modal, panelOpen: false, wcoWidth: 144 })
      const minimize = await controlCenter(page, 'Minimize window')
      await page.mouse.dblclick(minimize!.x, minimize!.y)
      expect(await modalDismissals(page)).toEqual([])
      expect(await controlClicks(page)).toEqual(['minimize', 'minimize'])
    }
  } finally {
    await page.close()
  }
})

test('fullscreen hides the cluster and clears its published reservation, then restores it identically', async () => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, reducedMotion: 'reduce' })

  try {
    await page.goto(url)
    await setState(page, { mode: 'advanced', panelOpen: false, wcoWidth: 144 })
    const restored = await measure(page, 'advanced')

    expect(restored.cluster).not.toBeNull()
    expect(restored.controlsEnd).toBe(true)

    await setState(page, { fullscreen: true, mode: 'advanced', panelOpen: false, wcoWidth: 144 })
    const fullscreen = await measure(page, 'advanced')

    expect(fullscreen.cluster).toBeNull()
    expect(fullscreen.controlsEnd).toBe(false)
    expect(fullscreen.reserve).toBe('0px')

    await setState(page, { fullscreen: false, mode: 'advanced', panelOpen: false, wcoWidth: 144 })
    const back = await measure(page, 'advanced')

    expect(back.cluster).toEqual(restored.cluster)
    expect(back.controlsEnd).toBe(true)
    expect(back.reserve).toBe(restored.reserve)
  } finally {
    await page.close()
  }
})

test('maximize swaps the glyph to restore, keeps the rem footprint, and works over a modal', async () => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, reducedMotion: 'reduce' })

  try {
    await page.goto(url)
    await setState(page, { maximized: true, mode: 'advanced', modal: 'dialog', panelOpen: false, wcoWidth: 144 })

    await expect(page.locator('[aria-label="Restore window"]')).toBeVisible()
    const center = await controlCenter(page, 'Restore window')

    await page.mouse.click(center!.x, center!.y)
    expect(await controlClicks(page)).toEqual(['toggleMaximize'])
    expect(await modalDismissals(page)).toEqual([])

    await setState(page, { maximized: false, mode: 'advanced', modal: 'dialog', panelOpen: false, wcoWidth: 144 })
    await expect(page.locator('[aria-label="Maximize window"]')).toBeVisible()
  } finally {
    await page.close()
  }
})

test('RTL keeps the cluster on the physical right and clear of the sheet close', async () => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, reducedMotion: 'reduce' })

  try {
    await page.goto(url)
    await page.evaluate(() => {
      document.documentElement.dir = 'rtl'
    })
    await setState(page, { mode: 'advanced', modal: 'sheet', panelOpen: false, wcoWidth: 144 })
    const geometry = await measure(page, 'advanced')

    expect(geometry.cluster!.right).toBe(geometry.viewportWidth - 7)
    expect(geometry.cluster!.left).toBeGreaterThan(0)
    expect(geometry.sheetClose).not.toBeNull()

    // The sheet's × drops below the 54px cluster bottom; the two never intersect.
    expect(geometry.sheetClose!.top).toBeGreaterThanOrEqual(geometry.cluster!.bottom)

    const center = await controlCenter(page, 'Close window')
    const hit = await page.evaluate(
      ({ x, y }) => Boolean(document.elementFromPoint(x, y)?.closest('[data-window-controls]')),
      center!
    )
    expect(hit).toBe(true)
    await page.mouse.click(center!.x, center!.y)
    expect(await modalDismissals(page)).toEqual([])
    expect(await controlClicks(page)).toContain('close')
  } finally {
    await page.close()
  }
})

test('Classic shell keeps the right sheet close below the cluster', async () => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, reducedMotion: 'reduce' })

  try {
    await page.goto(url)
    await setState(page, { mode: 'advanced', modal: 'sheet', panelOpen: false, shell: 'classic', wcoWidth: 144 })
    await expect(page.locator('html')).not.toHaveAttribute('data-shell', /.*/)
    const geometry = await measure(page, 'advanced')

    expect(geometry.cluster!.bottom).toBe(34)
    expect(geometry.sheetClose!.top).toBeGreaterThanOrEqual(geometry.cluster!.bottom)
  } finally {
    await page.close()
  }
})

test('the Library image lightbox header clears the cluster in every shell', async () => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, reducedMotion: 'reduce' })

  try {
    await page.goto(url)
    // The fixture doesn't load the Library page's stylesheet; Vite serves it to the page.
    await page.evaluate(path => import(/* @vite-ignore */ path), '/src/app/library/library.css')

    const cases = [
      { label: 'portal desktop', shell: 'portal', width: 1280 },
      { label: 'portal compact', shell: 'portal', width: 500 },
      { label: 'classic', shell: 'classic', width: 1280 }
    ] as const

    for (const { label, shell, width } of cases) {
      await page.setViewportSize({ width, height: 800 })
      await setState(page, { mode: 'advanced', panelOpen: false, shell, wcoWidth: 144 })

      // library-image-view.tsx's header row: title, then its Download and Close (×) buttons.
      const head = await page.evaluate(() => {
        const lightbox = document.createElement('div')
        lightbox.className = 'library-lightbox'
        lightbox.innerHTML =
          '<div class="library-lightbox-head"><div class="library-lightbox-title"><h2>image</h2></div>' +
          '<button style="height:2rem">Download</button><button style="height:2rem;width:2rem">×</button></div>'
        document.body.append(lightbox)
        const head = lightbox.querySelector('.library-lightbox-head')!.getBoundingClientRect()
        lightbox.remove()

        return { top: Math.round(head.top) }
      })

      const { cluster } = await measure(page, 'advanced')

      expect(head.top, `${label}: lightbox header must start below the cluster`).toBeGreaterThanOrEqual(cluster!.bottom)
    }
  } finally {
    await page.close()
  }
})

test('caption glyphs are rem-sized and follow the root font size', async () => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, reducedMotion: 'reduce' })

  try {
    await page.goto(url)

    for (const [rootFontSize, expected, expectedSquare] of [
      [16, 12, 10],
      [20, 15, 12.5]
    ] as const) {
      await setState(page, { mode: 'advanced', panelOpen: false, rootFontSize, wcoWidth: 144 })
      const sizes = await page.evaluate(() =>
        Array.from(document.querySelectorAll<HTMLElement>('[data-window-controls] .codicon')).map(
          icon => getComputedStyle(icon).fontSize
        )
      )

      expect(sizes).toEqual([`${expected}px`, `${expectedSquare}px`, `${expected}px`])
    }
  } finally {
    await page.close()
  }
})

test('zero -webkit-app-region: drag elements or pseudo-elements intersect WindowControls across Portal, Classic, Compact, RTL, and modals', async () => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, reducedMotion: 'reduce' })

  const scenarios: {
    dir: 'ltr' | 'rtl'
    expectSurface?: string
    name: string
    state: FixtureState
    viewport: { height: number; width: number }
  }[] = [
    {
      dir: 'ltr',
      name: 'Portal Desktop Advanced (panel closed)',
      state: { customWindowControls: true, mode: 'advanced', panelOpen: false, shell: 'portal', wcoWidth: 144 },
      viewport: { height: 800, width: 1280 }
    },
    {
      dir: 'ltr',
      name: 'Portal Desktop Advanced (panel open)',
      state: { customWindowControls: true, mode: 'advanced', panelOpen: true, shell: 'portal', wcoWidth: 144 },
      viewport: { height: 800, width: 1280 }
    },
    {
      dir: 'ltr',
      name: 'Portal Desktop Simple (panel closed)',
      state: { customWindowControls: true, mode: 'simple', panelOpen: false, shell: 'portal', wcoWidth: 144 },
      viewport: { height: 800, width: 1280 }
    },
    {
      dir: 'ltr',
      name: 'Portal Desktop Simple (panel open with overview top-drag)',
      state: { customWindowControls: true, mode: 'simple', panelOpen: true, shell: 'portal', wcoWidth: 144 },
      viewport: { height: 800, width: 1280 }
    },
    {
      dir: 'ltr',
      name: 'Portal Desktop Advanced 20px root font',
      state: {
        customWindowControls: true,
        mode: 'advanced',
        panelOpen: false,
        rootFontSize: 20,
        shell: 'portal',
        wcoWidth: 144
      },
      viewport: { height: 800, width: 1280 }
    },
    {
      dir: 'ltr',
      name: 'Portal Compact 500px Advanced',
      state: {
        customWindowControls: true,
        mode: 'advanced',
        nativeTop: 34,
        panelOpen: false,
        rootFontSize: 16,
        shell: 'portal',
        wcoWidth: 144
      },
      viewport: { height: 800, width: 500 }
    },
    {
      dir: 'ltr',
      name: 'Portal Compact 500px Simple',
      state: {
        customWindowControls: true,
        mode: 'simple',
        nativeTop: 34,
        panelOpen: false,
        rootFontSize: 16,
        shell: 'portal',
        wcoWidth: 144
      },
      viewport: { height: 800, width: 500 }
    },
    {
      dir: 'ltr',
      name: 'Classic Desktop 1280px',
      state: {
        customWindowControls: true,
        mode: 'advanced',
        panelOpen: false,
        rootFontSize: 16,
        shell: 'classic',
        wcoWidth: 144
      },
      viewport: { height: 800, width: 1280 }
    },
    {
      dir: 'rtl',
      name: 'Portal Desktop RTL Advanced',
      state: {
        customWindowControls: true,
        mode: 'advanced',
        panelOpen: false,
        rootFontSize: 16,
        shell: 'portal',
        wcoWidth: 144
      },
      viewport: { height: 800, width: 1280 }
    },
    {
      dir: 'rtl',
      name: 'Portal Desktop RTL Simple',
      state: {
        customWindowControls: true,
        mode: 'simple',
        panelOpen: false,
        rootFontSize: 16,
        shell: 'portal',
        wcoWidth: 144
      },
      viewport: { height: 800, width: 1280 }
    },
    {
      dir: 'ltr',
      name: 'Portal Desktop Advanced + Sheet',
      state: {
        customWindowControls: true,
        modal: 'sheet',
        mode: 'advanced',
        panelOpen: false,
        rootFontSize: 16,
        shell: 'portal',
        wcoWidth: 144
      },
      viewport: { height: 800, width: 1280 }
    },
    {
      dir: 'ltr',
      name: 'Portal Desktop Advanced + Dialog',
      state: {
        customWindowControls: true,
        modal: 'dialog',
        mode: 'advanced',
        panelOpen: false,
        rootFontSize: 16,
        shell: 'portal',
        wcoWidth: 144
      },
      viewport: { height: 800, width: 1280 }
    },
    {
      dir: 'ltr',
      expectSurface: '[data-fixture-surface="classic-overlay"] [data-window-drag]',
      name: 'Classic overlay titlebar (far-end drag strip)',
      state: {
        customWindowControls: true,
        mode: 'advanced',
        panelOpen: false,
        rootFontSize: 16,
        shell: 'classic',
        surface: 'classic-overlay',
        wcoWidth: 144
      },
      viewport: { height: 800, width: 1280 }
    },
    {
      dir: 'rtl',
      expectSurface: '[data-fixture-surface="classic-overlay"] [data-window-drag]',
      name: 'Classic overlay titlebar (RTL far-end drag strip)',
      state: {
        customWindowControls: true,
        mode: 'advanced',
        panelOpen: false,
        rootFontSize: 16,
        shell: 'classic',
        surface: 'classic-overlay',
        wcoWidth: 144
      },
      viewport: { height: 800, width: 1280 }
    },
    {
      dir: 'ltr',
      expectSurface: '[data-fixture-surface="secondary-strip"] [aria-hidden="true"]',
      name: 'Secondary window titlebar strip',
      state: {
        customWindowControls: true,
        mode: 'advanced',
        panelOpen: false,
        rootFontSize: 16,
        shell: 'portal',
        surface: 'secondary-strip',
        wcoWidth: 144
      },
      viewport: { height: 800, width: 1280 }
    },
    {
      dir: 'ltr',
      expectSurface: '[data-fixture-surface="browser-popout"]',
      name: 'Browser pop-out shell titlebar',
      state: {
        customWindowControls: true,
        mode: 'advanced',
        panelOpen: false,
        rootFontSize: 16,
        shell: 'classic',
        surface: 'browser-popout',
        wcoWidth: 144
      },
      viewport: { height: 800, width: 1280 }
    }
  ]

  try {
    await page.goto(url)

    for (const scenario of scenarios) {
      await page.setViewportSize(scenario.viewport)
      await page.evaluate(dir => {
        document.documentElement.dir = dir
      }, scenario.dir)
      await setState(page, scenario.state)

      if (scenario.expectSurface) {
        expect(
          await page.locator(scenario.expectSurface).count(),
          `${scenario.name}: the real drag surface must be mounted`
        ).toBe(1)
      }

      const audit = await page.evaluate(() => {
        type BoxLike = { bottom: number; left: number; right: number; top: number }
        const intersects = (a: BoxLike, b: BoxLike) =>
          !(a.right <= b.left || a.left >= b.right || a.bottom <= b.top || a.top >= b.bottom)
        const appRegionOf = (cs: CSSStyleDeclaration) =>
          (cs.getPropertyValue('-webkit-app-region') || cs.getPropertyValue('app-region')).trim()

        const pseudoOverlap = (el: Element, rect: DOMRect, clusterRect: DOMRect): string[] => {
          const hits: string[] = []
          for (const pseudo of ['::before', '::after'] as const) {
            const pcs = getComputedStyle(el, pseudo)
            if (appRegionOf(pcs) !== 'drag' || pcs.content === 'none' || pcs.display === 'none') {
              continue
            }
            const width = Number.parseFloat(pcs.width) || 0
            const height = Number.parseFloat(pcs.height) || 0
            if (width <= 0 || height <= 0) {
              continue
            }
            const top = Number.parseFloat(pcs.top) || 0
            const left = Number.parseFloat(pcs.left) || 0
            const originX = pcs.position === 'fixed' ? 0 : rect.left
            const originY = pcs.position === 'fixed' ? 0 : rect.top
            const pr = {
              bottom: originY + top + height,
              left: originX + left,
              right: originX + left + width,
              top: originY + top
            }
            if (intersects(pr, clusterRect)) {
              hits.push(`${el.tagName.toLowerCase()}${pseudo}.${String(el.className).slice(0, 48)}`)
            }
          }
          return hits
        }

        const collectDragOverlaps = (clusterRect: DOMRect): string[] => {
          const overlaps: string[] = []
          for (const el of [document.documentElement, ...Array.from(document.querySelectorAll('*'))]) {
            if (el.closest('[data-window-controls]')) {
              continue
            }
            const rect = el.getBoundingClientRect()
            if (
              appRegionOf(getComputedStyle(el)) === 'drag' &&
              rect.width > 0 &&
              rect.height > 0 &&
              intersects(rect, clusterRect)
            ) {
              overlaps.push(`${el.tagName.toLowerCase()}.${String(el.className).slice(0, 48)}`)
            }
            overlaps.push(...pseudoOverlap(el, rect, clusterRect))
          }
          return overlaps
        }

        const collectMissedHits = (buttons: HTMLButtonElement[]): string[] => {
          const missed: string[] = []
          for (const button of buttons) {
            const rect = button.getBoundingClientRect()
            const isClose = button.getAttribute('aria-label') === 'Close window'
            const points: [string, number, number][] = [
              ['center', rect.left + rect.width / 2, rect.top + rect.height / 2],
              ['tl', rect.left + 2, rect.top + 2],
              ['tr', isClose ? rect.right - 14 : rect.right - 2, rect.top + 2],
              ['bl', rect.left + 2, rect.bottom - 2],
              ['br', rect.right - 2, rect.bottom - 2]
            ]
            for (const [name, x, y] of points) {
              const hit = document.elementFromPoint(x, y)
              if (!hit || (hit !== button && !button.contains(hit))) {
                missed.push(`${button.getAttribute('aria-label')}:${name}`)
              }
            }
          }
          return missed
        }

        const cluster = document.querySelector<HTMLElement>('[data-window-controls]')
        if (!cluster) {
          return {
            buttonOrder: [] as number[],
            dragOverlaps: ['missing [data-window-controls]'],
            missedHits: [] as string[]
          }
        }

        const buttons = Array.from(cluster.querySelectorAll<HTMLButtonElement>('button'))
        return {
          buttonOrder: buttons.map(button => Math.round(button.getBoundingClientRect().left)),
          dragOverlaps: collectDragOverlaps(cluster.getBoundingClientRect()),
          missedHits: collectMissedHits(buttons)
        }
      })

      expect(audit.dragOverlaps, `${scenario.name}: no drag region may intersect WindowControls`).toEqual([])
      expect(audit.missedHits, `${scenario.name}: every button hit point must reach the button`).toEqual([])
      expect(audit.buttonOrder.length, `${scenario.name}: 3 caption buttons`).toBe(3)
      expect(audit.buttonOrder[0], `${scenario.name}: Minimize left of Maximize`).toBeLessThan(audit.buttonOrder[1])
      expect(audit.buttonOrder[1], `${scenario.name}: Maximize left of Close`).toBeLessThan(audit.buttonOrder[2])
    }
  } finally {
    await page.close()
  }
})
