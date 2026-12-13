import { fileURLToPath } from 'node:url'

import { type Browser, expect, type Locator, type Page, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

import { launchCoreChromium } from './harness'

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))
let server: ViteDevServer
let browser: Browser
let url: string

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/webapp-scaled-terminal`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false },
    plugins: [
      {
        name: 'webapp-scaled-terminal-fixture',
        configureServer(vite) {
          vite.middlewares.use('/webapp-scaled-terminal-test', async (_request, response, next) => {
            try {
              response.setHeader('Content-Type', 'text/html')
              response.end(
                await vite.transformIndexHtml(
                  '/webapp-scaled-terminal-test',
                  `<!doctype html>
<html lang="en" data-hermes-desktop-host="browser" style="height:100%">
<head><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="margin:0;height:100%;overflow:hidden"><div id="root" style="height:100%"></div>
<script type="module" src="/src/test/webapp-scaled-terminal.fixture.tsx"></script></body></html>`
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
  url = `${server.resolvedUrls!.local[0]}webapp-scaled-terminal-test`
  browser = await launchCoreChromium({
    // Enable SwiftShader WebGL in headless runs so xterm mounts @xterm/addon-webgl
    // instead of silently falling back to the DOM renderer and masking gl.viewport drift.
    args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-webgl', '--ignore-gpu-blocklist']
  })
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
})

async function setScale(page: Page, percent: number) {
  await page.evaluate(async value => {
    ;(window as unknown as { setTestZoom: (percent: number) => void }).setTestZoom(value)
    await new Promise<void>(resolve => {
      requestAnimationFrame(() => requestAnimationFrame(() => resolve()))
    })
  }, percent)
  // Allow ResizeObserver({ box: ['device-pixel-content-box'] }) and fit rAFs to settle.
  await page.waitForTimeout(120)
}

async function readTerminalGeometry(page: Page) {
  return page.evaluate(() => {
    const slot = document.querySelector<HTMLElement>('[data-terminal-slot]')!
    const overlay = document.querySelector<HTMLElement>('[data-persistent-terminal]')!
    const instance = document.querySelector<HTMLElement>('[data-slot="terminal-instance"].visible')!
    const host = instance.querySelector<HTMLElement>('[data-xterm-host]') ?? (instance.lastElementChild as HTMLElement)
    const screen = host.querySelector<HTMLElement>('.xterm-screen')!
    const slotRect = slot.getBoundingClientRect()
    const overlayRect = overlay.getBoundingClientRect()
    const hostRect = host.getBoundingClientRect()
    const screenRect = screen.getBoundingClientRect()
    const ptySize = (window as unknown as { getLastPtySize: () => { cols: number; rows: number } }).getLastPtySize()

    const canvases = Array.from(host.querySelectorAll<HTMLCanvasElement>('canvas'))
    const webglCanvas = canvases.find(canvas => canvas.getContext('webgl2') !== null)
    const gl = webglCanvas?.getContext('webgl2') ?? null
    const glViewport = gl ? Array.from(gl.getParameter(gl.VIEWPORT) as Int32Array) : null
    const glDrawingBuffer = gl ? { width: gl.drawingBufferWidth, height: gl.drawingBufferHeight } : null

    return {
      overlayDelta: {
        bottom: Math.abs(overlayRect.bottom - slotRect.bottom),
        left: Math.abs(overlayRect.left - slotRect.left),
        right: Math.abs(overlayRect.right - slotRect.right),
        top: Math.abs(overlayRect.top - slotRect.top)
      },
      glDrawingBuffer,
      glViewport,
      hasWebgl: Boolean(gl),
      hostRect: {
        height: hostRect.height,
        left: hostRect.left,
        top: hostRect.top,
        width: hostRect.width
      },
      ptySize,
      screenRect: {
        height: screenRect.height,
        left: screenRect.left,
        top: screenRect.top,
        width: screenRect.width
      }
    }
  })
}

/** The Portal rail names the removed gateway inside its tab rather than drawing an icon badge. */
async function readHostLabelHeight(page: Page) {
  const label = page.getByRole('tab').getByText(/Removed machine/)
  await expect(label).toBeVisible()
  return label.evaluate(element => element.getBoundingClientRect().height)
}

async function dragRowPrefix(page: Page, row: number, colsToSelect: number) {
  const geo = await readTerminalGeometry(page)
  const cellW = geo.screenRect.width / geo.ptySize.cols
  const cellH = geo.screenRect.height / geo.ptySize.rows
  const y = geo.screenRect.top + (row + 0.5) * cellH
  const x1 = geo.screenRect.left + 0.5 * cellW
  const x2 = geo.screenRect.left + (colsToSelect + 0.5) * cellW

  await page.mouse.move(x1, y)
  await page.mouse.down()
  await page.mouse.move(x2, y, { steps: 6 })
  await page.mouse.up()
  await page.waitForTimeout(50)

  return page.evaluate(() => {
    const instance = document.querySelector<HTMLElement>('[data-slot="terminal-instance"].visible')!
    const textarea = instance.querySelector<HTMLTextAreaElement>('.xterm-helper-textarea')

    return textarea?.value ?? ''
  })
}

async function dragSplitter(page: Page, splitter: Locator, dx: number, dy: number) {
  const box = (await splitter.boundingBox())!
  const x = box.x + box.width / 2
  const y = box.y + box.height / 2
  await page.mouse.move(x, y)
  await page.mouse.down()
  await page.mouse.move(x + dx, y + dy, { steps: 5 })
  await page.mouse.up()
}

test('right tools panel resizes beside a bottom terminal near the wide breakpoint at both UI scales', async () => {
  const page = await browser.newPage({ viewport: { width: 1040, height: 900 } })

  try {
    await page.goto(`${url}?dock=tight`)
    const panel = page.locator('[data-tree-group="panel"]')
    const width = async () => (await panel.boundingBox())!.width
    const dividers = page.locator('[role="separator"][aria-orientation="vertical"]')
    await expect(page.locator('[data-persistent-terminal] .xterm-screen').first()).toBeVisible()

    for (const scale of [1, 1.5]) {
      await page.setViewportSize({ width: 1040 * scale, height: 900 * scale })
      await setScale(page, scale * 100)
      await expect(dividers).toHaveCount(2)
      const initial = await width()

      for (const dx of [-40, 40]) {
        await dragSplitter(page, dividers.last(), dx * scale, 0)
        const target = initial + (dx < 0 ? 40 * scale : 0)
        await expect.poll(async () => Math.abs((await width()) - target), { timeout: 3000 }).toBeLessThanOrEqual(1)
      }
    }
  } finally {
    await page.close()
  }
})

test('bottom terminal tracks the dock after rail and divider restores and a side-panel resize', async () => {
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } })

  try {
    await page.goto(`${url}?dock`)
    const dock = page.locator('[data-tree-group="dock"]:not([data-pane-host])')
    const panel = page.locator('[data-tree-group="panel"]')
    const overlay = page.locator('[data-persistent-terminal]')
    const aligned = async () => {
      await expect(overlay).toHaveAttribute('aria-hidden', 'false')
      await expect
        .poll(async () => {
          const { overlayDelta } = await readTerminalGeometry(page)
          const band = (await dock.boundingBox())!
          const surface = (await overlay.boundingBox())!

          return Math.max(...Object.values(overlayDelta), Math.abs(surface.y + surface.height - band.y - band.height))
        })
        .toBeLessThanOrEqual(1)
    }

    await expect(overlay.locator('.xterm-screen').first()).toBeVisible()
    await aligned()
    await expect(dock.locator('[data-slot="zone-minimize"] .codicon-chevron-down')).toHaveCount(1)
    await expect(dock.getByRole('button', { name: 'Hide terminal', exact: true })).toHaveCount(0)
    await expect(page.locator('[data-slot="portal-terminal-toggle"]')).toHaveAttribute('aria-pressed', 'true')
    const width = (await panel.boundingBox())!.width

    for (const dx of [-80, 80]) {
      await dragSplitter(page, page.locator('[role="separator"][aria-orientation="vertical"]'), dx, 0)
      await expect.poll(async () => (await panel.boundingBox())!.width).toBeCloseTo(dx < 0 ? width + 80 : width, 0)
      await aligned()
    }

    for (const collapse of ['button', 'divider']) {
      if (collapse === 'button') {
        await dock.locator('[data-slot="zone-minimize"]').click()
      } else {
        const divider = page.locator('[role="separator"][aria-orientation="horizontal"]')
        await dragSplitter(page, divider, 0, (await dock.boundingBox())!.height - 12)
      }

      await expect(overlay).toHaveAttribute('aria-hidden', 'true')
      await expect(dock.locator('[data-tree-tab="terminal"]')).toBeVisible()
      await dock.locator('[data-tree-tab="terminal"]').click()
      await aligned()
    }
  } finally {
    await page.close()
  }
})

test('the terminal tab ✕ closes the selected session and keeps the dock open until the last one', async () => {
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } })

  try {
    await page.goto(`${url}?dock`)
    const dock = page.locator('[data-tree-group="dock"]:not([data-pane-host])')
    const overlay = page.locator('[data-persistent-terminal]')
    const sessions = page.getByRole('tablist', { name: 'Terminals' }).getByRole('tab')
    const close = page.getByRole('tablist', { name: 'Terminals' })
      .getByRole('listitem').filter({ has: page.getByRole('tab', { selected: true }) })
      .getByRole('button', { name: /^Close / })

    await expect(overlay.locator('.xterm-screen').first()).toBeVisible()
    await expect(sessions).toHaveCount(3)
    const middle = page.getByRole('tab', { name: /Removed machine/ })
    await middle.click()
    await expect(middle).toHaveAttribute('aria-selected', 'true')
    await close.click()
    await expect(sessions).toHaveCount(2)
    await expect(middle).toHaveCount(0)
    await expect(overlay).toHaveAttribute('aria-hidden', 'false')

    await sessions.first().click()
    await close.click()
    await expect(sessions).toHaveCount(1)
    await expect(sessions).toHaveAccessibleName(/scaled-agent-proc/)
    await expect(overlay).toHaveAttribute('aria-hidden', 'false')

    await close.click()
    await expect(overlay).toHaveAttribute('aria-hidden', 'true')
    await expect(overlay.locator('[data-terminal]')).toHaveCount(0)
    await dock.locator('[data-tree-tab="terminal"]').click()
    await expect(sessions).toHaveCount(1)
    await expect(overlay.locator('[data-interactive-terminal] .xterm-screen')).toBeVisible()
  } finally {
    await page.close()
  }
})

async function openTerminalMenu(page: Page, checked: boolean) {
  await page.getByRole('button', { name: 'Open in this panel' }).click()
  const item = page.getByRole('menuitem', { name: 'Terminal', exact: true })
  await expect(item).toBeVisible()
  await expect(item.locator('.codicon-check')).toHaveCount(checked ? 1 : 0, { timeout: 5000 })

  return item
}

test('the panel menu keeps a minimized Terminal checked until the dock is closed', async () => {
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } })

  try {
    await page.goto(`${url}?dock`)
    const dock = page.locator('[data-tree-group="dock"]:not([data-pane-host])')
    const panel = page.locator('[data-tree-group="panel"]')
    const overlay = page.locator('[data-persistent-terminal]')
    const tab = page.locator('[data-tree-tab="terminal"]')
    const closePane = async () => {
      await tab.hover()
      await tab.getByRole('button', { name: 'Close', exact: true }).click()
      await expect(tab).toHaveCount(0)
      await expect(overlay).toHaveAttribute('aria-hidden', 'true')
    }

    await expect(overlay.locator('.xterm-screen').first()).toBeVisible()
    await openTerminalMenu(page, true)
    await page.keyboard.press('Escape')
    await dock.locator('[data-slot="zone-minimize"]').click()
    await expect(overlay).toHaveAttribute('aria-hidden', 'true')
    const restore = await openTerminalMenu(page, true)
    await restore.click()
    await expect(dock.locator('[data-tree-tab="terminal"]')).toBeVisible()
    await expect(overlay).toHaveAttribute('aria-hidden', 'false')

    await closePane()
    await expect(dock).toHaveCount(0)
    const reopen = await openTerminalMenu(page, false)
    await reopen.click()
    await expect(panel.locator('[data-tree-tab="terminal"]')).toHaveAttribute('aria-selected', 'true')
    await expect(page.getByRole('tablist', { name: 'Terminals' }).getByRole('tab')).toHaveCount(3)
    const hide = panel.getByRole('button', { name: 'Hide right sidebar', exact: true })
    await expect(hide).toBeVisible()
    await expect(hide.locator('.codicon-chevron-down')).toHaveCount(0)
    await expect(panel.locator('[data-slot="zone-minimize"]')).toHaveCount(0)
    await openTerminalMenu(page, true)
    await page.keyboard.press('Escape')
    await closePane()
    await openTerminalMenu(page, false)
  } finally {
    await page.close()
  }
})

test('Terminal in the chat tab strip keeps the chat controls and stays put across sidebar toggles', async () => {
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } })

  try {
    await page.goto(`${url}?dock=tab`)
    const chat = page.locator('[data-tree-group="chat"]:not([data-pane-host])')
    const terminal = chat.locator('[data-tree-tab="terminal"]')
    const chats = chat.locator('[data-slot="portal-chats-toggle"]')
    const sidebar = chat.locator('[data-slot="portal-side-panel-toggle"]')
    const view = chat.getByRole('button', { name: 'View', exact: true })
    const shell = page.locator('[data-persistent-terminal][aria-hidden="false"] .xterm-screen').first()

    await expect(chats).toBeVisible()
    await expect(sidebar).toHaveAttribute('aria-pressed', 'true')
    await expect(view).toBeVisible()
    await terminal.click()
    await expect(shell).toBeVisible()
    await expect(chats).toBeVisible()
    const terminalToggle = chat.locator('[data-slot="portal-terminal-toggle"]')
    await expect(terminalToggle).toHaveAttribute('aria-pressed', 'true')
    await expect(page.getByRole('button', { name: 'Hide terminal', exact: true })).toHaveCount(1)
    await expect(chat.locator('[data-slot="zone-minimize"]')).toHaveCount(0)
    await expect(page.getByRole('tablist', { name: 'Terminals' }).getByRole('button', { name: /^Close / })).toHaveCount(3)
    await view.click()
    await expect(page.getByRole('menu')).toBeVisible()
    await page.keyboard.press('Escape')

    for (const open of ['false', 'true']) {
      await sidebar.click()
      await expect(sidebar).toHaveAttribute('aria-pressed', open)
      await expect(terminal).toHaveAttribute('aria-selected', 'true')
      await expect(shell).toBeVisible()
    }

    await openTerminalMenu(page, true)
    await page.keyboard.press('Escape')
    await chat.locator('[data-tree-tab="workspace"]').click()
    await expect(shell).not.toBeVisible()
    await expect(terminalToggle).toHaveAttribute('aria-pressed', 'false')
    await expect(view).toBeVisible()
    const refocus = await openTerminalMenu(page, true)
    await refocus.click()
    await expect(terminal).toHaveAttribute('aria-selected', 'true')
    await expect(shell).toBeVisible()
  } finally {
    await page.close()
  }
})

test('tools dragged out of Overview keep their tab, size and restore rail across sidebar toggles', async () => {
  const page = await browser.newPage({ viewport: { width: 1580, height: 960 } })

  try {
    await page.goto(`${url}?dock=tools`)
    const chat = page.locator('[data-tree-group="chat"]:not([data-pane-host])')
    const panel = page.locator('[data-tree-group="panel"]:not([data-pane-host])')
    const sidebar = chat.locator('[data-slot="portal-side-panel-toggle"]')
    const drag = async (tab: Locator, x: number, y: number) => {
      const start = (await tab.boundingBox())!
      const box = (await chat.boundingBox())!
      await page.mouse.move(start.x + start.width / 2, start.y + start.height / 2)
      await page.mouse.down()
      await page.mouse.move(box.x + box.width * x, box.y + box.height * y, { steps: 12 })
      await page.mouse.up()
    }
    const toolMenu = async (name: string, checked = true) => {
      await panel.getByRole('button', { name: 'Open in this panel' }).click()
      const tool = page.getByRole('menuitem', { name, exact: true })
      await expect(tool).toBeVisible()
      await expect(tool.locator('.codicon-check')).toHaveCount(checked ? 1 : 0, { timeout: 5000 })
      await tool.click()
    }
    const files = page.locator('[data-tree-tab="files"]')
    const review = page.locator('[data-tree-tab="review"]')
    const browserTab = page.locator('[data-tree-tab^="preview-tile:"]')
    await expect(files).toBeVisible()
    await drag(files, 0.5, 0.5)
    await expect(chat.locator('[data-tree-tab="files"]')).toHaveAttribute('aria-selected', 'true', { timeout: 5000 })
    await expect(chat.getByRole('button', { name: 'View', exact: true })).toBeVisible()
    await drag(review, 0.5, 0.94)
    const dock = page.locator('[data-tree-group]:not([data-pane-host])').filter({ has: review })
    await dock.locator('[data-slot="zone-minimize"]').click({ timeout: 5000 })
    await drag(browserTab, 0.06, 0.5)
    const browserZone = page.locator('[data-tree-group]:not([data-pane-host])').filter({ has: browserTab })
    const dividers = page.locator('[role="separator"][aria-orientation="vertical"]')
    await expect(dividers).toHaveCount(2, { timeout: 5000 })
    const width = async (zone: Locator) => (await zone.boundingBox())!.width
    const initial = await width(browserZone)
    const panelWidth = await width(panel)
    await dragSplitter(page, dividers.last(), -50, 0)
    await expect.poll(() => width(panel)).toBeCloseTo(panelWidth + 50, 0)
    expect(await width(browserZone)).toBeCloseTo(initial, 0)
    await dragSplitter(page, dividers.first(), 60, 0)
    await expect.poll(() => width(browserZone)).toBeCloseTo(initial + 60, 0)
    expect(await width(panel)).toBeCloseTo(panelWidth + 50, 0)

    // The fold action on a docked tool must leave a clickable restore rail
    // even when the tool also supplies the sidebar's drag-to-hide handler.
    for (const gesture of ['button', 'divider']) {
      if (gesture === 'button') {
        await browserZone.locator('[data-slot="zone-minimize"]').click({ timeout: 5000 })
      } else {
        await dragSplitter(page, dividers.first(), 100 - (await width(browserZone)), 0)
      }

      await expect(browserTab).toBeVisible({ timeout: 3000 })
      await expect.poll(() => width(browserZone), { timeout: 3000 }).toBeLessThan(50)
      await browserTab.click()
      await expect.poll(() => width(browserZone)).toBeCloseTo(initial + 60, 0)
    }

    for (const open of ['false', 'true']) {
      await sidebar.click()
      await expect(sidebar).toHaveAttribute('aria-pressed', open, { timeout: 5000 })
      await expect(chat.locator('[data-tree-tab="files"]')).toHaveAttribute('aria-selected', 'true')
      await expect(browserTab).toBeVisible()
      await expect(review).toBeVisible()
      await expect(page.locator('[data-test-tool="review"]')).not.toBeVisible()
    }
    await toolMenu('Review')
    await expect(page.locator('[data-test-tool="review"]')).toBeVisible()
    await toolMenu('Browser')
    await toolMenu('Files')
    await expect(panel.locator('[data-tree-tab]')).toHaveCount(1)
    await expect(browserTab).toHaveCount(1)
    await expect(chat.locator('[data-tree-tab="files"]')).toBeVisible()

    await files.hover()
    await files.getByRole('button', { name: 'Close', exact: true }).click()
    await expect(files).toHaveCount(0)
    await sidebar.click()
    await sidebar.click()
    await expect(files).toHaveCount(0)
    await toolMenu('Files', false)
    await expect(panel.locator('[data-tree-tab="files"]')).toHaveAttribute('aria-selected', 'true')
  } finally {
    await page.close()
  }
})

test('terminal follows a position-only dock move in the same layout pass without hover', async () => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 } })

  try {
    await page.goto(url)
    await expect(page.locator('[data-persistent-terminal][aria-hidden="false"] .xterm-screen').first()).toBeVisible()
    const { before, after, overlay } = await page.evaluate(() => {
      const slot = document.querySelector<HTMLElement>('[data-terminal-slot]')!
      const host = document.querySelector<HTMLElement>('[data-persistent-terminal]')!
      const before = slot.getBoundingClientRect()
      // Like restoring a kept pane, moving its sibling changes the slot's position
      // without resizing it or mutating any of its ancestors.
      document.querySelector<HTMLElement>('main > header')!.style.order = '1'

      return { before, after: slot.getBoundingClientRect(), overlay: host.getBoundingClientRect() }
    })

    expect(after.top).toBeLessThan(before.top)
    expect(after.height).toBe(before.height)
    expect(Math.abs(overlay.top - after.top)).toBeLessThanOrEqual(1)
  } finally {
    await page.close()
  }
})

test('terminal overlay, WebGL viewport, and pointer selection stay aligned across Webapp UI scales', async () => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, reducedMotion: 'reduce' })

  try {
    await page.goto(url)
    await expect(page.locator('[data-slot="terminal-instance"].visible .xterm-screen')).toBeVisible()
    await page.waitForTimeout(200)

    const cellHeights = new Map<number, number>()
    const hostLabelHeights = new Map<number, number>()

    for (const percent of [100, 125, 150, 80, 200]) {
      const scale = percent / 100
      await setScale(page, percent)

      await expect
        .poll(async () => readTerminalGeometry(page), {
          message: `terminal geometry aligned at ${percent}% UI scale`,
          timeout: 5000
        })
        .toMatchObject({
          hasWebgl: true,
          overlayDelta: {
            bottom: expect.any(Number),
            left: expect.any(Number),
            right: expect.any(Number),
            top: expect.any(Number)
          }
        })

      const geo = await readTerminalGeometry(page)
      const tolerance = 2 * scale + 1

      expect(geo.overlayDelta.top, `top delta at ${percent}%`).toBeLessThanOrEqual(tolerance)
      expect(geo.overlayDelta.left, `left delta at ${percent}%`).toBeLessThanOrEqual(tolerance)
      expect(geo.overlayDelta.right, `right delta at ${percent}%`).toBeLessThanOrEqual(tolerance)
      expect(geo.overlayDelta.bottom, `bottom delta at ${percent}%`).toBeLessThanOrEqual(tolerance)
      expect(geo.screenRect.width, `screen fits host width at ${percent}%`).toBeLessThanOrEqual(geo.hostRect.width + 2)
      expect(geo.screenRect.height, `screen fits host height at ${percent}%`).toBeLessThanOrEqual(
        geo.hostRect.height + 2
      )

      expect(geo.glViewport, `WebGL viewport matches drawing buffer at ${percent}%`).toEqual([
        0,
        0,
        geo.glDrawingBuffer!.width,
        geo.glDrawingBuffer!.height
      ])

      cellHeights.set(percent, geo.screenRect.height / geo.ptySize.rows)
      hostLabelHeights.set(percent, await readHostLabelHeight(page))

      const selected = await dragRowPrefix(page, 5, 15)
      expect(selected, `drag selection at ${percent}%`).toBe('ROW_05: 0123456')
    }

    // Font size must scale monotonically with UI scale (catches stale currentCSSZoom lag).
    expect(cellHeights.get(80)!).toBeLessThan(cellHeights.get(100)!)
    expect(cellHeights.get(100)!).toBeLessThan(cellHeights.get(125)!)
    expect(cellHeights.get(125)!).toBeLessThan(cellHeights.get(150)!)
    expect(cellHeights.get(150)!).toBeLessThan(cellHeights.get(200)!)

    // Only the emulator host counter-zooms: the rail's host label scales with its tab.
    expect(hostLabelHeights.get(100)!).toBeGreaterThan(0)

    for (const [percent, height] of hostLabelHeights) {
      expect(height / hostLabelHeights.get(100)!, `host label scale at ${percent}%`).toBeCloseTo(percent / 100, 1)
    }

    // Also verify the sibling read-only AgentTerminalInstance at 125% UI scale.
    await setScale(page, 125)
    await page.evaluate(async () => {
      ;(window as unknown as { switchToTerminalKind: (kind: 'user' | 'agent') => void }).switchToTerminalKind('agent')
      await new Promise<void>(resolve => {
        requestAnimationFrame(() => requestAnimationFrame(() => resolve()))
      })
    })
    await page.waitForTimeout(150)

    const agentGeo = await page.evaluate(() => {
      const instance = document.querySelector<HTMLElement>('[data-slot="terminal-instance"].visible')!
      const host =
        instance.querySelector<HTMLElement>('[data-xterm-host]') ?? (instance.lastElementChild as HTMLElement)
      const canvases = Array.from(host.querySelectorAll<HTMLCanvasElement>('canvas'))
      const webglCanvas = canvases.find(canvas => canvas.getContext('webgl2') !== null)
      const gl = webglCanvas?.getContext('webgl2') ?? null
      const screenRect = host.querySelector<HTMLElement>('.xterm-screen')!.getBoundingClientRect()

      return {
        glDrawingBuffer: gl ? { width: gl.drawingBufferWidth, height: gl.drawingBufferHeight } : null,
        glViewport: gl ? Array.from(gl.getParameter(gl.VIEWPORT) as Int32Array) : null,
        hasWebgl: Boolean(gl),
        screenRect: {
          height: screenRect.height,
          left: screenRect.left,
          top: screenRect.top,
          width: screenRect.width
        }
      }
    })

    expect(agentGeo.hasWebgl).toBe(true)
    expect(agentGeo.glViewport).toEqual([0, 0, agentGeo.glDrawingBuffer!.width, agentGeo.glDrawingBuffer!.height])

    // Drag across the first line of agent output (`AGENT_00: 0123456`) using screen geometry.
    const rowHeight = await page.evaluate(() => {
      const instance = document.querySelector<HTMLElement>('[data-slot="terminal-instance"].visible')!
      const screen = instance.querySelector<HTMLElement>('.xterm-screen')!
      const rows = instance.querySelectorAll('.xterm-rows > div').length
      const screenRect = screen.getBoundingClientRect()

      return { cellH: rows > 0 ? screenRect.height / rows : 18, screenRect }
    })
    const y = rowHeight.screenRect.top + 0.5 * rowHeight.cellH
    await page.mouse.move(rowHeight.screenRect.left + 4, y)
    await page.mouse.down()
    await page.mouse.move(rowHeight.screenRect.left + 160, y, { steps: 6 })
    await page.mouse.up()
    await page.waitForTimeout(50)

    const agentSelected = await page.evaluate(() => {
      const instance = document.querySelector<HTMLElement>('[data-slot="terminal-instance"].visible')!

      return instance.querySelector<HTMLTextAreaElement>('.xterm-helper-textarea')?.value ?? ''
    })
    expect(agentSelected).toContain('AGENT_00:')
  } finally {
    await page.close()
  }
})

test('the classic icon rail host badge scales with its tab across Webapp UI scales', async () => {
  // The Portal pill names the host in text; the classic icon rail still draws TerminalHostBadge,
  // whose `data-terminal-host` a counter-zoom aimed at the emulator once matched too.
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, reducedMotion: 'reduce' })

  try {
    await page.goto(`${url}?shell=classic`)
    const badge = page.locator('[data-terminal-host="removed"]')
    await expect(badge).toBeAttached()
    const badgeHeights = new Map<number, number>()

    for (const percent of [100, 125, 150, 80, 200]) {
      await setScale(page, percent)
      badgeHeights.set(percent, await badge.evaluate(element => element.getBoundingClientRect().height))
    }

    expect(badgeHeights.get(100)!).toBeGreaterThan(0)

    for (const [percent, height] of badgeHeights) {
      expect(height / badgeHeights.get(100)!, `host badge scale at ${percent}%`).toBeCloseTo(percent / 100, 1)
    }
  } finally {
    await page.close()
  }
})
