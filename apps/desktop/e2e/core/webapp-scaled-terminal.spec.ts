import { fileURLToPath } from 'node:url'

import { type Browser, chromium, expect, type Page, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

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
  browser = await chromium.launch({
    executablePath: process.env.HERMES_E2E_CHROMIUM || undefined,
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
