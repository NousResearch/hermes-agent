import { createHash } from 'node:crypto'
import http from 'node:http'
import type { Duplex } from 'node:stream'
import { fileURLToPath } from 'node:url'

import { type Browser, chromium, expect, type Page, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))
const FB_WIDTH = 1440
const FB_HEIGHT = 900
const CURSOR_HOT_X = 2
const CURSOR_HOT_Y = 2
const WS_MAGIC = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11'

interface RfbPointerEvent {
  mask: number
  x: number
  y: number
}

interface LoopbackRfbServer {
  clearPointerEvents: () => void
  close: () => Promise<void>
  pointerEvents: () => RfbPointerEvent[]
  port: number
}

function wsFrame(payload: Uint8Array, opcode = 0x2): Buffer {
  const len = payload.length
  const header =
    len < 126
      ? Buffer.from([0x80 | opcode, len])
      : len < 65_536
        ? Buffer.from([0x80 | opcode, 126, (len >> 8) & 0xff, len & 0xff])
        : Buffer.from([
            0x80 | opcode,
            127,
            0,
            0,
            0,
            0,
            (len >>> 24) & 0xff,
            (len >>> 16) & 0xff,
            (len >>> 8) & 0xff,
            len & 0xff
          ])

  return Buffer.concat([header, payload])
}

function serverInitMessage(): Uint8Array {
  const name = Buffer.from('Agent Screen')
  const out = Buffer.alloc(24 + name.length)
  out.writeUInt16BE(FB_WIDTH, 0)
  out.writeUInt16BE(FB_HEIGHT, 2)
  out[4] = 32
  out[5] = 24
  out[6] = 0
  out[7] = 1
  out.writeUInt16BE(255, 8)
  out.writeUInt16BE(255, 10)
  out.writeUInt16BE(255, 12)
  out[14] = 16
  out[15] = 8
  out[16] = 0
  out.writeUInt32BE(name.length, 20)
  name.copy(out, 24)

  return out
}

function cursorUpdateMessage(): Uint8Array {
  const cw = 8
  const ch = 8
  const rgbaLen = cw * ch * 4
  const maskLen = Math.floor((cw + 7) / 8) * ch
  const out = Buffer.alloc(4 + 12 + rgbaLen + maskLen)
  out[0] = 0
  out.writeUInt16BE(1, 2)
  out.writeUInt16BE(CURSOR_HOT_X, 4)
  out.writeUInt16BE(CURSOR_HOT_Y, 6)
  out.writeUInt16BE(cw, 8)
  out.writeUInt16BE(ch, 10)
  out.writeInt32BE(-239, 12)
  out.fill(0xff, 16)

  return out
}

function decodeWsFrames(buffer: Buffer): { messages: Buffer[]; rest: Buffer } {
  const messages: Buffer[] = []
  let offset = 0

  while (offset + 2 <= buffer.length) {
    const opcode = buffer[offset] & 0x0f
    const masked = (buffer[offset + 1] & 0x80) !== 0
    let payloadLen = buffer[offset + 1] & 0x7f
    let cursor = offset + 2

    if (payloadLen === 126) {
      if (cursor + 2 > buffer.length) {
        break
      }

      payloadLen = buffer.readUInt16BE(cursor)
      cursor += 2
    } else if (payloadLen === 127) {
      if (cursor + 8 > buffer.length) {
        break
      }

      payloadLen = Number(buffer.readBigUInt64BE(cursor))
      cursor += 8
    }

    const maskBytes = masked ? 4 : 0

    if (cursor + maskBytes + payloadLen > buffer.length) {
      break
    }

    const payload = Buffer.alloc(payloadLen)

    if (masked) {
      const mask = buffer.subarray(cursor, cursor + 4)
      cursor += 4

      for (let i = 0; i < payloadLen; i += 1) {
        payload[i] = buffer[cursor + i] ^ mask[i & 3]
      }
    } else {
      buffer.copy(payload, 0, cursor, cursor + payloadLen)
    }

    cursor += payloadLen
    offset = cursor

    if (opcode === 0x2 || opcode === 0x1 || opcode === 0x0) {
      messages.push(payload)
    }
  }

  return { messages, rest: buffer.subarray(offset) }
}

async function startLoopbackRfbServer(): Promise<LoopbackRfbServer> {
  const recorded: RfbPointerEvent[] = []
  const sockets = new Set<Duplex>()

  const httpServer = http.createServer((_req, res) => {
    res.writeHead(404)
    res.end()
  })

  httpServer.on('upgrade', (req, socket) => {
    const key = req.headers['sec-websocket-key']

    if (!key) {
      socket.destroy()

      return
    }

    const accept = createHash('sha1').update(`${key}${WS_MAGIC}`).digest('base64')
    socket.write(
      `HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n`
    )
    sockets.add(socket)
    socket.on('close', () => sockets.delete(socket))

    let wsBuf: Buffer = Buffer.alloc(0)
    let rfbBuf: Buffer = Buffer.alloc(0)
    let stage: 'version' | 'security' | 'clientInit' | 'normal' = 'version'
    let sentCursor = false

    const sendRfb = (payload: Uint8Array) => {
      if (!socket.destroyed) {
        socket.write(wsFrame(payload))
      }
    }

    sendRfb(Buffer.from('RFB 003.008\n'))

    const pumpRfb = () => {
      while (rfbBuf.length > 0) {
        if (stage === 'version') {
          if (rfbBuf.length < 12) {
            return
          }

          rfbBuf = rfbBuf.subarray(12)
          stage = 'security'
          sendRfb(Uint8Array.from([1, 1]))
        } else if (stage === 'security') {
          if (rfbBuf.length < 1) {
            return
          }

          rfbBuf = rfbBuf.subarray(1)
          stage = 'clientInit'
          sendRfb(Uint8Array.from([0, 0, 0, 0]))
        } else if (stage === 'clientInit') {
          if (rfbBuf.length < 1) {
            return
          }

          rfbBuf = rfbBuf.subarray(1)
          stage = 'normal'
          sendRfb(serverInitMessage())
        } else {
          const msgType = rfbBuf[0]

          if (msgType === 0) {
            if (rfbBuf.length < 20) {
              return
            }

            rfbBuf = rfbBuf.subarray(20)
          } else if (msgType === 2) {
            if (rfbBuf.length < 4) {
              return
            }

            const count = rfbBuf.readUInt16BE(2)

            if (rfbBuf.length < 4 + count * 4) {
              return
            }

            rfbBuf = rfbBuf.subarray(4 + count * 4)
          } else if (msgType === 3) {
            if (rfbBuf.length < 10) {
              return
            }

            rfbBuf = rfbBuf.subarray(10)

            if (!sentCursor) {
              sentCursor = true
              sendRfb(cursorUpdateMessage())
            }
          } else if (msgType === 4) {
            if (rfbBuf.length < 8) {
              return
            }

            rfbBuf = rfbBuf.subarray(8)
          } else if (msgType === 5) {
            if (rfbBuf.length < 6) {
              return
            }

            recorded.push({
              mask: rfbBuf[1],
              x: rfbBuf.readUInt16BE(2),
              y: rfbBuf.readUInt16BE(4)
            })
            rfbBuf = rfbBuf.subarray(6)
          } else {
            return
          }
        }
      }
    }

    socket.on('data', chunk => {
      wsBuf = Buffer.concat([wsBuf, chunk])
      const { messages, rest } = decodeWsFrames(wsBuf)
      wsBuf = rest

      for (const message of messages) {
        rfbBuf = Buffer.concat([rfbBuf, message])
        pumpRfb()
      }
    })
  })

  await new Promise<void>(resolve => {
    httpServer.listen(0, '127.0.0.1', () => resolve())
  })

  const address = httpServer.address()
  const port = typeof address === 'object' && address ? address.port : 0

  return {
    clearPointerEvents: () => {
      recorded.length = 0
    },
    close: async () => {
      for (const socket of sockets) {
        socket.destroy()
      }

      await new Promise<void>(resolve => httpServer.close(() => resolve()))
    },
    pointerEvents: () => recorded.slice(),
    port
  }
}

let server: ViteDevServer
let rfbServer: LoopbackRfbServer
let browser: Browser
let baseUrl: string

test.beforeAll(async () => {
  rfbServer = await startLoopbackRfbServer()
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/webapp-scaled-screen`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false },
    plugins: [
      {
        name: 'webapp-scaled-screen-fixture',
        configureServer(vite) {
          vite.middlewares.use('/webapp-scaled-screen-test', async (request, response, next) => {
            try {
              response.setHeader('Content-Type', 'text/html')
              response.end(
                await vite.transformIndexHtml(
                  request.url ?? '/webapp-scaled-screen-test',
                  `<!doctype html>
<html lang="en" data-hermes-desktop-host="browser" style="height:100%">
<head><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="margin:0;height:100%;overflow:hidden"><div id="root" style="height:100%"></div>
<script type="module" src="/src/test/webapp-scaled-screen.fixture.tsx"></script></body></html>`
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
  baseUrl = `${server.resolvedUrls!.local[0]}webapp-scaled-screen-test?rfbPort=${rfbServer.port}`
  browser = await chromium.launch({
    executablePath: process.env.HERMES_E2E_CHROMIUM || undefined
  })
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
  await rfbServer?.close()
})

async function setUiScale(page: Page, percent: number) {
  await page.evaluate(async value => {
    const setter = (window as unknown as { setTestZoom?: (next: number) => void }).setTestZoom

    if (!setter) {
      throw new Error('window.setTestZoom unavailable')
    }

    setter(value)
    await new Promise<void>(resolve => {
      requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(() => resolve())))
    })
  }, percent)

  await expect
    .poll(
      () =>
        page.evaluate(() => ({
          cssVar: Number(document.documentElement.style.getPropertyValue('--browser-ui-scale')) || 1,
          zoom: Number(getComputedStyle(document.documentElement).zoom) || 1
        })),
      { timeout: 5000 }
    )
    .toEqual({ cssVar: percent / 100, zoom: percent / 100 })
}

async function readScreenGeometry(page: Page) {
  return page.evaluate(() => {
    const header = document.querySelector<HTMLElement>('[data-slot="bot-screen-header"]')!
    const stage = document.querySelector<HTMLElement>('[data-slot="bot-screen-stage"]')!
    const host = document.querySelector<HTMLElement>('[data-remote-screen]')!
    const canvas = host.querySelector<HTMLCanvasElement>('canvas')!
    const cursorCanvas = document.querySelector<HTMLCanvasElement>('[data-remote-screen-cursor]')
    const fallbackBodyCanvas = Array.from(document.body.children).find(
      (el): el is HTMLCanvasElement => el.tagName === 'CANVAS' && (el as HTMLElement).style.zIndex === '65535'
    )

    const headerRect = header.getBoundingClientRect()
    const stageRect = stage.getBoundingClientRect()
    const hostRect = host.getBoundingClientRect()
    const canvasRect = canvas.getBoundingClientRect()
    const cursorEl = cursorCanvas ?? fallbackBodyCanvas ?? null
    const cursorRect = cursorEl?.getBoundingClientRect() ?? null

    return {
      canvas: {
        bottom: canvasRect.bottom,
        height: canvasRect.height,
        left: canvasRect.left,
        right: canvasRect.right,
        top: canvasRect.top,
        width: canvasRect.width
      },
      cursor: cursorRect
        ? {
            height: cursorRect.height,
            left: cursorRect.left,
            tagged: Boolean(cursorCanvas),
            top: cursorRect.top,
            width: cursorRect.width,
            zoom: (cursorEl as unknown as { currentCSSZoom?: number }).currentCSSZoom ?? null
          }
        : null,
      header: {
        height: headerRect.height,
        zoom: (header as unknown as { currentCSSZoom?: number }).currentCSSZoom ?? null
      },
      host: {
        height: hostRect.height,
        width: hostRect.width,
        zoom: (host as unknown as { currentCSSZoom?: number }).currentCSSZoom ?? null
      },
      stage: {
        bottom: stageRect.bottom,
        height: stageRect.height,
        left: stageRect.left,
        right: stageRect.right,
        top: stageRect.top,
        width: stageRect.width
      }
    }
  })
}

async function waitForRfbCanvas(page: Page) {
  await expect(page.locator('[data-remote-screen] canvas')).toBeVisible()
  await expect
    .poll(
      () =>
        page.evaluate(() => {
          const canvas = document.querySelector<HTMLCanvasElement>('[data-remote-screen] canvas')

          return canvas ? { h: canvas.height, w: canvas.width } : { h: 0, w: 0 }
        }),
      { timeout: 10_000 }
    )
    .toEqual({ h: FB_HEIGHT, w: FB_WIDTH })
}

test('Bot Screen fits stage and maps pointer coordinates 1:1 across live Webapp UI scales', async () => {
  const page = await browser.newPage({ reducedMotion: 'reduce', viewport: { height: 800, width: 1280 } })

  try {
    await page.goto(`${baseUrl}&scale=100`)
    await waitForRfbCanvas(page)

    for (const percent of [100, 125, 150, 80, 200, 100]) {
      await setUiScale(page, percent)

      await expect
        .poll(
          async () => {
            const geo = await readScreenGeometry(page)
            const expectedW = Math.min(geo.stage.width, (geo.stage.height * FB_WIDTH) / FB_HEIGHT)

            return Math.abs(geo.canvas.width - expectedW)
          },
          { message: `canvas fits stage at ${percent}%`, timeout: 5000 }
        )
        .toBeLessThanOrEqual(2)

      const geo = await readScreenGeometry(page)
      const expectedW = Math.min(geo.stage.width, (geo.stage.height * FB_WIDTH) / FB_HEIGHT)
      const expectedH = (expectedW * FB_HEIGHT) / FB_WIDTH

      expect(geo.canvas.left, `left inside stage at ${percent}%`).toBeGreaterThanOrEqual(geo.stage.left - 1)
      expect(geo.canvas.top, `top inside stage at ${percent}%`).toBeGreaterThanOrEqual(geo.stage.top - 1)
      expect(geo.canvas.right, `right inside stage at ${percent}%`).toBeLessThanOrEqual(geo.stage.right + 1)
      expect(geo.canvas.bottom, `bottom inside stage at ${percent}%`).toBeLessThanOrEqual(geo.stage.bottom + 1)
      expect(Math.abs(geo.canvas.width - expectedW), `canvas fills stage width at ${percent}%`).toBeLessThanOrEqual(2)
      expect(Math.abs(geo.canvas.height - expectedH), `canvas preserves aspect at ${percent}%`).toBeLessThanOrEqual(2)
      expect(geo.host.zoom, `counter-zoom active at ${percent}%`).toBeCloseTo(1, 2)
      expect(geo.header.zoom, `header remains scaled at ${percent}%`).toBeCloseTo(percent / 100, 2)

      const fbTolerance = Math.ceil(FB_WIDTH / geo.canvas.width) + 1

      for (const [fx, fy] of [
        [0.25, 0.25],
        [0.5, 0.5],
        [0.75, 0.75]
      ] as const) {
        rfbServer.clearPointerEvents()
        const clickX = geo.canvas.left + geo.canvas.width * fx
        const clickY = geo.canvas.top + geo.canvas.height * fy

        await page.mouse.move(clickX, clickY)
        await page.mouse.down()
        await page.mouse.up()

        await expect.poll(() => rfbServer.pointerEvents().length, { timeout: 3000 }).toBeGreaterThan(0)
        const last = rfbServer.pointerEvents().at(-1)!
        const expectedFbX = Math.round(fx * FB_WIDTH)
        const expectedFbY = Math.round(fy * FB_HEIGHT)

        expect(Math.abs(last.x - expectedFbX), `pointer X at ${percent}% (${fx},${fy})`).toBeLessThanOrEqual(
          fbTolerance
        )
        expect(Math.abs(last.y - expectedFbY), `pointer Y at ${percent}% (${fx},${fy})`).toBeLessThanOrEqual(
          fbTolerance
        )
      }
    }

    await setUiScale(page, 125)
    await page.setViewportSize({ height: 560, width: 880 })
    await expect
      .poll(
        async () => {
          const geo = await readScreenGeometry(page)
          const expectedW = Math.min(geo.stage.width, (geo.stage.height * FB_WIDTH) / FB_HEIGHT)

          return Math.abs(geo.canvas.width - expectedW)
        },
        { message: 'canvas rescales after viewport resize at 125%', timeout: 5000 }
      )
      .toBeLessThanOrEqual(2)

    const resized = await readScreenGeometry(page)
    // One integer screen pixel spans FB_WIDTH / canvas.width framebuffer pixels when scaled down.
    const resizedTolerance = Math.ceil(FB_WIDTH / resized.canvas.width) + 1
    rfbServer.clearPointerEvents()
    await page.mouse.click(
      resized.canvas.left + resized.canvas.width * 0.75,
      resized.canvas.top + resized.canvas.height * 0.25
    )
    await expect.poll(() => rfbServer.pointerEvents().length, { timeout: 3000 }).toBeGreaterThan(0)
    const resizedHit = rfbServer.pointerEvents().at(-1)!
    expect(Math.abs(resizedHit.x - Math.round(0.75 * FB_WIDTH))).toBeLessThanOrEqual(resizedTolerance)
    expect(Math.abs(resizedHit.y - Math.round(0.25 * FB_HEIGHT))).toBeLessThanOrEqual(resizedTolerance)
  } finally {
    await page.close()
  }
})

test('touch fallback cursor tracks pointer 1:1 under non-100% Webapp UI scales', async () => {
  const context = await browser.newContext({
    hasTouch: true,
    reducedMotion: 'reduce',
    viewport: { height: 800, width: 1280 }
  })
  const page = await context.newPage()

  try {
    await page.goto(`${baseUrl}&scale=125`)
    await waitForRfbCanvas(page)

    for (const percent of [125, 150, 80]) {
      await setUiScale(page, percent)

      await expect
        .poll(
          async () => {
            const geo = await readScreenGeometry(page)
            const expectedW = Math.min(geo.stage.width, (geo.stage.height * FB_WIDTH) / FB_HEIGHT)

            return Math.abs(geo.canvas.width - expectedW)
          },
          { message: `touch canvas fits stage at ${percent}%`, timeout: 5000 }
        )
        .toBeLessThanOrEqual(2)

      const geo = await readScreenGeometry(page)
      const clickX = geo.canvas.left + geo.canvas.width * 0.5
      const clickY = geo.canvas.top + geo.canvas.height * 0.5

      rfbServer.clearPointerEvents()
      await page.mouse.move(clickX, clickY)
      await page.mouse.down()
      await page.mouse.up()

      await expect.poll(() => rfbServer.pointerEvents().length, { timeout: 3000 }).toBeGreaterThan(0)
      const last = rfbServer.pointerEvents().at(-1)!
      expect(Math.abs(last.x - FB_WIDTH / 2), `touch pointer X at ${percent}%`).toBeLessThanOrEqual(2)
      expect(Math.abs(last.y - FB_HEIGHT / 2), `touch pointer Y at ${percent}%`).toBeLessThanOrEqual(2)

      await expect
        .poll(
          async () => {
            const after = await readScreenGeometry(page)

            if (!after.cursor || !after.cursor.tagged) {
              return Number.POSITIVE_INFINITY
            }

            return Math.max(
              Math.abs(after.cursor.left - (clickX - CURSOR_HOT_X)),
              Math.abs(after.cursor.top - (clickY - CURSOR_HOT_Y))
            )
          },
          { message: `fallback cursor tracks pointer at ${percent}%`, timeout: 3000 }
        )
        .toBeLessThanOrEqual(2)

      const after = await readScreenGeometry(page)
      expect(after.cursor!.zoom, `fallback cursor counter-zoomed at ${percent}%`).toBeCloseTo(1, 2)
    }
  } finally {
    await context.close()
  }
})
