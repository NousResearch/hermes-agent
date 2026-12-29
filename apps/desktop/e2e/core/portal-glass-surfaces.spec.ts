import { fileURLToPath } from 'node:url'

import { type Browser, expect, type Page, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

import { launchCoreChromium } from './harness'

// Window Glass in the redesign (HADESK-698, HADESK-669). A Glass window's backing is transparent:
// the OS material (DWM backdrop, macOS vibrancy) shows wherever the page paints nothing opaque, and
// Chromium keeps LCD text (ClearType) only in a layer it knows is opaque. The page here gets the
// same transparent backing, so the composited pixels answer both questions on any OS:
//  - alpha below 255 is where the material shows;
//  - colour-fringed glyph edges are LCD text, grey-only ones are grayscale antialiasing.

interface Region {
  alpha: number
  lcd: number
}

interface Regions {
  content: Region
  sidebar: Region
}

type FixtureWindow = Window & { setGlass: (scope: 'sidebar' | 'window' | null) => void }

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))

test.describe.configure({ timeout: 60_000 })

let server: ViteDevServer
let browser: Browser
let url: string

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/portal-glass-surfaces`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false },
    plugins: [
      {
        name: 'portal-glass-surfaces-fixture',
        configureServer(vite) {
          vite.middlewares.use('/portal-glass-surfaces-test', async (_request, response, next) => {
            try {
              response.setHeader('Content-Type', 'text/html')
              response.end(
                await vite.transformIndexHtml(
                  '/portal-glass-surfaces-test',
                  `<!doctype html>
<html lang="en" style="height:100%">
<head><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="margin:0;height:100%"><div id="root" style="height:100%"></div>
<script type="module" src="/src/test/portal-glass-surfaces.fixture.ts"></script></body></html>`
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
  url = `${server.resolvedUrls!.local[0]}portal-glass-surfaces-test`
  // LCD text needs whole device pixels: at a fractional scale Chromium draws every glyph grey.
  browser = await launchCoreChromium({ args: ['--force-device-scale-factor=1'] })
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
})

async function glassWindow(scope: 'sidebar' | 'window' | null): Promise<Page> {
  const page = await browser.newPage({ deviceScaleFactor: 1, viewport: { height: 600, width: 1100 } })
  const cdp = await page.context().newCDPSession(page)

  await cdp.send('Emulation.setDefaultBackgroundColorOverride', { color: { a: 0, b: 0, g: 0, r: 0 } })
  await page.goto(url)
  await page.waitForFunction(() => typeof (window as unknown as FixtureWindow).setGlass === 'function')
  await page.evaluate(next => (window as unknown as FixtureWindow).setGlass(next), scope)
  await page.evaluate(() => document.fonts.ready)

  return page
}

/** Mean alpha and the LCD share of glyph edges in the sidebar and the stage, from the real pixels. */
async function measure(page: Page): Promise<Regions> {
  // A plain capture keeps the page's own transparent backing; omitBackground re-renders without LCD text.
  const shot = (await page.screenshot()).toString('base64')

  return page.evaluate(async png => {
    const image = new Image()
    image.src = `data:image/png;base64,${png}`
    await image.decode()
    const canvas = document.createElement('canvas')
    canvas.width = image.width
    canvas.height = image.height
    const context = canvas.getContext('2d')!
    context.drawImage(image, 0, 0)
    const { data, width } = context.getImageData(0, 0, image.width, image.height)
    const at = (x: number, y: number, c: number) => data[(y * width + x) * 4 + c]!
    const median = (values: number[]) => values.sort((a, b) => a - b)[values.length >> 1]!

    const region = (x0: number, x1: number) => {
      let alpha = 0
      let pixels = 0
      let edges = 0
      let lcd = 0

      for (let y = 40; y < 560; y += 1) {
        for (let x = x0; x < x1; x += 1) {
          alpha += at(x, y, 3)
          pixels += 1

          if (at(x, y, 3) < 250) {
            continue
          }

          // The local background is the neighbourhood's median: a tinted field is not a fringe.
          const offsets = [-4, -2, 0, 2, 4]
          const shift = [0, 1, 2].map(
            c => at(x, y, c) - median(offsets.flatMap(dx => offsets.map(dy => at(x + dx, y + dy, c))))
          )
          const size = Math.max(...shift.map(Math.abs))

          if (size < 40) {
            continue
          }

          edges += 1

          // Grayscale antialiasing moves R, G and B together; LCD text moves each subpixel apart.
          if ((Math.max(...shift) - Math.min(...shift)) / size > 0.45) {
            lcd += 1
          }
        }
      }

      return { alpha: Math.round(alpha / pixels), lcd: edges ? lcd / edges : 0 }
    }

    const rail = document.querySelector('[data-slot="sidebar"]')!.getBoundingClientRect()
    const edge = Math.round(rail.right)

    return { content: region(edge + 20, 1080), sidebar: region(Math.round(rail.left) + 20, edge - 20) }
  }, shot)
}

/** Mean per-channel difference of the content column between two captures of the same window. */
async function contentDifference(page: Page, a: Buffer, b: Buffer): Promise<number> {
  return page.evaluate(
    async ([first, second]) => {
      const pixels = async (png: string) => {
        const image = new Image()
        image.src = `data:image/png;base64,${png}`
        await image.decode()
        const canvas = document.createElement('canvas')
        canvas.width = image.width
        canvas.height = image.height
        const context = canvas.getContext('2d')!
        context.drawImage(image, 0, 0)

        return context.getImageData(0, 0, image.width, image.height)
      }

      const [one, two] = await Promise.all([pixels(first!), pixels(second!)])
      const edge = Math.round(document.querySelector('[data-slot="sidebar"]')!.getBoundingClientRect().right)
      let total = 0
      let count = 0

      for (let y = 40; y < 560; y += 2) {
        for (let x = edge + 20; x < 1080; x += 2) {
          const i = (y * one.width + x) * 4

          for (let c = 0; c < 3; c += 1) {
            total += Math.abs(one.data[i + c]! - two.data[i + c]!)
            count += 1
          }
        }
      }

      return total / count
    },
    [a.toString('base64'), b.toString('base64')]
  )
}

/** Alpha just outside the frame: beside it, above and below the sidebar, and in its four corners. */
async function outsideFrame(page: Page): Promise<Record<string, number>> {
  const shot = (await page.screenshot()).toString('base64')

  return page.evaluate(async png => {
    const image = new Image()
    image.src = `data:image/png;base64,${png}`
    await image.decode()
    const canvas = document.createElement('canvas')
    canvas.width = image.width
    canvas.height = image.height
    const context = canvas.getContext('2d')!
    context.drawImage(image, 0, 0)
    const alpha = (x: number, y: number) => context.getImageData(Math.floor(x), Math.floor(y), 1, 1).data[3]!
    const frame = document.querySelector('[data-slot="layout-tree"]')!.getBoundingClientRect()

    return {
      above: alpha(frame.left + 100, frame.top - 3),
      below: alpha(frame.left + 100, frame.bottom + 2),
      nav: alpha(frame.left - 60, 300),
      topLeft: alpha(frame.left + 1, frame.top + 1),
      topRight: alpha(frame.right - 2, frame.top + 1),
      bottomLeft: alpha(frame.left + 1, frame.bottom - 2),
      bottomRight: alpha(frame.right - 2, frame.bottom - 2)
    }
  }, shot)
}

test('the control: an opaque window keeps LCD text and hides what is behind it', async () => {
  const page = await glassWindow(null)
  const { content } = await measure(page)

  // Without Glass the window paints itself; LCD text is what the stage's text looks like there.
  expect(content.alpha).toBe(255)
  expect(content.lcd).toBeGreaterThan(0.3)
  await page.close()
})

test('Glass (sidebar scope, the default) shows the material beside a ClearType content column', async () => {
  const page = await glassWindow('sidebar')
  const { content, sidebar } = await measure(page)

  // The chat sidebar is glass, as classic's is.
  expect(sidebar.alpha).toBeLessThan(250)
  // The column stays opaque, and its text keeps LCD antialiasing.
  expect(content.alpha).toBe(255)
  expect(content.lcd).toBeGreaterThan(0.3)
  await page.close()
})

test('Glass (window scope) shows the material across the whole field', async () => {
  const page = await glassWindow('window')
  const { content, sidebar } = await measure(page)

  expect(sidebar.alpha).toBeLessThan(250)
  expect(content.alpha).toBeLessThan(250)
  await page.close()
})

test('Glass (sidebar scope) stays inside the workspace frame', async () => {
  const page = await glassWindow('sidebar')

  // One opaque canvas all round the frame, corners included: no strip of material past its edges.
  expect(Object.values(await outsideFrame(page))).toEqual(Array(7).fill(255))
  await page.close()
})

// The artwork keeps its ground under Window Glass (63865abe4e1): Glass trades the rail and the chat
// sidebar for the material, never the picture the content column shows.
test('Glass (sidebar scope) keeps the chosen artwork in the content column', async () => {
  const page = await glassWindow(null)
  // A new chat's stage takes the lighter veil, the one the picture shows through (02 · Composer).
  const choose = (artwork: string) =>
    page.evaluate(name => {
      const root = document.documentElement
      root.classList.remove('dark')
      root.dataset.artworkLight = name
      // The light theme's ink, so the glyph edges read on its lighter ground.
      document.querySelectorAll('p').forEach(line => line.style.setProperty('color', '#202024'))
      document.querySelector('[data-chat-surface]')!.setAttribute('data-chat-landing', 'true')
    }, artwork)

  await choose('ascend')
  // The artwork is a background image: wait until it is decoded before reading pixels.
  await page.evaluate(async () => {
    const paint = getComputedStyle(document.querySelector('[data-contrib-shell]')!).backgroundImage
    const src = /url\("([^"]+)"\)/.exec(paint)?.[1]

    if (src) {
      const image = new Image()
      image.src = src
      await image.decode()
    }
  })
  const withoutGlass = await page.screenshot()

  await page.evaluate(() => (window as unknown as FixtureWindow).setGlass('sidebar'))
  const withGlass = await page.screenshot()
  const { content, sidebar } = await measure(page)

  await choose('none')
  const noArtwork = await page.screenshot()

  // The control: the artwork is visible in the column at all.
  expect(await contentDifference(page, withGlass, noArtwork)).toBeGreaterThan(4)
  // Under Glass the column shows the same picture as without it, its text keeps LCD antialiasing on
  // the art, and the chat sidebar still shows the material.
  expect(await contentDifference(page, withGlass, withoutGlass)).toBeLessThan(1)
  expect(content.lcd).toBeGreaterThan(0.3)
  expect(sidebar.alpha).toBeLessThan(250)
  await page.close()
})
