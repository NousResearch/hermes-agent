import { fileURLToPath } from 'node:url'

import { type Browser, expect, type Page, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

import { launchCoreChromium } from './harness'

// Where row controls land is only real in a browser: the real rows and stylesheets, with made-up contents
// (src/test/webapp-row-alignment.fixture.tsx).

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))
const path = '/webapp-row-alignment-test'

let server: ViteDevServer
let browser: Browser
let url: string

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/webapp-row-alignment`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false },
    plugins: [
      {
        name: 'webapp-row-alignment-fixture',
        configureServer(vite) {
          vite.middlewares.use(path, async (_request, response, next) => {
            try {
              response.setHeader('Content-Type', 'text/html')
              response.end(
                await vite.transformIndexHtml(
                  path,
                  `<!doctype html>
<html lang="en" class="dark">
<head><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body><div id="root"></div>
<script type="module" src="/src/test/webapp-row-alignment.fixture.tsx"></script></body></html>`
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
  url = new URL(path, server.resolvedUrls!.local[0]).href
  browser = await launchCoreChromium()
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
})

/** Where the rows are drawn: a mouse on Desktop, or a finger in the Webapp, whose buttons take the 44px target. */
interface Screen {
  name: string
  rtl?: boolean
  scale?: number
  touch?: boolean
  width: number
}

const DESKTOP: Screen = { name: 'mouse', width: 1000 }

const SCREENS: Screen[] = [
  DESKTOP,
  { name: 'touch Webapp', touch: true, width: 1280 },
  { name: 'touch Webapp, narrow, right to left, 125%', rtl: true, scale: 1.25, touch: true, width: 390 }
]

async function open({ rtl, scale = 1, touch = false, width }: Screen = DESKTOP) {
  const page = await browser.newPage({
    hasTouch: touch,
    isMobile: touch,
    reducedMotion: 'reduce',
    viewport: { height: 1200, width }
  })

  await page.goto(rtl ? `${url}?rtl` : url)
  await page.evaluate(
    ([host, zoom]) => {
      if (host) {
        document.documentElement.dataset.hermesDesktopHost = 'browser'
      }

      document.documentElement.style.zoom = String(zoom)
      document.documentElement.style.setProperty('--browser-ui-scale', String(zoom))
    },
    [touch, scale] as const
  )
  await expect(page.locator('.photo-clear img')).toBeVisible()
  await expect(page.locator('html')).toHaveAttribute('dir', rtl ? 'rtl' : 'ltr')
  await page.evaluate(() => document.fonts.ready)

  return page
}

const box = async (page: Page, selector: string, nth = 0) => (await page.locator(selector).nth(nth).boundingBox())!

for (const screen of SCREENS) {
  const target = screen.touch ? 44 * (screen.scale ?? 1) : 0

  test(`plugin switches stand in one column whether or not a row has the ⋯ menu: ${screen.name} (#167930)`, async () => {
    const page = await open(screen)
    const lefts = await page
      .getByRole('switch')
      .evaluateAll(switches => switches.map(el => el.getBoundingClientRect().left))
    const menu = (await page.getByRole('button', { name: /Notes/ }).boundingBox())!

    expect(lefts).toHaveLength(4)
    expect(Math.max(...lefts) - Math.min(...lefts)).toBeLessThan(1)
    expect(menu.width).toBeGreaterThanOrEqual(target - 0.5)
    expect(menu.height).toBeGreaterThanOrEqual(target - 0.5)
  })

  test(`a saved key keeps its eye button inside a field as big as an empty one: ${screen.name} (#167930)`, async () => {
    const page = await open(screen)
    const empty = await box(page, '[data-testid="keys"] input', 0)
    const saved = await box(page, '[data-testid="keys"] input', 1)
    const eye = await box(page, '[data-testid="keys"] button')

    const text = await page
      .locator('[data-testid="keys"] input')
      .nth(1)
      .evaluate(el => {
        const { left, right } = el.getBoundingClientRect()
        const { direction, paddingInlineEnd } = getComputedStyle(el)
        const room = Number.parseFloat(paddingInlineEnd) * Number(document.documentElement.style.zoom || 1)

        return direction === 'rtl' ? { from: left + room, to: right } : { from: left, to: right - room }
      })

    expect(Math.abs(saved.width - empty.width)).toBeLessThan(1)
    expect(Math.abs(saved.height - empty.height)).toBeLessThan(1)
    expect(eye.width).toBeGreaterThanOrEqual(target - 0.5)
    expect(eye.height).toBeGreaterThanOrEqual(target - 0.5)
    expect(eye.x).toBeGreaterThanOrEqual(saved.x - 0.5)
    expect(eye.x + eye.width).toBeLessThanOrEqual(saved.x + saved.width + 0.5)
    expect(eye.y).toBeGreaterThanOrEqual(saved.y - 0.5)
    expect(eye.y + eye.height).toBeLessThanOrEqual(saved.y + saved.height + 0.5)
    // The value's text ends before the button on either side.
    expect(screen.rtl ? eye.x + eye.width - text.from : text.to - eye.x).toBeLessThanOrEqual(0.5)
  })
}

test('System readouts share one name column, with icon and value on the row’s middle (#167930)', async () => {
  const page = await open()
  const rows = await page.locator('[data-slot="sidebar-status"] > div').evaluateAll(all =>
    all.map(row => {
      const { bottom, top } = row.getBoundingClientRect()
      const icon = row.querySelector('svg')?.getBoundingClientRect()
      const words = [...row.querySelectorAll('span.truncate')].filter(el => !el.querySelector('span.truncate'))

      return {
        end: Math.round(words.at(-1)!.getBoundingClientRect().right),
        iconOff: icon ? Math.abs((icon.top + icon.bottom) / 2 - (top + bottom) / 2) : null,
        name: Math.round(words[0].getBoundingClientRect().left),
        valueWidth: Math.round(words.at(-1)!.getBoundingClientRect().width)
      }
    })
  )

  expect(rows).toHaveLength(3)

  for (const row of rows) {
    expect(row.name).toBe(rows[0].name)
    expect(row.end).toBe(rows[0].end)
    expect(row.iconOff).not.toBeNull()
    expect(row.iconOff!).toBeLessThanOrEqual(1)
    expect(row.valueWidth).toBeLessThan(80)
  }
})

test('a long self-improvement note goes on under its title (#167930)', async () => {
  const page = await open()
  const title = await box(page, '.review-entrance-title')

  const lines = await page
    .locator('.review-entrance-detail')
    .evaluate(el => [...el.getClientRects()].map(({ left, top }) => ({ left, top })))

  expect(lines.length).toBeGreaterThan(1)
  expect(Math.abs(lines[1].left - title.x)).toBeLessThanOrEqual(1)
  expect(lines[1].top).toBeGreaterThan(title.y)
})

/** The brightest pixel in the outer 3px of a picture's circle, and the one at its middle. */
async function brightness(page: Page, selector: string) {
  const shot = (await page.locator(selector).screenshot()).toString('base64')

  return page.evaluate(async png => {
    const image = new Image()
    image.src = `data:image/png;base64,${png}`
    await image.decode()
    const canvas = document.createElement('canvas')
    canvas.width = image.width
    canvas.height = image.height
    const pen = canvas.getContext('2d')!
    pen.drawImage(image, 0, 0)
    const { data } = pen.getImageData(0, 0, image.width, image.height)
    const middle = image.width / 2
    const at = (x: number, y: number) => data[(y * image.width + x) * 4]
    let edge = 0

    for (let y = 0; y < image.height; y++) {
      for (let x = 0; x < image.width; x++) {
        if (Math.hypot(x + 0.5 - middle, y + 0.5 - middle) > middle - 3) {
          edge = Math.max(edge, at(x, y))
        }
      }
    }

    return { edge, middle: at(Math.floor(middle), Math.floor(middle)) }
  }, shot)
}

test('a dark photo has no light ring, and a see-through picture keeps its white backing (#167465)', async () => {
  const page = await open()
  // Photo and page are the same 16/255 grey: anything brighter is a ring.
  expect((await brightness(page, '.photo-dark')).edge).toBeLessThanOrEqual(18)
  expect((await brightness(page, '.photo-clear')).middle).toBe(255)
})
