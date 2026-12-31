/**
 * Scrolled to the end, the last line of a chat is painted in full wherever a chat is shown. The
 * docked message box hides the text behind it by fading the transcript out (app/chat/stage.css), and
 * the same fade with no box over it erased the end of a subagent's watch window for good.
 *
 * Real Chromium against `src/test/transcript-end.fixture.tsx`: only its pixels show what a mask eats.
 */

import { fileURLToPath } from 'node:url'

import { type Browser, expect, type Locator, type Page, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

import { launchCoreChromium } from './harness'

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))
const PATH = '/transcript-end-test'

/** Every place that shows a transcript, and whether a message box is docked over its end there. */
const PLACES: { docked: boolean; name: string; query?: string }[] = [
  { docked: true, name: 'docked' },
  { docked: true, name: 'status-line' },
  { docked: true, name: 'tray' },
  { docked: true, name: 'read-only' },
  { docked: true, name: 'split' },
  { docked: true, name: 'held' },
  { docked: true, name: 'held', query: '&box=tall' },
  { docked: true, name: 'voice-call' },
  { docked: true, name: 'voice-call', query: '&box=tall' },
  { docked: true, name: 'hud' },
  { docked: true, name: 'classic' },
  { docked: false, name: 'watch', query: '&win=secondary&watch=1' },
  { docked: false, name: 'trial-ended' },
  { docked: false, name: 'popped-out' },
  { docked: false, name: 'room' }
]

let server: ViteDevServer
let browser: Browser
let origin: string

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/transcript-end`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false },
    plugins: [
      {
        name: 'transcript-end-fixture',
        configureServer(vite) {
          vite.middlewares.use(PATH, async (_request, response, next) => {
            try {
              response.setHeader('Content-Type', 'text/html')
              response.end(
                await vite.transformIndexHtml(
                  PATH,
                  `<!doctype html>
<html lang="en" data-hermes-desktop-host="browser" style="height:100%">
<head><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="margin:0;height:100%;overflow:hidden"><div id="root" style="height:100%"></div>
<script type="module" src="/src/test/transcript-end.fixture.tsx"></script></body></html>`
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
  origin = server.resolvedUrls!.local[0]!.replace(/\/$/, '')
  browser = await launchCoreChromium()
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
})

/** Opens a place; loads it again when one of its many dev modules was dropped on the way. */
const open = (page: Page, query: string, ready: Locator) =>
  expect(async () => {
    await page.goto(`${origin}${PATH}?${query}`)
    await expect(ready).toBeAttached({ timeout: 40_000 })
  }).toPass({ timeout: 130_000 })

const TRANSCRIPTS = '[data-slot="aui_thread-viewport"], [data-slot="held-exchange"], [data-room-transcript]'

/** Scrolls every transcript to its end; returns each one's last line and whether it can go further. */
const toEnd = (page: Page) =>
  page.evaluate(async TRANSCRIPTS => {
    const scrollers = [
      ...document.querySelectorAll<HTMLElement>(TRANSCRIPTS)
    ].filter(scroller => scroller.innerText.includes('Last line'))

    for (let pass = 0; pass < 6; pass++) {
      scrollers.forEach(scroller => (scroller.scrollTop = scroller.scrollHeight))
      await new Promise(resolve => setTimeout(resolve, 60))
    }

    return scrollers.map(scroller => {
      // A held message ends with the way to sign up, under its answer.
      const last =
        scroller.querySelector('.discovery-held-action') ??
        [...scroller.querySelectorAll('p, li')].findLast(line => line.textContent?.startsWith('Last line'))!
      const range = document.createRange()
      range.selectNodeContents(last)
      const { height, width, x, y } = range.getBoundingClientRect()

      return { below: scroller.getBoundingClientRect().bottom - (y + height), height, width, x, y }
    })
  }, TRANSCRIPTS)

/** How much ink a clip holds, against its own corner pixel. */
async function ink(page: Page, clip: { height: number; width: number; x: number; y: number }) {
  const png = (await page.screenshot({ clip })).toString('base64')

  return page.evaluate(async data => {
    const image = await createImageBitmap(await (await fetch(`data:image/png;base64,${data}`)).blob())
    const context = new OffscreenCanvas(image.width, image.height).getContext('2d')!
    context.drawImage(image, 0, 0)
    const { data: pixels } = context.getImageData(0, 0, image.width, image.height)
    let sum = 0

    for (let i = 0; i < pixels.length; i += 4) {
      for (const channel of [0, 1, 2]) {
        sum += Math.abs(pixels[i + channel]! - pixels[channel]!)
      }
    }

    return sum
  }, png)
}

for (const place of PLACES) {
  test(`the last line is whole at the end of the scroll: ${place.name}${place.query ?? ''}`, async () => {
    test.setTimeout(180_000)

    // A watch window's own size; a wide page would leave its short last line outside the faded column.
    const page = await browser.newPage({ reducedMotion: 'reduce', viewport: { height: 720, width: place.name === 'split' ? 1100 : 540 } })

    try {
      for (const kind of ['plain', 'artwork', 'backdrop']) {
        await open(page, `place=${place.name}&page=${kind}${place.query ?? ''}`, page.getByText(/^Last line/).last())

        const boxes = place.docked ? (place.name === 'split' ? 2 : 1) : 0
        await expect(page.locator('[data-composer-docked]')).toHaveCount(boxes)

        if (place.name === 'tray') {
          await expect(page.getByText('And book the hotel')).toBeVisible()
        }

        // Late measurements (trays, fonts) move the end: wait until it stands still.
        await expect(async () => {
          const before = await toEnd(page)
          await page.waitForTimeout(300)
          expect(await toEnd(page)).toEqual(before)
        }).toPass({ timeout: 20_000 })

        const lines = await toEnd(page)
        expect(lines).toHaveLength(place.name === 'split' ? 2 : 1)
        // Still so once everything has settled: a box that left takes its fade with it.
        await expect(page.locator('[data-composer-docked]')).toHaveCount(boxes)

        for (const [index, line] of lines.entries()) {
          const label = `${kind}, transcript ${index}`
          expect(line.below, `${label}: inside the transcript`).toBeGreaterThanOrEqual(0)

          const painted = await ink(page, line)
          // The same line with nothing over it: no message box, and a mask that hides nothing, because
          // a masked layer smooths its text in grey and a plain one in colour.
          const bare = await page.addStyleTag({
            content: `:is([data-slot='aui_thread-viewport'], [data-slot='held-exchange']) { mask-image: linear-gradient(#000, #000) !important; }
              [data-slot='composer-dock'], [data-slot='free-tier-paused-bar'] { opacity: 0 !important; }`
          })
          await page.waitForTimeout(200)
          const whole = await ink(page, line)
          await bare.evaluate(style => (style as unknown as Element).remove())
          await page.waitForTimeout(200)

          expect(whole, `${label}: there is a line to read`).toBeGreaterThan(3000)
          expect(painted / whole, `${label}: painted in full`).toBeGreaterThan(0.97)
        }
      }
    } finally {
      await page.close()
    }
  })
}

/** The largest difference between two shots of a clip, over every pixel and channel. */
async function difference(page: Page, one: string, other: string) {
  return page.evaluate(
    async shots => {
      const [a, b] = await Promise.all(
        shots.map(async data => {
          const image = await createImageBitmap(await (await fetch(`data:image/png;base64,${data}`)).blob())
          const context = new OffscreenCanvas(image.width, image.height).getContext('2d')!
          context.drawImage(image, 0, 0)

          return context.getImageData(0, 0, image.width, image.height).data
        })
      )

      return a!.reduce((most, value, i) => Math.max(most, Math.abs(value - b![i]!)), 0)
    },
    [one, other]
  )
}

for (const place of ['docked', 'held', 'voice-call']) {
  test(`text scrolling behind the docked box cannot be read: ${place}`, async () => {
    test.setTimeout(180_000)

    const page = await browser.newPage({ reducedMotion: 'reduce', viewport: { height: 720, width: 540 } })

    try {
      for (const kind of ['plain', 'artwork', 'backdrop']) {
        await open(page, `place=${place}&page=${kind}`, page.getByText(/^Last line/).last())
        await expect(page.locator('[data-composer-docked]')).toHaveCount(1)
        await toEnd(page)

        const dock = (await page.locator('[data-slot="composer-dock"]').boundingBox())!
        const card = (await page.locator('[data-slot="composer-surface"]').boundingBox())!
        const tab = (await page.locator('.portal-project-tab-trigger').boundingBox())!
        const beside = tab.x + tab.width + 4
        // Around the box the stage shows in two strips across the dock: beside the project tab, once the
        // fade is over, and under the box, which only a held message reaches (a transcript ends behind it).
        const above = { height: card.y - dock.y - 18, width: dock.x + dock.width - beside, x: beside, y: dock.y + 17 }
        const under = card.y + card.height + 1
        const below = { height: dock.y + dock.height - under, width: dock.width, x: dock.x, y: under }

        const shot = async (clip: typeof above, css: string) => {
          const style = await page.addStyleTag({ content: `:root { --test: 1 } ${css}` })
          await page.waitForTimeout(80)
          const png = (await page.screenshot({ clip })).toString('base64')
          await style.evaluate(element => (element as unknown as Element).remove())

          return png
        }

        const uncovered = `:is([data-slot='aui_thread-viewport'], [data-slot='held-exchange']) { mask-image: none !important }
          [data-slot='composer-dock']::before { content: none !important }`
        const noText = `:is([data-slot='aui_thread-content'], .discovery-held-column) { visibility: hidden !important }`
        const text = async (clip: typeof above, css: string) =>
          difference(page, await shot(clip, css), await shot(clip, css + noText))
        const most = { above: 0, aboveBare: 0, below: 0, belowBare: 0 }

        // The wheel, as a reader would: a transcript moved by script goes back to its end.
        await page.mouse.move(dock.x + dock.width / 2, 200)
        await page.mouse.wheel(0, -300)

        for (let step = 0; step < 6; step++) {
          await page.mouse.wheel(0, -7)
          await page.waitForTimeout(80)
          most.above = Math.max(most.above, await text(above, ''))
          most.aboveBare = Math.max(most.aboveBare, await text(above, uncovered))

          if (place === 'held') {
            most.below = Math.max(most.below, await text(below, ''))
            most.belowBare = Math.max(most.belowBare, await text(below, uncovered))
          }
        }

        expect(most.aboveBare, `${kind}: text does run behind the box`).toBeGreaterThan(60)
        expect(most.above, `${kind}: none of it shows above the box`).toBeLessThanOrEqual(3)

        if (place === 'held') {
          expect(most.belowBare, `${kind}: text does run under the box`).toBeGreaterThan(60)
          expect(most.below, `${kind}: none of it shows under the box`).toBeLessThanOrEqual(3)
        }
      }
    } finally {
      await page.close()
    }
  })
}

test('a chat with nothing to scroll has no cover behind the box', async () => {
  test.setTimeout(180_000)

  const page = await browser.newPage({ reducedMotion: 'reduce', viewport: { height: 720, width: 540 } })

  try {
    for (const kind of ['plain', 'artwork', 'backdrop']) {
      await open(page, `place=empty&page=${kind}`, page.locator('[data-composer-docked]'))

      const cover = await page.evaluate(() => [
        getComputedStyle(document.querySelector('[data-slot="composer-dock"]')!, '::before').content,
        getComputedStyle(document.querySelector('[data-slot="aui_thread-viewport"]')!).maskImage
      ])

      expect(cover, kind).toEqual(['none', 'none'])
    }
  } finally {
    await page.close()
  }
})
