/**
 * Every attachment chip of the composer has a remove button that is visible without hovering, large
 * enough to hit, beside the name and named for screen readers (#171330). However many there are, each
 * one can be reached, and the message field and Send stay on screen.
 *
 * Real Chromium against the composer fixture, no gateway: size and hit area need a real layout.
 */

import { fileURLToPath } from 'node:url'

import { type Browser, expect, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

import { launchCoreChromium } from './harness'

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))
const KINDS = ['audio', 'file', 'folder', 'image', 'terminal', 'url', 'video']

let server: ViteDevServer
let browser: Browser
let url: string

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/composer-attachment-remove`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false },
    plugins: [
      {
        name: 'composer-attachment-remove-fixture',
        configureServer(vite) {
          vite.middlewares.use('/composer-attachment-remove-test', async (_request, response, next) => {
            try {
              response.setHeader('Content-Type', 'text/html')
              response.end(
                await vite.transformIndexHtml(
                  '/composer-attachment-remove-test',
                  `<!doctype html><html lang="en" data-hermes-desktop-host="browser" style="height:100%">
<head><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="margin:0;height:100%"><div id="root" style="height:100%"></div>
<script type="module" src="/src/test/portal-composer-alignment.fixture.tsx"></script></body></html>`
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
  url = `${server.resolvedUrls!.local[0]}composer-attachment-remove-test`
  browser = await launchCoreChromium()
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
})

for (const hasTouch of [false, true]) {
  test(`every chip's remove button is visible, easy to hit and off the name (${hasTouch ? 'touch' : 'mouse'})`, async () => {
    test.setTimeout(180_000)
    const context = await browser.newContext({ hasTouch, isMobile: hasTouch, viewport: { height: 840, width: 900 } })

    try {
      const page = await context.newPage()

      await page.goto(`${url}?stage=full`)
      await expect(page.locator('[data-portal-composer] [data-slot="composer-surface"]')).toBeVisible({
        timeout: 120_000
      })
      await page.evaluate(async kinds => {
        const store = '/src/store/composer.ts'
        const { addComposerAttachment } = await import(/* @vite-ignore */ store)

        for (const kind of kinds) {
          addComposerAttachment({ id: kind, kind, label: `${kind}-with-a-name-long-enough-to-be-cut-short.txt` })
        }
      }, KINDS)

      for (const kind of KINDS) {
        const button = page.getByRole('button', { name: new RegExp(`^Remove ${kind}-with`) })

        await expect(button).toHaveCSS('opacity', '1')

        const seen = await button.evaluate(el => {
          const box = el.getBoundingClientRect()
          const chip = el.parentElement!.querySelector('[data-slot="composer-attachment"]')!.getBoundingClientRect()

          const hits = (dx: number, dy: number) =>
            el.contains(document.elementFromPoint(box.x + box.width / 2 + dx, box.y + box.height / 2 + dy))

          // The four corners of a 24px square around the middle.
          return { gap: box.left - chip.right, hit: [-11, 11].every(dx => [-11, 11].every(dy => hits(dx, dy))) }
        })

        expect(seen.hit, kind).toBe(true)
        expect(seen.gap, kind).toBeGreaterThanOrEqual(0)
      }

      // The keyboard presses it like any button, and the chip itself never opens.
      const first = page.getByRole('button', { name: /^Remove audio-with/ })

      await first.focus()
      await page.keyboard.press('Enter')
      await expect(first).toHaveCount(0)
      await expect(page.getByRole('dialog')).toHaveCount(0)
    } finally {
      await context.close()
    }
  })
}

const PHOTOS = Array.from({ length: 12 }, (_, index) => `IMG_${4200 + index}.jpeg`)

for (const shell of ['portal', 'classic']) {
  for (const { hasTouch, height, width } of [
    { hasTouch: true, height: 667, width: 375 },
    { hasTouch: true, height: 480, width: 360 },
    { hasTouch: false, height: 480, width: 900 }
  ]) {
    test(`twelve photos: every one can be removed at ${width}x${height} (${shell}, ${hasTouch ? 'touch' : 'mouse'})`, async () => {
      test.setTimeout(180_000)
      const context = await browser.newContext({ hasTouch, isMobile: hasTouch, viewport: { height, width } })

      try {
        const page = await context.newPage()
        const tray = page.locator('[data-slot="composer-attachments"]')
        const remove = (label: string) => page.getByRole('button', { name: `Remove ${label}` })

        await page.goto(`${url}?stage=full&shell=${shell}`)
        await expect(page.locator('[data-slot="composer-surface"]')).toBeVisible({ timeout: 120_000 })
        await page.evaluate(async labels => {
          const store = '/src/store/composer.ts'
          const { addComposerAttachment } = await import(/* @vite-ignore */ store)

          for (const label of labels) {
            addComposerAttachment({ id: label, kind: 'image', label })
            await new Promise(resolve => requestAnimationFrame(resolve))
          }
        }, PHOTOS)

        await expect(remove(PHOTOS[11])).toBeAttached()
        // The one just added is in view, and the message can still be written and sent.
        await expect(remove(PHOTOS[11])).toBeInViewport({ ratio: 1 })
        await expect(tray).toBeInViewport({ ratio: 1 })
        await expect(page.locator('[data-slot="composer-rich-input"]')).toBeInViewport({ ratio: 1 })
        await expect(page.locator('[data-slot="composer-trailing-actions"] button').last()).toBeInViewport({ ratio: 1 })

        // From the keyboard: focus brings the first one into view with room for its ring.
        await remove(PHOTOS[0]).focus()
        await expect(remove(PHOTOS[0])).toBeInViewport({ ratio: 1 })

        const ring = await remove(PHOTOS[0]).evaluate(el => {
          const at = el.getBoundingClientRect()
          const clip = el.closest('[data-slot="composer-attachments"]')!.getBoundingClientRect()

          return Math.min(at.top - clip.top, clip.bottom - at.bottom, at.left - clip.left, clip.right - at.right)
        })

        expect(ring).toBeGreaterThanOrEqual(3)
        await page.keyboard.press('Enter')
        await expect(remove(PHOTOS[0])).toHaveCount(0)

        // By wheel or finger: the tray scrolls to both ends, and what is there can be pressed.
        for (const [label, top] of [
          [PHOTOS[11], 9999],
          [PHOTOS[1], 0]
        ] as const) {
          await tray.evaluate((el, to) => el.scrollTo({ top: to }), top)

          const box = (await remove(label).boundingBox())!

          await (hasTouch ? page.touchscreen.tap(box.x + 14, box.y + 14) : page.mouse.click(box.x + 14, box.y + 14))
          await expect(remove(label)).toHaveCount(0)
        }
      } finally {
        await context.close()
      }
    })
  }
}
