import { fileURLToPath } from 'node:url'

import { type Browser, expect, type Page, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

import { launchCoreChromium } from './harness'

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))
let server: ViteDevServer
let browser: Browser
let url: string

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/webapp-scaled-chat`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false },
    plugins: [
      {
        name: 'webapp-scaled-chat-fixture',
        configureServer(vite) {
          vite.middlewares.use('/webapp-scaled-chat-test', async (_request, response, next) => {
            try {
              response.setHeader('Content-Type', 'text/html')
              response.end(
                await vite.transformIndexHtml(
                  '/webapp-scaled-chat-test',
                  `<!doctype html>
<html lang="en" data-hermes-desktop-host="browser" data-artwork-dark="angel" style="height:100%">
<head><meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="/src/app/redesign/portal-artwork.css">
<link rel="stylesheet" href="/src/app/redesign/portal-shell.css"></head>
<body style="margin:0;height:100%;overflow:hidden">
<div data-contrib-shell style="height:100%"><div id="root" data-tree-group="stage" data-zone-pane="workspace" style="height:100%"></div></div>
<script type="module" src="/src/test/webapp-scaled-chat.fixture.tsx"></script></body></html>`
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
  url = `${server.resolvedUrls!.local[0]}webapp-scaled-chat-test`
  browser = await launchCoreChromium()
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
}

test('pinning a prompt leaves the artwork beside the scrolling reply unchanged', async () => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, reducedMotion: 'reduce' })

  try {
    await page.goto(url, { waitUntil: 'networkidle' })
    // Offset the pane from the window origin as a sidebar and tab bar do.
    await page.locator('[data-contrib-shell]').evaluate(el => {
      el.style.padding = '55px 8px 8px 240px'
    })
    const viewport = page.locator('[data-slot="aui_thread-viewport"]')
    await viewport.hover()
    await page.mouse.wheel(0, 900)
    const edge = page.locator('[data-sticky-prompt-edge]')
    await expect(edge).toHaveCSS('opacity', '1')
    const { x, y, width } = (await edge.boundingBox())!
    // An empty stretch of the picture to the right of the fixture's short reply lines.
    const clip = { x: x + width - 320, y: y + 1, width: 280, height: 18 }
    const pinned = await page.screenshot({ clip })
    await page.mouse.wheel(0, -1200)
    await expect(edge).toHaveCount(0)
    const rest = await page.screenshot({ clip })

    // The mask blends two copies of the same pixel. Allow one rounding step per channel.
    const maxDifference = await page.evaluate(async images => {
      const canvas = document.createElement('canvas')
      const context = canvas.getContext('2d')!

      for (const png of images) {
        const image = new Image()
        image.src = `data:image/png;base64,${png}`
        await image.decode()
        context.drawImage(image, 0, 0)
        context.globalCompositeOperation = 'difference'
      }

      const { data } = context.getImageData(0, 0, canvas.width, canvas.height)
      let max = 0

      for (let i = 0; i < data.length; i += 4) {
        max = Math.max(max, data[i]!, data[i + 1]!, data[i + 2]!)
      }

      return max
    }, [pinned.toString('base64'), rest.toString('base64')])

    expect(maxDifference).toBeLessThanOrEqual(1)
  } finally {
    await page.close()
  }
})

test('sticky-prompt clip, edge fade, and jump button stay aligned across Webapp UI scales', async () => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, reducedMotion: 'reduce' })

  try {
    await page.goto(url)
    const jump = page.getByRole('button', { name: 'Scroll to bottom' })
    await expect(jump).toBeVisible()

    for (const percent of [100, 125, 150, 80, 200]) {
      const scale = percent / 100
      await setScale(page, percent)

      await page.evaluate(async () => {
        const viewport = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
        viewport.scrollTop = 900
        viewport.dispatchEvent(new Event('scroll'))
        await new Promise<void>(resolve => {
          requestAnimationFrame(() => requestAnimationFrame(() => resolve()))
        })
      })

      await expect
        .poll(
          async () =>
            page.evaluate(() => {
              const dock = document.querySelector<HTMLElement>('[data-slot="composer-dock"]')!
              const jumpButton = document.querySelector<HTMLElement>('.thread-jump-button')!
              const prompt = document.querySelector<HTMLElement>('[data-slot="aui_user-message-root"]')!
              const edge = document.querySelector<HTMLElement>('[data-slot="aui_sticky-prompt-edge"]')!
              const reply = document.querySelector<HTMLElement>('[data-slot="aui_response-group"]')!
              const child = reply.querySelector<HTMLElement>('[data-testid="reply-line-1"]')!

              const dockRect = dock.getBoundingClientRect()
              const jumpRect = jumpButton.getBoundingClientRect()
              const promptRect = prompt.getBoundingClientRect()
              const edgeRect = edge.getBoundingClientRect()
              const replyRect = reply.getBoundingClientRect()
              const probeX = replyRect.left + Math.min(40, replyRect.width / 2)
              const probeY = promptRect.bottom + 10
              const hitBelowPrompt = document.elementFromPoint(probeX, probeY)
              // Beside the right-aligned bubble, just above the prompt's lower edge: the clip hides the reply here.
              const hitAbovePromptEdge = document.elementFromPoint(probeX, promptRect.bottom - 4)

              const childClip = getComputedStyle(child).getPropertyValue('--sticky-prompt-clip').trim()
              const hostClip = getComputedStyle(reply).getPropertyValue('--sticky-prompt-clip').trim()

              return {
                childInheritsClip: childClip === hostClip || Number.parseFloat(childClip) !== 0,
                edgeDelta: Math.abs(edgeRect.top - promptRect.bottom),
                jumpGap: Math.abs(dockRect.top - jumpRect.bottom),
                replyClippedAbovePromptEdge: !(hitAbovePromptEdge && reply.contains(hitAbovePromptEdge)),
                replyVisibleBelowPrompt: Boolean(hitBelowPrompt && reply.contains(hitBelowPrompt))
              }
            }),
          { message: `aligned at ${percent}% UI scale`, timeout: 5000 }
        )
        .toEqual({
          childInheritsClip: false,
          edgeDelta: expect.any(Number),
          jumpGap: expect.any(Number),
          replyClippedAbovePromptEdge: true,
          replyVisibleBelowPrompt: true
        })

      const metrics = await page.evaluate(() => {
        const dock = document.querySelector<HTMLElement>('[data-slot="composer-dock"]')!
        const jumpButton = document.querySelector<HTMLElement>('.thread-jump-button')!
        const prompt = document.querySelector<HTMLElement>('[data-slot="aui_user-message-root"]')!
        const edge = document.querySelector<HTMLElement>('[data-slot="aui_sticky-prompt-edge"]')!

        return {
          edgeDelta: Math.abs(edge.getBoundingClientRect().top - prompt.getBoundingClientRect().bottom),
          jumpGap: Math.abs(dock.getBoundingClientRect().top - jumpButton.getBoundingClientRect().bottom)
        }
      })

      expect(metrics.edgeDelta).toBeLessThanOrEqual(2 * scale + 1)
      expect(metrics.jumpGap).toBeLessThanOrEqual(12 * scale)
    }
  } finally {
    await page.close()
  }
})
