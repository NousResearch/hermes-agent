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

async function maxAndRatioDiff(page: Page, a: Buffer, b: Buffer): Promise<{ max: number; ratio: number }> {
  return page.evaluate(
    async ([first, second]) => {
      const decode = async (png: string) => {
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

      const [one, two] = await Promise.all([decode(first!), decode(second!)])
      let max = 0
      let differing = 0
      const pixels = one.data.length / 4

      for (let i = 0; i < one.data.length; i += 4) {
        const delta = Math.max(
          Math.abs(one.data[i]! - two.data[i]!),
          Math.abs(one.data[i + 1]! - two.data[i + 1]!),
          Math.abs(one.data[i + 2]! - two.data[i + 2]!)
        )
        max = Math.max(max, delta)
        if (delta > 2) {
          differing += 1
        }
      }

      return { max, ratio: differing / pixels }
    },
    [a.toString('base64'), b.toString('base64')]
  )
}

test('pinning a prompt leaves the artwork beside the scrolling reply unchanged', async () => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, reducedMotion: 'reduce' })

  try {
    await page.goto(url, { waitUntil: 'networkidle' })
    // Confirm the selected AVIF artwork actually resolved and decoded before comparing pixels.
    const artUrl = await page.evaluate(async () => {
      const bg = getComputedStyle(document.querySelector('[data-contrib-shell]')!).backgroundImage
      const match = /url\("([^"]+artwork-angel[^"]+)"\)/.exec(bg)
      if (!match) {
        return null
      }
      const image = new Image()
      image.src = match[1]!
      await image.decode()

      return match[1]!
    })
    expect(artUrl).toBeTruthy()

    const scrollTo = (top: number) =>
      page.evaluate(async nextTop => {
        const viewport = document.querySelector<HTMLElement>('[data-slot="aui_thread-viewport"]')!
        viewport.scrollTop = nextTop
        viewport.dispatchEvent(new Event('scroll'))
        await new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())))
      }, top)

    // Offset the pane from the window origin as a sidebar and tab bar do.
    await page.locator('[data-contrib-shell]').evaluate(el => {
      el.style.padding = '55px 8px 8px 240px'
    })

    // Verify artwork continuity at 100%, fractional 125% scale, and after a position-only move
    // (without scrolling again after the move).
    const settle = () =>
      page.evaluate(
        () => new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())))
      )

    for (const step of [
      { label: '100%', padding: '55px 8px 8px 240px', scale: 100, scroll: true },
      { label: '125%', padding: '55px 8px 8px 240px', scale: 125, scroll: true },
      { label: 'moved', padding: '55px 200px 8px 48px', scale: 100, scroll: false }
    ]) {
      await setScale(page, step.scale)
      if (step.scroll) {
        await page.locator('[data-contrib-shell]').evaluate((el, padding) => {
          el.style.padding = padding
        }, step.padding)
        await scrollTo(900)
      } else {
        // Keep the prompt pinned at scrollTop=900, then move the pane without scrolling.
        await scrollTo(900)
        await page.locator('[data-contrib-shell]').evaluate((el, padding) => {
          el.style.padding = padding
          window.dispatchEvent(new Event('resize'))
        }, step.padding)
        await settle()
      }
      const edge = page.locator('[data-sticky-prompt-edge]')
      await expect(edge).toHaveCSS('opacity', '1')
      const { x, y, width } = (await edge.boundingBox())!
      const clip = { x: Math.round(x + width - 320), y: Math.round(y + 1), width: 280, height: 18 }
      const pinned = await page.screenshot({ clip })

      if (step.label === '100%') {
        // Positive control: replacing ONLY the edge painter with the old flat fill visibly cuts
        // a stripe through the artwork, proving the edge actively paints the aligned picture.
        await edge.evaluate(el => {
          el.style.background = 'var(--portal-surface-stage)'
        })
        const flatEdge = await page.screenshot({ clip })
        await edge.evaluate(el => {
          el.style.removeProperty('background')
        })
        const control = await maxAndRatioDiff(page, pinned, flatEdge)
        expect(control.max).toBeGreaterThan(5)
      }

      await scrollTo(0)
      await expect(edge).toHaveCount(0)
      const rest = await page.screenshot({ clip })
      const diff = await maxAndRatioDiff(page, pinned, rest)
      expect(diff.ratio, `${step.label} differing pixel ratio`).toBeLessThanOrEqual(0.01)
      expect(diff.max, `${step.label} max channel delta`).toBeLessThanOrEqual(3)
    }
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
