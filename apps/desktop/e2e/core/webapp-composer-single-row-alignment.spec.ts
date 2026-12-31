/**
 * The Portal single-row composer shares ONE vertical centreline: `+`, the placeholder/typed editor,
 * the model and effort pills, the mic split button and the circular voice/send button all sit on the
 * card's own centre at every chat-text scale, and the row still grows upward without moving `+`.
 *
 * Real Chromium against the fixture (`src/test/portal-composer-alignment.fixture.tsx`), no gateway:
 * the geometry is read off the painted layout. This guards the regression where the editor's scaled
 * line-height made a single-row editor taller than the 36px control lane, and the body's
 * `align-items: end` then dropped the model/effort/mic/send lane below the centreline.
 */

import { fileURLToPath } from 'node:url'

import { type Browser, expect, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

import { launchCoreChromium } from './harness'

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))

/** The chat-text presets (`store/chat-text-scale.ts`), as `--chat-text-scale-relative` (Default 110). */
const SCALES = [90, 100, 110, 125, 150, 175].map(preset => preset / 110)

let server: ViteDevServer
let browser: Browser
let url: string

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/portal-composer-alignment`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false },
    plugins: [
      {
        name: 'portal-composer-alignment-fixture',
        configureServer(vite) {
          vite.middlewares.use('/portal-composer-alignment-test', async (_request, response, next) => {
            try {
              response.setHeader('Content-Type', 'text/html')
              response.end(
                await vite.transformIndexHtml(
                  '/portal-composer-alignment-test',
                  `<!doctype html>
<html lang="en" data-hermes-desktop-host="browser" style="height:100%">
<head><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="margin:0;height:100%;overflow:hidden"><div id="root" style="height:100%"></div>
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
  url = `${server.resolvedUrls!.local[0]}portal-composer-alignment-test`
  browser = await launchCoreChromium()
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
})

/** Vertical centres (border-box) of the single row's controls, read from the live layout. */
function readCentres() {
  const centre = (selector: string) => {
    const el = document.querySelector<HTMLElement>(`[data-portal-composer] ${selector}`)

    if (!el) {
      return null
    }

    const box = el.getBoundingClientRect()

    return box.width === 0 && box.height === 0 ? null : (box.top + box.bottom) / 2
  }

  return {
    attach: centre('[data-slot="composer-leading-actions"] button'),
    cardHeight: document.querySelector<HTMLElement>('[data-portal-composer] [data-slot="composer-surface"]')!
      .getBoundingClientRect().height,
    effort: centre("[data-testid='reasoning-pill']"),
    field: centre('.portal-composer-field'),
    grown: Boolean(document.querySelector('[data-portal-composer] .portal-composer-body[data-expanded]')),
    mic: centre('.portal-composer-mic'),
    model: centre("[data-testid='model-pill']"),
    placeholder: centre('.portal-composer-placeholder'),
    send: centre('.portal-composer-send, .portal-composer-talk, .portal-composer-stop'),
    toggle: centre('.portal-composer-voice-toggle'),
    tools: centre('.portal-composer-tools')
  }
}

test('single-row composer: every control shares one centre at every chat-text scale', async () => {
  test.setTimeout(180_000)

  const page = await browser.newPage({ viewport: { width: 1280, height: 840 }, reducedMotion: 'reduce' })

  try {
    await page.goto(url)
    await expect(page.locator('[data-portal-composer] [data-slot="composer-surface"]')).toBeVisible({ timeout: 120_000 })

    for (const scale of SCALES) {
      await page.evaluate(value => document.documentElement.style.setProperty('--chat-text-scale-relative', String(value)), scale)
      await page.waitForTimeout(150)

      const m = await page.evaluate(readCentres)
      const label = `scale ${scale.toFixed(3)}`

      // The single row, not the grown/own-row layout.
      expect(m.grown, label).toBe(false)
      expect(m.tools, label).not.toBeNull()
      expect(m.effort, label).not.toBeNull() // the effort pill stays in the wide lane
      expect(m.placeholder, label).not.toBeNull()

      // The card stays one 54px strip: the editor's one-line box IS the 36px control lane.
      expect(m.cardHeight, label).toBeCloseTo(54, 0)

      for (const [name, cy] of Object.entries({ attach: m.attach, effort: m.effort, field: m.field, mic: m.mic, model: m.model, placeholder: m.placeholder, send: m.send, toggle: m.toggle })) {
        expect(cy, `${label}: ${name} is painted`).not.toBeNull()
        expect(Math.abs(cy! - m.tools!), `${label}: ${name} shares the lane centre`).toBeLessThanOrEqual(0.5)
      }
    }

    // Grown: the editor takes its own row and the card grows upward; `+` and the actions stay put.
    await page.evaluate(() => document.documentElement.style.setProperty('--chat-text-scale-relative', '1'))
    const attachTop = () => page.locator('[data-slot="composer-leading-actions"] button').boundingBox().then(b => b!.y)
    const before = await attachTop()

    await page.locator('[data-slot="composer-rich-input"]').first().click()
    for (let line = 0; line < 6; line++) {
      await page.keyboard.down('Shift')
      await page.keyboard.press('Enter')
      await page.keyboard.up('Shift')
      await page.keyboard.type(`line ${line}`)
    }

    await expect(page.locator('[data-portal-composer] .portal-composer-body[data-expanded]')).toHaveCount(1, {
      timeout: 10_000
    })
    expect(await attachTop()).toBeCloseTo(before, 0)
  } finally {
    await page.close()
  }
})

// jsdom has no layout, so "the buttons stay on screen" can only be checked here (#176477).
test('failed image prompt: a long text never pushes its buttons out of the chat column', async () => {
  test.setTimeout(180_000)

  const page = await browser.newPage({ viewport: { width: 1280, height: 840 }, reducedMotion: 'reduce' })

  try {
    await page.goto(url)
    await expect(page.locator('[data-portal-composer] [data-slot="composer-surface"]')).toBeVisible({ timeout: 120_000 })
    await page.evaluate(async () => {
      const hooks = '/src/app/session/hooks/use-prompt-actions'
      const { captureSubmissionDestination } = await import(/* @vite-ignore */ `${hooks}/submission-destination.ts`)
      const { preparedSubmissionKey, writePreparedSubmission } = await import(/* @vite-ignore */ `${hooks}/prepared-submissions.ts`)
      const session = 'portal-composer-alignment'
      const destination = captureSubmissionDestination(session, async () => undefined)
      const attachments = [{ id: 'photo', kind: 'image', label: 'photo.png' }]
      const text = 'Use these real photos to create the characters. '.repeat(20)

      await writePreparedSubmission(preparedSubmissionKey(session, destination, text, attachments), {
        id: 'failed', owner: destination.owner, text, attachments, params: {}
      })
    })
    await page.reload()

    const column = page.locator('[data-slot="composer-above"]')

    for (const width of [1280, 480]) {
      await page.setViewportSize({ width, height: 840 })

      for (const name of ['Restore image draft', 'Discard']) {
        await expect(column.getByRole('button', { name })).toBeInViewport({ ratio: 1, timeout: 60_000 })
      }

      expect(await column.evaluate(el => el.scrollWidth - el.clientWidth), `width ${width}`).toBeLessThanOrEqual(0)
    }
  } finally {
    await page.close()
  }
})

test('project tab: the label is cut only once the folder path has given up its room', async () => {
  test.setTimeout(180_000)

  const page = await browser.newPage({ viewport: { width: 1280, height: 840 }, reducedMotion: 'reduce' })

  const read = () =>
    page.locator('.portal-project-tab-trigger').evaluate(tab => {
      const name = tab.querySelector<HTMLElement>('.portal-project-tab-name')!
      const path = tab.querySelector<HTMLElement>('.portal-project-tab-path')
      const text = document.createRange()
      const edges = tab.getBoundingClientRect()
      const card = document.querySelector('[data-portal-composer] [data-slot="composer-surface"]')!.getBoundingClientRect()

      text.selectNodeContents(name)

      return {
        // scrollWidth rounds away a sub-pixel cut; an ellipsis splits the text into two boxes.
        cut: text.getClientRects().length > 1,
        iconWidth: tab.querySelector<HTMLElement>('.codicon')!.getBoundingClientRect().width,
        overhang: Math.max(edges.right - card.right, card.left - edges.left),
        pathWidth: path?.getBoundingClientRect().width ?? 0
      }
    })

  const openIn = (cwd: string) =>
    page.evaluate(async folder => {
      const { setNewChatWorkspaceTarget } = await import(/* @vite-ignore */ `${'/src/store'}/session.ts`)

      setNewChatWorkspaceTarget(folder || null)
    }, cwd)

  try {
    await page.goto(url)

    const name = page.locator('.portal-project-tab-name')

    await expect(name).toHaveText('Choose a project', { timeout: 120_000 })
    await page.evaluate(async () => {
      // A new chat's composer is narrower than a running conversation's.
      document.querySelector<HTMLElement>('[data-chat-surface]')!.dataset.chatLanding = 'true'
      await document.fonts.ready
    })

    for (const width of [1280, 640, 390]) {
      await page.setViewportSize({ width, height: 840 })

      for (const scale of [0.9, 1, 1.1, 1.25, 1.5, 1.75]) {
        await page.evaluate(value => {
          document.documentElement.style.setProperty('zoom', String(value))
          document.documentElement.style.setProperty('--browser-ui-scale', String(value))
        }, scale)

        const label = `width ${width}, UI scale ${scale}`

        await openIn('')
        await expect(name).toHaveText('Choose a project')
        const empty = await read()

        expect(empty.cut, `${label}: Choose a project`).toBe(false)
        expect(empty.overhang, `${label}: the empty tab stays on the composer`).toBeLessThanOrEqual(0)

        await openIn('/work/a-really-long-folder-name-for-the-storefront-rewrite-project')
        await expect(name).toHaveText(/^a-really-long/)
        const long = await read()

        if (width === 1280 && scale === 1) {
          expect(long.cut, `${label}: a long name fits`).toBe(false)
          expect(long.pathWidth, `${label}: its path shows too`).toBeGreaterThan(1)
        }

        expect(long.cut && long.pathWidth > 1, `${label}: the path gives way before the name`).toBe(false)
        expect(long.iconWidth, `${label}: the folder icon keeps its size`).toBeCloseTo(empty.iconWidth, 0)
        expect(long.overhang, `${label}: the tab stays on the composer`).toBeLessThanOrEqual(0)
      }
    }
  } finally {
    await page.close()
  }
})
