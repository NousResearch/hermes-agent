import { fileURLToPath } from 'node:url'

import { type Browser, expect, type Page, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

import { launchCoreChromium } from './harness'

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))
const ROUTE = '/transcript-text-scale-test'
let server: ViteDevServer
let browser: Browser
let page: Page

// Each line's size at the Default preset (110%, the redesign's Figma sizes), found by its words
// (or by `scope` alone when it has none of its own).
const LINES = {
  diffCounts: { at: 10, scope: "[data-slot='aui_thread-content']", text: '+1' },
  diffLine: { at: 11.2, scope: '[data-file-edit]', text: 'bar' },
  toolCommand: { at: 11.2, scope: "[data-slot='aui_thread-content']", text: '$ tail build.log' },
  exitBadge: { at: 9.6, scope: "[data-slot='aui_thread-content']", text: 'exit 1' },
  toolCount: { at: 10, scope: "[data-tool-count='1']", text: '3 results' },
  toolDuration: { at: 10, scope: "[data-tool-count='1']", text: '2.0s' },
  liveRowCount: { at: 10, scope: "[data-tool-count='2']", text: '4 results' },
  usageGauge: { at: 10.4, scope: "[data-slot='aui_system-message-root']", text: /Today {2}\[\|\|/ },
  roomAuthor: { at: 12, scope: "[data-room-message='user']", text: 'Teknium' },
  roomNotice: { at: 12, scope: '[data-room-notice]', text: 'scout failed' },
  roomPaused: { at: 11, scope: "[data-testid='room-paused'] > strong" },
  roomContinued: { at: 12, scope: "[data-testid='room-continued']" },
  roomTyping: { at: 12, scope: '[data-room-typing]', text: /^scout · working/ }
} as const satisfies Record<string, { at: number; scope: string; text?: RegExp | string }>

type Line = keyof typeof LINES

const locate = (line: Line) => {
  const entry: { scope: string; text?: RegExp | string } = LINES[line]

  return entry.text === undefined ? page.locator(entry.scope) : page.locator(entry.scope).getByText(entry.text, { exact: true })
}

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/transcript-text-scale`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false },
    plugins: [
      {
        name: 'transcript-text-scale-fixture',
        configureServer(vite) {
          vite.middlewares.use(ROUTE, async (_request, response, next) => {
            try {
              response.setHeader('Content-Type', 'text/html')
              response.end(
                await vite.transformIndexHtml(
                  ROUTE,
                  `<!doctype html>
<html lang="en" data-hermes-desktop-host="browser" style="height:100%">
<head><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="margin:0;height:100%"><div id="root" style="height:100%"></div>
<script type="module" src="/src/test/transcript-text-scale.fixture.tsx"></script></body></html>`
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
  browser = await launchCoreChromium()
  page = await browser.newPage({ viewport: { width: 1280, height: 1200 }, reducedMotion: 'reduce' })
  await page.goto(`${server.resolvedUrls!.local[0]}${ROUTE.slice(1)}`)
  // The settled turn's work sits in one "Worked for" fold on each side of what it wrote: the edit, then the
  // command and search.
  const closedFolds = page.locator("[data-slot='aui_turn-work-summary'] button[aria-expanded='false']")
  await expect(closedFolds).toHaveCount(2)
  await closedFolds.first().click()
  await closedFolds.click()
  // A terminal row opens on demand; its command and exit badge paint only then.
  await page.locator("[data-slot='aui_thread-content'] button[aria-expanded='false']", { hasText: 'tail build.log' }).click()

  for (const line of Object.keys(LINES) as Line[]) {
    await expect(locate(line)).toBeAttached()
  }
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
})

/** The computed font size (px) of `line` with the chat text scale at `preset` percent. */
async function fontSizeAt(line: Line, preset: number): Promise<number> {
  await page.evaluate(async value => {
    ;(window as unknown as { setChatTextScale: (value: number) => void }).setChatTextScale(value)
    await new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())))
  }, preset)

  return locate(line).evaluate(element => Number.parseFloat(getComputedStyle(element).fontSize))
}

/** The line is its Figma size at Default and grows with the chat text scale (175% is 175/110 of it).
 *  Polled, setting the scale on each read: the dev server can reload the page when it optimizes a
 *  late dependency, and the reload resets the preset. */
async function expectScales(line: Line) {
  const base = LINES[line].at

  await expect.poll(() => fontSizeAt(line, 110), { message: `${line} at Default` }).toBeCloseTo(base, 1)
  await expect.poll(() => fontSizeAt(line, 175), { message: `${line} at 175%` }).toBeCloseTo((base * 175) / 110, 1)
}

test.describe('the redesigned transcript at every chat text size', () => {
  test("a group room's author, notice and typing lines grow with the chat text", async () => {
    await expectScales('roomAuthor')
    await expectScales('roomNotice')
    await expectScales('roomTyping')
  })

  test("a paused or continued discussion's line grows with the chat text", async () => {
    await expectScales('roomPaused')
    await expectScales('roomContinued')
  })

  // A live run is one row per call now, not a summary over a one-line ticker (532a8133ae01).
  test("a single call's count and duration, and a live run's row count, grow with the chat text", async () => {
    await expectScales('toolCount')
    await expectScales('toolDuration')
    await expectScales('liveRowCount')
  })

  test('a /usage plan gauge grows with the chat text', async () => {
    await expectScales('usageGauge')
  })

  test("a file edit's +/- counts grow with the chat text", async () => {
    await expectScales('diffCounts')
  })

  test("a tool's diff, command and exit badge grow with the chat text", async () => {
    await expectScales('diffLine')
    await expectScales('toolCommand')
    await expectScales('exitBadge')
  })
})
