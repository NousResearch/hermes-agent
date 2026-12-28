import { fileURLToPath } from 'node:url'

import { type Browser, expect, type Page, test } from '@playwright/test'
import { createServer, type ViteDevServer } from 'vite'

import { launchCoreChromium } from './harness'

const desktopRoot = fileURLToPath(new URL('../..', import.meta.url))
let server: ViteDevServer
let browser: Browser
let baseUrl: string

test.beforeAll(async () => {
  server = await createServer({
    cacheDir: `${desktopRoot}/node_modules/.cache/tool-group-grid-containment`,
    configFile: `${desktopRoot}/vite.config.ts`,
    root: desktopRoot,
    server: { host: '127.0.0.1', port: 0, strictPort: false },
    plugins: [
      {
        name: 'tool-group-grid-containment-fixture',
        configureServer(vite) {
          vite.middlewares.use('/tool-group-grid-containment-test', async (request, response, next) => {
            try {
              response.setHeader('Content-Type', 'text/html')
              response.end(
                await vite.transformIndexHtml(
                  request.url || '/tool-group-grid-containment-test',
                  `<!doctype html>
<html lang="en" data-hermes-desktop-host="browser" style="height:100%">
<head><meta name="viewport" content="width=device-width, initial-scale=1"></head>
<body style="margin:0;min-height:100%"><div id="root"></div>
<script type="module" src="/src/test/tool-group-grid-containment.fixture.tsx"></script></body></html>`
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
  baseUrl = `${server.resolvedUrls!.local[0]}tool-group-grid-containment-test`
  browser = await launchCoreChromium()
})

test.afterAll(async () => {
  await browser?.close()
  await server?.close()
})

interface GridCheckFailure {
  caseId: string
  detail: string
}

// A chat's run of calls is one row per call, live and settled (532a8133ae01): the live cases are that
// work log. Only a finished record outside a chat still sums a run into the "N steps" summary line
// (the fixture paints the settled cases as records), so only those carry the header and chevron.
const SUMMARIZED_CASES = ['expanded-search-and-table', 'settled-long-summary'] as const

const REQUIRED_TARGETS_BY_CASE: Record<string, readonly { minCount: number; selector: string }[]> = {
  'delegate-live': [
    { minCount: 1, selector: '[data-delegate-card]' },
    { minCount: 1, selector: '[data-slot="aui_work-task-status"]' },
    { minCount: 2, selector: '[data-slot="aui_work-task-activity"] > p' }
  ],
  'expanded-search-and-table': [
    { minCount: 1, selector: '[data-tool-summary]' },
    { minCount: 1, selector: '[data-tool-steps]' },
    { minCount: 2, selector: '[data-slot="tool-entry-body"]' },
    { minCount: 1, selector: 'ol > li' },
    { minCount: 1, selector: 'ol a' },
    { minCount: 1, selector: 'table' }
  ],
  'live-long-summary': [
    { minCount: 1, selector: '[data-tool-steps]' },
    { minCount: 2, selector: '[data-tool-row]' }
  ],
  'live-short-summary': [
    { minCount: 1, selector: '[data-tool-steps]' },
    { minCount: 2, selector: '[data-tool-row]' }
  ],
  'settled-long-summary': [{ minCount: 1, selector: '[data-tool-summary]' }]
}

// A delegated child is a named task row whose activity is folded underneath (ff37ad399d08). Open it, so
// the long live command it holds is measured against the card too.
async function openDelegateActivity(page: Page) {
  await page.locator('[data-case="delegate-live"] [data-slot="aui_work-task"] button[aria-expanded="false"]').click()
}

async function assertRequiredTargetsVisible(
  page: Page,
  portal: boolean,
  showTimestamps: boolean,
  expectFullCount: boolean
) {
  const headerSelectors = portal
    ? ['.tool-summary-count', '.tool-summary-chevron']
    : ['[data-tool-summary] [data-slot="disclosure-row-toggle"]']

  for (const [caseId, targets] of Object.entries(REQUIRED_TARGETS_BY_CASE)) {
    const host = page.locator(`[data-case="${caseId}"]`)
    await expect(host, `case ${caseId} rendered`).toHaveCount(1)

    for (const target of targets) {
      const locator = host.locator(target.selector)
      await expect(locator.first(), `${caseId}: ${target.selector} visible`).toBeVisible()
      expect(await locator.count(), `${caseId}: ${target.selector} count`).toBeGreaterThanOrEqual(target.minCount)
    }

    if ((SUMMARIZED_CASES as readonly string[]).includes(caseId)) {
      for (const selector of headerSelectors) {
        await expect(host.locator(selector).first(), `${caseId}: ${selector} visible`).toBeVisible()
      }
    }

    if (portal && expectFullCount && caseId === 'expanded-search-and-table') {
      await expect(
        host.locator('[data-tool-steps] [data-slot="tool-meta"]').first(),
        `${caseId}: [data-tool-steps] [data-slot="tool-meta"] visible`
      ).toBeVisible()
    }

    if (portal && showTimestamps && (caseId === 'settled-long-summary' || caseId === 'expanded-search-and-table')) {
      await expect(
        host.locator('.tool-summary-duration time').first(),
        `${caseId}: .tool-summary-duration time visible`
      ).toBeVisible()
    }
  }
}

async function auditContainment(page: Page): Promise<{
  chevronReachable: Record<string, boolean>
  failures: GridCheckFailure[]
}> {
  return await page.evaluate(() => {
    const failures: GridCheckFailure[] = []
    const chevronReachable: Record<string, boolean> = {}

    const assertContained = (caseId: string, label: string, el: Element, cardRect: DOMRect) => {
      const rect = el.getBoundingClientRect()

      if (rect.left < cardRect.left - 1 || rect.right > cardRect.right + 1) {
        failures.push({
          caseId,
          detail: `${label} escaped card bounds: [${rect.left.toFixed(1)}, ${rect.right.toFixed(1)}] vs card [${cardRect.left.toFixed(1)}, ${cardRect.right.toFixed(1)}]`
        })
      }
    }

    for (const host of document.querySelectorAll('[data-case]')) {
      const caseId = host.getAttribute('data-case') ?? 'unknown'
      const card = host.querySelector('[data-tool-group], [data-delegate-card]')

      if (!card) {
        failures.push({ caseId, detail: 'missing card root' })
        continue
      }

      const cardRect = card.getBoundingClientRect()

      // Every single-column grid inside the card must keep its computed track
      // within its own rendered box (no implicit `auto` blowout).
      for (const el of host.querySelectorAll(
        '[data-tool-group], [data-tool-steps], [data-slot="tool-entry-body"], ol, ol > li, [data-delegate-card], [data-delegate-card] > *, [data-slot="aui_work-task-activity"]'
      )) {
        const style = getComputedStyle(el)

        if (style.display !== 'grid' && style.display !== 'inline-grid') {
          continue
        }

        const rect = el.getBoundingClientRect()
        const trackPx = Number.parseFloat(style.gridTemplateColumns)

        if (Number.isFinite(trackPx) && trackPx > rect.width + 1) {
          failures.push({
            caseId,
            detail: `<${el.tagName.toLowerCase()}> grid track ${trackPx.toFixed(1)}px exceeds box width ${rect.width.toFixed(1)}px`
          })
        }
      }

      for (const selector of [
        '.tool-summary-count',
        '.tool-summary-duration',
        '.tool-summary-chevron',
        '[data-tool-summary] [data-slot="disclosure-row-toggle"]',
        '[data-tool-summary] [data-slot="timeline-timestamp"]',
        '[data-tool-steps] [data-slot="tool-meta"]',
        '[data-slot="aui_work-task"]',
        '[data-slot="aui_work-task-status"]',
        '[data-slot="aui_work-task-activity"] > p',
        '[data-tool-row]',
        '[data-tool-row] [data-slot="tool-title"]',
        'ol a',
        '[data-slot="tool-entry-body"]'
      ]) {
        for (const el of host.querySelectorAll(selector)) {
          assertContained(caseId, selector, el, cardRect)
        }
      }

      const chevron = host.querySelector('.tool-summary-chevron')
      const toggle = host.querySelector('[data-tool-summary] button[aria-expanded]')

      if (chevron && toggle) {
        const rect = chevron.getBoundingClientRect()
        const hit = document.elementFromPoint(rect.left + rect.width / 2, rect.top + rect.height / 2)
        chevronReachable[caseId] = Boolean(hit && toggle.contains(hit))
      }
    }

    return { chevronReachable, failures }
  })
}

async function auditUnclippedCounts(page: Page): Promise<GridCheckFailure[]> {
  return await page.evaluate(() => {
    const failures: GridCheckFailure[] = []

    const assertUnclipped = (caseId: string, label: string, el: Element) => {
      const rect = el.getBoundingClientRect()

      if (el.scrollWidth > el.clientWidth + 1 || rect.width < el.scrollWidth - 1) {
        failures.push({
          caseId,
          detail: `${label} shrunk: rect=${rect.width.toFixed(1)}px clientWidth=${el.clientWidth}px scrollWidth=${el.scrollWidth}px (${el.textContent?.trim() ?? ''})`
        })
      }
    }

    for (const host of document.querySelectorAll('[data-case]')) {
      const caseId = host.getAttribute('data-case') ?? 'unknown'

      for (const el of host.querySelectorAll('.tool-summary-count')) {
        assertUnclipped(caseId, '.tool-summary-count', el)
      }

      for (const el of host.querySelectorAll('[data-tool-steps] [data-slot="tool-meta"]')) {
        assertUnclipped(caseId, '[data-slot="tool-meta"]', el)
      }

      if (caseId === 'live-long-summary') {
        // The running call's row carries the long command; its title text clips inside the row.
        const titles = [...host.querySelectorAll('[data-tool-row] [data-slot="tool-title"] > span')]
        const title = titles[titles.length - 1]

        if (!title || title.scrollWidth <= title.clientWidth + 1 || title.getBoundingClientRect().width <= 0) {
          failures.push({
            caseId,
            detail: `live row [data-slot="tool-title"] text did not truncate cleanly: clientWidth=${title?.clientWidth ?? 0}px scrollWidth=${title?.scrollWidth ?? 0}px`
          })
        }
      }
    }

    return failures
  })
}

test('tool groups, search lists, and delegate cards stay within card bounds across viewports and themes', async () => {
  const groups = [
    {
      query: 'shell=portal&theme=dark&timestamps=0',
      viewports: [
        { expectFullCount: true, width: 280 },
        { expectFullCount: true, width: 320 },
        { expectFullCount: true, width: 360 },
        { expectFullCount: true, width: 416 },
        { expectFullCount: true, width: 640 },
        { expectFullCount: true, width: 1280 }
      ]
    },
    {
      query: 'shell=portal&theme=light&timestamps=0',
      viewports: [
        { expectFullCount: true, width: 320 },
        { expectFullCount: true, width: 416 },
        { expectFullCount: true, width: 640 },
        { expectFullCount: true, width: 1280 }
      ]
    },
    {
      query: 'shell=portal&theme=dark&timestamps=1',
      viewports: [
        { expectFullCount: false, width: 360 },
        { expectFullCount: true, width: 416 },
        { expectFullCount: true, width: 640 },
        { expectFullCount: true, width: 1280 }
      ]
    },
    {
      query: 'shell=classic&theme=dark&timestamps=0',
      viewports: [{ expectFullCount: false, width: 416 }]
    }
  ]

  for (const group of groups) {
    const isPortal = group.query.includes('shell=portal')
    const showTimestamps = group.query.includes('timestamps=1')
    const page = await browser.newPage({
      reducedMotion: 'reduce',
      viewport: { height: 1400, width: group.viewports[0].width }
    })

    try {
      await page.goto(`${baseUrl}?${group.query}`, { waitUntil: 'networkidle' })
      await openDelegateActivity(page)

      for (const entry of group.viewports) {
        await page.setViewportSize({ height: 1400, width: entry.width })
        await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))))
        await assertRequiredTargetsVisible(page, isPortal, showTimestamps, entry.expectFullCount)

        const { chevronReachable, failures } = await auditContainment(page)

        if (isPortal && entry.expectFullCount) {
          failures.push(...(await auditUnclippedCounts(page)))
        }

        expect(failures, `containment at ${entry.width}px (${group.query})`).toEqual([])

        if (isPortal) {
          expect(chevronReachable, `chevron hit targets at ${entry.width}px (${group.query})`).toEqual(
            Object.fromEntries(SUMMARIZED_CASES.map(caseId => [caseId, true]))
          )
        }
      }
    } finally {
      await page.close()
    }
  }
})

test('settled tool group expands when its chevron edge is clicked on a narrow mobile viewport', async () => {
  const page = await browser.newPage({ reducedMotion: 'reduce', viewport: { height: 1000, width: 416 } })

  try {
    await page.goto(`${baseUrl}?shell=portal&theme=dark&timestamps=0`, { waitUntil: 'networkidle' })

    const settled = page.locator('[data-case="settled-long-summary"]')
    const chevron = settled.locator('.tool-summary-chevron')
    await expect(chevron).toBeVisible()
    await expect(settled.locator('[data-tool-steps]')).toHaveCount(0)

    const box = await chevron.boundingBox()
    expect(box).not.toBeNull()
    await page.mouse.click(box!.x + box!.width / 2, box!.y + box!.height / 2)

    await expect(settled.locator('[data-tool-steps] [data-tool-row]')).toHaveCount(2)
  } finally {
    await page.close()
  }
})
