import { mkdirSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import { seedUiPreferences } from '../ui-preferences-seed'

import { composer, send, webappLaunchLink, withWebapp } from './harness'

const GUIDANCE = {
  checkIn: 'dismissed',
  firstTimeSplash: 'seen',
  renameSplash: 'not_applicable',
  usageStatsOffer: 'cleared'
} as const

interface SurfaceMeasurement {
  page: string
  width: number
  mode: 'dark' | 'light'
  expectedBleed: number
  textEdge: { left: number; right: number } | null
  sectionHeads: Array<{ text: string; left: number; right: number; leftDelta: number | null }>
  cards: Array<{
    selector: string
    left: number
    right: number
    bleedLeft: number | null
    bleedRight: number | null
    borderWidths: string[]
    background: string
    firstRowLeft: number | null
    rowLeftDelta: number | null
  }>
  borderedContainers: Array<{ selector: string; border: string }>
  borderedControlsCount: number
  clippedCards: string[]
  hitTestedCards: number
  headerClipped: boolean
  horizontalOverflow: boolean
}

async function measureSurface(
  page: Page,
  label: string,
  width: number,
  mode: 'dark' | 'light'
): Promise<SurfaceMeasurement> {
  const expectedBleed = width < 640 ? 16 : 24

  return page.evaluate(
    ({ expectedBleed, label, mode, width }) => {
      const round = (n: number) => Math.round(n * 10) / 10
      const visible = (el: Element | null): el is HTMLElement => {
        if (!(el instanceof HTMLElement)) {
          return false
        }

        const r = el.getBoundingClientRect()
        const cs = getComputedStyle(el)

        return r.width > 0 && r.height > 0 && cs.visibility !== 'hidden' && cs.display !== 'none'
      }

      // Compute the inner content box of the page header (excluding any outer padding-inline on
      // .portal-page-header itself on PageSearchShell & Global Settings pages).
      const contentEdges = (el: HTMLElement) => {
        const r = el.getBoundingClientRect()
        const cs = getComputedStyle(el)

        return {
          left: r.left + parseFloat(cs.paddingLeft || '0'),
          right: r.left + el.clientWidth - parseFloat(cs.paddingRight || '0')
        }
      }

      const subpageHeader = document.querySelector('.agent-settings-body > header h2')
      const agentBody = document.querySelector('.agent-settings-body')
      const pageHeader = document.querySelector('.portal-page-header')

      let textEdge: { left: number; right: number } | null = null

      if (visible(subpageHeader) && visible(agentBody)) {
        const edges = contentEdges(agentBody)
        textEdge = { left: round(edges.left), right: round(edges.right) }
      } else if (visible(pageHeader)) {
        const edges = contentEdges(pageHeader)
        textEdge = { left: round(edges.left), right: round(edges.right) }
      }

      const sectionHeads = [...document.querySelectorAll('[data-slot="portal-section-head"], .catalog-section-heading')]
        .filter(visible)
        .map(el => {
          const r = el.getBoundingClientRect()

          return {
            left: round(r.left),
            leftDelta: textEdge ? round(r.left - textEdge.left) : null,
            right: round(r.right),
            text: (el.textContent ?? '').trim().slice(0, 40)
          }
        })

      const cardSelectors = [
        '[data-slot="portal-card"]',
        '.global-settings-disclosure',
        '.catalog-featured-track',
        '[data-catalog-section="featured"] > [data-catalog-card]',
        '.catalog-bento',
        '.catalog-developer'
      ].join(', ')

      const cardElements = [...document.querySelectorAll(cardSelectors)]
        .filter(visible)
        .filter(el => !el.parentElement?.closest('[data-slot="portal-card"], .global-settings-disclosure-body'))

      const cards = cardElements.map(el => {
        const r = el.getBoundingClientRect()
        const cs = getComputedStyle(el)
        const borderWidths = [cs.borderTopWidth, cs.borderRightWidth, cs.borderBottomWidth, cs.borderLeftWidth]

        const row = el.querySelector(
          '[data-slot="settings-row"] > div, .agent-directory-card, .agent-directory-shared-row, .agent-overview-row, .agent-collection-row, .routines-row, .conn-app-row, .library-table, .portal-safety-mode, .global-settings-link-row, .global-settings-add-row, .global-settings-empty-row, summary, [data-catalog-card] .catalog-card-topline, [data-catalog-card] .catalog-card-copy'
        )
        const rowContent = visible(row) ? contentEdges(row) : null
        const colParent = el.closest('.agent-overview-column')
        const refEdges = visible(colParent) ? contentEdges(colParent) : textEdge

        return {
          background: cs.backgroundColor,
          bleedLeft: refEdges ? round(refEdges.left - r.left) : null,
          bleedRight: refEdges ? round(r.right - refEdges.right) : null,
          borderWidths,
          firstRowLeft: rowContent ? round(rowContent.left) : null,
          left: round(r.left),
          right: round(r.right),
          rowLeftDelta: rowContent && refEdges ? round(rowContent.left - refEdges.left) : null,
          selector: el.className || el.tagName
        }
      })

      // Paint containment (content-visibility: auto) or a clipping ancestor cuts a card's bleed off
      // without moving its rectangle, so hit-test just inside both bleeding edges of each card in view.
      const hitTests = cardElements.flatMap(el => {
        const r = el.getBoundingClientRect()
        const xs = [r.left + 2, r.right - 2]
        // Test only the band its scrollers show: a scroller's own clip is not a bleed defect.
        // Also inset past the card's top/bottom corner radii so a card peeking only by its rounded
        // cap at the fold is not hit-tested in the empty corner outside its border-radius curve.
        const cs = getComputedStyle(el)
        const topRadius = Math.max(parseFloat(cs.borderTopLeftRadius) || 0, parseFloat(cs.borderTopRightRadius) || 0)
        const bottomRadius = Math.max(
          parseFloat(cs.borderBottomLeftRadius) || 0,
          parseFloat(cs.borderBottomRightRadius) || 0
        )
        let top = Math.max(r.top + topRadius, 0)
        let bottom = Math.min(r.bottom - bottomRadius, window.innerHeight)

        for (let a = el.parentElement; a; a = a.parentElement) {
          if (getComputedStyle(a).overflowY !== 'visible') {
            const box = a.getBoundingClientRect()

            top = Math.max(top, box.top)
            bottom = Math.min(bottom, box.bottom)
          }
        }

        if (bottom - top < 4 || xs.some(x => x < 0 || x >= window.innerWidth)) {
          return []
        }

        const y = (top + bottom) / 2

        return [
          {
            clipped: xs.some(x => !document.elementsFromPoint(x, y).includes(el)),
            selector: el.className || el.tagName
          }
        ]
      })

      const containerSelectors = [
        '[data-slot="portal-card"]',
        '.global-settings-card',
        '.global-settings-disclosure',
        '[data-catalog-card]',
        '.library-table-card',
        '.library-card',
        '[data-slot="empty-state"]',
        '[data-testid^="relay-link-"]'
      ].join(', ')

      const borderedContainers = [...document.querySelectorAll(containerSelectors)].filter(visible).flatMap(el => {
        const cs = getComputedStyle(el)
        const widths = [cs.borderTopWidth, cs.borderRightWidth, cs.borderBottomWidth, cs.borderLeftWidth]
        const hasBorder = widths.some(w => parseFloat(w) > 0)

        return hasBorder ? [{ border: widths.join(' '), selector: `${el.tagName}.${el.className}` }] : []
      })

      // Verify form fields keep visible borders / rings.
      const controls = [
        ...document.querySelectorAll(
          'input:not([type="radio"]):not([type="checkbox"]), [data-slot="search-field"], [data-slot="input-group"], [data-slot="select-trigger"], button[data-variant="outline"]'
        )
      ].filter(visible)
      const borderedControlsCount = controls.filter(el => {
        const cs = getComputedStyle(el)

        return (
          parseFloat(cs.borderTopWidth) > 0 ||
          parseFloat(cs.borderBottomWidth) > 0 ||
          (cs.boxShadow !== 'none' && cs.boxShadow.includes('inset'))
        )
      }).length

      const headerStyle = visible(pageHeader) ? getComputedStyle(pageHeader) : null
      const headerClipped =
        visible(pageHeader) &&
        headerStyle !== null &&
        headerStyle.overflowY !== 'visible' &&
        pageHeader.scrollHeight > pageHeader.clientHeight + 2

      return {
        borderedContainers,
        borderedControlsCount,
        cards,
        clippedCards: hitTests.filter(hit => hit.clipped).map(hit => hit.selector),
        expectedBleed,
        headerClipped,
        hitTestedCards: hitTests.length,
        horizontalOverflow: document.documentElement.scrollWidth > window.innerWidth + 1,
        mode,
        page: label,
        sectionHeads,
        textEdge,
        width
      }
    },
    { expectedBleed, label, mode, width }
  )
}

/** Every page on the shared page column has one text edge, whether its stage scrolls itself
 *  (Routines, Library), hands its paddings to a scroller that reserves both scrollbar gutters
 *  (Agents, the agent page) or reaches the column through --page-content-max-width (Market,
 *  Connections). */
function expectSharedTextEdge(results: SurfaceMeasurement[]) {
  const sharedColumn = [
    'agents',
    'agent-overview',
    'agent-settings-general',
    'agent-settings-model',
    'agent-settings-safety',
    'agent-settings-memory',
    'connections-apps',
    'connections-messaging',
    'library',
    'market'
  ]
  const anchors = results.filter(m => m.page === 'routines')
  let compared = 0

  for (const anchor of anchors) {
    const peers = results.filter(
      r => sharedColumn.includes(r.page) && r.mode === anchor.mode && r.width === anchor.width
    )

    for (const m of peers) {
      const at = `${m.page} ${m.mode}@${m.width} text edge ${JSON.stringify(m.textEdge)} vs routines ${JSON.stringify(anchor.textEdge)}`

      expect(Math.abs((m.textEdge?.left ?? -999) - (anchor.textEdge?.left ?? 999)), at).toBeLessThanOrEqual(1)
      expect(Math.abs((m.textEdge?.right ?? -999) - (anchor.textEdge?.right ?? 999)), at).toBeLessThanOrEqual(1)
      compared += 1
    }
  }

  expect(compared, 'every shared-column page was compared at every width').toBe(anchors.length * sharedColumn.length)
}

/** Every kind of full-width row in a bleeding card paints its hover across the whole card, and the
 *  band it paints is part of the row's click target, as the full-width row was. */
async function expectRowHoversBleed(page: Page) {
  await page.setViewportSize({ height: 900, width: 1440 })

  const hoverRows = [
    ['#/cron', '.routines-row'],
    ['#/settings?agentProfile=default', 'button.agent-overview-row'],
    ['#/settings', '.global-settings-link-row'],
    ['#/settings?agentProfile=default&panel=settings&tab=config:model&full=1', '.global-settings-add-row']
  ] as const

  for (const [hash, selector] of hoverRows) {
    await page.evaluate(h => {
      window.location.hash = h
    }, hash)

    const row = page.locator(selector).first()

    await row.waitFor({ state: 'visible', timeout: 15_000 })
    await row.hover()

    const bleed = await row.evaluate(el => {
      const before = getComputedStyle(el, '::before')
      const r = el.getBoundingClientRect()
      const y = r.top + r.height / 2

      const bandHits = [r.left - 12, r.right + 12].map(x => {
        const hit = document.elementFromPoint(x, y)

        return Boolean(hit && (hit === el || el.contains(hit)))
      })

      return {
        background: before.backgroundColor,
        bandHits,
        interactive: el.matches('button:not(:disabled), a[href]'),
        left: before.left,
        right: before.right
      }
    })

    expect(bleed.background, `${selector} hover paints its bleed`).not.toBe('rgba(0, 0, 0, 0)')
    expect([bleed.left, bleed.right], `${selector} hover bleeds to both card edges`).toEqual(['-24px', '-24px'])
    expect(bleed.interactive, `${selector} is a full-row interactive control`).toBe(true)
    expect(bleed.bandHits, `${selector} side bands are part of its click target`).toEqual([true, true])
  }
}

/** A card inside an open Advanced disclosure (Settings › Notifications) yields its fill to the
 *  disclosure: one fill, not two. */
async function expectOneFillInOpenDisclosure(page: Page) {
  await page.evaluate(() => {
    window.location.hash = '#/settings?tab=notifications'
  })

  // Global Settings' own pane: the agent pages' Advanced panels (the previous page here) render
  // outside it, so a disclosure left over from them never answers.
  const disclosure = page.locator('[data-slot="overlay-main"] .global-settings-disclosure').first()

  await disclosure.waitFor({ state: 'visible', timeout: 15_000 })

  if (!(await disclosure.evaluate(el => (el as HTMLDetailsElement).open))) {
    await disclosure.locator('summary').first().click()
  }

  await disclosure.locator('.global-settings-disclosure-body [data-slot="portal-card"]').first().waitFor()

  const fills = await disclosure.evaluate(el => {
    const nested = el.querySelector('.global-settings-disclosure-body [data-slot="portal-card"]')

    return {
      nested: nested ? getComputedStyle(nested).backgroundColor : 'missing',
      outer: getComputedStyle(el).backgroundColor
    }
  })

  expect(fills.outer, 'the open disclosure keeps its card fill').not.toBe('rgba(0, 0, 0, 0)')
  expect(fills.nested, 'a card inside the open disclosure adds no second fill').toBe('rgba(0, 0, 0, 0)')
}

/** A table wider than its card in a medium window (the 36rem Library table at 660px) scrolls inside
 *  the card instead of being cut off at the card's rounded edge. */
async function expectWideTableScrolls(page: Page) {
  await page.setViewportSize({ height: 900, width: 660 })
  await page.evaluate(() => {
    window.location.hash = '#/artifacts'
  })
  await page.locator('.library-table-card th').first().waitFor({ state: 'visible', timeout: 15_000 })

  const libraryTable = await page.evaluate(() => {
    const card = document.querySelector<HTMLElement>('.library-table-card')
    const columns = [...(card?.querySelectorAll('th') ?? [])].filter(th => getComputedStyle(th).display !== 'none')
    const lastColumn = columns.pop()

    if (!card || !lastColumn) {
      return { cardRight: Number.NaN, lastColumnRight: Number.NaN, overflowing: false }
    }

    const overflowing = card.scrollWidth > card.clientWidth
    card.scrollLeft = card.scrollWidth

    return {
      cardRight: card.getBoundingClientRect().right,
      lastColumnRight: lastColumn.getBoundingClientRect().right,
      overflowing
    }
  })

  expect(libraryTable.overflowing, 'library table is wider than its card at 660px').toBe(true)
  expect(
    libraryTable.lastColumnRight,
    `library table scrolls its last column into the card (column right=${libraryTable.lastColumnRight}, card right=${libraryTable.cardRight})`
  ).toBeLessThanOrEqual(libraryTable.cardRight + 1)
}

test('HADESK-379: shared bleeding borderless cards and one text edge across widths and modes', async () => {
  test.setTimeout(180_000)
  const shotDir = process.env.HADESK_379_SHOTS || ''

  if (shotDir) {
    mkdirSync(shotDir, { recursive: true })
  }

  await withWebapp('webapp-card-bleed', async (sandbox, provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, { 'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE) })

    // Seed a second agent profile so Agents renders 2 cards in its 2-column grid.
    const secondProfile = join(sandbox.hermesHome, 'profiles', 'research')
    mkdirSync(secondProfile, { recursive: true })
    writeFileSync(join(secondProfile, 'config.yaml'), 'model:\n  default: mock-model\n')
    writeFileSync(join(secondProfile, 'SOUL.md'), 'You are a focused research assistant.\n')
    writeFileSync(join(sandbox.hermesHome, 'SOUL.md'), 'You are Hermes, a careful engineering partner.\n')

    // Seed two cron routines (one active, one paused) so Routines & Agent Settings › Routines have real rows.
    const cronDir = join(sandbox.hermesHome, 'cron')
    mkdirSync(cronDir, { recursive: true })
    writeFileSync(
      join(cronDir, 'jobs.json'),
      JSON.stringify(
        {
          jobs: [
            {
              created_at: '2026-12-01T08:00:00Z',
              deliver: 'local',
              enabled: true,
              id: 'routine-morning-brief',
              name: 'Morning engineering brief',
              next_run_at: '2026-12-05T08:00:00Z',
              prompt: 'Summarize open pull requests and failing checks.',
              schedule: { expr: '0 8 * * 1-5', kind: 'cron' },
              schedule_display: 'Weekdays at 8:00 AM',
              state: 'active'
            },
            {
              created_at: '2026-12-01T09:00:00Z',
              deliver: 'local',
              enabled: false,
              id: 'routine-weekly-audit',
              name: 'Weekly dependency audit',
              prompt: 'Check outdated workspace packages.',
              schedule: { expr: '0 10 * * 1', kind: 'cron' },
              schedule_display: 'Mondays at 10:00 AM',
              state: 'paused'
            }
          ]
        },
        null,
        2
      )
    )

    provider.script('U1-lib', [
      { text: ['LIBRARY_SEED_OK see https://hermes-agent.nousresearch.com/docs and `/tmp/notes.md`.'] }
    ])

    const context = await browser.newContext({ colorScheme: 'dark', viewport: { width: 1440, height: 900 } })

    await context.addInitScript(() => {
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    })

    const page = await context.newPage()
    page.setDefaultTimeout(20_000)

    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })

    // Create one real assistant reply with a link + file path so Library and Agent Overview › Recent populate.
    await send(page, 'U1-lib')
    await expect(page.getByText('LIBRARY_SEED_OK')).toBeVisible({ timeout: 30_000 })

    const routes: Array<{ label: string; hash: string; waitFor: string; checkBleed: boolean }> = [
      { checkBleed: true, hash: '#/profiles', label: 'agents', waitFor: '[data-slot="portal-card"]' },
      {
        checkBleed: true,
        hash: '#/settings?agentProfile=default',
        label: 'agent-overview',
        waitFor: '.agent-overview-stack'
      },
      {
        checkBleed: true,
        hash: '#/settings?agentProfile=default&panel=settings&tab=agent:general',
        label: 'agent-settings-general',
        waitFor: '.agent-settings-body [data-slot="portal-card"]'
      },
      {
        checkBleed: true,
        hash: '#/settings?agentProfile=default&panel=settings&tab=config:model&full=1',
        label: 'agent-settings-model',
        waitFor: '.agent-settings-main-model'
      },
      {
        checkBleed: true,
        hash: '#/settings?agentProfile=default&panel=settings&tab=config:safety&full=1',
        label: 'agent-settings-safety',
        waitFor: '.portal-safety-options'
      },
      {
        checkBleed: true,
        hash: '#/settings?agentProfile=default&panel=settings&tab=config:memory',
        label: 'agent-settings-memory',
        waitFor: '.agent-collection [data-slot="portal-card"]'
      },
      { checkBleed: true, hash: '#/cron', label: 'routines', waitFor: '.routines-row' },
      {
        checkBleed: true,
        hash: '#/connections?tab=connectors',
        label: 'connections-apps',
        waitFor: '.conn-page [data-slot="portal-card"]'
      },
      {
        checkBleed: true,
        hash: '#/connections?tab=messaging',
        label: 'connections-messaging',
        waitFor: '.msg-search'
      },
      { checkBleed: true, hash: '#/artifacts', label: 'library', waitFor: '.library-table-card' },
      {
        checkBleed: true,
        hash: '#/capabilities?tab=plugins',
        label: 'market',
        waitFor: '.catalog-featured-track, .catalog-bento'
      },
      {
        checkBleed: true,
        hash: '#/settings',
        label: 'global-settings-home',
        waitFor: '.settings-home-row'
      },
      {
        checkBleed: true,
        hash: '#/settings?tab=config:appearance',
        label: 'global-settings',
        waitFor: '.global-settings-card'
      }
    ]

    const results: SurfaceMeasurement[] = []
    const darkWidths = [1280, 1440, 1600, 1920, 600] as const
    const lightWidths = [1440, 600] as const

    for (const mode of ['dark', 'light'] as const) {
      await page.emulateMedia({ colorScheme: mode })
      await page.evaluate(() => {
        window.location.hash = '#/settings?tab=config:appearance'
      })
      await expect(page.getByRole('group', { name: 'Color mode', exact: true })).toBeVisible({ timeout: 15_000 })
      await page.locator(`label.appearance-thumb:has(input[value="${mode}"])`).click()

      if (mode === 'dark') {
        await expect(page.locator('html')).toHaveClass(/\bdark\b/)
      } else {
        await expect(page.locator('html')).not.toHaveClass(/\bdark\b/)
      }

      const modeWidths = mode === 'dark' ? darkWidths : lightWidths

      for (const width of modeWidths) {
        await page.setViewportSize({ height: 900, width })

        for (const route of routes) {
          await page.evaluate(hash => {
            window.location.hash = hash
          }, route.hash)
          await expect(
            page.locator(route.waitFor).first(),
            `${route.label} ${mode}@${width} renders ${route.waitFor}`
          ).toBeVisible({ timeout: 15_000 })
          await page.waitForTimeout(200)

          const m = await measureSurface(page, route.label, width, mode)
          results.push(m)

          if (shotDir && (width === 1440 || (width === 600 && mode === 'dark'))) {
            await page.screenshot({ path: join(shotDir, `${route.label}-${mode}-${width}.png`) })
          }

          // Strict behavioral assertions per surface & width.
          expect(m.borderedContainers, `${route.label} ${mode}@${width} has bordered container`).toEqual([])
          expect(m.headerClipped, `${route.label} ${mode}@${width} page header clipped`).toBe(false)
          expect(m.horizontalOverflow, `${route.label} ${mode}@${width} horizontal overflow`).toBe(false)

          if (route.checkBleed) {
            expect(m.cards.length, `${route.label} ${mode}@${width} renders cards`).toBeGreaterThan(0)
            expect(m.hitTestedCards, `${route.label} ${mode}@${width} hit-tests a card in view`).toBeGreaterThan(0)
            expect(m.clippedCards, `${route.label} ${mode}@${width} cards with a clipped bleed`).toEqual([])

            for (const card of m.cards) {
              expect(
                Math.abs((card.bleedLeft ?? -999) - m.expectedBleed),
                `${route.label} ${mode}@${width} ${card.selector} left bleed=${card.bleedLeft} expected=${m.expectedBleed}`
              ).toBeLessThanOrEqual(1.5)
              expect(
                Math.abs((card.bleedRight ?? -999) - m.expectedBleed),
                `${route.label} ${mode}@${width} ${card.selector} right bleed=${card.bleedRight} expected=${m.expectedBleed}`
              ).toBeLessThanOrEqual(1.5)

              if (card.rowLeftDelta !== null) {
                expect(
                  Math.abs(card.rowLeftDelta),
                  `${route.label} ${mode}@${width} ${card.selector} row left delta=${card.rowLeftDelta}`
                ).toBeLessThanOrEqual(1.5)
              }
            }
          }

          if (route.label === 'market' && width === 1440) {
            const card = page
              .locator('.catalog-bento [data-catalog-card]:has(.catalog-card-topline button:enabled)')
              .first()
            const action = card.locator('.catalog-card-topline button:enabled').first()

            await action.press('Tab')
            await expect(card.locator('.catalog-card-copy button[aria-haspopup="dialog"]')).toBeFocused()
            // The rounded card owns the inset ring, not the square title hit area.
            await expect(card).toHaveCSS('outline-style', 'solid')
            await expect(card).toHaveCSS('outline-offset', '-2px')
            await page.keyboard.press('Shift+Tab')
            await expect(action).toBeFocused()
            await expect(card).toHaveCSS('outline-style', 'none')
          }

          if (route.label === 'connections-messaging' || route.label === 'agent-settings-model') {
            expect(
              m.borderedControlsCount,
              `${route.label} ${mode}@${width} form controls keep borders`
            ).toBeGreaterThan(0)
          }
        }
      }
    }

    expectSharedTextEdge(results)
    await expectRowHoversBleed(page)
    await expectOneFillInOpenDisclosure(page)
    await expectWideTableScrolls(page)

    if (shotDir) {
      writeFileSync(join(shotDir, 'measurements.json'), JSON.stringify(results, null, 2))
    }

    await context.close()
  })
})
