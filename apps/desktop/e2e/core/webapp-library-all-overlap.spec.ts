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

/** 6rem. What it keeps beside Pinned and Group chats: webapp-portal-sidebar-agents-floor.spec.ts. */
const AGENTS_FLOOR_PX = 96

interface LibrarySectionRect {
  label: string
  top: number
  bottom: number
  height: number
  headTop: number
  headBottom: number
  minHeight: string
  flexShrink: string
  gap: string
  maxChildBottom: number
}

interface LibraryLayoutReport {
  stageClientHeight: number
  stageScrollHeight: number
  stickyBarBottom: number | null
  stickyContentBottom: number | null
  sections: LibrarySectionRect[]
  imageCards: Array<{ name: string; top: number; bottom: number; height: number }>
  filesHeadTop: number | null
  linksHeadTop: number | null
  maxImageCardBottom: number | null
  filesTableBottom: number | null
}

interface SidebarCheckReport {
  sections: Array<{
    slot: string
    open: string | null
    minHeight: string
    gap: string
    flexShrink: string
    bottom: number
  }>
  containerBottom: number
}

interface SiblingPageReport {
  sections: Array<{
    top: number
    bottom: number
    minHeight: string
    flexShrink: string
    gap: string
    maxChildBottom: number
  }>
}

function seedRoutines(hermesHome: string) {
  const cronDir = join(hermesHome, 'cron')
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
            id: 'routine-alpha',
            name: 'Morning brief',
            next_run_at: '2026-12-05T08:00:00Z',
            prompt: 'Summarize recent updates.',
            schedule: { expr: '0 8 * * 1-5', kind: 'cron' },
            schedule_display: 'Weekdays at 8:00 AM',
            state: 'active'
          },
          {
            created_at: '2026-12-01T09:00:00Z',
            deliver: 'local',
            enabled: false,
            id: 'routine-beta',
            name: 'Weekly audit',
            prompt: 'Check workspace packages.',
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
}

function writeLibraryFixtures(root: string): { images: string[]; files: string[] } {
  const palette = [
    ['poster-alpha.svg', '#1d4ed8', 'ALPHA'],
    ['poster-beta.svg', '#047857', 'BETA'],
    ['poster-gamma.svg', '#b45309', 'GAMMA'],
    ['poster-delta.svg', '#7e22ce', 'DELTA']
  ] as const

  const images = palette.map(([name, fill, label]) => {
    const file = join(root, name)
    writeFileSync(
      file,
      `<svg xmlns="http://www.w3.org/2000/svg" width="640" height="400"><rect width="100%" height="100%" fill="${fill}"/><text x="50%" y="54%" fill="#ffffff" font-size="48" font-family="sans-serif" text-anchor="middle">${label}</text></svg>`
    )

    return file
  })

  const fileSpecs = [
    ['report-q4.md', '# Q4 Report\n\nSummary metrics.\n'],
    ['metrics.csv', 'date,value\n2026-12-01,42\n'],
    ['notes.txt', 'Synthetic meeting notes.\n'],
    ['schema.json', '{"version":1}\n'],
    ['brief.pdf', '%PDF-1.4\n% synthetic\n'],
    ['bundle.zip', 'PK\x05\x06']
  ] as const

  const files = fileSpecs.map(([name, body]) => {
    const file = join(root, name)
    writeFileSync(file, body)

    return file
  })

  return { files, images }
}

async function settleLayout(page: Page, selector: string) {
  await page.evaluate(async sel => {
    const els = [...document.querySelectorAll<HTMLElement>(sel)]
    const animations = els.flatMap(el => el.getAnimations().map(a => a.finished))

    if (animations.length > 0) {
      await Promise.race([Promise.allSettled(animations), new Promise(resolve => setTimeout(resolve, 250))])
    }

    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))
  }, selector)
}

async function setColorMode(page: Page, mode: 'dark' | 'light') {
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
}

async function measureLibraryAll(page: Page): Promise<LibraryLayoutReport> {
  return page.evaluate(() => {
    const round = (n: number) => Math.round(n * 10) / 10
    const stage = document.querySelector<HTMLElement>('.library-stage')
    const sectionEls = [...document.querySelectorAll<HTMLElement>('.library-stage > section.library-section')]

    const sections = sectionEls.map(section => {
      const r = section.getBoundingClientRect()
      const cs = getComputedStyle(section)
      const head = section.querySelector<HTMLElement>('[data-slot="portal-section-head"]')
      const hr = head ? head.getBoundingClientRect() : r
      const heading = head ? head.querySelector('h2, h3') : null
      const children = [...section.children] as HTMLElement[]
      const maxChildBottom = children.reduce((acc, child) => Math.max(acc, child.getBoundingClientRect().bottom), r.top)

      return {
        bottom: round(r.bottom),
        flexShrink: cs.flexShrink,
        gap: cs.gap,
        headBottom: round(hr.bottom),
        headTop: round(hr.top),
        height: round(r.height),
        label: (heading?.textContent ?? '').trim(),
        maxChildBottom: round(maxChildBottom),
        minHeight: cs.minHeight,
        top: round(r.top)
      }
    })

    const imageCards = [...document.querySelectorAll<HTMLElement>('.library-grid .library-card')].map(card => {
      const r = card.getBoundingClientRect()
      const nameEl = card.querySelector('.library-card-name')

      return {
        bottom: round(r.bottom),
        height: round(r.height),
        name: (nameEl?.textContent ?? '').trim(),
        top: round(r.top)
      }
    })

    const filesSection = sections.find(s => /^Files\b/i.test(s.label))
    const linksSection = sections.find(s => /^Links\b/i.test(s.label))
    const filesEl = sectionEls.find(el => /^Files\b/i.test((el.querySelector('h2, h3')?.textContent ?? '').trim()))
    const filesTable = filesEl ? filesEl.querySelector<HTMLElement>('.library-table-card') : null

    const stickyBar = stage ? stage.querySelector<HTMLElement>('.portal-page-sticky-bar') : null
    const stickyBarRect = stickyBar ? stickyBar.getBoundingClientRect() : null
    const stickyChildren = stickyBar ? ([...stickyBar.children] as HTMLElement[]) : []
    const stickyContentBottom = stickyBarRect
      ? round(
          stickyChildren.reduce((acc, child) => Math.max(acc, child.getBoundingClientRect().bottom), stickyBarRect.top)
        )
      : null

    return {
      filesHeadTop: filesSection ? filesSection.headTop : null,
      filesTableBottom: filesTable ? round(filesTable.getBoundingClientRect().bottom) : null,
      imageCards,
      linksHeadTop: linksSection ? linksSection.headTop : null,
      maxImageCardBottom: imageCards.length ? Math.max(...imageCards.map(c => c.bottom)) : null,
      sections,
      stageClientHeight: stage ? stage.clientHeight : 0,
      stageScrollHeight: stage ? stage.scrollHeight : 0,
      stickyBarBottom: stickyBarRect ? round(stickyBarRect.bottom) : null,
      stickyContentBottom
    }
  })
}

async function assertLibraryScrollsToLinks(page: Page, contextLabel: string) {
  const scrolled = await page.evaluate(() => {
    const stage = document.querySelector<HTMLElement>('.library-stage')

    if (!stage) {
      return { linksVisible: false, scrollTop: 0 }
    }

    stage.scrollTop = stage.scrollHeight
    const linksHeading = [...stage.querySelectorAll<HTMLElement>('section.library-section h2')].find(h =>
      /^Links\b/i.test((h.textContent ?? '').trim())
    )
    const stageRect = stage.getBoundingClientRect()
    const headRect = linksHeading ? linksHeading.getBoundingClientRect() : null

    return {
      linksVisible: Boolean(headRect && headRect.top >= stageRect.top - 1 && headRect.bottom <= stageRect.bottom + 1),
      scrollTop: stage.scrollTop
    }
  })

  expect(scrolled.scrollTop, `${contextLabel}: Library stage actually scrolled`).toBeGreaterThan(0)
  expect(scrolled.linksVisible, `${contextLabel}: Links header reachable after scrolling`).toBe(true)
}

async function assertNoLibraryOverlap(page: Page, contextLabel: string, shotPath: string | null) {
  await page.evaluate(() => {
    const stage = document.querySelector<HTMLElement>('.library-stage')

    if (stage) {
      stage.scrollTop = 0
    }
  })
  await settleLayout(page, '.library-stage, .portal-page-sticky-bar, .library-section')

  const report = await measureLibraryAll(page)

  if (shotPath) {
    await page.screenshot({ path: shotPath })
  }

  expect(report.imageCards.length, `${contextLabel}: expected 4 image cards`).toBe(4)
  expect(report.filesHeadTop, `${contextLabel}: expected Files section header`).not.toBeNull()
  expect(report.maxImageCardBottom, `${contextLabel}: expected image card bottom`).not.toBeNull()

  const imagesSection = report.sections.find(s => /^Images\b/i.test(s.label))
  expect(imagesSection, `${contextLabel}: Images section present`).toBeDefined()

  expect(
    report.maxImageCardBottom!,
    `${contextLabel}: image card bottom (${report.maxImageCardBottom}) must not overlap Files header top (${report.filesHeadTop}); sections=${JSON.stringify(report.sections)}`
  ).toBeLessThanOrEqual(report.filesHeadTop! - 12)

  expect(
    imagesSection!.maxChildBottom,
    `${contextLabel}: Images section content (${imagesSection!.maxChildBottom}) must fit inside Images section box (${imagesSection!.bottom})`
  ).toBeLessThanOrEqual(imagesSection!.bottom + 1)

  expect(report.stickyBarBottom, `${contextLabel}: sticky bar present`).not.toBeNull()
  expect(
    report.stickyContentBottom!,
    `${contextLabel}: sticky bar content (${report.stickyContentBottom}) must fit inside sticky bar box (${report.stickyBarBottom})`
  ).toBeLessThanOrEqual(report.stickyBarBottom! + 1)
  expect(
    report.stickyBarBottom!,
    `${contextLabel}: sticky bar bottom (${report.stickyBarBottom}) must not overlap Images header top (${imagesSection!.headTop})`
  ).toBeLessThanOrEqual(imagesSection!.headTop - 12)

  expect(imagesSection!.minHeight, `${contextLabel}: Images section does not inherit sidebar min-height: 0`).toBe(
    'auto'
  )
  expect(imagesSection!.flexShrink, `${contextLabel}: Images section does not shrink`).toBe('0')

  if (report.filesTableBottom !== null && report.linksHeadTop !== null) {
    expect(
      report.filesTableBottom,
      `${contextLabel}: Files table bottom (${report.filesTableBottom}) must not overlap Links header top (${report.linksHeadTop})`
    ).toBeLessThanOrEqual(report.linksHeadTop - 12)
  }

  expect(
    report.stageScrollHeight,
    `${contextLabel}: Library stage must overflow and remain scrollable`
  ).toBeGreaterThan(report.stageClientHeight)

  await assertLibraryScrollsToLinks(page, contextLabel)
}

async function measureSidebarSections(page: Page): Promise<SidebarCheckReport> {
  return page.evaluate(() => {
    const container = document.querySelector<HTMLElement>('.portal-sidebar-sections')
    const containerBottom = container ? Math.round(container.getBoundingClientRect().bottom * 10) / 10 : 0

    const sections = [...document.querySelectorAll<HTMLElement>('.portal-sidebar .portal-section')].map(el => {
      const cs = getComputedStyle(el)

      return {
        bottom: Math.round(el.getBoundingClientRect().bottom * 10) / 10,
        flexShrink: cs.flexShrink,
        gap: cs.gap,
        minHeight: cs.minHeight,
        open: el.getAttribute('data-open'),
        slot: el.getAttribute('data-slot') ?? ''
      }
    })

    return { containerBottom, sections }
  })
}

async function assertSidebarSectionsPreserved(page: Page, shotDir: string) {
  await page.setViewportSize({ height: 420, width: 1280 })
  const agentSection = page.locator('.portal-sidebar [data-slot="agent-section"]')
  await expect(agentSection).toHaveCSS('gap', 'normal')
  await expect(agentSection).toHaveCSS('flex-shrink', '1')
  await settleLayout(page, '.portal-sidebar .portal-section')

  const openReport = await measureSidebarSections(page)

  if (shotDir) {
    writeFileSync(join(shotDir, 'sidebar-metrics.json'), JSON.stringify(openReport, null, 2))
  }

  const agentOpen = openReport.sections.find(s => s.slot === 'agent-section')
  expect(agentOpen, `sidebar agent-section present: ${JSON.stringify(openReport)}`).toBeDefined()
  expect(agentOpen!.bottom, 'open sidebar agent-section stays contained in short viewport').toBeLessThanOrEqual(
    openReport.containerBottom + 1
  )

  // Squeezed into a column with no room at all, the section still keeps its floor: a caption and a few rows.
  const squeezed = await agentSection.evaluate(section => {
    const column = section.closest<HTMLElement>('.portal-sidebar-sections')!
    const before = column.style.cssText
    column.style.cssText += ';flex:none;height:40px;min-height:0'
    const heights = { column: column.clientHeight, section: section.getBoundingClientRect().height }
    column.style.cssText = before

    return heights
  })
  expect(squeezed.column, 'the column is squeezed below the floor').toBeLessThan(AGENTS_FLOOR_PX)
  expect(squeezed.section, 'sidebar agent-section keeps its floor').toBeGreaterThanOrEqual(AGENTS_FLOOR_PX)
  // Agents header is a plain caption (no collapse toggle, e032882f8a7), so its section stays open. A toggle
  // would be the title itself (`button.portal-section-title`), and the child combinators skip the
  // collapsible Bot Mode section headers nested in the section's body.
  const agentsTitle = page.locator(
    '.portal-sidebar [data-slot="agent-section"] > .portal-section-header > .portal-section-title'
  )
  await expect(agentsTitle).toHaveCount(1)
  await expect(agentsTitle).not.toHaveRole('button')
}

async function measureSiblingPageSections(page: Page): Promise<SiblingPageReport> {
  return page.evaluate(() => {
    const round = (n: number) => Math.round(n * 10) / 10
    const visible = (el: HTMLElement) => {
      const r = el.getBoundingClientRect()
      const cs = getComputedStyle(el)

      return r.width > 0 && r.height > 0 && cs.display !== 'none' && cs.visibility !== 'hidden'
    }

    const sections = [...document.querySelectorAll<HTMLElement>('[data-page-surface] .portal-section')]
      .filter(visible)
      .map(section => {
        const r = section.getBoundingClientRect()
        const cs = getComputedStyle(section)
        const children = [...section.children] as HTMLElement[]
        const maxChildBottom = children.reduce((acc, c) => Math.max(acc, c.getBoundingClientRect().bottom), r.top)

        return {
          bottom: round(r.bottom),
          flexShrink: cs.flexShrink,
          gap: cs.gap,
          maxChildBottom: round(maxChildBottom),
          minHeight: cs.minHeight,
          top: round(r.top)
        }
      })

    return { sections }
  })
}

async function assertSiblingPagesUnshrunk(page: Page) {
  await page.setViewportSize({ height: 720, width: 1280 })

  const routes = [
    { hash: '#/cron', label: 'routines', waitFor: '.routines-row' },
    { hash: '#/profiles', label: 'agents', waitFor: '[data-slot="portal-section"]' },
    { hash: '#/connections?tab=connectors', label: 'connections', waitFor: '.conn-page [data-slot="portal-section"]' },
    { hash: '#/settings?tab=config:appearance', label: 'global-settings', waitFor: '.global-settings-section' }
  ] as const

  for (const route of routes) {
    await page.evaluate(h => {
      window.location.hash = h
    }, route.hash)
    await page.locator(route.waitFor).first().waitFor({ state: 'visible', timeout: 15_000 })
    await settleLayout(page, '[data-page-surface] .portal-section')

    const report = await measureSiblingPageSections(page)
    expect(report.sections.length, `${route.label}: renders at least one page section`).toBeGreaterThan(0)

    for (const [index, section] of report.sections.entries()) {
      expect(section.minHeight, `${route.label} section[${index}] min-height`).toBe('auto')
      expect(section.flexShrink, `${route.label} section[${index}] flex-shrink`).toBe('0')
      expect(section.gap, `${route.label} section[${index}] gap`).toBe('12px')
      expect(section.maxChildBottom, `${route.label} section[${index}] fits content`).toBeLessThanOrEqual(
        section.bottom + 1
      )

      if (index > 0) {
        expect(
          report.sections[index - 1].bottom,
          `${route.label} section[${index - 1}] does not overlap section[${index}]`
        ).toBeLessThanOrEqual(section.top + 1)
      }
    }
  }
}

test('HADESK-423: Library All tab sections keep full content height without Files header overlapping image cards', async () => {
  test.setTimeout(180_000)
  const shotDir = process.env.HADESK_423_SHOTS || ''

  if (shotDir) {
    mkdirSync(shotDir, { recursive: true })
  }

  await withWebapp('webapp-library-all-overlap', async (sandbox, provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, { 'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE) })
    seedRoutines(sandbox.hermesHome)

    const { files, images } = writeLibraryFixtures(sandbox.root)
    const mediaLines = [...images, ...files].map(file => `MEDIA:${file}`).join('\n')

    provider.script('U1-liboverlap', [
      {
        text: [
          `${mediaLines}\n\nReferences: https://hermes-agent.nousresearch.com/docs and https://portal.nousresearch.com/ds\n\nLIBRARY_OVERLAP_SEED_OK`
        ]
      }
    ])

    const context = await browser.newContext({
      colorScheme: 'dark',
      reducedMotion: 'reduce',
      viewport: { height: 720, width: 1280 }
    })

    await context.addInitScript(() => {
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    })

    const page = await context.newPage()
    page.setDefaultTimeout(20_000)

    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })

    await send(page, 'U1-liboverlap')
    await expect(page.getByText('LIBRARY_OVERLAP_SEED_OK')).toBeVisible({ timeout: 30_000 })

    const viewports = [
      { height: 720, label: 'desktop-1280x720', width: 1280 },
      { height: 900, label: 'desktop-1440x900', width: 1440 },
      { height: 800, label: 'compact-600x800', width: 600 },
      { height: 844, label: 'compact-390x844', width: 390 }
    ] as const

    for (const mode of ['dark', 'light'] as const) {
      await setColorMode(page, mode)
      await page.evaluate(() => {
        window.location.hash = '#/artifacts'
      })
      await expect(page.locator('.library-grid .library-card')).toHaveCount(4, { timeout: 20_000 })
      await expect(page.locator('.library-table-card').first()).toBeVisible({ timeout: 20_000 })

      for (const vp of viewports) {
        await page.setViewportSize({ height: vp.height, width: vp.width })
        const shotPath = shotDir ? join(shotDir, `library-all-${mode}-${vp.label}.png`) : null
        await assertNoLibraryOverlap(page, `${mode}@${vp.label}`, shotPath)
      }
    }

    await setColorMode(page, 'dark')
    await page.setViewportSize({ height: 420, width: 1280 })
    await page.evaluate(() => {
      window.location.hash = '#/'
    })
    await expect(page.locator('.portal-sidebar [data-slot="agent-section"]')).toBeVisible({ timeout: 15_000 })
    await assertSidebarSectionsPreserved(page, shotDir)
    await assertSiblingPagesUnshrunk(page)

    await context.close()
  })
})
