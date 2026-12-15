import { mkdirSync } from 'node:fs'
import { join } from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import { DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import { webappLaunchLink, withWebapp } from './harness'

const ONE_BY_ONE_PNG = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
  'base64'
)

interface Box {
  left: number
  top: number
  right: number
  bottom: number
  width: number
  height: number
}

interface ActionItemBox {
  text: string
  rect: Box
}

interface ArtworkRowMeasurement {
  row: Box
  labelCol: Box
  actionCol: Box
  actions: Box
  items: ActionItemBox[]
  horizontalOverflow: boolean
}

const centerY = (box: Box) => box.top + box.height / 2

async function waitForLayoutSettle(page: Page, animatedContainerSelector?: string) {
  await page.evaluate(async selector => {
    const nextFrame = () =>
      new Promise<void>(resolve => {
        requestAnimationFrame(() => resolve())
      })

    await nextFrame()
    await nextFrame()

    const container = selector ? document.querySelector(selector) : null

    if (container && typeof container.getAnimations === 'function') {
      await Promise.allSettled(container.getAnimations({ subtree: true }).map(animation => animation.finished))
      await nextFrame()
    }
  }, animatedContainerSelector)
}

async function measureArtworkRow(page: Page, rootSelector = '.agent-avatar-setting'): Promise<ArtworkRowMeasurement> {
  return page.evaluate(selector => {
    const round = (n: number) => Math.round(n * 10) / 10
    const box = (el: Element): Box => {
      const r = el.getBoundingClientRect()

      return {
        bottom: round(r.bottom),
        height: round(r.height),
        left: round(r.left),
        right: round(r.right),
        top: round(r.top),
        width: round(r.width)
      }
    }

    const root = document.querySelector(selector)
    const row = root?.querySelector('[data-slot="settings-row"]')
    const grid = row?.firstElementChild
    const labelCol = grid?.children[0]
    const actionCol = grid?.children[1]
    const actions = root?.querySelector('.agent-avatar-setting-actions')

    if (!row || !labelCol || !actionCol || !actions) {
      throw new Error(`Artwork row DOM not mounted for selector: ${selector}`)
    }

    const items = [...actions.children]
      .filter((el): el is HTMLElement => el instanceof HTMLElement && !(el instanceof HTMLInputElement))
      .map(el => ({ rect: box(el), text: (el.textContent ?? '').trim() || 'orb' }))

    return {
      actionCol: box(actionCol),
      actions: box(actions),
      horizontalOverflow: document.documentElement.scrollWidth > window.innerWidth + 1,
      items,
      labelCol: box(labelCol),
      row: box(row)
    }
  }, rootSelector)
}

function assertSingleHorizontalRow(m: ArtworkRowMeasurement, context: string) {
  expect(m.items.length, `${context}: renders orb and actions`).toBeGreaterThanOrEqual(3)

  const baseline = centerY(m.items[0].rect)

  for (let i = 1; i < m.items.length; i += 1) {
    const prev = m.items[i - 1]
    const cur = m.items[i]

    expect(
      Math.abs(centerY(cur.rect) - baseline),
      `${context}: "${cur.text}" wrapped off the orb's row (dy=${Math.abs(centerY(cur.rect) - baseline)})`
    ).toBeLessThanOrEqual(1.5)
    expect(cur.rect.left, `${context}: "${cur.text}" should sit to the right of "${prev.text}"`).toBeGreaterThan(
      prev.rect.right - 0.5
    )
  }
}

function assertRowBounds(m: ArtworkRowMeasurement, context: string) {
  expect(m.horizontalOverflow, `${context}: horizontal overflow`).toBe(false)

  for (const item of m.items) {
    expect(item.rect.left, `${context}: "${item.text}" overflows left edge`).toBeGreaterThanOrEqual(m.row.left - 1.5)
    expect(item.rect.right, `${context}: "${item.text}" overflows right edge`).toBeLessThanOrEqual(m.row.right + 1.5)
  }
}

function assertSideBySideLayout(m: ArtworkRowMeasurement, context: string) {
  assertRowBounds(m, context)
  assertSingleHorizontalRow(m, context)
  expect(m.labelCol.width, `${context}: label column crushed`).toBeGreaterThanOrEqual(190)
  expect(m.actions.left, `${context}: actions overlap label`).toBeGreaterThanOrEqual(m.labelCol.right - 0.5)
  expect(
    Math.abs(m.items.at(-1)!.rect.right - m.row.right),
    `${context}: trailing button aligns to card right edge`
  ).toBeLessThanOrEqual(1.5)
}

function assertStackedSingleRowLayout(m: ArtworkRowMeasurement, context: string) {
  assertRowBounds(m, context)
  assertSingleHorizontalRow(m, context)
  expect(m.actions.top, `${context}: stacked actions sit under label`).toBeGreaterThanOrEqual(m.labelCol.bottom - 1)
  expect(
    Math.abs(m.items[0].rect.left - m.labelCol.left),
    `${context}: orb start-aligns under label (delta=${m.items[0].rect.left - m.labelCol.left})`
  ).toBeLessThanOrEqual(1.5)
}

function assertStackedStartAlignedWrap(m: ArtworkRowMeasurement, context: string) {
  assertRowBounds(m, context)
  expect(m.actions.top, `${context}: stacked actions sit under label`).toBeGreaterThanOrEqual(m.labelCol.bottom - 1)

  // Every visual line (including the first and any wrapped line) must start flush with the label.
  const lineStarts: number[] = []
  let currentLineTop: number | null = null

  for (const item of m.items) {
    if (currentLineTop === null || Math.abs(centerY(item.rect) - currentLineTop) > 8) {
      currentLineTop = centerY(item.rect)
      lineStarts.push(item.rect.left)
    }
  }

  for (const [idx, left] of lineStarts.entries()) {
    expect(
      Math.abs(left - m.labelCol.left),
      `${context}: wrapped line ${idx} is not start-aligned (delta=${left - m.labelCol.left})`
    ).toBeLessThanOrEqual(1.5)
  }
}

type LayoutAssertion = (m: ArtworkRowMeasurement, context: string) => void

// The layout each viewport width must show, without and with an uploaded photo. The full-width
// Agent Settings page (chrome=false, HADESK-380) is a >= 42rem row from 1024px up. The orb plus
// artwork, companion and upload actions (~28rem) fit beside the label there and on one stacked line
// down to 768; with a photo the fourth action (~35rem) needs a ~48rem row beside the label, so
// 1024 stacks on one line and 800/768 wrap. Phone widths always wrap, start-aligned (HADESK-394).
const ARTWORK_ROW_LAYOUTS: {
  width: number
  noPhoto: LayoutAssertion
  photo: LayoutAssertion
  shot: (withPhoto: boolean) => boolean
}[] = [
  { width: 1440, noPhoto: assertSideBySideLayout, photo: assertSideBySideLayout, shot: () => false },
  { width: 1280, noPhoto: assertSideBySideLayout, photo: assertSideBySideLayout, shot: () => true },
  { width: 1024, noPhoto: assertSideBySideLayout, photo: assertStackedSingleRowLayout, shot: p => p },
  { width: 900, noPhoto: assertStackedSingleRowLayout, photo: assertStackedSingleRowLayout, shot: p => p },
  { width: 800, noPhoto: assertStackedSingleRowLayout, photo: assertStackedStartAlignedWrap, shot: () => false },
  { width: 768, noPhoto: assertStackedSingleRowLayout, photo: assertStackedStartAlignedWrap, shot: () => false },
  { width: 640, noPhoto: assertStackedStartAlignedWrap, photo: assertStackedStartAlignedWrap, shot: p => p },
  { width: 390, noPhoto: assertStackedStartAlignedWrap, photo: assertStackedStartAlignedWrap, shot: p => p }
]

async function openGeneralSettingsInMode(page: Page, mode: 'dark' | 'light') {
  await page.setViewportSize({ height: 900, width: 1280 })
  await page.emulateMedia({ colorScheme: mode })
  await page.evaluate(() => {
    window.location.hash = '#/settings?tab=config:appearance'
  })
  await expect(page.getByRole('group', { name: 'Color mode', exact: true })).toBeVisible({ timeout: 20_000 })
  await page.locator(`label.appearance-thumb:has(input[value="${mode}"])`).click()

  await page.evaluate(() => {
    window.location.hash = '#/settings?agentProfile=default&panel=settings&tab=agent:general'
  })
  await expect(page.locator('.agent-avatar-setting')).toBeVisible({ timeout: 20_000 })
}

async function setUploadedPhoto(page: Page, enabled: boolean) {
  await page.setViewportSize({ height: 900, width: 1280 })

  const removeButton = page.getByRole('button', { name: 'Remove photo' })

  if (enabled) {
    if ((await removeButton.count()) === 0) {
      await page.locator('.agent-avatar-setting input[type="file"]').setInputFiles({
        buffer: ONE_BY_ONE_PNG,
        mimeType: 'image/png',
        name: 'avatar.png'
      })
      await expect(removeButton).toBeVisible({ timeout: 15_000 })
    }
  } else if ((await removeButton.count()) > 0) {
    await removeButton.click()
    await expect(removeButton).toHaveCount(0, { timeout: 15_000 })
  }
}

async function checkLocalizedLabels(page: Page) {
  await page.setViewportSize({ height: 900, width: 1280 })
  await waitForLayoutSettle(page)

  const originalTexts = await page.evaluate(() => {
    const buttons = [...document.querySelectorAll<HTMLButtonElement>('.agent-avatar-setting-actions button')]
    const prev = buttons.map(btn => btn.textContent ?? '')
    const localized = ['Grafik auswählen', 'Haustier auswählen', 'Foto hochladen', 'Foto entfernen']

    buttons.forEach((btn, idx) => {
      if (localized[idx]) {
        btn.textContent = localized[idx]
      }
    })

    return prev
  })

  try {
    const wide = await measureArtworkRow(page)
    assertSideBySideLayout(wide, 'localized@1280 withPhoto')

    await page.setViewportSize({ height: 900, width: 390 })
    await waitForLayoutSettle(page)

    const compact = await measureArtworkRow(page)
    assertStackedStartAlignedWrap(compact, 'localized@390 withPhoto')
  } finally {
    await page.evaluate(texts => {
      const buttons = [...document.querySelectorAll<HTMLButtonElement>('.agent-avatar-setting-actions button')]

      buttons.forEach((btn, idx) => {
        if (texts[idx] !== undefined) {
          btn.textContent = texts[idx]
        }
      })
    }, originalTexts)
  }
}

async function checkNameColorSheet(page: Page, mode: 'dark' | 'light', shotDir?: string) {
  await page.setViewportSize({ height: 900, width: 1280 })
  await page.evaluate(() => {
    window.location.hash = '#/settings?agentProfile=default&panel=settings&tab=agent:name'
  })
  await expect(page.locator('.agent-sheet .agent-avatar-setting')).toBeVisible({ timeout: 20_000 })
  await waitForLayoutSettle(page, '.agent-sheet')

  const desktopSheet = await measureArtworkRow(page, '.agent-sheet .agent-avatar-setting')
  // The sheet is narrower than the orb plus four photo actions (~35rem): they wrap, start-aligned.
  assertStackedStartAlignedWrap(desktopSheet, `${mode} sheet@1280 withPhoto`)

  if (shotDir) {
    await page.locator('.agent-sheet').screenshot({ path: join(shotDir, `sheet-withPhoto-${mode}-1280.png`) })
  }

  await page.setViewportSize({ height: 900, width: 390 })
  await waitForLayoutSettle(page, '.agent-sheet')

  const compactSheet = await measureArtworkRow(page, '.agent-sheet .agent-avatar-setting')
  assertStackedStartAlignedWrap(compactSheet, `${mode} sheet@390 withPhoto`)

  if (shotDir) {
    await page.locator('.agent-sheet').screenshot({ path: join(shotDir, `sheet-withPhoto-${mode}-390.png`) })
  }
}

test('Agent Settings artwork actions stay aligned without right-aligned wrapping across desktop and compact widths (HADESK-394)', async () => {
  const shotDir = process.env.HADESK394_SHOT_DIR

  if (shotDir) {
    mkdirSync(shotDir, { recursive: true })
  }

  await withWebapp('agent-artwork-row', async (sandbox, _provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, DISCOVERY_SPLASHES_SEEN)

    const context = await browser.newContext({ viewport: { height: 900, width: 1280 } })

    try {
      const page = await context.newPage()
      await page.goto(webappLaunchLink(sandbox))
      await expect(page.getByRole('navigation', { name: 'Hermes', exact: true })).toBeVisible({ timeout: 120_000 })

      for (const mode of ['dark', 'light'] as const) {
        await openGeneralSettingsInMode(page, mode)

        for (const withPhoto of [false, true]) {
          await setUploadedPhoto(page, withPhoto)
          const photoTag = withPhoto ? 'withPhoto' : 'noPhoto'

          for (const { width, noPhoto, photo, shot } of ARTWORK_ROW_LAYOUTS) {
            await page.setViewportSize({ height: 900, width })
            await waitForLayoutSettle(page)
            const assertLayout = withPhoto ? photo : noPhoto
            assertLayout(await measureArtworkRow(page), `${mode}@${width} ${photoTag}`)

            if (shotDir && shot(withPhoto)) {
              await page
                .locator('.agent-settings-card')
                .first()
                .screenshot({ path: join(shotDir, `card-${photoTag}-${mode}-${width}.png`) })
            }
          }
        }

        if (mode === 'dark') {
          await checkLocalizedLabels(page)

          // Verify Choose artwork -> Done toggle keeps the row aligned and mounts the picker.
          await page.setViewportSize({ height: 900, width: 1280 })
          await waitForLayoutSettle(page)
          await page.getByRole('button', { name: 'Choose artwork' }).click()
          await expect(page.getByRole('button', { name: 'Done' })).toBeVisible()
          await expect(page.locator('.agent-avatar-picker-panel [data-slot="agent-orb-picker"]')).toBeVisible()
          assertSideBySideLayout(await measureArtworkRow(page), 'dark@1280 pickerOpen')
          await page.getByRole('button', { name: 'Done' }).click()
        }

        await checkNameColorSheet(page, mode, shotDir)
      }
    } finally {
      await context.close()
    }
  })
})
