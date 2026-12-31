/**
 * HADESK-468: the redesign composer keeps the selected model's NAME, chevron and direct picker
 * at every composer width down to 320px. Under pressure the effort pill and the voice options fold
 * into `…` first, and at the smallest widths the field moves above the controls instead of the
 * name disappearing (it used to drop to a chevron at ≤520px and vanish at ≤380px). A running turn
 * with a typed follow-up (Steer · Queue · Stop) must not squeeze the name away either.
 */

import { expect, type Page, test } from '@playwright/test'

import { seedUiPreferences } from '../ui-preferences-seed'

import { composer, send, webappLaunchLink, withWebapp } from './harness'
import { gate } from './provider'

const GUIDANCE_SEEN = {
  checkIn: 'dismissed',
  firstTimeSplash: 'seen',
  renameSplash: 'not_applicable',
  usageStatsOffer: 'cleared'
} as const

/** Narrowing, then widening again: the layout is CSS-only, so both directions must agree. */
const SWEEP = [1280, 760, 600, 540, 480, 420, 372, 352, 420, 540, 760, 1280]

/** Geometry of the card's controls, read off the live layout. */
async function measure(page: Page) {
  return page.evaluate(() => {
    const visible = (el: Element): el is HTMLElement => {
      if (!(el instanceof HTMLElement)) {
        return false
      }

      const r = el.getBoundingClientRect()

      return r.width > 0 && r.height > 0 && getComputedStyle(el).visibility !== 'hidden'
    }

    const boxes = (selector: string) =>
      [...document.querySelectorAll(`[data-portal-composer] ${selector}`)]
        .filter(visible)
        .map(el => el.getBoundingClientRect().toJSON() as DOMRect)

    const name = [...document.querySelectorAll('[data-portal-composer] .portal-composer-model-name')].find(visible)
    const caret = document.querySelector('[data-portal-composer] [data-testid="model-pill"] .portal-composer-pill-caret')
    const toggle = document.querySelector('[data-slot="portal-status-bar-toggle"]')

    return {
      actions: boxes('.portal-composer-mic, .portal-composer-more, [data-slot="composer-trailing-actions"] button'),
      // The caret is an <svg>, not an HTMLElement: read its box directly.
      caret: caret ? caret.getBoundingClientRect().width > 0 : false,
      effort: boxes('[data-testid="reasoning-pill"]').length > 0,
      field: boxes('.portal-composer-field')[0] ?? null,
      name: name ? { text: name.textContent ?? '', width: name.getBoundingClientRect().width } : null,
      pill: boxes('[data-testid="model-pill"]')[0] ?? null,
      surface: boxes('[data-slot="composer-surface"]')[0] ?? null,
      toggle: toggle && visible(toggle) ? (toggle.getBoundingClientRect().toJSON() as DOMRect) : null
    }
  })
}

const overlaps = (a: DOMRect, b: DOMRect) =>
  Math.min(a.right, b.right) - Math.max(a.left, b.left) > 0.5 && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 0.5

/** Every sweep step: the name is readable, nothing overlaps or leaves the card, the draft survives. */
async function sweep(page: Page, leg: string, draft: string) {
  const pill = page.getByTestId('model-pill')
  const widths = new Set<number>()

  for (const viewport of SWEEP) {
    await page.setViewportSize({ height: 860, width: viewport })
    await page.waitForTimeout(150)

    const m = await measure(page)
    const label = `${leg}: viewport ${viewport}, card ${Math.round(m.surface?.width ?? 0)}px`

    expect(m.surface, label).not.toBeNull()
    widths.add(Math.round(m.surface!.width))

    // The name itself is on screen and readable; the picker stays one click away.
    expect(m.name?.text, label).toBe('Mock Model')
    expect(m.name!.width, label).toBeGreaterThan(40)
    expect(m.pill, label).not.toBeNull()
    // However short the visible name gets, the accessible name keeps the full model id.
    expect(await pill.getAttribute('aria-label'), label).toContain('mock-model')

    // No control is lost, stacked on another, or pushed out of the card.
    expect(m.field, label).not.toBeNull()
    expect(m.actions.length, label).toBeGreaterThanOrEqual(2)

    for (const part of [m.field!, m.pill!, ...m.actions]) {
      expect(part.left, label).toBeGreaterThanOrEqual(m.surface!.left - 0.5)
      expect(part.right, label).toBeLessThanOrEqual(m.surface!.right + 0.5)
    }

    expect(overlaps(m.field!, m.pill!), label).toBe(false)

    if (m.toggle) {
      expect(overlaps(m.surface!, m.toggle), label).toBe(false)
    }

    // One dropdown cue per lane: the Effort pill's ▾ while it is in the lane, the model pill's own
    // caret once Effort folds into `…` (it used to be dropped from the DOM, leaving no chevron).
    expect(m.caret, label).toBe(!m.effort)

    if (m.surface!.width <= 520) {
      expect(m.effort, label).toBe(false)
      expect(m.caret, label).toBe(true)
    }

    for (const action of m.actions) {
      expect(overlaps(m.pill!, action), label).toBe(false)
    }

    if (m.surface!.width <= 380) {
      // The smallest cards give the field its own row above the controls.
      expect(m.field!.bottom, label).toBeLessThanOrEqual(m.pill!.top + 0.5)
    }

    await expect(composer(page), label).toContainText(draft)
  }

  // The sweep really crossed both narrow stages.
  expect([...widths].some(w => w > 380 && w <= 520), [...widths].join(',')).toBe(true)
  expect([...widths].some(w => w >= 320 && w <= 380), [...widths].join(',')).toBe(true)
}

test('the composer keeps the model name visible from wide down to a 320px card, both ways', async () => {
  test.setTimeout(180_000)

  await withWebapp('webapp-narrow-composer-model', async (sandbox, provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, {
      'hermes.desktop.agentShell.v1': 'true',
      'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE_SEEN),
      'hermes.desktop.interfaceMode.v1': 'advanced'
    })

    // Touch: 44px targets, the tightest lane.
    const context = await browser.newContext({ hasTouch: true, viewport: { height: 860, width: 1280 } })
    const page = await context.newPage()

    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })
    await expect(page.locator('html[data-shell="portal"]')).toHaveCount(1)

    const pill = page.getByTestId('model-pill')

    await expect(pill).toContainText('Mock Model', { timeout: 60_000 })
    await expect(pill).toHaveAttribute('aria-label', /mock-model/, { timeout: 60_000 })
    // The scripted model offers reasoning effort, so the wide lane shows Effort and hides the model caret.
    await expect(page.locator('[data-portal-composer] [data-testid="reasoning-pill"]')).toBeVisible({ timeout: 60_000 })
    await expect(pill).toHaveAttribute('data-caret-hidden', 'true')

    const input = composer(page)

    await input.click()
    await page.keyboard.type('a draft that survives resizing')
    await sweep(page, 'idle', 'a draft that survives resizing')

    // At the narrowest card the picker still opens straight from the pill.
    await page.setViewportSize({ height: 860, width: 352 })
    await pill.click()
    await expect(page.getByRole('menu')).toBeVisible()
    await page.keyboard.press('Escape')
    await expect(page.getByRole('menu')).toHaveCount(0)

    // A running turn with a typed follow-up puts Steer, Queue and Stop in the lane.
    await page.setViewportSize({ height: 860, width: 1280 })
    await input.fill('')
    const held = gate()
    provider.script('U1-narrow', [{ holdAfterFirstChunk: held, text: ['A1-narrow ', 'done'] }])
    await send(page, 'U1-narrow hello', 'Enter')
    await expect(page.getByText('A1-narrow').first()).toBeVisible({ timeout: 120_000 })

    // A populated chat docks the card in the same corner as the collapsed status toggle.
    const toggle = page.locator('[data-slot="portal-status-bar-toggle"]')

    await toggle.click()
    await expect(toggle).toHaveAttribute('aria-expanded', 'false')
    await input.click()
    await page.keyboard.type('a follow-up while it runs')
    await expect(page.locator('[data-portal-composer] [data-slot="composer-trailing-actions"] button')).toHaveCount(3)
    await sweep(page, 'running', 'a follow-up while it runs')

    held.open()
    await context.close()
  })
})
