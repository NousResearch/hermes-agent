/**
 * HADESK-468: the redesign composer keeps the selected model's NAME, chevron and direct picker
 * at every composer width down to 320px. Under pressure the effort pill and the voice options fold
 * into `…` first, and at the smallest widths the field moves above the controls instead of the
 * name disappearing (it used to drop to a chevron at ≤520px and vanish at ≤380px).
 */

import { expect, type Page, test } from '@playwright/test'

import { seedUiPreferences } from '../ui-preferences-seed'

import { composer, webappLaunchLink, withWebapp } from './harness'

const GUIDANCE_SEEN = {
  checkIn: 'dismissed',
  firstTimeSplash: 'seen',
  renameSplash: 'not_applicable',
  usageStatsOffer: 'cleared'
} as const

/** Geometry of the card's controls, read off the live layout. */
async function measure(page: Page) {
  return page.evaluate(() => {
    const visible = (el: Element | null): el is HTMLElement => {
      if (!(el instanceof HTMLElement)) {
        return false
      }

      const r = el.getBoundingClientRect()

      return r.width > 0 && r.height > 0 && getComputedStyle(el).visibility !== 'hidden'
    }

    const box = (selector: string) => {
      const el = [...document.querySelectorAll(selector)].find(visible)

      return el ? el.getBoundingClientRect().toJSON() as DOMRect : null
    }

    const name = [...document.querySelectorAll('[data-portal-composer] .portal-composer-model-name')].find(visible)

    return {
      field: box('[data-portal-composer] .portal-composer-field'),
      mic: box('[data-portal-composer] .portal-composer-mic'),
      name: name ? { text: name.textContent ?? '', width: name.getBoundingClientRect().width } : null,
      pill: box('[data-portal-composer] [data-testid="model-pill"]'),
      send: box('[data-portal-composer] [data-slot="composer-trailing-actions"] button'),
      surface: box('[data-portal-composer] [data-slot="composer-surface"]')
    }
  })
}

const overlaps = (a: DOMRect, b: DOMRect) =>
  Math.min(a.right, b.right) - Math.max(a.left, b.left) > 0.5 && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 0.5

test('the composer keeps the model name visible from wide down to a 320px card, both ways', async () => {
  test.setTimeout(180_000)

  await withWebapp('webapp-narrow-composer-model', async (sandbox, _provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, {
      'hermes.desktop.agentShell.v1': 'true',
      'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE_SEEN),
      'hermes.desktop.interfaceMode.v1': 'advanced'
    })

    const context = await browser.newContext({ viewport: { height: 860, width: 1280 } })
    const page = await context.newPage()

    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })
    await expect(page.locator('html[data-shell="portal"]')).toHaveCount(1)

    const pill = page.getByTestId('model-pill')

    await expect(pill).toContainText('Mock Model', { timeout: 60_000 })
    await expect(pill).toHaveAttribute('aria-label', /mock-model/, { timeout: 60_000 })

    const input = composer(page)

    await input.click()
    await page.keyboard.type('a draft that survives resizing')

    const widths = new Set<number>()

    // Narrowing, then widening again: the layout is CSS-only, so both directions must agree.
    for (const viewport of [1280, 760, 600, 540, 480, 420, 372, 352, 420, 540, 760, 1280]) {
      await page.setViewportSize({ height: 860, width: viewport })
      await page.waitForTimeout(150)

      const m = await measure(page)
      const label = `viewport ${viewport}, card ${Math.round(m.surface?.width ?? 0)}px`

      expect(m.surface, label).not.toBeNull()
      widths.add(Math.round(m.surface!.width))

      // The name itself is on screen, readable, and the picker stays one click away.
      expect(m.name?.text, label).toBe('Mock Model')
      expect(m.name!.width, label).toBeGreaterThan(40)
      expect(m.pill, label).not.toBeNull()
      // However short the visible name gets, the accessible name keeps the full model id.
      expect(await pill.getAttribute('aria-label'), label).toContain('mock-model')

      // No control is lost or stacked on another.
      for (const part of [m.field, m.pill, m.mic, m.send]) {
        expect(part, label).not.toBeNull()
        expect(part!.left, label).toBeGreaterThanOrEqual(m.surface!.left - 0.5)
        expect(part!.right, label).toBeLessThanOrEqual(m.surface!.right + 0.5)
      }

      expect(overlaps(m.field!, m.pill!), label).toBe(false)
      expect(overlaps(m.pill!, m.mic!), label).toBe(false)
      expect(overlaps(m.mic!, m.send!), label).toBe(false)

      if (m.surface!.width <= 380) {
        // The smallest cards give the field its own row above the controls.
        expect(m.field!.bottom, label).toBeLessThanOrEqual(m.pill!.top + 0.5)
      }

      await expect(input, label).toContainText('a draft that survives resizing')
    }

    // The sweep really crossed both narrow stages.
    expect([...widths].some(w => w > 380 && w <= 520), [...widths].join(',')).toBe(true)
    expect([...widths].some(w => w >= 320 && w <= 380), [...widths].join(',')).toBe(true)

    // At the narrowest card the picker still opens straight from the pill.
    await page.setViewportSize({ height: 860, width: 352 })
    await pill.click()
    await expect(page.getByRole('menu')).toBeVisible()

    await context.close()
  })
})
