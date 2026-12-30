/**
 * HADESK-465: the redesign's composer `+` keeps still and the agent-output tray joins the composer
 * card as one outline. Real Chromium against a real gateway (only the model is scripted): the agent
 * writes two HTML files, the tray lists them, and the geometry is read off the painted page.
 */

import fs from 'node:fs'
import path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import { DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import { composer, send, webappLaunchLink, withWebapp } from './harness'

const ADD = '[data-slot="composer-leading-actions"] button[aria-haspopup="menu"]'

/** The `+` glyph's transform, its box, and how much of its focus ring the card's clip leaves visible. */
function readAdd(page: Page) {
  return page.evaluate(selector => {
    const button = window.document.querySelector<HTMLElement>(selector)!
    const glyph = button.querySelector<SVGElement | HTMLElement>('svg, i')!
    const fade = button.closest<HTMLElement>('[data-slot="composer-fade"]')!
    const clip = fade.getBoundingClientRect()
    const box = button.getBoundingClientRect()
    const style = getComputedStyle(button)
    const reach = parseFloat(style.outlineWidth) + parseFloat(style.outlineOffset)

    return {
      // Relative to the card, so a page that is still settling cannot read as the `+` moving.
      box: [box.left - clip.left, box.top - clip.top, box.width, box.height].map(Math.round),
      fadeOverflowStyle: getComputedStyle(fade).overflowY,
      fadeOverflowY: Math.max(0, fade.scrollHeight - fade.clientHeight),
      fadeScrollTop: fade.scrollTop,
      ringInsideClip:
        box.left - reach >= clip.left - 0.5 &&
        box.top - reach >= clip.top - 0.5 &&
        box.right + reach <= clip.right + 0.5 &&
        box.bottom + reach <= clip.bottom + 0.5,
      transform: getComputedStyle(glyph).transform
    }
  }, ADD)
}

function readJoin(page: Page) {
  return page.evaluate(() => {
    const tray = window.document.querySelector<HTMLElement>('[data-slot="composer-status-stack"] > div')
    const surface = window.document.querySelector<HTMLElement>('[data-portal-composer] [data-slot="composer-surface"]')!
    const s = getComputedStyle(surface)
    const surfaceBox = surface.getBoundingClientRect()

    if (!tray) {
      return { surfaceTopRadius: s.borderTopLeftRadius, tray: null }
    }

    const t = getComputedStyle(tray)
    const trayBox = tray.getBoundingClientRect()

    return {
      surfaceTopRadius: s.borderTopLeftRadius,
      tray: {
        bottomBorder: t.borderBottomColor,
        gapToCard: Math.round(surfaceBox.top - trayBox.bottom),
        leftStep: Math.round(Math.abs(trayBox.left - surfaceBox.left)),
        rightStep: Math.round(Math.abs(trayBox.right - surfaceBox.right)),
        topRadius: t.borderTopLeftRadius
      }
    }
  })
}

// Floating Composer adds a 6px grab band above the docked card, and a popped-out composer keeps a
// 5px grab platform on all four sides: the join must close the band above the card in both.
const MODES = [
  { floating: false, name: 'docked', poppedOut: false },
  { floating: true, name: 'floating composer on', poppedOut: false },
  { floating: true, name: 'floating composer popped out', poppedOut: true }
] as const

for (const { floating, name, poppedOut } of MODES) {
  test(`redesign composer: + stays still with a whole focus ring; outputs join the card and leave one at a time (${name})`, async () => {
    test.setTimeout(180_000)

    await withWebapp(`webapp-composer-output-tray-${name.replaceAll(' ', '-')}`, async (sandbox, provider, browser) => {
      const site = path.join(sandbox.root, 'site')
      fs.mkdirSync(site, { recursive: true })
      const files = ['index.html', 'status.html'].map(name => path.join(site, name))
      provider.script('U1-write', [
        {
          toolCalls: files.map(file => ({
            name: 'write_file',
            args: { content: '<!doctype html><title>page</title><h1>page</h1>', path: file }
          }))
        },
        { text: ['Wrote ', 'both ', 'pages.'] }
      ])

      seedUiPreferences(
        sandbox.hermesHome,
        { ...DISCOVERY_SPLASHES_SEEN, 'hermes.desktop.composerPopout.gesturesEnabled': String(floating) },
        { overwrite: true }
      )
      const context = await browser.newContext({ reducedMotion: 'reduce', viewport: { width: 1280, height: 840 } })
      if (poppedOut) {
        // The window's float placement is per-origin storage, not a synced preference.
        await context.addInitScript(() =>
          window.localStorage.setItem(
            'hermes.desktop.composerPopout.window.v1',
            JSON.stringify({ poppedOut: true, position: { bottom: 24, right: 24 } })
          )
        )
      }

      const page = await context.newPage()
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(page.locator('html')).toHaveAttribute('data-shell', 'portal')
      await expect(page.locator('[data-slot="composer-drag-region"]')).toHaveCount(floating ? 1 : 0)
      await expect(page.locator('[data-slot="composer-root"][data-popped-out]')).toHaveCount(poppedOut ? 1 : 0)

      // `+`: opening and closing its menu neither turns nor moves the glyph; Escape returns focus to
      // it with a focus ring the card's clip does not cut down to one edge.
      const add = page.locator(ADD)
      const rest = await readAdd(page)
      expect(rest.fadeOverflowStyle, 'composer-fade clips without becoming a scroll container').toBe('clip')
      expect(rest.fadeOverflowY, 'composer-fade carries no hidden vertical overflow').toBe(0)
      await add.click()
      await expect(page.getByRole('menu')).toBeVisible()
      const open = await readAdd(page)
      expect(open.transform, 'the plus does not rotate while its menu is open').toBe('none')
      expect(open.box, 'the plus does not move while its menu is open').toEqual(rest.box)
      expect(open.fadeScrollTop, 'opening the + menu does not scroll composer-fade').toBe(0)
      await page.keyboard.press('Escape')
      await expect(page.getByRole('menu')).toHaveCount(0)
      await expect(add).toBeFocused()
      // Polled: the button's `transition-all` grows the ring in from the UA's 3px outset outline over
      // 100ms, and the popped-out card is no taller than the `+`, so a first-frame read pokes out.
      await expect
        .poll(async () => (await readAdd(page)).ringInsideClip, { message: 'the whole focus ring is visible' })
        .toBe(true)
      const closed = await readAdd(page)
      expect(closed.box, 'the plus does not move after closing its menu').toEqual(rest.box)
      expect(closed.fadeScrollTop, 'closing the + menu does not scroll composer-fade').toBe(0)

      // Output-only: the agent's files sit in a tray that shares the card's edges and its one divider.
      await send(page, 'U1-write make two pages')
      const tray = page.locator('[data-slot="composer-status-stack"]')
      await expect(tray.getByText('status.html')).toBeVisible({ timeout: 60_000 })
      await expect(tray.getByText('index.html')).toBeVisible()
      const joined = await readJoin(page)
      expect(joined.tray, 'tray mounted').not.toBeNull()
      expect(joined.tray!.leftStep, 'no step at the left junction').toBe(0)
      expect(joined.tray!.rightStep, 'no step at the right junction').toBe(0)
      expect(joined.tray!.gapToCard, 'no gap between tray and card').toBe(0)
      expect(joined.tray!.bottomBorder, "the card's top hairline is the only divider").toBe('rgba(0, 0, 0, 0)')
      expect(joined.surfaceTopRadius, 'the card squares its top corners under the tray').toBe('0px')
      expect(joined.tray!.topRadius, 'the tray keeps the rounded exterior corners').not.toBe('0px')

      // Dismissing one output keeps the other and the draft; the last one takes the tray with it and
      // hands the card its rounded corners back. Nothing on disk is deleted.
      await composer(page).fill('draft survives')
      await tray.locator('.status-row', { hasText: 'index.html' }).getByRole('button', { name: 'Dismiss' }).click()
      await expect(tray.getByText('index.html')).toHaveCount(0)
      await expect(tray.getByText('status.html')).toBeVisible()
      await tray.locator('.status-row', { hasText: 'status.html' }).getByRole('button', { name: 'Dismiss' }).press('Enter')
      await expect(tray).toHaveCount(0)
      expect((await readJoin(page)).surfaceTopRadius, 'rounded again once the tray is gone').not.toBe('0px')
      await expect(composer(page)).toHaveText('draft survives')
      expect(files.every(file => fs.existsSync(file)), 'dismissing never deletes the file').toBe(true)
    })
  })
}
