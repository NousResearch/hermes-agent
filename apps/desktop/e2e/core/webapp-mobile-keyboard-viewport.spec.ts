/**
 * HADESK-368: Browser virtual keyboard and short-viewport detection works
 * across `resizes-content` tall phones (above 30rem / 480px), landscape phones,
 * and non-touch browser tablets, collapses the composer without losing focus or
 * draft text, and avoids false triggers on unfocused desktop window resizes.
 */

import { expect, test } from '@playwright/test'

import { CLASSIC_SHELL, seedUiPreferences } from '../ui-preferences-seed'

import { composer, webappLaunchLink, withWebapp } from './harness'

const GUIDANCE_SEEN = {
  checkIn: 'dismissed',
  firstTimeSplash: 'seen',
  renameSplash: 'not_applicable',
  usageStatsOffer: 'cleared'
} as const

test('tall resizes-content phone keyboard collapses composer while keeping draft and desktop resize stays unaffected', async () => {
  test.setTimeout(180_000)

  await withWebapp('webapp-mobile-keyboard-viewport', async (sandbox, _provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, {
      ...CLASSIC_SHELL,
      'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE_SEEN),
      'hermes.desktop.interfaceMode.v1': 'advanced'
    })

    const context = await browser.newContext({
      colorScheme: 'dark',
      hasTouch: true,
      isMobile: true,
      viewport: { height: 860, width: 412 }
    })

    await context.addInitScript(() => {
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    })

    const page = await context.newPage()

    await page.goto(webappLaunchLink(sandbox))
    const input = composer(page)

    await expect(input).toBeVisible({ timeout: 120_000 })

    const html = page.locator('html')
    const modelRow = page.locator('[data-slot="composer-model-row"]').first()
    const surface = page.locator('[data-slot="composer-surface"]').first()

    await expect(modelRow).toBeVisible()
    await expect(html).not.toHaveAttribute('data-virtual-keyboard', /.+/)
    await expect(html).not.toHaveAttribute('data-viewport-short', /.*/)

    const restHeight = (await surface.boundingBox())?.height ?? 0

    // Focus composer and type a draft, then shrink viewport to 540px (> 480px / 30rem)
    // to model a tall Android phone under `interactive-widget=resizes-content`.
    await input.click()
    await page.keyboard.type('keep this draft across keyboard resize')
    await page.setViewportSize({ height: 540, width: 412 })

    await expect(html).toHaveAttribute('data-virtual-keyboard', 'open')
    await expect(html).not.toHaveAttribute('data-viewport-short', /.*/)
    await expect(modelRow).toBeHidden()
    await expect(input).toContainText('keep this draft across keyboard resize')
    await expect(input).toBeFocused()

    const typingHeight = (await surface.boundingBox())?.height ?? 0

    expect(typingHeight, 'keyboard-open composer shrinks noticeably below resting height').toBeLessThan(restHeight - 24)

    // Restoring viewport height while still focused (Android keyboard-hide button) clears the signal.
    await page.setViewportSize({ height: 860, width: 412 })
    await expect(html).not.toHaveAttribute('data-virtual-keyboard', /.+/)
    await expect(modelRow).toBeVisible()
    await expect(input).toContainText('keep this draft across keyboard resize')
    await expect(input).toBeFocused()

    // At phone width the model menu lives in the compact controls sheet (HADESK-369). Its search
    // field takes focus and can raise the keyboard itself; the sheet that anchors the menu stays on
    // screen, with the search field in view, while the menu is open.
    await page.getByTestId('composer-compact-controls-trigger').click()
    const sheet = page.locator('[data-slot="composer-controls-sheet"]')

    await expect(sheet).toBeVisible()
    await sheet.getByTestId('model-pill').click()
    const modelSearch = page.locator('[data-slot="dropdown-menu-search"] input')

    await expect(modelSearch).toBeFocused()
    await page.setViewportSize({ height: 540, width: 412 })
    await expect(html).toHaveAttribute('data-virtual-keyboard', 'open')
    await expect(sheet).toBeVisible()
    await expect(modelSearch).toBeInViewport()
    // A smaller phone's keyboard takes it under 30rem, where the media rule hides the model row.
    await page.setViewportSize({ height: 400, width: 412 })
    await expect(html).toHaveAttribute('data-viewport-short', '')
    await expect(sheet).toBeVisible()
    await expect(modelSearch).toBeInViewport()
    await page.keyboard.press('Escape')
    await expect(modelSearch).toBeHidden()
    // Closing the menu leaves focus in the sheet, not in the composer behind it.
    await expect(sheet.getByTestId('model-pill')).toBeFocused()
    // Escape steps out one layer at a time: the pill's focus tooltip, then the sheet.
    await expect(async () => {
      await page.keyboard.press('Escape')
      await expect(sheet).toBeHidden({ timeout: 1_000 })
    }).toPass({ timeout: 10_000 })
    await page.setViewportSize({ height: 860, width: 412 })
    await expect(html).not.toHaveAttribute('data-virtual-keyboard', /.+/)

    // Rotating to landscape (844x390) marks short viewport without falsely signalling virtual keyboard.
    await page.evaluate(() => (document.activeElement as HTMLElement | null)?.blur())
    await page.setViewportSize({ height: 390, width: 844 })
    await expect(html).toHaveAttribute('data-viewport-short', '')
    await expect(html).not.toHaveAttribute('data-virtual-keyboard', /.+/)
    await expect(modelRow).toBeHidden()

    await context.close()

    // Non-touch desktop browser: resizing vertically (or docking DevTools) even with an auto-focused
    // composer must not falsely trigger virtual keyboard mode.
    const desktopCtx = await browser.newContext({
      colorScheme: 'dark',
      hasTouch: false,
      viewport: { height: 900, width: 1200 }
    })

    await desktopCtx.addInitScript(() => {
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    })

    const desktopPage = await desktopCtx.newPage()

    await desktopPage.goto(webappLaunchLink(sandbox))
    const desktopInput = composer(desktopPage)

    await expect(desktopInput).toBeVisible({ timeout: 120_000 })
    await desktopInput.click()
    await desktopPage.setViewportSize({ height: 650, width: 1200 })
    // The viewport update runs on the next animation frame; let it land before the negative check.
    await desktopPage.evaluate(
      () => new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())))
    )
    await expect(desktopPage.locator('html')).not.toHaveAttribute('data-virtual-keyboard', /.+/)
    await desktopCtx.close()

    // Touch-capable tablet at desktop width (even with non-mobile UA / external mouse):
    // raising an on-screen keyboard still collapses the composer cleanly.
    const tabletCtx = await browser.newContext({
      colorScheme: 'dark',
      hasTouch: true,
      isMobile: false,
      viewport: { height: 800, width: 1024 }
    })

    await tabletCtx.addInitScript(() => {
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    })

    const tabletPage = await tabletCtx.newPage()

    await tabletPage.goto(webappLaunchLink(sandbox))
    const tabletInput = composer(tabletPage)

    await expect(tabletInput).toBeVisible({ timeout: 120_000 })

    const tabletHtml = tabletPage.locator('html')
    const statusBar = tabletPage.locator('[data-slot="portal-status-bar"]')
    const frame = tabletPage.locator('[data-slot="layout-cover"]').first()
    // The workspace frame's floor gap: the open status bar's room, or the 6px resting gap.
    const frameFloor = () => frame.evaluate(el => Number.parseFloat(getComputedStyle(el).marginBlockEnd))

    await expect(tabletHtml).toHaveAttribute('data-portal-status-bar', /.*/)
    await expect(statusBar).toBeVisible()
    const restingFloor = await frameFloor()

    expect(restingFloor, 'the open bar reserves its floor gap').toBeGreaterThan(6)

    await tabletInput.click()
    await tabletPage.setViewportSize({ height: 500, width: 1024 })
    await expect(tabletHtml).toHaveAttribute('data-virtual-keyboard', 'open')
    // The raised keyboard hides the bar, so the frame gives its floor gap back.
    await expect(statusBar).toBeHidden()
    await expect.poll(frameFloor).toBe(6)

    await tabletPage.setViewportSize({ height: 800, width: 1024 })
    await expect(tabletHtml).not.toHaveAttribute('data-virtual-keyboard', /.+/)
    await expect(statusBar).toBeVisible()
    await expect.poll(frameFloor).toBe(restingFloor)
    await tabletCtx.close()

    // A notched phone (Chromium's safe-area emulation): with the keyboard up the app root ends at the
    // keyboard, instead of running past it by the top inset.
    const notchCtx = await browser.newContext({
      colorScheme: 'dark',
      hasTouch: true,
      isMobile: true,
      viewport: { height: 860, width: 412 }
    })

    await notchCtx.addInitScript(() => {
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    })

    const notchPage = await notchCtx.newPage()
    const cdp = await notchCtx.newCDPSession(notchPage)

    await cdp.send('Emulation.setSafeAreaInsetsOverride', { insets: { bottom: 34, top: 47 } })
    await notchPage.goto(webappLaunchLink(sandbox))
    const notchInput = composer(notchPage)
    const notchHtml = notchPage.locator('html')

    const rootEdges = () =>
      notchPage.locator('#root').evaluate(el => {
        const box = el.getBoundingClientRect()

        return { bottom: box.bottom, top: box.top }
      })

    await expect(notchInput).toBeVisible({ timeout: 120_000 })
    await expect(notchHtml).toHaveAttribute('data-portal-safe-area', '')
    await notchInput.click()
    await notchPage.setViewportSize({ height: 540, width: 412 })
    await expect(notchHtml).toHaveAttribute('data-virtual-keyboard', 'open')
    await expect.poll(rootEdges).toEqual({ bottom: 540, top: 47 })
    await notchCtx.close()
  })
})
