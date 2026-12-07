/**
 * HADESK-368 / HADESK-453: Browser virtual keyboard and short-viewport detection
 * works across `resizes-content` tall phones (above 30rem / 480px), landscape
 * phones, and touch tablets on Portal's single-row composer, keeps compact
 * (`< 640px`) dialogs inside the viewport without off-screen centering translate
 * while preserving desktop (`>= 640px`) dialog centering, and avoids false
 * triggers on non-touch desktop window resizes.
 */

import { expect, type Locator, type Page, test } from '@playwright/test'

import { seedUiPreferences } from '../ui-preferences-seed'

import { composer, webappLaunchLink, withWebapp } from './harness'

const GUIDANCE_SEEN = {
  checkIn: 'dismissed',
  firstTimeSplash: 'seen',
  renameSplash: 'not_applicable',
  usageStatsOffer: 'cleared'
} as const

async function expectCompactDialogContained(page: Page, dialog: Locator, label: string) {
  const viewport = page.viewportSize()!

  await expect
    .poll(
      () =>
        dialog.evaluate(
          (el, vp) => {
            const rect = el.getBoundingClientRect()
            const style = getComputedStyle(el)

            return {
              contained:
                rect.left >= -1 &&
                rect.top >= -1 &&
                rect.right <= vp.width + 1 &&
                rect.bottom <= vp.height + 1,
              height: Math.round(rect.height),
              left: Math.round(rect.left),
              top: Math.round(rect.top),
              transform: style.transform,
              translate: style.translate,
              width: Math.round(rect.width)
            }
          },
          viewport
        ),
      { message: `${label} stays full-screen inside ${viewport.width}x${viewport.height}`, timeout: 10_000 }
    )
    .toEqual({
      contained: true,
      height: viewport.height,
      left: 0,
      top: 0,
      transform: 'none',
      translate: 'none',
      width: viewport.width
    })
}

async function expectDesktopDialogCentered(page: Page, dialog: Locator) {
  const viewport = page.viewportSize()!

  await expect
    .poll(
      () =>
        dialog.evaluate(
          (el, vp) => {
            const rect = el.getBoundingClientRect()
            const style = getComputedStyle(el)

            return {
              centered:
                Math.abs(rect.left + rect.width / 2 - vp.width / 2) <= 4 &&
                Math.abs(rect.top + rect.height / 2 - vp.height / 2) <= 4,
              inside:
                rect.left > 16 &&
                rect.top > 16 &&
                rect.right < vp.width - 16 &&
                rect.bottom < vp.height - 16,
              translate: style.translate
            }
          },
          viewport
        ),
      { message: `desktop dialog stays centered inside ${viewport.width}x${viewport.height}`, timeout: 10_000 }
    )
    .toEqual({
      centered: true,
      inside: true,
      translate: expect.not.stringMatching(/^none$/)
    })
}

test('tall resizes-content phone keyboard keeps Portal draft and compact dialog in view while desktop resize stays unaffected', async () => {
  test.setTimeout(180_000)

  await withWebapp('webapp-mobile-keyboard-viewport', async (sandbox, _provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, {
      'hermes.desktop.agentShell.v1': 'true',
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
    const surface = page.locator('[data-slot="composer-surface"]').first()

    await expect(page.locator('[data-portal-composer]')).toHaveCount(1)
    await expect(page.locator('[data-slot="composer-model-row"]')).toHaveCount(0)
    await expect(page.getByTestId('composer-compact-controls-trigger')).toHaveCount(0)
    await expect(html).not.toHaveAttribute('data-virtual-keyboard', /.+/)
    await expect(html).not.toHaveAttribute('data-viewport-short', /.*/)

    // Focus composer and type a draft, then shrink viewport to 540px (> 480px / 30rem)
    // to model a tall Android phone under `interactive-widget=resizes-content`.
    await input.click()
    await page.keyboard.type('keep this draft across keyboard resize')
    await page.setViewportSize({ height: 540, width: 412 })

    await expect(html).toHaveAttribute('data-virtual-keyboard', 'open')
    await expect(html).not.toHaveAttribute('data-viewport-short', /.*/)
    await expect(input).toContainText('keep this draft across keyboard resize')
    await expect(input).toBeFocused()

    const typingHeight = (await surface.boundingBox())?.height ?? 0

    expect(typingHeight, 'keyboard-open composer stays compact').toBeLessThanOrEqual(240)

    // Restoring viewport height while still focused (Android keyboard-hide button) clears the signal.
    await page.setViewportSize({ height: 860, width: 412 })
    await expect(html).not.toHaveAttribute('data-virtual-keyboard', /.+/)
    await expect(input).toContainText('keep this draft across keyboard resize')
    await expect(input).toBeFocused()

    // On narrow Portal viewports, Change model lives in the `…` menu and opens the compact full-screen
    // ModelPickerDialog. Its search input must stay inside the viewport across keyboard resizes.
    const moreOptions = page.getByRole('button', { name: 'More options', exact: true })

    await expect(moreOptions).toBeVisible()
    await moreOptions.click()
    await page.getByRole('menuitem', { name: 'Change model', exact: true }).click()

    const modelDialog = page.locator('[data-slot="dialog-content"]')
    const modelSearch = modelDialog.locator('[data-slot="command-input"]')

    await expect(modelDialog).toBeVisible()
    await expect(modelSearch).toBeFocused()
    await expectCompactDialogContained(page, modelDialog, 'compact model dialog at 412x860')
    await expect(modelSearch).toBeInViewport()

    await page.setViewportSize({ height: 540, width: 412 })
    await expect(html).toHaveAttribute('data-virtual-keyboard', 'open')
    await expect(modelDialog).toBeVisible()
    await expectCompactDialogContained(page, modelDialog, 'compact model dialog at 412x540')
    await expect(modelSearch).toBeInViewport()

    // A smaller phone's keyboard takes it under 30rem (`data-viewport-short`).
    await page.setViewportSize({ height: 400, width: 412 })
    await expect(html).toHaveAttribute('data-viewport-short', '')
    await expect(modelDialog).toBeVisible()
    await expectCompactDialogContained(page, modelDialog, 'compact model dialog at 412x400')
    await expect(modelSearch).toBeInViewport()

    await page.keyboard.press('Escape')
    await expect(modelDialog).toBeHidden()
    await expect(modelSearch).toBeHidden()

    await page.setViewportSize({ height: 860, width: 412 })
    await expect(html).not.toHaveAttribute('data-virtual-keyboard', /.+/)
    await expect(html).not.toHaveAttribute('data-viewport-short', /.*/)

    // Rotating to landscape (844x390) marks short viewport without falsely signalling virtual keyboard.
    await page.evaluate(() => (document.activeElement as HTMLElement | null)?.blur())
    await page.setViewportSize({ height: 390, width: 844 })
    await expect(html).toHaveAttribute('data-viewport-short', '')
    await expect(html).not.toHaveAttribute('data-virtual-keyboard', /.+/)
    await expect(input).toContainText('keep this draft across keyboard resize')

    await context.close()

    // Non-touch desktop browser: resizing vertically (or docking DevTools) even with an auto-focused
    // composer must not falsely trigger virtual keyboard mode, and >= 640px dialogs stay centered.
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

    await desktopPage.getByRole('button', { name: 'Add files or links', exact: true }).click()
    await desktopPage.getByRole('menuitem', { name: 'Link', exact: true }).click()
    const desktopDialog = desktopPage.locator('[data-slot="dialog-content"]')

    await expect(desktopDialog).toBeVisible()
    await expectDesktopDialogCentered(desktopPage, desktopDialog)
    await desktopPage.keyboard.press('Escape')
    await expect(desktopDialog).toBeHidden()
    await desktopCtx.close()

    // Touch-capable tablet at desktop width (even with non-mobile UA / external mouse):
    // raising an on-screen keyboard hides the Portal status bar cleanly.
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
