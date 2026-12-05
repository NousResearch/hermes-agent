import { appendFileSync } from 'node:fs'

import { chromium, expect, type Locator, type Page, test } from '@playwright/test'

import { composer, createCoreSandbox, freePort, send, webappLaunchLink, writeProviderHome } from './harness'
import { startScriptedProvider } from './provider'

test('redesigned web app stays usable on touch screens and restores the classic interface', async () => {
  test.setTimeout(180_000)
  const provider = await startScriptedProvider()
  provider.script('U1-preview', [{ text: ['The history preview is ready.'] }])
  const sandbox = createCoreSandbox('redesign-responsive')
  writeProviderHome(sandbox.hermesHome, provider.url)
  appendFileSync(sandbox.hermesHome + '/config.yaml', `\nwebapp:\n  enabled: true\n  port: ${await freePort()}\n`)
  const browser = await chromium.launch({ executablePath: process.env.HERMES_E2E_CHROMIUM })

  try {
    const context = await browser.newContext({ viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true })
    // An unrelated release notification must not cover the touch-sized rail.
    await context.addInitScript(() => {
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    })
    const page = await context.newPage()
    page.setDefaultTimeout(12_000)
    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })

    const go = async (route: string) =>
      page.evaluate(route => {
        location.hash = route
      }, route)

    for (const viewport of [
      { width: 320, height: 740 },
      { width: 390, height: 844 },
      { width: 768, height: 1024 },
      { width: 844, height: 390 }
    ]) {
      await page.setViewportSize(viewport)
      await go('/')
      await expect(composer(page)).toBeVisible()
      await expect(page.locator('html')).toHaveAttribute('data-shell', 'portal')
      const nav = page.getByRole('navigation', { name: 'Hermes', exact: true })
      await nav.getByRole('button', { name: 'Plugins & skills', exact: true }).tap()
      await expect(page).toHaveURL(/capabilities/)
      await expect(page.getByRole('heading', { name: 'Plugins & skills', exact: true }).first()).toBeVisible()
      await nav.getByRole('button', { name: 'Chats', exact: true }).tap()
      await expect(composer(page)).toBeVisible()
      const sidebar = page.locator('.portal-sidebar')

      if (!(await sidebar.isVisible())) {
        await page.getByRole('button', { name: 'Show sidebar', exact: true }).tap()
      }

      await expect(sidebar).toBeVisible()
      const bounds = await sidebar.boundingBox()
      expect(bounds!.x).toBeGreaterThanOrEqual(0)
      expect(bounds!.x + bounds!.width).toBeLessThanOrEqual(viewport.width)
      // The redesigned shell parks the window controls: its sidebar toggle lives in the chat bar.
      await page.getByRole('button', { name: 'Hide sidebar', exact: true }).tap()
      await expect(sidebar).not.toBeVisible()
      await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
      await go('/settings?tab=config:appearance&page=window-layout')
      const toggle = page.getByRole('switch', { name: 'Redesigned interface', exact: true })
      await expect(toggle).toBeVisible()
      await expect(toggle).toBeChecked()
      await toggle.tap()
      await expect(toggle).not.toBeChecked()
      await expect(page.locator('html')).not.toHaveAttribute('data-shell', /.*/)
      await toggle.tap()
      await expect(toggle).toBeChecked()
      await expect(page.locator('html')).toHaveAttribute('data-shell', 'portal')
      await go('/')
      await expect(composer(page)).toBeVisible()
      // The usage-stats offer is a card at the foot of the chat sidebar; it needs the sidebar open.
      if (!(await sidebar.isVisible())) {
        await page.getByRole('button', { name: 'Show sidebar', exact: true }).tap()
      }
      const consent = page.locator('[data-slot="usage-stats-offer"]')
      await expect(consent).toBeVisible()
      const consentBounds = await consent.boundingBox()

      for (const name of ['Share with Nous', 'No thanks', 'Details']) {
        const choice = consent.getByRole('button', { name, exact: true })
        await expect(choice).toBeVisible()
        const bounds = await choice.boundingBox()
        expect(bounds!.x).toBeGreaterThanOrEqual(consentBounds!.x)
        expect(bounds!.x + bounds!.width).toBeLessThanOrEqual(consentBounds!.x + consentBounds!.width)
      }

      await page.screenshot({ path: test.info().outputPath(`redesign-${viewport.width}.png`) })
    }

    await page.setViewportSize({ width: 1280, height: 860 })
    await exerciseHistoryPreview(page)
    await exerciseManagementEntries(page, true)

    if (!(await page.locator('.portal-sidebar').isVisible())) {
      await page.getByRole('button', { name: 'Show sidebar', exact: true }).tap()
    }

    const sidebarWidth = (await page.locator('.portal-sidebar').boundingBox())!.width

    // Both modes let the wing show through the translucent sidebar as a trace.
    for (const colorScheme of ['dark', 'light'] as const) {
      await page.emulateMedia({ colorScheme })
      await expect(page.locator('html')).toHaveClass(colorScheme === 'dark' ? /\bdark\b/ : /^(?!.*\bdark\b)/)
      await expectFaintWing(page, page.locator('.portal-sidebar'))
    }

    await go('/settings?tab=config:appearance&page=window-layout')
    await page.getByRole('button', { name: 'Simple', exact: true }).tap()
    await go('/')
    // Simple mode hides the developer tool panel, so its "Open in this panel" door is gone.
    await expect(page.getByRole('button', { name: 'Open in this panel', exact: true })).toBeHidden()
    await go('/settings?tab=config:appearance&page=window-layout')
    await page
      .locator('[id="setting-field-appearance.interface-mode"]')
      .getByRole('button', { name: 'Advanced', exact: true })
      .tap()
    await go('/settings?tab=config:safety&page=approvals')
    await expect(page.getByRole('radio', { name: /^Smart/ })).toBeVisible()
    const settings = page.locator('[data-page-surface]')
    const rail = page.locator('[data-slot="global-nav"]')
    // Settings is a sibling of the shell: it must still clear the rail rather than inherit classic
    // geometry. Portal Settings has no internal nav column; its page card runs from the rail to the
    // window's end, while a classic-style nav (if one is ever mounted again) shares the sidebar width.
    await expect
      .poll(
        async () => {
          const railBounds = (await rail.boundingBox())!

          return (await settings.boundingBox())!.x - (railBounds.x + railBounds.width)
        },
        { timeout: 5000 }
      )
      .toBeCloseTo(0)
    const settingsNav = settings.locator('[data-tour="overlay-nav"]')

    if ((await settingsNav.count()) > 0) {
      await expect.poll(async () => (await settingsNav.boundingBox())!.width, { timeout: 5000 }).toBe(sidebarWidth)
    } else {
      await expect
        .poll(
          async () => {
            const bounds = (await settings.boundingBox())!
            const windowWidth = page.viewportSize()!.width

            return Math.round(windowWidth - (bounds.x + bounds.width))
          },
          { timeout: 5000 }
        )
        .toBeLessThanOrEqual(1)
    }
    // Portal Safety renders its advanced fields in the shared disclosure (a native <details>).
    const advancedSafety = page.locator('details.global-settings-disclosure')
    await advancedSafety.locator('summary').tap()
    await expect(advancedSafety).toHaveAttribute('open', '')
    await page.screenshot({ path: test.info().outputPath('redesign-safety.png') })
    await page.emulateMedia({ colorScheme: 'dark' })
    await expect(page.locator('html')).toHaveClass(/dark/)
    await expectFaintWing(page, settings)
    await page.screenshot({ path: test.info().outputPath('redesign-safety-dark.png') })
    await page.emulateMedia({ colorScheme: 'light' })
    await expect(page.locator('html')).not.toHaveClass(/dark/)
    await expectFaintWing(page, settings)
    await go('/settings?tab=config:appearance')
    await page.getByRole('button', { name: 'Switch language', exact: true }).tap()
    await page.getByRole('combobox').fill('العربية')
    await page.getByRole('combobox').press('Enter')
    await expect(page.locator('html')).toHaveAttribute('dir', 'rtl')
    await expect
      .poll(async () => {
        const railBounds = (await rail.boundingBox())!
        const settingsBounds = (await settings.boundingBox())!

        return railBounds.x - (settingsBounds.x + settingsBounds.width)
      })
      .toBeCloseTo(0)
    await rail.getByRole('button', { name: 'المحادثات', exact: true }).tap()
    await expect(composer(page)).toBeVisible()
    await go('/settings?tab=config:appearance')
    await page.getByRole('button', { name: 'تغيير اللغة', exact: true }).tap()
    await page.getByRole('combobox').fill('English')
    await page.getByRole('combobox').press('Enter')
    await expect(page.locator('html')).toHaveAttribute('dir', 'ltr')
    await go('/')

    if (!(await page.locator('.portal-sidebar').isVisible())) {
      await page.getByRole('button', { name: 'Show sidebar', exact: true }).tap()
    }

    await page.getByRole('button', { name: 'New group chat', exact: true }).tap()
    await expect(page.getByRole('dialog')).toBeVisible()
    // Body-portalled dialogs sit outside the shell and must still wear its rounder geometry.
    await expect
      .poll(() =>
        page.getByRole('dialog').evaluate(dialog => getComputedStyle(dialog).getPropertyValue('--radius-scalar').trim())
      )
      .toBe('0.6')
    await page.getByRole('dialog').getByRole('button', { name: 'Cancel', exact: true }).tap()
    await expect(page.getByRole('dialog')).not.toBeVisible()
    // Engineer mode's side panel is the consolidated tool panel: reveal it, then add Terminal
    // from its "Open in this panel" (+) menu.
    const sidePanelToggle = page.locator('[data-slot="portal-side-panel-toggle"]')
    const addTool = page.getByRole('button', { name: 'Open in this panel', exact: true })

    if ((await sidePanelToggle.getAttribute('aria-pressed')) !== 'true') {
      await sidePanelToggle.tap()
    }

    await expect(addTool).toBeVisible()
    await addTool.tap()
    await page.getByRole('menuitem', { name: 'Terminal', exact: true }).tap()
    const terminal = page.locator('[data-persistent-terminal][aria-hidden="false"] .xterm-helper-textarea').first()
    await expect(terminal).toBeVisible()
    const terminalTab = page.getByRole('tab', { name: 'Terminal', exact: true })
    const terminalPanel = page.locator('[data-persistent-terminal]')
    await expect.poll(async () => (await terminalPanel.boundingBox())?.height ?? 0).toBeGreaterThan(600)
    await page.screenshot({ path: test.info().outputPath('redesign-terminal.png') })

    for (const name of ['Files', 'Review', 'Browser']) {
      await addTool.tap()
      await page.getByRole('menuitem', { name, exact: true }).tap()
      const toolTab = page.getByRole('tab', { name, exact: true })
      await expect(toolTab).toHaveAttribute('aria-selected', 'true', { timeout: 10_000 })
      await expect(terminalTab).toHaveAttribute('aria-selected', 'false', { timeout: 10_000 })
      await expect(terminalPanel).toHaveAttribute('aria-hidden', 'true')
      await terminalTab.tap()
      await expect(terminal).toBeVisible()
      await expect(toolTab).toHaveAttribute('aria-selected', 'false', { timeout: 10_000 })
      await expect.poll(async () => (await terminalPanel.boundingBox())?.height ?? 0).toBeGreaterThan(600)
      await expect.poll(async () => (await terminalPanel.boundingBox())?.width ?? 0).toBeGreaterThan(300)
    }

    await page.getByRole('button', { name: 'Hide terminal', exact: true }).tap()
    await expect(page.locator('[data-persistent-terminal]')).toHaveAttribute('aria-hidden', 'true', { timeout: 5000 })
    await expect(page.locator('[data-persistent-terminal]')).toHaveAttribute('inert', '')
    await expect(page.locator('[data-persistent-terminal]')).toHaveCSS('opacity', '0')
    await expect(terminal).not.toBeVisible()
    await expect(page.locator('[data-persistent-terminal] .xterm-helper-textarea')).toHaveCount(1)
    // Hiding the terminal folds the whole tool panel; reveal it and add Terminal back.
    await sidePanelToggle.tap()
    await expect(addTool).toBeVisible()
    await addTool.tap()
    await page.getByRole('menuitem', { name: 'Terminal', exact: true }).tap()
    await expect(terminal).toBeVisible()
    await page.getByRole('button', { name: 'Hide terminal', exact: true }).tap()
    await page.screenshot({ path: test.info().outputPath('redesign-desktop.png') })
    await go('/settings?tab=config:appearance&page=window-layout')
    await page.getByRole('switch', { name: 'Redesigned interface', exact: true }).tap()
    await go('/')
    await expect(composer(page)).toBeVisible()
    await exerciseManagementEntries(page, false)
    await page.screenshot({ path: test.info().outputPath('classic-desktop.png') })
  } finally {
    await browser.close()
    sandbox.cleanup()
    await provider.close()
  }
})

// The largest per-channel change (0-255) the wing may make to any pixel: a trace, never the
// full-strength art the bare canvas would show.
const WING_FAINT_PEAK = 32

/** The wing art's (portal-artwork.css) own contribution to `region`: the same pixels rendered with
 *  it and with its strength set to zero, compared channel by channel. Content cancels out, so the
 *  number is the art alone. */
async function wingPeak(page: Page, region: Locator): Promise<number> {
  const clip = (await region.boundingBox())!
  const shoot = async () => (await page.screenshot({ animations: 'disabled', clip })).toString('base64')

  const setArtworkNone = (off: boolean) =>
    page.evaluate(hide => {
      const root = document.documentElement
      for (const attr of ['data-artwork-dark', 'data-artwork-light'] as const) {
        const saved = `data-test-saved-${attr}`
        if (hide) {
          root.setAttribute(saved, root.getAttribute(attr) ?? '')
          root.setAttribute(attr, 'none')
        } else {
          const prev = root.getAttribute(saved)
          if (prev) {
            root.setAttribute(attr, prev)
          } else {
            root.removeAttribute(attr)
          }
          root.removeAttribute(saved)
        }
      }
    }, off)

  const withArt = await shoot()
  await setArtworkNone(true)
  const withoutArt = await shoot()
  await setArtworkNone(false)
  return page.evaluate(
    async pngs => {
      const pixels = await Promise.all(
        pngs.map(async png => {
          const image = new Image()
          image.src = `data:image/png;base64,${png}`
          await image.decode()
          const canvas = document.createElement('canvas')
          canvas.width = image.width
          canvas.height = image.height
          const context = canvas.getContext('2d')!
          context.drawImage(image, 0, 0)

          return context.getImageData(0, 0, image.width, image.height).data
        })
      )

      const [withArt, withoutArt] = pixels as [Uint8ClampedArray, Uint8ClampedArray]
      let peak = 0

      for (let i = 0; i < withArt.length; i++) {
        if (i % 4 !== 3) {
          peak = Math.max(peak, Math.abs(withArt[i]! - withoutArt[i]!))
        }
      }

      return peak
    },
    [withArt, withoutArt]
  )
}

async function expectFaintWing(page: Page, region: Locator) {
  const peak = await wingPeak(page, region)

  expect(peak, 'the wing shows through').toBeGreaterThan(0)
  expect(peak, 'the wing stays a faint trace').toBeLessThanOrEqual(WING_FAINT_PEAK)
}

async function exerciseHistoryPreview(page: Page) {
  await page.getByRole('button', { name: 'No thanks', exact: true }).tap()
  await send(page, 'U1-preview Keep this conversation for the history preview.')
  await expect(page.getByText('The history preview is ready.', { exact: true })).toBeVisible()
  // Portal has no window-band Agent settings button: the default agent's page is reached from the
  // Agents rail directory, and its history is a page tab there.
  await page.getByRole('button', { name: 'Agents', exact: true }).tap()
  await page
    .getByRole('button', { name: /^(hermes|default) · /i })
    .first()
    .tap()
  await page.getByRole('tab', { name: 'History', exact: true }).tap()

  for (const viewport of [
    { width: 1280, height: 860 },
    { width: 320, height: 740 }
  ]) {
    await page.setViewportSize(viewport)
    await page
      .getByRole('button', { name: /^Chat actions/ })
      .first()
      .tap()
    await page.getByRole('menuitem', { name: 'Preview', exact: true }).tap()
    const preview = page.getByRole('dialog')
    await expect(preview.getByText('The history preview is ready.', { exact: true })).toBeVisible()
    await expect
      .poll(async () => {
        const bounds = await preview.boundingBox()

        return (
          bounds !== null &&
          bounds.x >= 0 &&
          bounds.y >= 0 &&
          bounds.x + bounds.width <= viewport.width &&
          bounds.y + bounds.height <= viewport.height
        )
      })
      .toBe(true)
    await expect(preview.getByRole('button', { name: 'Open chat', exact: true })).toBeInViewport({ ratio: 1 })
    await preview.getByRole('button', { name: 'Close', exact: true }).tap()
    await expect(preview).not.toBeVisible()
  }

  await page.setViewportSize({ width: 1280, height: 860 })
}

// Exercise the same Agent/Routine concepts from navigation through both editors.
async function exerciseManagementEntries(page: Page, redesigned: boolean) {
  const rail = page.locator('[data-slot="global-nav"]')
  // Portal says routine/agent; classic keeps main's cron/profile words.
  const scheduledTitle = redesigned ? 'Routines' : 'Scheduled jobs'
  const newScheduleName = redesigned ? 'New routine' : 'New cron'
  const scheduleDialogName = redesigned ? 'Create a new routine' : 'New cron job'
  const instructionName = redesigned ? 'Instruction' : 'Prompt'

  if (redesigned) {
    await rail.getByRole('button', { name: 'Routines', exact: true }).click()
  } else {
    await page.evaluate(() => {
      location.hash = '/cron'
    })
  }

  await expect(page).toHaveURL(/#\/cron/)
  await page.getByRole('heading', { name: scheduledTitle, exact: true }).first().waitFor({ state: 'visible' })
  // The empty-state button is replaced when the async blueprint catalog arrives.
  // Use the schedule-list action so this assertion tracks the same opener.
  const newSchedule = page.getByRole('button', { name: newScheduleName, exact: true }).first()
  await newSchedule.click()
  const schedule = page.getByRole('dialog', { name: scheduleDialogName, exact: true })
  await schedule.getByRole('textbox', { name: /^Name\b/ }).fill('Weekly briefing')
  await schedule.getByRole('textbox', { name: instructionName, exact: true }).fill('Summarize the week.')
  await schedule.getByRole('button', { name: 'Cancel', exact: true }).click()
  await expect(schedule).not.toBeVisible()

  if (redesigned) {
    await expect(newSchedule).toBeFocused()
  }

  if (redesigned) {
    await rail.getByRole('button', { name: 'Agents', exact: true }).click()
  } else {
    await page.evaluate(() => {
      location.hash = '/profiles?manage=true'
    })
  }

  const agentsTitle = redesigned ? 'Agents' : 'Profiles'
  const newAgentName = redesigned ? 'New agent' : 'New profile'

  await page.getByRole('heading', { name: agentsTitle, exact: true }).first().waitFor({ state: 'visible' })

  const newAgent = page.getByRole('button', { name: newAgentName, exact: true }).first()
  await newAgent.click()
  const agent = page.getByRole('dialog', { name: newAgentName, exact: true })
  await agent.getByRole('textbox', { name: /^Name\b/ }).fill('terminology-smoke')
  await agent.getByRole('button', { name: 'Cancel', exact: true }).click()
  await expect(agent).not.toBeVisible()

  if (redesigned) {
    await expect(newAgent).toBeFocused()
  }

  await page.evaluate(() => {
    location.hash = '/'
  })
  await expect(composer(page)).toBeVisible()
}
