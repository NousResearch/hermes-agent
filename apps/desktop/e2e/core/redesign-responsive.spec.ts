import { appendFileSync } from 'node:fs'

import { expect, type Locator, type Page, test } from '@playwright/test'

import { composer, createCoreSandbox, freePort, launchCoreChromium, send, webappLaunchLink, writeProviderHome } from './harness'
import { startScriptedProvider } from './provider'

test('redesigned web app stays usable on touch screens and restores the classic interface', async () => {
  test.setTimeout(180_000)
  const provider = await startScriptedProvider()
  provider.script('U1-agent', [{ text: ['The agent chat is ready.'] }])
  const sandbox = createCoreSandbox('redesign-responsive')
  writeProviderHome(sandbox.hermesHome, provider.url)
  appendFileSync(sandbox.hermesHome + '/config.yaml', `\nwebapp:\n  enabled: true\n  port: ${await freePort()}\n`)
  const browser = await launchCoreChromium()

  try {
    const context = await browser.newContext({ viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true })
    // An unrelated release notification must not cover the touch-sized rail; opt into background
    // artwork explicitly since fresh installs default to no artwork (artwork.ts).
    await context.addInitScript(() => {
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
      localStorage.setItem('hermes.desktop.portalArtwork.v1', 'wing')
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
      const nav = page.locator('[data-slot="global-nav"]')
      const compact = viewport.width < 640

      if (compact) {
        await page.locator('[data-slot="compact-nav-toggle"]').tap()
      }

      await expect(nav).toBeVisible()
      await nav.getByRole('button', { name: 'Hermes Market', exact: true }).tap()
      await expect(page).toHaveURL(/#\/capabilities/)
      const market = page.locator('[data-capabilities-v2]')
      await expect(market.getByRole('heading', { name: 'Hermes Market', exact: true })).toBeVisible()

      if (compact) {
        // Picking Market closes the compact sheet; the settled Market page's compact nav reopens it.
        await expect(nav).toBeHidden()
        await page.locator('[data-slot="compact-nav-toggle"]').filter({ visible: true }).tap()
      }

      await expect(nav).toBeVisible()
      await nav.getByRole('button', { name: 'Chats', exact: true }).tap()
      await expect(composer(page)).toBeVisible()
      const sidebar = page.locator('.portal-sidebar')

      if (!(await sidebar.isVisible())) {
        await page
          .locator(
            '[data-slot="compact-nav-toggle"], [data-slot="portal-chats-toggle"], [data-slot="portal-simple-chats-toggle"]'
          )
          .filter({ visible: true })
          .first()
          .tap()
      }

      await expect(sidebar).toBeVisible()
      const bounds = await sidebar.boundingBox()
      expect(bounds!.x).toBeGreaterThanOrEqual(0)
      expect(bounds!.x + bounds!.width).toBeLessThanOrEqual(viewport.width)
      // Below 1024px the sidebar opens as a narrow overlay sheet whose backdrop covers the chat bar;
      // dismiss it with Escape (or tap Hide chats when docked on wide viewports).
      if (viewport.width < 1024) {
        await page.keyboard.press('Escape')
      } else {
        await page.getByRole('button', { name: 'Hide chats', exact: true }).filter({ visible: true }).first().tap()
      }

      await expect(sidebar).not.toBeVisible()
      await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true)
      await go('/settings?tab=config:appearance')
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
        await page
          .locator(
            '[data-slot="compact-nav-toggle"], [data-slot="portal-chats-toggle"], [data-slot="portal-simple-chats-toggle"]'
          )
          .filter({ visible: true })
          .first()
          .tap()
      }
      const consent = page.locator('[data-slot="usage-stats-offer"]')
      await expect(consent).toBeVisible()

      for (const name of ['Share with Nous', 'No thanks', 'Details']) {
        const choice = consent.getByRole('button', { name, exact: true })
        await expect(choice).toBeVisible()
        // Measure both rects atomically while polling so the sheet's slide-in animation cannot
        // skew two separate boundingBox() IPC reads.
        await expect
          .poll(async () =>
            choice.evaluate(button => {
              const card = button.closest('[data-slot="usage-stats-offer"]')?.getBoundingClientRect()
              const rect = button.getBoundingClientRect()

              return Boolean(card && rect.left >= card.left - 0.5 && rect.right <= card.right + 0.5)
            })
          )
          .toBe(true)
      }

      await page.screenshot({ path: test.info().outputPath(`redesign-${viewport.width}.png`) })

      // Close the narrow overlay sheet before advancing to the next viewport so its backdrop
      // does not linger over the global rail when the width crosses the 640px/1024px boundary.
      if (viewport.width < 1024 && (await sidebar.isVisible())) {
        await page.keyboard.press('Escape')
        await expect(sidebar).not.toBeVisible()
      }
    }

    await page.setViewportSize({ width: 1280, height: 860 })
    await exerciseAgentOverview(page)
    await exerciseManagementEntries(page, true)

    if (!(await page.locator('.portal-sidebar').isVisible())) {
      await page.getByRole('button', { name: 'Show chats', exact: true }).tap()
    }

    // Dark lets the wing show through the translucent sidebar as a faint trace; light's 98%-opaque
    // sidebar veil keeps it at most a trace (tokens/color.css --portal-sidebar-panel-background).
    for (const colorScheme of ['dark', 'light'] as const) {
      await page.emulateMedia({ colorScheme })
      await expect(page.locator('html')).toHaveClass(colorScheme === 'dark' ? /\bdark\b/ : /^(?!.*\bdark\b)/)
      await expectFaintWing(page, page.locator('.portal-sidebar'), colorScheme === 'dark')
    }

    await go('/settings?tab=config:appearance&page=window-layout')
    await page.getByRole('button', { name: 'Simple', exact: true }).tap()
    await go('/')
    // Simple mode replaces Engineer's chat-bar tool controls with the floating Simple panel toggle.
    await expect(page.locator('[data-slot="portal-simple-panel-toggle"]')).toBeVisible()
    await expect(page.locator('[data-slot="portal-side-panel-toggle"]')).toBeHidden()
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
    // geometry, and its page card runs from the rail to the window's end.
    await expect
      .poll(
        async () => {
          const railBounds = (await rail.boundingBox())!

          return (await settings.boundingBox())!.x - (railBounds.x + railBounds.width)
        },
        { timeout: 5000 }
      )
      .toBeCloseTo(0)
    await expect
      .poll(
        async () => {
          const bounds = (await settings.boundingBox())!
          const windowWidth = page.viewportSize()!.width

          return Math.abs(windowWidth - (bounds.x + bounds.width))
        },
        { timeout: 5000 }
      )
      .toBeLessThanOrEqual(1)
    // Portal Safety renders its advanced fields in the shared disclosure (a native <details>).
    const advancedSafety = page.locator('details.global-settings-disclosure')
    await advancedSafety.locator('summary').tap()
    await expect(advancedSafety).toHaveAttribute('open', '')
    await page.screenshot({ path: test.info().outputPath('redesign-safety.png') })
    await page.emulateMedia({ colorScheme: 'dark' })
    await expect(page.locator('html')).toHaveClass(/dark/)
    await expectFaintWing(page, settings.locator('[data-glass-raised]').first())
    await page.screenshot({ path: test.info().outputPath('redesign-safety-dark.png') })
    await page.emulateMedia({ colorScheme: 'light' })
    await expect(page.locator('html')).not.toHaveClass(/dark/)
    await expectFaintWing(page, settings.locator('[data-glass-raised]').first(), false)
    await go('/settings?tab=config:appearance')
    await page.getByRole('button', { name: 'Switch language', exact: true }).tap()
    await page.locator('[data-slot="command-input"]').fill('العربية')
    await page.locator('[data-slot="command-input"]').press('Enter')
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
    await page.locator('[data-slot="command-input"]').fill('English')
    await page.locator('[data-slot="command-input"]').press('Enter')
    await expect(page.locator('html')).toHaveAttribute('dir', 'ltr')
    await go('/')

    if (!(await page.locator('.portal-sidebar').isVisible())) {
      await page.getByRole('button', { name: 'Show chats', exact: true }).tap()
    }

    await page.getByRole('button', { name: 'New group chat', exact: true }).tap()
    await expect(page.getByRole('dialog')).toBeVisible()
    // Body-portalled dialogs sit outside the shell and must still wear its rounder geometry.
    await expect
      .poll(() =>
        page
          .getByRole('dialog')
          .evaluate(dialog => Number.parseFloat(getComputedStyle(dialog).getPropertyValue('--radius-scalar').trim()))
      )
      .toBeCloseTo(0.6)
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
    // The terminal bar's own button: the chat bar's toggle has the same name while the terminal is open.
    const terminalBar = page.getByRole('tablist', { name: 'Terminals', exact: true }).locator('..')
    const hideTerminal = terminalBar.getByRole('button', { name: 'Hide terminal', exact: true })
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

    await hideTerminal.tap()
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
    await hideTerminal.tap()
    await page.screenshot({ path: test.info().outputPath('redesign-desktop.png') })
    await go('/settings?tab=config:appearance')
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
  const shoot = async () => {
    await page.evaluate(
      () => new Promise<void>(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve())))
    )

    return (await page.screenshot({ animations: 'disabled', clip })).toString('base64')
  }

  const setArtworkNone = (off: boolean) =>
    page.evaluate(hide => {
      const root = document.documentElement

      // Hide only the artwork bitmap layer so the surface ground and background-blend-mode stay
      // identical between shots (changing blend mode flips Chromium's LCD subpixel text AA).
      if (hide) {
        root.style.setProperty('--artwork-image', 'linear-gradient(transparent)')
      } else {
        root.style.removeProperty('--artwork-image')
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

async function expectFaintWing(page: Page, region: Locator, requireVisible = true) {
  const peak = await wingPeak(page, region)

  if (requireVisible) {
    expect(peak, 'the wing shows through').toBeGreaterThan(0)
  }

  expect(peak, 'the wing stays a faint trace').toBeLessThanOrEqual(WING_FAINT_PEAK)
}

async function exerciseAgentOverview(page: Page) {
  await page.getByRole('button', { name: 'No thanks', exact: true }).tap()
  await send(page, 'U1-agent Keep this conversation in the sidebar.')
  await expect(page.getByText('The agent chat is ready.', { exact: true })).toBeVisible()
  const rail = page.locator('[data-slot="global-nav"]')
  await rail.getByRole('button', { name: 'Agents', exact: true }).tap()
  await page
    .getByRole('button', { name: /^(hermes|default) · /i })
    .first()
    .tap()
  const askBeforeActing = page.getByRole('button', { name: /^Ask before acting\b/ })
  await expect(askBeforeActing).toBeVisible()

  for (const viewport of [
    { width: 1280, height: 860 },
    { width: 320, height: 740 }
  ]) {
    await page.setViewportSize(viewport)
    await askBeforeActing.tap()
    const sheet = page.getByRole('dialog', { name: 'Ask before acting', exact: true })
    await expect(sheet).toBeVisible()
    await expect(sheet.getByText('Smart', { exact: true })).toBeVisible()
    await expect
      .poll(() =>
        sheet.evaluate(panel => {
          const bounds = panel.getBoundingClientRect()
          const win = panel.ownerDocument.defaultView!

          return (
            bounds.left >= -0.5 &&
            bounds.top >= -0.5 &&
            bounds.right <= win.innerWidth + 0.5 &&
            bounds.bottom <= win.innerHeight + 0.5
          )
        })
      )
      .toBe(true)
    await expect(sheet.getByRole('button', { name: 'More settings', exact: true })).toBeInViewport({ ratio: 1 })
    const close = sheet.getByRole('button', { name: 'Close', exact: true })
    await expect(close).toBeInViewport({ ratio: 1 })
    await close.tap()
    await expect(sheet).not.toBeVisible()
  }

  await page.setViewportSize({ width: 1280, height: 860 })
  await rail.getByRole('button', { name: 'Chats', exact: true }).tap()
  await expect(composer(page)).toBeVisible()
  const sidebar = page.locator('.portal-sidebar')
  await expect(sidebar).toBeVisible()
  await expect(
    sidebar.getByRole('button', { name: 'U1-agent Keep this conversation in the sidebar.', exact: true })
  ).toBeVisible()
  await expect(page.getByText('The agent chat is ready.', { exact: true })).toBeVisible()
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

  if (redesigned) {
    await schedule.getByText('Blank', { exact: true }).click()
  }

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
  const newAgentName = redesigned ? 'Create agent' : 'New profile'
  const agentDialogName = redesigned ? 'New agent' : 'New profile'

  await page.getByRole('heading', { name: agentsTitle, exact: true }).first().waitFor({ state: 'visible' })

  const newAgent = page.getByRole('button', { name: newAgentName, exact: true }).first()
  await newAgent.click()
  const agent = page.getByRole('dialog', { name: agentDialogName, exact: true })
  await agent.getByRole('textbox').first().fill('terminology-smoke')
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
