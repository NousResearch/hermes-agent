/**
 * HADESK-293: Picking a non-blue accent in Settings -> Appearance must recolour
 * brand gestures (switches, active accents) while keeping dark card surfaces and
 * sidebar agent slabs in the blue-navy family.
 */

import { expect, type Page, test } from '@playwright/test'

import { seedUiPreferences } from '../ui-preferences-seed'

import { composer, webappLaunchLink, withWebapp } from './harness'

const CARD_ACCENT_GUIDANCE = {
  checkIn: 'dismissed',
  firstTimeSplash: 'seen',
  renameSplash: 'not_applicable',
  usageStatsOffer: 'cleared'
} as const

async function readPaintedColors(page: Page) {
  return page.evaluate(() => {
    const probe = document.createElement('div')
    probe.style.position = 'fixed'
    probe.style.pointerEvents = 'none'
    document.body.appendChild(probe)

    const resolveColor = (cssVar: string) => {
      probe.style.backgroundColor = ''
      probe.style.backgroundColor = `var(${cssVar})`

      return getComputedStyle(probe).backgroundColor
    }

    const themeControls = document.querySelector<HTMLElement>('.discovery-theme-controls')
    const settingsCard = document.querySelector<HTMLElement>('.global-settings-card')
    const checkedSwitch = document.querySelector<HTMLElement>('[role="switch"][aria-checked="true"]')

    const result = {
      accentAttr: document.documentElement.dataset.portalAccent ?? 'blue',
      brandFill: resolveColor('--portal-surface-brand'),
      checkedSwitchBg: checkedSwitch ? getComputedStyle(checkedSwitch).backgroundColor : null,
      settingsCardBg: settingsCard ? getComputedStyle(settingsCard).backgroundColor : null,
      settingsCardToken: resolveColor('--portal-settings-card'),
      sidebarAgentFillToken: resolveColor('--portal-sidebar-agent-fill'),
      sidebarAgentRuleToken: resolveColor('--portal-sidebar-agent-rule'),
      surfaceCardToken: resolveColor('--portal-surface-card'),
      themeControlsBg: themeControls ? getComputedStyle(themeControls).backgroundColor : null
    }

    probe.remove()

    return result
  })
}

test('Portal cards and sidebar agent slabs stay navy across all Appearance accents', async () => {
  test.setTimeout(180_000)

  await withWebapp('webapp-card-accent', async (sandbox, _provider, browser) => {
    const guidanceValue = JSON.stringify(CARD_ACCENT_GUIDANCE)
    // Seed the identical 4-mark guidance value on disk so `/api/ui-preferences` hydration preserves
    // `checkIn` and `usageStatsOffer` instead of replacing them with the 2-mark default seed.
    seedUiPreferences(sandbox.hermesHome, { 'hermes.desktop.guidance.v1': guidanceValue })

    const context = await browser.newContext({ colorScheme: 'dark', viewport: { width: 1280, height: 900 } })

    await context.addInitScript(guidance => {
      localStorage.setItem('hermes.desktop.guidance.v1', guidance)
      localStorage.setItem('hermes:update-toast-snooze-until', String(Date.now() + 86_400_000))
    }, guidanceValue)

    const page = await context.newPage()

    await page.goto(webappLaunchLink(sandbox))
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })

    const hydratedGuidance = await page.evaluate(() => {
      const raw = localStorage.getItem('hermes.desktop.guidance.v1')

      return raw ? (JSON.parse(raw) as Record<string, unknown>) : null
    })

    expect(hydratedGuidance, '4-mark guidance survives /api/ui-preferences hydration').toMatchObject(
      CARD_ACCENT_GUIDANCE
    )

    await page.evaluate(() => {
      window.location.hash = '#/settings?tab=config:appearance'
    })
    await expect(page.locator('.discovery-theme-controls')).toBeVisible({ timeout: 30_000 })
    await expect(page.locator('.global-settings-card').first()).toBeVisible({ timeout: 30_000 })

    await page.locator('.discovery-artwork[data-artwork="none"]').click()
    await expect(page.locator('.discovery-theme-color[data-accent="blue"] input')).toBeChecked()

    const baselineDark = await readPaintedColors(page)

    expect(baselineDark.settingsCardBg).toBeTruthy()
    expect(baselineDark.themeControlsBg).toBeTruthy()
    expect(baselineDark.checkedSwitchBg).toBeTruthy()

    const checkedSwitch = page.locator('[role="switch"][aria-checked="true"]').first()

    for (const accent of ['cyan', 'yellow', 'green', 'red'] as const) {
      await page.locator(`.discovery-theme-color[data-accent="${accent}"]`).click()
      await expect(page.locator('html')).toHaveAttribute('data-portal-accent', accent)

      const painted = await readPaintedColors(page)

      expect(painted.brandFill, `${accent} brand fill`).not.toBe(baselineDark.brandFill)
      await expect(checkedSwitch, `${accent} checked switch`).toHaveCSS('background-color', painted.brandFill)
      expect(painted.themeControlsBg, `${accent} theme controls card`).toBe(baselineDark.themeControlsBg)
      expect(painted.settingsCardBg, `${accent} settings card`).toBe(baselineDark.settingsCardBg)
      expect(painted.surfaceCardToken, `${accent} --portal-surface-card`).toBe(baselineDark.surfaceCardToken)
      expect(painted.settingsCardToken, `${accent} --portal-settings-card`).toBe(baselineDark.settingsCardToken)
      expect(painted.sidebarAgentFillToken, `${accent} --portal-sidebar-agent-fill`).toBe(
        baselineDark.sidebarAgentFillToken
      )
    }

    await page.locator('.discovery-theme-color[data-accent="blue"]').click()
    await page.locator('label.discovery-theme-mode', { has: page.locator('input[value="light"]') }).click()
    await expect(page.locator('html')).not.toHaveClass(/\bdark\b/)

    const baselineLight = await readPaintedColors(page)

    await page.locator('.discovery-theme-color[data-accent="cyan"]').click()
    await expect(page.locator('html')).toHaveAttribute('data-portal-accent', 'cyan')

    const cyanLight = await readPaintedColors(page)

    expect(cyanLight.brandFill).not.toBe(baselineLight.brandFill)
    expect(cyanLight.sidebarAgentRuleToken).toBe(baselineLight.sidebarAgentRuleToken)
    expect(cyanLight.sidebarAgentFillToken).toBe(baselineLight.sidebarAgentFillToken)

    await context.close()
  })
})
