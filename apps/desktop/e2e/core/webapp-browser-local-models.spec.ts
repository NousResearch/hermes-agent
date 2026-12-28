import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, test } from '@playwright/test'

import { composer, webappLaunchLink, withWebapp } from './harness'

const STAGED_MODEL_ID = 'Local-Fixture-7B-Q4_K_M'
const STAGED_MENU_LABEL = /Local Fixture 7B/i

test('Webapp shows and selects configured Local models in Portal and Classic while hiding desktop local-runtime controls', async () => {
  await withWebapp('browser-local-models', async (sandbox, _provider, browser) => {
    // Stage a synthetic GGUF under the sandbox's machine-scoped models dir so
    // the real gateway's `inject_local_runtime_row` advertises `llamacpp`.
    const modelsDir = path.join(sandbox.hermesHome, 'models')

    fs.mkdirSync(modelsDir, { recursive: true })
    fs.writeFileSync(path.join(modelsDir, `${STAGED_MODEL_ID}.gguf`), 'GGUF')

    const link = webappLaunchLink(sandbox)
    const context = await browser.newContext({ reducedMotion: 'reduce', viewport: { width: 1280, height: 860 } })
    const page = await context.newPage()
    const localModelRequests: string[] = []

    page.on('request', req => {
      if (req.url().includes('/api/local-models')) {
        localModelRequests.push(`${req.method()} ${req.url()}`)
      }
    })

    await page.goto(link)
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })
    await expect.poll(() => page.evaluate(() => window.document.documentElement.dataset.shell ?? 'classic')).toBe(
      'portal'
    )

    // 1. Portal composer model switcher shows and selects the configured Local model.
    const pill = page.locator('[data-tour="model-pill"]')

    await expect(pill).toContainText('Mock Model', { timeout: 60_000 })
    await pill.click()

    const menu = page.locator('[data-slot="model-catalog-menu"]')

    await expect(menu).toBeVisible({ timeout: 15_000 })
    await expect(page.locator('[data-slot="model-menu-local-setup"]')).toHaveCount(0)
    await expect(menu.getByText('Local', { exact: true })).toBeVisible()

    const portalLocalRow = menu.getByRole('menuitem').filter({ hasText: STAGED_MENU_LABEL }).first()

    await expect(portalLocalRow).toBeVisible()
    await portalLocalRow.click()
    await expect(pill).toContainText(STAGED_MENU_LABEL, { timeout: 15_000 })

    // 2. ModelPickerDialog (opened via `/model`) shows and selects the Local model too.
    await composer(page).click()
    await composer(page).fill('/model')
    await composer(page).press('Enter')

    const pickerDialog = page.getByRole('dialog', { name: 'Switch model' })

    await expect(pickerDialog).toBeVisible({ timeout: 15_000 })

    const pickerLocalRow = pickerDialog.getByRole('option').filter({ hasText: STAGED_MODEL_ID }).first()

    await expect(pickerLocalRow).toBeVisible()
    // CommandList starts pointer-quiet until pointer movement so a parked
    // cursor cannot hijack cmdk's keyboard selection.
    await page.mouse.move(640, 420, { steps: 3 })
    await pickerDialog.getByRole('option').filter({ hasText: 'mock-model' }).first().click()
    await expect(pickerDialog).toBeHidden({ timeout: 15_000 })
    await expect(pill).toContainText('Mock Model', { timeout: 15_000 })

    // Re-open ModelPickerDialog and pick the Local model back via the dialog too.
    await composer(page).click()
    await composer(page).fill('/model')
    await composer(page).press('Enter')
    await expect(pickerDialog).toBeVisible({ timeout: 15_000 })
    await page.mouse.move(640, 460, { steps: 3 })
    await pickerDialog.getByRole('option').filter({ hasText: STAGED_MODEL_ID }).first().click()
    await expect(pickerDialog).toBeHidden({ timeout: 15_000 })
    await expect(pill).toContainText(STAGED_MENU_LABEL, { timeout: 15_000 })

    // 3. Desktop-only Local Models settings / install controls stay absent in the browser,
    // even on a direct ?tab=providers&pview=local deep link.
    const origin = new URL(page.url()).origin

    await page.goto(`${origin}/#/settings?tab=providers`)
    await expect(page.getByText('Providers').first()).toBeVisible({ timeout: 30_000 })
    await expect(page.getByRole('button', { name: 'Local models' })).toHaveCount(0)
    await expect(page.getByText('Run open models on this machine')).toHaveCount(0)

    await page.goto(`${origin}/#/settings?tab=providers&pview=local`)
    await expect(page.getByText('Providers').first()).toBeVisible({ timeout: 30_000 })
    await expect(page.getByRole('button', { name: 'Local models' })).toHaveCount(0)
    await expect(page.getByText('Set up for me')).toHaveCount(0)

    // 4. Classic shell (`?shell=classic`) opens on the model picked in Portal: the pick is sticky
    // per browser and agent, so a reload keeps it instead of returning to the Settings default.
    await page.goto(`${origin}/?shell=classic#/`)
    await expect(composer(page)).toBeVisible({ timeout: 120_000 })
    await expect.poll(() => page.evaluate(() => window.document.documentElement.dataset.shell ?? 'classic')).toBe(
      'classic'
    )

    const classicPill = page.locator('[data-tour="model-pill"]')

    await expect(classicPill).toContainText(STAGED_MENU_LABEL, { timeout: 30_000 })
    await classicPill.click()

    const classicMenu = page.locator('[data-slot="model-catalog-menu"]')

    await expect(classicMenu).toBeVisible({ timeout: 15_000 })
    await expect(page.locator('[data-slot="model-menu-local-setup"]')).toHaveCount(0)
    await expect(classicMenu.getByText('Local', { exact: true })).toBeVisible()

    const classicLocalRow = classicMenu.getByRole('menuitem').filter({ hasText: STAGED_MENU_LABEL }).first()

    await expect(classicLocalRow).toBeVisible()
    // The catalog has loaded, so a boot-time reseed would have repainted the pill by now.
    await expect(classicPill).toContainText(STAGED_MENU_LABEL)

    // Its model switcher works both ways: away from the Local model, then back to it.
    await classicMenu.getByRole('menuitem').filter({ hasText: 'Mock Model' }).first().click()
    await expect(classicPill).toContainText('Mock Model', { timeout: 15_000 })
    await expect(classicMenu).toBeHidden()
    await classicPill.click()
    await expect(classicLocalRow).toBeVisible({ timeout: 15_000 })
    await classicLocalRow.click()
    await expect(classicPill).toContainText(STAGED_MENU_LABEL, { timeout: 15_000 })

    // 5. No local-runtime management endpoints were polled anywhere in browser mode.
    expect(localModelRequests).toEqual([])
  })
})
