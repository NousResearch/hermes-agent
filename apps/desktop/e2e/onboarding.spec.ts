/**
 * E2E onboarding tests. The redesign's deterministic guide renders without an inference provider,
 * provider setup remaining an explicit choice from the model step. The classic shell (the redesign
 * switched off) still shows the provider picker when no inference provider is configured.
 *
 * A fresh desktop install claims the Nous welcome trial (`tui_gateway/methods_onboarding.py`
 * `onboarding.start`), which creates a guest account at the Nous portal, so a test never makes it:
 * the sandbox switches guests off (`nous.guest: false`, `no-provider-sandbox.ts`) and nothing may
 * leave the machine.
 *
 * Prerequisite: `pnpm run build` must have been run so dist/ exists.
 */

import * as fs from 'node:fs'
import * as path from 'node:path'

import { type NoProviderFixture, setupNoProvider, waitForOnboarding } from './fixtures'
import { nousAccountAttempts } from './no-provider-sandbox'
import { expect, test } from './test'
import { CLASSIC_SHELL } from './ui-preferences-seed'
import { expectVisualSnapshot } from './visual-snapshot'

let fixture: NoProviderFixture | null = null

test.afterAll(async () => {
  await fixture?.cleanup()
  fixture = null
})

/** The sandbox profile holds a Nous identity (a minted guest is saved before anything else). */
function hasNousIdentity(hermesHome: string): boolean {
  const authPath = path.join(hermesHome, 'auth.json')

  if (!fs.existsSync(authPath)) {
    return false
  }

  const store = JSON.parse(fs.readFileSync(authPath, 'utf8')) as { providers?: Record<string, unknown> }

  return Boolean(store.providers?.nous)
}

/**
 * Nothing reached for a Nous account: no sandbox process, the app included, even tried a Nous
 * account or inference host, and no Nous identity was saved. Everything else the sandbox asked for
 * off the machine (the catalog and update fetches a backend makes at boot, the theme's web font)
 * reached only the fixture's recorder, which refused it; it is listed on the test, not failed on.
 */
function expectStayedLocal({ egress, sandbox }: NoProviderFixture): void {
  const attempts = egress()

  test.info().annotations.push({ type: 'refused egress', description: attempts.join(', ') || 'none' })
  expect(nousAccountAttempts(attempts)).toEqual([])
  expect(hasNousIdentity(sandbox.hermesHome)).toBe(false)
}

test.describe('onboarding with no provider configured', () => {
  test('onboarding overlay appears on first boot', async () => {
    fixture = await setupNoProvider()

    const guide = fixture.page.getByRole('dialog')
    await expect(guide.getByRole('heading', { name: 'Set up Hermes' })).toBeVisible({ timeout: 90_000 })
    await guide.getByRole('button', { name: 'Continue', exact: true }).click()
    await expect(guide.getByRole('heading', { name: 'Choose a model', exact: true })).toBeVisible()
    await expect(guide.getByRole('button', { name: 'Finish setup', exact: true })).toBeDisabled()
    await expect(guide.getByRole('button', { name: 'Connect a provider', exact: true })).toBeEnabled()
    expectStayedLocal(fixture)
  })

  test('screenshot of onboarding overlay', async () => {
    if (!fixture) {
      test.skip(true, 'Previous test failed — no app running')

      return
    }

    await expectVisualSnapshot(fixture.page, { name: 'onboarding-overlay', app: fixture.app })
    expectStayedLocal(fixture)
  })
})

test.describe('classic shell onboarding with no provider configured', () => {
  let classic: NoProviderFixture | null = null

  test.afterAll(async () => {
    await classic?.cleanup()
    classic = null
  })

  test('onboarding overlay appears on first boot', async () => {
    classic = await setupNoProvider(CLASSIC_SHELL)

    // The app should boot (hermes serve starts fine even without a provider),
    // but the renderer should show the onboarding overlay because no
    // provider is configured.
    await waitForOnboarding(classic.page, 90_000)
    await expect(classic.page.locator('html')).not.toHaveAttribute('data-shell', /.*/)
    expectStayedLocal(classic)
  })
})
