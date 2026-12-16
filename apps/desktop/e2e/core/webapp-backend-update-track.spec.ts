import * as path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import { CLASSIC_SHELL, seedUiPreferences } from '../ui-preferences-seed'

import { composer, webappLaunchLink, withWebapp } from './harness'

const GUIDANCE_SEEN = {
  checkIn: 'dismissed',
  firstTimeSplash: 'seen',
  renameSplash: 'not_applicable',
  usageStatsOffer: 'cleared'
} as const

interface MockBackendCheck {
  ahead_of_release?: boolean | null
  behind: number
  branch?: null | string
  can_apply: boolean
  channel?: null | string
  channel_selectable?: boolean
  current_version: string
  install_method: string
  message: string
  source_version?: null | string
  update_available: boolean
  update_command: string
}

const BASE_CHECK: MockBackendCheck = {
  install_method: 'git',
  current_version: '0.23.6+5',
  behind: 0,
  update_available: false,
  can_apply: true,
  update_command: 'hermes update',
  message: "You're on the latest version."
}

const AHEAD_STABLE: MockBackendCheck = {
  ...BASE_CHECK,
  channel: 'stable',
  branch: null,
  source_version: '0.23.6',
  ahead_of_release: true
}

const MAIN_TRACK: MockBackendCheck = {
  ...BASE_CHECK,
  channel: null,
  branch: 'main',
  source_version: null,
  ahead_of_release: null
}

const CANARY_TRACK: MockBackendCheck = {
  ...BASE_CHECK,
  current_version: '0.24.0',
  channel: 'canary',
  branch: null,
  source_version: '0.24.0',
  ahead_of_release: false
}

const LEGACY_BACKEND: MockBackendCheck = {
  ...BASE_CHECK,
  current_version: '0.21.0'
}

async function maybeShot(page: Page, name: string): Promise<void> {
  const dir = process.env.HADESK_360_SHOT_DIR

  if (dir) {
    await page.screenshot({ path: path.join(dir, `${name}.png`) })
  }
}

async function openAboutPage(page: Page, url: string): Promise<void> {
  await page.goto(url)
  await expect(composer(page)).toBeVisible({ timeout: 120_000 })
  await expect(page.locator('[data-glass-opaque]')).toHaveCount(0, { timeout: 30_000 })
  await page.evaluate(() => {
    window.location.hash = '#/settings?tab=about'
  })
  await expect(page.locator('#setting-field-about\\.updates')).toBeVisible({ timeout: 60_000 })
}

async function cycleTracks(
  page: Page,
  setNext: (payload: MockBackendCheck) => void,
  buttonName: string,
  expected: { ahead: string; canary: string; legacy: string; main: string },
  shotPrefix: string
): Promise<void> {
  const checkButton = page.getByRole('button', { name: buttonName }).last()

  await expect(page.getByText(expected.ahead, { exact: false })).toBeVisible({ timeout: 60_000 })
  await maybeShot(page, `${shotPrefix}-dark`)

  await page.emulateMedia({ colorScheme: 'light' })
  await expect(page.locator('html')).not.toHaveClass(/\bdark\b/, { timeout: 15_000 })
  await expect(page.getByText(expected.ahead, { exact: false })).toBeVisible()
  await maybeShot(page, `${shotPrefix}-light`)

  setNext(MAIN_TRACK)
  await checkButton.click()
  await expect(page.getByText(expected.main, { exact: false })).toBeVisible({ timeout: 30_000 })

  setNext(CANARY_TRACK)
  await checkButton.click()
  await expect(page.getByText(expected.canary, { exact: false })).toBeVisible({ timeout: 30_000 })

  setNext(LEGACY_BACKEND)
  await checkButton.click()
  await expect(page.getByText(expected.legacy, { exact: false })).toBeVisible({ timeout: 30_000 })
  await expect(page.getByText('undefined', { exact: false })).toHaveCount(0)
}

test('Portal Redesign About page shows backend update track across tracks and themes', async () => {
  await withWebapp('backend-update-track-portal', async (sandbox, _provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, { 'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE_SEEN) })
    const context = await browser.newContext({
      colorScheme: 'dark',
      reducedMotion: 'reduce',
      viewport: { width: 1280, height: 860 }
    })

    try {
      let currentPayload: MockBackendCheck = AHEAD_STABLE
      const page = await context.newPage()

      await page.route('**/api/hermes/update/check*', route =>
        route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(currentPayload) })
      )

      await openAboutPage(page, webappLaunchLink(sandbox))
      await expect(page.locator('html')).toHaveAttribute('data-shell', 'portal', { timeout: 60_000 })
      await expect(page.locator('html')).toHaveClass(/\bdark\b/)

      await cycleTracks(
        page,
        next => {
          currentPayload = next
        },
        'Check for updates',
        // The redesign lists the host as one machine row (version · status); its track is the
        // Advanced channel row, so each check is read back from the version it reports.
        {
          ahead: 'v0.23.6+5 · Up to date',
          main: 'v0.23.6+5 · Up to date',
          canary: 'v0.24.0 · Up to date',
          legacy: 'v0.21.0 · Up to date'
        },
        'portal'
      )
    } finally {
      await context.close()
    }
  })
})

test('Classic About page shows backend update track across tracks and themes', async () => {
  await withWebapp('backend-update-track-classic', async (sandbox, _provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, {
      ...CLASSIC_SHELL,
      'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE_SEEN)
    })
    const context = await browser.newContext({
      colorScheme: 'dark',
      reducedMotion: 'reduce',
      viewport: { width: 1280, height: 860 }
    })

    try {
      let currentPayload: MockBackendCheck = AHEAD_STABLE
      const page = await context.newPage()

      await page.route('**/api/hermes/update/check*', route =>
        route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(currentPayload) })
      )

      await openAboutPage(page, webappLaunchLink(sandbox))
      await expect(page.locator('html')).not.toHaveAttribute('data-shell', 'portal', { timeout: 60_000 })
      await expect(page.locator('html')).toHaveClass(/\bdark\b/)

      await cycleTracks(
        page,
        next => {
          currentPayload = next
        },
        'Check now',
        {
          ahead: 'The backend is ahead of the latest release (Stable v0.23.6).',
          main: 'The backend is running the latest version (main).',
          canary: 'The backend is running the latest version (Canary v0.24.0).',
          legacy: 'The backend is running the latest version.'
        },
        'classic'
      )
    } finally {
      await context.close()
    }
  })
})

test('Webapp About page switches remote backend between Every commit, Canary, and Stable releases', async () => {
  await withWebapp('backend-update-channel-switch', async (sandbox, _provider, browser) => {
    seedUiPreferences(sandbox.hermesHome, { 'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE_SEEN) })
    const context = await browser.newContext({
      colorScheme: 'dark',
      reducedMotion: 'reduce',
      viewport: { width: 1280, height: 860 }
    })

    try {
      const selectableMain: MockBackendCheck = { ...MAIN_TRACK, channel_selectable: true }
      const selectableCanary: MockBackendCheck = { ...CANARY_TRACK, channel_selectable: true }
      const selectableStable: MockBackendCheck = { ...AHEAD_STABLE, channel_selectable: true }
      let currentPayload: MockBackendCheck = selectableMain
      const postedChannels: string[] = []
      const page = await context.newPage()

      await page.route('**/api/hermes/update/check*', route =>
        route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(currentPayload) })
      )
      await page.route('**/api/hermes/update/channel*', async route => {
        const body = route.request().postDataJSON() as { channel?: string }
        const next = body?.channel ?? ''
        postedChannels.push(next)
        currentPayload = next === 'canary' ? selectableCanary : next === 'stable' ? selectableStable : selectableMain
        await route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(currentPayload) })
      })

      await openAboutPage(page, webappLaunchLink(sandbox))
      await expect(page.getByText('Update channel', { exact: true })).toBeVisible({ timeout: 60_000 })
      await expect(page.getByRole('button', { name: 'Every commit' })).toHaveAttribute('aria-pressed', 'true')

      // Switch to Canary — applies directly with no confirmation modal.
      await page.getByRole('button', { name: 'Canary' }).click()
      await expect(page.getByRole('button', { name: 'Canary' })).toHaveAttribute('aria-pressed', 'true', {
        timeout: 30_000
      })
      // The host's row follows the version its backend reports on the new channel.
      await expect(page.getByText('v0.24.0 · Up to date', { exact: false })).toBeVisible({ timeout: 30_000 })
      expect(postedChannels).toEqual(['canary'])
      await maybeShot(page, 'channel-switch-canary-dark')

      // Switch to Stable releases — confirms first, then persists and updates the row.
      await page.getByRole('button', { name: 'Stable releases' }).click()
      await expect(page.getByRole('button', { name: 'Switch to stable' })).toBeVisible({ timeout: 15_000 })
      await page.getByRole('button', { name: 'Switch to stable' }).click()
      await expect(page.getByRole('button', { name: 'Stable releases' })).toHaveAttribute('aria-pressed', 'true', {
        timeout: 30_000
      })
      await expect(page.getByText('v0.23.6+5 · Up to date', { exact: false })).toBeVisible({ timeout: 30_000 })
      expect(postedChannels).toEqual(['canary', 'stable'])
    } finally {
      await context.close()
    }
  })
})
