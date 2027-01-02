import { expect, type Page, test } from '@playwright/test'

import { DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import { composer, currentSessionId, send, webappLaunchLink, withWebapp } from './harness'

const GUIDANCE_SEEN = {
  checkIn: 'dismissed',
  firstTimeSplash: 'seen',
  renameSplash: 'not_applicable',
  usageStatsOffer: 'cleared'
} as const

interface MockUpdateState {
  activeWork: Array<{
    current_tool?: string
    elapsed_s: number
    kind: string
    profile: string
    session_id: string
    title: string
    waiting_for_user?: boolean
  }>
  activeWorkError?: string | null
  canCancel: boolean
  cancelCalls: number
  checkVersion?: string
  completed: boolean
  forceCalls: number
  running: boolean
  startCalls: number
  waitRemainingS: number
  waitingForIdle: boolean
}

const UPDATE_AVAILABLE_CHECK = {
  behind: 3,
  branch: 'main',
  can_apply: true,
  commits: [
    { at: 1_760_000_000, author: 'alice', sha: '1111111', summary: 'fix: keep active turns visible during update wait' },
    { at: 1_759_999_000, author: 'bob', sha: '2222222', summary: 'feat: allow cancelling pre-pause update wait' }
  ],
  current_version: '0.23.6+10',
  install_method: 'git',
  message: '3 updates available.',
  update_available: true,
  update_command: 'hermes update'
}

async function installBackendUpdateRoutes(page: Page, state: MockUpdateState): Promise<void> {
  await page.route('**/api/hermes/update/check*', route => {
    const checkBase = state.checkVersion
      ? { ...UPDATE_AVAILABLE_CHECK, current_version: state.checkVersion }
      : UPDATE_AVAILABLE_CHECK

    return route.fulfill({
      body: JSON.stringify(
        state.completed ? { ...checkBase, behind: 0, commits: [], update_available: false } : checkBase
      ),
      contentType: 'application/json',
      status: 200
    })
  })

  await page.route('**/api/hermes/update/active-work*', route => {
    if (state.activeWorkError) {
      return route.fulfill({
        body: JSON.stringify({ detail: state.activeWorkError }),
        contentType: 'application/json',
        status: 503
      })
    }

    return route.fulfill({
      body: JSON.stringify({ active_work: state.activeWork, count: state.activeWork.length }),
      contentType: 'application/json',
      status: 200
    })
  })

  await page.route('**/api/hermes/update/cancel*', route => {
    state.cancelCalls += 1
    state.running = false
    state.waitingForIdle = false
    state.canCancel = false

    return route.fulfill({
      body: JSON.stringify({ cancelled: true, ok: true, pending_exit: false }),
      contentType: 'application/json',
      status: 200
    })
  })

  await page.route(
    url => url.pathname === '/api/hermes/update',
    async route => {
    if (route.request().method() !== 'POST') {
      return route.continue()
    }

    let forced = false

    try {
      const parsed = route.request().postDataJSON() as { force?: boolean } | null
      forced = parsed?.force === true
    } catch {
      forced = false
    }

    if (forced) {
      state.forceCalls += 1
      state.waitingForIdle = false
      state.canCancel = false
      state.running = false
      state.completed = true

      return route.fulfill({
        body: JSON.stringify({ action_id: 'act-e2e-wait', forced: true, name: 'hermes-update', ok: true, pid: 4242 }),
        contentType: 'application/json',
        status: 200
      })
    }

    state.startCalls += 1
    state.running = true
    state.waitingForIdle = true
    state.canCancel = true
    state.completed = false

    return route.fulfill({
      body: JSON.stringify({ action_id: 'act-e2e-wait', forced: false, name: 'hermes-update', ok: true, pid: 4242 }),
      contentType: 'application/json',
      status: 200
    })
  })

  await page.route('**/api/actions/hermes-update/status*', route => {
    if (state.running) {
      return route.fulfill({
        body: JSON.stringify({
          action_id: 'act-e2e-wait',
          active_work: state.activeWork,
          can_cancel: state.canCancel,
          exit_code: null,
          lines: [
            '=== hermes-update started 2026-12-06 00:00:00 act-e2e-wait ===',
            `  ⏳ still waiting for idle — ${state.waitRemainingS}s left of this wait`
          ],
          name: 'hermes-update',
          pid: 4242,
          running: true,
          wait_remaining_s: state.waitRemainingS,
          waiting_for_idle: state.waitingForIdle
        }),
        contentType: 'application/json',
        status: 200
      })
    }

    return route.fulfill({
      body: JSON.stringify({
        action_id: state.completed ? 'act-e2e-wait' : undefined,
        can_cancel: false,
        exit_code: state.completed ? 0 : null,
        lines: state.completed ? ['✓ Update complete!'] : [],
        name: 'hermes-update',
        pid: null,
        running: false,
        waiting_for_idle: false
      }),
      contentType: 'application/json',
      status: 200
    })
  })
}

async function openAbout(page: Page): Promise<void> {
  await page.evaluate(() => {
    window.location.hash = '#/settings?tab=about'
  })
  await expect(page.locator('#setting-field-about\\.updates')).toBeVisible({ timeout: 60_000 })
}

test('Portal Webapp backend update wait flow: pre-flight, waiting, open chat, tray/reload rejoin, cancel, force', async () => {
  await withWebapp('backend-update-wait', async (sandbox, provider, browser) => {
    seedUiPreferences(
      sandbox.hermesHome,
      {
        ...DISCOVERY_SPLASHES_SEEN,
        'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE_SEEN),
        'hermes-desktop-mode-v1': 'dark',
        'hermes-desktop-tips-enabled-v1': 'false'
      },
      { overwrite: true }
    )

    provider.script('U1-releasecheck', [{ text: ['Release checklist ready for approval.'] }])

    const context = await browser.newContext({
      colorScheme: 'dark',
      reducedMotion: 'reduce',
      viewport: { width: 1280, height: 860 }
    })

    try {
      const page = await context.newPage()

      const state: MockUpdateState = {
        activeWork: [],
        canCancel: false,
        cancelCalls: 0,
        completed: false,
        forceCalls: 0,
        running: false,
        startCalls: 0,
        waitRemainingS: 1554,
        waitingForIdle: false
      }

      await installBackendUpdateRoutes(page, state)
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(page.locator('html')).toHaveAttribute('data-shell', 'portal', { timeout: 60_000 })

      // 1) Create a real sandboxed session so "Open chat" navigates to a real stored transcript.
      await send(page, 'U1-releasecheck')
      await expect(page.getByText('Release checklist ready for approval.')).toBeVisible({ timeout: 60_000 })

      const realSessionId = await currentSessionId(page)

      expect(realSessionId).toBeTruthy()

      state.activeWork = [
        {
          current_tool: 'terminal',
          elapsed_s: 1440,
          kind: 'chat',
          profile: 'default',
          session_id: realSessionId,
          title: 'Release verification run',
          waiting_for_user: true
        }
      ]

      // Move off the blocking chat onto a fresh blank chat so jump-to-chat visibly navigates back.
      await page.evaluate(() => {
        window.location.hash = '#/'
      })
      await expect(composer(page)).toBeVisible({ timeout: 30_000 })

      // 2) Open the backend update pitch via Portal's Notification Tray and inspect pre-flight active work.
      const bell = page.getByRole('button', { name: 'Notifications' })
      await expect(bell).toBeVisible({ timeout: 30_000 })
      await bell.click()

      const tray = page.getByRole('dialog', { name: 'Notifications' })
      await expect(tray.getByText('Update available')).toBeVisible({ timeout: 30_000 })
      await tray.getByRole('button', { name: 'Update', exact: true }).click()

      const dialog = page.getByRole('dialog')
      await expect(dialog.getByTestId('backend-update-preflight')).toBeVisible({ timeout: 30_000 })
      await expect(dialog.getByText('1 active task is running')).toBeVisible()
      await expect(dialog.getByText('Release verification run')).toBeVisible()
      await expect(dialog.getByText('Needs your answer')).toBeVisible()

      // Two-step confirmation guards force stop on pre-flight.
      await dialog.getByRole('button', { name: 'Stop active work & update now' }).click()
      await expect(dialog.getByTestId('backend-update-force-confirm')).toBeVisible()
      await dialog.getByRole('button', { name: 'Keep waiting' }).click()
      await expect(dialog.getByTestId('backend-update-force-confirm')).toHaveCount(0)
      expect(state.forceCalls).toBe(0)

      // 3) Start "Update when idle" -> enters live Waiting view -> click "Open chat" jumps to the real session.
      await dialog.getByRole('button', { name: 'Update when idle' }).click()
      await expect(dialog.getByText('Waiting for active work to finish')).toBeVisible({ timeout: 30_000 })
      await expect(dialog.getByText('Waiting window: 25m left')).toBeVisible()
      await expect(dialog.getByRole('button', { name: 'Cancel update' })).toBeVisible()

      await dialog.getByRole('button', { name: 'Open chat' }).click()
      await expect(page.getByRole('dialog')).toHaveCount(0, { timeout: 15_000 })
      await expect(page.getByText('Release checklist ready for approval.')).toBeVisible({ timeout: 30_000 })

      // 4) Background waiting state stays visible on the statusbar pill, Notification Tray, and Settings -> About.
      const waitingPill = page.getByRole('button', { name: /backend .*waiting · 1/i })
      await expect(waitingPill).toBeVisible({ timeout: 15_000 })

      await bell.click()
      await expect(tray.getByText('Waiting for active work to finish')).toBeVisible({ timeout: 15_000 })
      await tray.getByRole('button', { name: 'waiting · 1' }).click()
      await expect(dialog.getByText('Waiting for active work to finish')).toBeVisible({ timeout: 15_000 })

      await dialog.getByRole('button', { name: 'Continue in background' }).click()
      await expect(page.getByRole('dialog')).toHaveCount(0, { timeout: 15_000 })
      await expect(waitingPill).toBeVisible()

      // 5) Reload rejoin: silently reattaches without popping the modal open; About row shows `waiting · 1`.
      await page.reload()
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(page.getByRole('dialog')).toHaveCount(0)

      await openAbout(page)
      await expect(waitingPill).toBeVisible({ timeout: 30_000 })
      const reopenBtn = page.getByRole('button', { exact: true, name: 'waiting · 1' })
      await expect(reopenBtn).toBeVisible({ timeout: 30_000 })
      await reopenBtn.click()
      await expect(dialog.getByText('Waiting for active work to finish')).toBeVisible({ timeout: 15_000 })

      // 6) Cancel waiting update cleanly (no red error modal).
      await dialog.getByRole('button', { name: 'Cancel update' }).click()
      await expect(page.getByRole('dialog')).toHaveCount(0, { timeout: 15_000 })
      expect(state.cancelCalls).toBe(1)
      await expect(page.getByText('Update didn’t finish')).toHaveCount(0)

      // 7) Restart update from About -> pre-flight warning also protects Settings -> About; start then confirm Force stop.
      // The host's row on About carries its own Update.
      await expect(page.getByRole('button', { exact: true, name: 'Update' })).toBeVisible({ timeout: 30_000 })
      await page.getByRole('button', { exact: true, name: 'Update' }).click()
      await expect(dialog.getByTestId('backend-update-preflight')).toBeVisible({ timeout: 30_000 })
      await dialog.getByRole('button', { name: 'Update when idle' }).click()
      await expect(dialog.getByText('Waiting for active work to finish')).toBeVisible({ timeout: 30_000 })

      await dialog.getByRole('button', { name: 'Stop active work & update now' }).click()
      await expect(dialog.getByTestId('backend-update-force-confirm')).toBeVisible()
      await dialog.getByRole('button', { name: 'Stop & update now' }).click()
      await expect(page.getByRole('dialog')).toHaveCount(0, { timeout: 30_000 })
      expect(state.forceCalls).toBe(1)
      await expect(page.getByText('Update didn’t finish')).toHaveCount(0)
    } finally {
      await context.close()
    }
  })
})

test('Portal Webapp backend update waiting pill stays visible when /api/status reports version "unknown"', async () => {
  await withWebapp('backend-update-wait-unknown-ver', async (sandbox, _provider, browser) => {
    seedUiPreferences(
      sandbox.hermesHome,
      {
        ...DISCOVERY_SPLASHES_SEEN,
        'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE_SEEN),
        'hermes-desktop-mode-v1': 'dark',
        'hermes-desktop-tips-enabled-v1': 'false'
      },
      { overwrite: true }
    )

    const context = await browser.newContext({
      colorScheme: 'dark',
      reducedMotion: 'reduce',
      viewport: { width: 1280, height: 860 }
    })

    try {
      const page = await context.newPage()

      const state: MockUpdateState = {
        activeWork: [
          {
            current_tool: 'terminal',
            elapsed_s: 1440,
            kind: 'chat',
            profile: 'default',
            session_id: 'sess-unknown-ver',
            title: 'Shallow checkout release run',
            waiting_for_user: true
          }
        ],
        canCancel: false,
        cancelCalls: 0,
        completed: false,
        forceCalls: 0,
        running: false,
        startCalls: 0,
        waitRemainingS: 1554,
        waitingForIdle: false
      }

      // Shallow/tagless checkouts (including CI) return base_version === "unknown" on /api/status.
      await page.route('**/api/status*', async route => {
        const upstream = await route.fetch()
        const body = (await upstream.json()) as Record<string, unknown>

        await route.fulfill({
          body: JSON.stringify({ ...body, version: 'unknown' }),
          contentType: 'application/json',
          status: upstream.status()
        })
      })
      // The pill's last fallback is the gateway's own running version from /api/health
      // (the bridge's backendVersion). A tagless checkout reports `git.<sha>` there, a
      // tagged one `X.Y.Z+N`; pin it so each step below chooses which source is known.
      let healthVersion = '0.23.6+12'
      await page.route('**/api/health*', async route => {
        const upstream = await route.fetch()
        const body = (await upstream.json()) as Record<string, unknown>

        await route.fulfill({
          body: JSON.stringify({ ...body, displayVersion: healthVersion, version: healthVersion }),
          contentType: 'application/json',
          status: upstream.status()
        })
      })
      await installBackendUpdateRoutes(page, state)

      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(page.locator('html')).toHaveAttribute('data-shell', 'portal', { timeout: 60_000 })

      const bell = page.getByRole('button', { name: 'Notifications' })
      await expect(bell).toBeVisible({ timeout: 30_000 })
      await bell.click()

      const tray = page.getByRole('dialog', { name: 'Notifications' })
      await expect(tray.getByText('Update available')).toBeVisible({ timeout: 30_000 })
      await tray.getByRole('button', { name: 'Update', exact: true }).click()

      const dialog = page.getByRole('dialog')
      await expect(dialog.getByTestId('backend-update-preflight')).toBeVisible({ timeout: 30_000 })
      await dialog.getByRole('button', { name: 'Update when idle' }).click()
      await expect(dialog.getByText('Waiting for active work to finish')).toBeVisible({ timeout: 30_000 })
      await dialog.getByRole('button', { name: 'Continue in background' }).click()
      await expect(page.getByRole('dialog')).toHaveCount(0, { timeout: 15_000 })

      // 1) Falls back to /api/hermes/update/check current_version while /api/status says "unknown"
      //    (ahead of the /api/health version, which is known too).
      const waitingPill = page.getByRole('button', { name: /backend .*waiting · 1/i })
      await expect(waitingPill).toBeVisible({ timeout: 15_000 })
      await expect(waitingPill).toContainText('backend v0.23.6+10 · waiting · 1')
      await waitingPill.click()
      await expect(dialog.getByText('Waiting for active work to finish')).toBeVisible({ timeout: 15_000 })
      await dialog.getByRole('button', { name: 'Continue in background' }).click()
      await expect(page.getByRole('dialog')).toHaveCount(0, { timeout: 15_000 })

      // 2) Reload rejoin when BOTH /api/status and /api/hermes/update/check report "unknown":
      //    the pill falls back to the gateway's running version from /api/health.
      state.checkVersion = 'unknown'
      await page.reload()
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(page.getByRole('dialog')).toHaveCount(0)

      await expect(waitingPill).toBeVisible({ timeout: 30_000 })
      await expect(waitingPill).toContainText('backend v0.23.6+12 · waiting · 1')
      await waitingPill.click()
      await expect(dialog.getByText('Waiting for active work to finish')).toBeVisible({ timeout: 15_000 })
      await dialog.getByRole('button', { name: 'Continue in background' }).click()
      await expect(page.getByRole('dialog')).toHaveCount(0, { timeout: 15_000 })

      // 3) Reload rejoin when every source (/api/status, update check, /api/health) reports
      //    "unknown": pill stays visible without a version string and still reopens the dialog.
      healthVersion = 'unknown'
      await page.reload()
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(page.getByRole('dialog')).toHaveCount(0)

      await expect(waitingPill).toBeVisible({ timeout: 30_000 })
      await expect(waitingPill).toContainText('Backend · waiting · 1')
      await waitingPill.click()
      await expect(dialog.getByText('Waiting for active work to finish')).toBeVisible({ timeout: 15_000 })
    } finally {
      // The app keeps polling: a poll a handler above is still reading must not fail the close.
      await Promise.all(context.pages().map(page => page.unrouteAll({ behavior: 'ignoreErrors' })))
      await context.close()
    }
  })
})

async function assertActiveWorkListContained(
  page: Page,
  expectedRowCount: number,
  truncatedRowIndices: readonly number[]
): Promise<void> {
  await expect
    .poll(
      async () => {
        return await page.evaluate(
          ({ count, truncatedIndices }) => {
            const dialog = window.document.querySelector('[role="dialog"]')
            const list = dialog?.querySelector('[data-testid="backend-update-active-work"]')

            if (!(dialog instanceof HTMLElement) || !(list instanceof HTMLElement)) {
              return { ok: false, reason: 'missing dialog or active-work list' }
            }

            const dialogRect = dialog.getBoundingClientRect()
            const listRect = list.getBoundingClientRect()
            const rows = Array.from(list.querySelectorAll('li'))

            if (rows.length !== count) {
              return { ok: false, reason: `expected ${count} rows, got ${rows.length}` }
            }

            if (list.scrollWidth > list.clientWidth + 1) {
              return {
                ok: false,
                reason: `list horizontally overflowed: scrollWidth=${list.scrollWidth} > clientWidth=${list.clientWidth}`
              }
            }

            for (let i = 0; i < rows.length; i += 1) {
              const btn = rows[i]?.querySelector('button')

              if (!(btn instanceof HTMLElement)) {
                return { ok: false, reason: `row ${i} missing Open chat button` }
              }

              const btnRect = btn.getBoundingClientRect()

              if (btnRect.width < 20 || btnRect.right > listRect.right + 0.5 || btnRect.right > dialogRect.right + 0.5) {
                return {
                  ok: false,
                  reason: `row ${i} button escaped bounds: btnRight=${btnRect.right.toFixed(1)} listRight=${listRect.right.toFixed(1)} dialogRight=${dialogRect.right.toFixed(1)}`
                }
              }

              if (btnRect.left < listRect.left - 0.5 || btnRect.right > window.innerWidth + 0.5) {
                return {
                  ok: false,
                  reason: `row ${i} button clipped by viewport: btn=[${btnRect.left.toFixed(1)}, ${btnRect.right.toFixed(1)}] vw=${window.innerWidth}`
                }
              }
            }

            for (const idx of truncatedIndices) {
              const titleEl = rows[idx]?.querySelector('span[title]')

              if (!(titleEl instanceof HTMLElement)) {
                return { ok: false, reason: `row ${idx} missing titled span` }
              }

              const titleStyle = window.getComputedStyle(titleEl)

              if (titleEl.scrollWidth <= titleEl.clientWidth || titleStyle.textOverflow !== 'ellipsis') {
                return {
                  ok: false,
                  reason: `row ${idx} title did not truncate with ellipsis: scrollWidth=${titleEl.scrollWidth} clientWidth=${titleEl.clientWidth} textOverflow=${titleStyle.textOverflow}`
                }
              }
            }

            return { ok: true, reason: 'ok' }
          },
          { count: expectedRowCount, truncatedIndices: truncatedRowIndices }
        )
      },
      { timeout: 10_000 }
    )
    .toEqual({ ok: true, reason: 'ok' })
}

async function assertBoxContainedInDialog(
  page: Page,
  selector: string,
  requiredButtonLabels: readonly string[]
): Promise<void> {
  await expect
    .poll(
      async () => {
        return await page.evaluate(
          ({ labels, targetSelector }) => {
            const dialog = window.document.querySelector('[role="dialog"]')
            const box = dialog?.querySelector(targetSelector)

            if (!(dialog instanceof HTMLElement) || !(box instanceof HTMLElement)) {
              return { ok: false, reason: `missing dialog or ${targetSelector}` }
            }

            const dialogRect = dialog.getBoundingClientRect()
            const boxRect = box.getBoundingClientRect()

            if (box.scrollWidth > box.clientWidth + 1) {
              return {
                ok: false,
                reason: `${targetSelector} horizontally overflowed: scrollWidth=${box.scrollWidth} > clientWidth=${box.clientWidth}`
              }
            }

            if (boxRect.left < dialogRect.left - 0.5 || boxRect.right > dialogRect.right + 0.5) {
              return {
                ok: false,
                reason: `${targetSelector} escaped dialog bounds: box=[${boxRect.left.toFixed(1)}, ${boxRect.right.toFixed(1)}] dialog=[${dialogRect.left.toFixed(1)}, ${dialogRect.right.toFixed(1)}]`
              }
            }

            const buttons = Array.from(box.querySelectorAll('button'))

            for (const label of labels) {
              const btn = buttons.find(b => b.textContent?.trim() === label)

              if (!(btn instanceof HTMLElement)) {
                return { ok: false, reason: `${targetSelector} missing button "${label}"` }
              }

              const btnRect = btn.getBoundingClientRect()

              if (
                btnRect.width < 20 ||
                btnRect.left < boxRect.left - 0.5 ||
                btnRect.right > boxRect.right + 0.5 ||
                btnRect.right > dialogRect.right + 0.5 ||
                btnRect.right > window.innerWidth + 0.5
              ) {
                return {
                  ok: false,
                  reason: `${targetSelector} button "${label}" escaped bounds: btn=[${btnRect.left.toFixed(1)}, ${btnRect.right.toFixed(1)}] box=[${boxRect.left.toFixed(1)}, ${boxRect.right.toFixed(1)}] dialog=[${dialogRect.left.toFixed(1)}, ${dialogRect.right.toFixed(1)}]`
                }
              }
            }

            return { ok: true, reason: 'ok' }
          },
          { labels: requiredButtonLabels, targetSelector: selector }
        )
      },
      { timeout: 10_000 }
    )
    .toEqual({ ok: true, reason: 'ok' })
}

test('long active chat titles truncate without pushing Open chat buttons past dialog bounds (Portal & Classic)', async () => {
  await withWebapp('backend-update-wait-overflow', async (sandbox, provider, browser) => {
    seedUiPreferences(
      sandbox.hermesHome,
      {
        ...DISCOVERY_SPLASHES_SEEN,
        'hermes.desktop.guidance.v1': JSON.stringify(GUIDANCE_SEEN),
        'hermes-desktop-mode-v1': 'dark',
        'hermes-desktop-tips-enabled-v1': 'false'
      },
      { overwrite: true }
    )

    provider.script('U1-longtitle', [{ text: ['Long title task ready.'] }])

    const context = await browser.newContext({
      colorScheme: 'dark',
      reducedMotion: 'reduce',
      viewport: { width: 1280, height: 860 }
    })

    try {
      const page = await context.newPage()

      const longUnbrokenError =
        'https://example.invalid/very/long/unbroken/backend/update/preflight/error/path/without/spaces/that/must/wrap/inside/the/alert/card'

      const state: MockUpdateState = {
        activeWork: [],
        activeWorkError: null,
        canCancel: false,
        cancelCalls: 0,
        completed: false,
        forceCalls: 0,
        running: false,
        startCalls: 0,
        waitRemainingS: 1554,
        waitingForIdle: false
      }

      await installBackendUpdateRoutes(page, state)
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(page.locator('html')).toHaveAttribute('data-shell', 'portal', { timeout: 60_000 })

      await send(page, 'U1-longtitle')
      await expect(page.getByText('Long title task ready.')).toBeVisible({ timeout: 60_000 })
      const realSessionId = await currentSessionId(page)

      expect(realSessionId).toBeTruthy()

      const longProseTitle =
        'Synthetic long release verification pipeline with extended packaging and multi-platform smoke diagnostics report'
      const longUnbrokenTitle =
        'UnbrokenIdentifierWithoutSpaces_alpha_beta_gamma_delta_epsilon_zeta_eta_theta_iota_kappa_lambda_mu_nu_xi'

      state.activeWork = [
        {
          current_tool: 'terminal',
          elapsed_s: 420,
          kind: 'chat',
          profile: 'default',
          session_id: realSessionId,
          title: longProseTitle,
          waiting_for_user: false
        },
        {
          current_tool: 'process_manage',
          elapsed_s: 240,
          kind: 'chat',
          profile: 'default',
          session_id: `${realSessionId}-sibling-short`,
          title: 'Short sibling task',
          waiting_for_user: true
        },
        {
          current_tool: 'web_extract',
          elapsed_s: 120,
          kind: 'chat',
          profile: 'default',
          session_id: `${realSessionId}-sibling-unbroken`,
          title: longUnbrokenTitle,
          waiting_for_user: false
        }
      ]
      state.activeWorkError = longUnbrokenError

      await page.evaluate(() => {
        window.location.hash = '#/'
      })
      await expect(composer(page)).toBeVisible({ timeout: 30_000 })

      // 1) Portal pre-flight error alert with a long unbroken string (desktop + phone width),
      //    then Retry into active-work + embedded force-confirm (desktop + phone width)
      const bell = page.getByRole('button', { name: 'Notifications' })
      await expect(bell).toBeVisible({ timeout: 30_000 })
      await bell.click()

      const tray = page.getByRole('dialog', { name: 'Notifications' })
      await expect(tray.getByText('Update available')).toBeVisible({ timeout: 30_000 })
      await tray.getByRole('button', { name: 'Update', exact: true }).click()

      const dialog = page.getByRole('dialog')
      await expect(dialog.getByTestId('backend-update-preflight-error')).toBeVisible({ timeout: 30_000 })
      await assertBoxContainedInDialog(page, '[data-testid="backend-update-preflight-error"]', ['Retry check'])
      await page.setViewportSize({ width: 390, height: 844 })
      await assertBoxContainedInDialog(page, '[data-testid="backend-update-preflight-error"]', ['Retry check'])
      await page.setViewportSize({ width: 1280, height: 860 })

      state.activeWorkError = null
      await dialog.getByRole('button', { name: 'Retry check' }).click()
      await expect(dialog.getByTestId('backend-update-preflight')).toBeVisible({ timeout: 30_000 })
      await assertActiveWorkListContained(page, 3, [0, 2])
      await page.setViewportSize({ width: 390, height: 844 })
      await assertActiveWorkListContained(page, 3, [0, 2])
      await page.setViewportSize({ width: 1280, height: 860 })

      await dialog.getByRole('button', { name: 'Stop active work & update now' }).click()
      await expect(dialog.getByTestId('backend-update-force-confirm')).toBeVisible()
      await assertBoxContainedInDialog(page, '[data-testid="backend-update-force-confirm"]', [
        'Stop & update now',
        'Keep waiting'
      ])
      await assertActiveWorkListContained(page, 3, [0, 2])
      await page.setViewportSize({ width: 390, height: 844 })
      await assertBoxContainedInDialog(page, '[data-testid="backend-update-force-confirm"]', [
        'Stop & update now',
        'Keep waiting'
      ])
      await assertActiveWorkListContained(page, 3, [0, 2])
      await page.setViewportSize({ width: 1280, height: 860 })
      await dialog.getByRole('button', { name: 'Keep waiting' }).click()

      // 2) Portal live waiting view + force-confirm (desktop width, then compact phone width)
      await dialog.getByRole('button', { name: 'Update when idle' }).click()
      await expect(dialog.getByText('Waiting for active work to finish')).toBeVisible({ timeout: 30_000 })
      await assertActiveWorkListContained(page, 3, [0, 2])

      await dialog.getByRole('button', { name: 'Stop active work & update now' }).click()
      await expect(dialog.getByTestId('backend-update-force-confirm')).toBeVisible()
      await assertBoxContainedInDialog(page, '[data-testid="backend-update-force-confirm"]', [
        'Stop & update now',
        'Keep waiting'
      ])

      await page.setViewportSize({ width: 390, height: 844 })
      await assertActiveWorkListContained(page, 3, [0, 2])
      await assertBoxContainedInDialog(page, '[data-testid="backend-update-force-confirm"]', [
        'Stop & update now',
        'Keep waiting'
      ])
      await dialog.getByRole('button', { name: 'Keep waiting' }).click()

      await page.setViewportSize({ width: 1280, height: 860 })
      await assertActiveWorkListContained(page, 3, [0, 2])

      // Real click on the long-titled row's Open chat button navigates back to the session.
      await dialog.getByTestId('backend-update-active-work').locator('li').first().getByRole('button', { name: 'Open chat' }).click()
      await expect(page.getByRole('dialog')).toHaveCount(0, { timeout: 15_000 })
      await expect(page.getByText('Long title task ready.')).toBeVisible({ timeout: 30_000 })

      // 3) Classic shell narrow max-w-sm dialog (waiting view, force-confirm, pre-flight error, pre-flight active-work)
      const classicUrl = new URL(page.url())
      classicUrl.searchParams.set('shell', 'classic')
      classicUrl.hash = '#/'
      await page.goto(classicUrl.toString())
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(page.locator('html')).not.toHaveAttribute('data-shell', 'portal', { timeout: 60_000 })

      const classicWaitingPill = page.getByRole('button', { name: /backend .*waiting · 3/i })
      await expect(classicWaitingPill).toBeVisible({ timeout: 30_000 })
      await classicWaitingPill.click()
      await expect(dialog.getByText('Waiting for active work to finish')).toBeVisible({ timeout: 15_000 })
      await assertActiveWorkListContained(page, 3, [0, 2])

      await dialog.getByRole('button', { name: 'Stop active work & update now' }).click()
      await expect(dialog.getByTestId('backend-update-force-confirm')).toBeVisible()
      await assertBoxContainedInDialog(page, '[data-testid="backend-update-force-confirm"]', [
        'Stop & update now',
        'Keep waiting'
      ])
      await dialog.getByRole('button', { name: 'Keep waiting' }).click()

      await dialog.getByRole('button', { name: 'Cancel update' }).click()
      await expect(page.getByRole('dialog')).toHaveCount(0, { timeout: 15_000 })

      state.activeWorkError = longUnbrokenError
      await openAbout(page)
      await expect(page.getByRole('button', { name: 'Update now' })).toBeVisible({ timeout: 30_000 })
      await page.getByRole('button', { name: 'Update now' }).click()
      await expect(dialog.getByTestId('backend-update-preflight-error')).toBeVisible({ timeout: 30_000 })
      await assertBoxContainedInDialog(page, '[data-testid="backend-update-preflight-error"]', ['Retry check'])

      state.activeWorkError = null
      await dialog.getByRole('button', { name: 'Retry check' }).click()
      await expect(dialog.getByTestId('backend-update-preflight')).toBeVisible({ timeout: 30_000 })
      await assertActiveWorkListContained(page, 3, [0, 2])

      await dialog.getByRole('button', { name: 'Stop active work & update now' }).click()
      await expect(dialog.getByTestId('backend-update-force-confirm')).toBeVisible()
      await assertBoxContainedInDialog(page, '[data-testid="backend-update-force-confirm"]', [
        'Stop & update now',
        'Keep waiting'
      ])
      await assertActiveWorkListContained(page, 3, [0, 2])
    } finally {
      await context.close()
    }
  })
})
