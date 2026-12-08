import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { DesktopUpdateStatus, DesktopVersionInfo } from '@/global'
import { I18nProvider, type Locale, TRANSLATIONS, type Translations } from '@/i18n'
import { en } from '@/i18n/en'
import type { UpdateApplyState } from '@/store/updates'
import { $backendUpdateApply, $backendUpdateStatus, $updateApply, $updateStatus } from '@/store/updates'

import { deriveUpdateStatus, UpdateStatusCard, VersionHero } from './update-status'

// VersionHero is the shared About/overlay hero. Its module imports the real
// updates store graph; mock it shallowly — these tests exercise the hero's
// own rendering, not the store.
vi.mock('@/store/updates', async () => {
  const { atom } = await import('nanostores')

  return {
    $backendUpdateApply: atom<UpdateApplyState | null>(null),
    $backendUpdateChecking: atom<boolean>(false),
    $backendUpdateStatus: atom<DesktopUpdateStatus | null>(null),
    $updateApply: atom<UpdateApplyState | null>(null),
    $updateChecking: atom<boolean>(false),
    $updateStatus: atom<DesktopUpdateStatus | null>(null),
    checkBackendUpdates: vi.fn(),
    checkUpdates: vi.fn(),
    openUpdateOverlayFor: vi.fn(),
    startActiveUpdate: vi.fn()
  }
})

const IDLE_APPLY: UpdateApplyState = {
  applying: false,
  stage: 'idle',
  message: '',
  percent: null,
  error: null,
  command: null,
  log: []
}

function derive(status: DesktopUpdateStatus | null, apply: UpdateApplyState = IDLE_APPLY, checking = false) {
  return deriveUpdateStatus({ apply, checking, status, target: 'client', u: en.updates })
}

describe('deriveUpdateStatus', () => {
  it('names the stable release only when the checkout is on it', () => {
    const latestRelease = en.settings.about.channel.latestRelease

    const stable = {
      supported: true,
      behind: 0,
      channel: 'stable',
      sourceVersion: '0.21.6',
      targetSha: 'a'.repeat(40),
      aheadOfRelease: false
    }

    const on = deriveUpdateStatus({
      apply: IDLE_APPLY,
      checking: false,
      latestRelease,
      status: { ...stable, currentSha: 'a'.repeat(40) },
      target: 'client',
      u: en.updates
    })

    expect(on.line).toBe('You’re on the latest stable release (v0.21.6).')

    // Ahead of the release (forward-only): the check pins the target to HEAD, so
    // targetSha === currentSha; aheadOfRelease keeps it from claiming the release.
    const ahead = deriveUpdateStatus({
      apply: IDLE_APPLY,
      checking: false,
      latestRelease,
      status: { ...stable, targetSha: 'b'.repeat(40), currentSha: 'b'.repeat(40), aheadOfRelease: true },
      target: 'client',
      u: en.updates
    })

    expect(ahead.line).toBe(en.updates.latestBody)

    // An older checker omits the field and may also pin an ahead checkout to HEAD: never name the release.
    const older = deriveUpdateStatus({
      apply: IDLE_APPLY,
      checking: false,
      latestRelease,
      status: { ...stable, currentSha: 'a'.repeat(40), aheadOfRelease: undefined },
      target: 'client',
      u: en.updates
    })

    expect(older.line).toBe(en.updates.latestBody)
    expect(derive({ supported: true, behind: 0, branch: 'main' }).line).toBe(en.updates.latestBody)
  })

  it('names a stable release the updater refuses as held, never an update', () => {
    const view = deriveUpdateStatus({
      apply: IDLE_APPLY,
      checking: false,
      held: en.settings.about.channel.heldBody,
      latestRelease: en.settings.about.channel.latestRelease,
      status: {
        supported: true,
        behind: 0,
        updateAvailable: false,
        held: 'downgrade',
        channel: 'stable',
        sourceVersion: '0.22.2',
        targetSha: 'd'.repeat(40),
        currentSha: 'e'.repeat(40),
        aheadOfRelease: false,
        rollback: false
      },
      target: 'client',
      u: en.updates
    })

    expect(view.updateAvailable).toBe(false)
    expect(view.tone).toBe('idle')
    expect(view.line).toBe(en.settings.about.channel.heldBody('v0.22.2'))
  })

  it('names a stable release the checkout already contains as a rollback, never a new update', () => {
    const status = {
      supported: true,
      behind: -1,
      channel: 'stable',
      sourceVersion: '0.21.7',
      updateAvailable: true,
      aheadOfRelease: false
    }

    const view = (rollback: boolean) =>
      deriveUpdateStatus({
        apply: IDLE_APPLY,
        checking: false,
        rollback: en.settings.about.channel.rollbackBody,
        status: { ...status, rollback },
        target: 'client',
        u: en.updates
      }).line

    expect(view(true)).toBe(en.settings.about.channel.rollbackBody('v0.21.7'))
    expect(view(true)).not.toBe(en.updates.updateReadyUnknown)
    expect(view(false)).toBe(en.updates.updateReadyUnknown)
  })

  it('never-checked: idle tone, invites a check', () => {
    const view = derive(null)

    expect(view.tone).toBe('idle')
    expect(view.updateAvailable).toBe(false)
    expect(view.line).toBe(en.updates.tapCheck)
  })

  it('unsupported wins over everything else and keeps the backend message', () => {
    const view = derive({ supported: false, message: 'managed install', behind: 5, updateAvailable: true })

    expect(view.tone).toBe('unsupported')
    expect(view.line).toBe('managed install')
    expect(view.supported).toBe(false)
  })

  it('check error shows one plain line and keeps the transport message with the error', () => {
    const view = derive({ supported: true, error: 'check-failed', message: 'ECONNREFUSED' })

    expect(view.tone).toBe('error')
    expect(view.line).toBe(en.updates.cantReach)
    expect(view.error).toBe('ECONNREFUSED\ncheck-failed')
  })

  it.each([undefined, ''])('keeps the error when the transport message is %s', message => {
    const view = derive({ supported: true, error: 'check-failed', message })

    expect(view.error).toBe('check-failed')
  })

  it('applying beats available so the card cannot offer a second install', () => {
    const view = derive({ supported: true, behind: 3 }, { ...IDLE_APPLY, applying: true, stage: 'update' })

    expect(view.applying).toBe(true)
    expect(view.tone).toBe('available')
    expect(view.line).toBe(en.updates.installing)
  })

  it('restart stage counts as applying even when the applying flag already dropped', () => {
    const view = derive({ supported: true }, { ...IDLE_APPLY, applying: false, stage: 'restart' })

    expect(view.applying).toBe(true)
  })

  it('behind count renders counted copy; count-free updateAvailable falls back', () => {
    expect(derive({ supported: true, behind: 4 }).line).toBe(en.updates.updateReady(4))

    // Shallow clone: exact count unknowable, flagged via updateAvailable.
    const unknown = derive({ supported: true, behind: 0, updateAvailable: true })

    expect(unknown.line).toBe(en.updates.updateReadyUnknown)
    expect(unknown.updateAvailable).toBe(true)
  })

  it('up to date: idle tone with the latest-version line', () => {
    const view = derive({ supported: true, behind: 0 })

    expect(view.tone).toBe('idle')
    expect(view.updateAvailable).toBe(false)
    expect(view.line).toBe(en.updates.latestBody)
  })

  it('pre-staged client update sets readyToRestart and swaps copy; background staging reports preparing copy', () => {
    const staging = derive({
      supported: true,
      updateAvailable: true,
      prestageStatus: 'staging',
      prestageSupported: true
    })

    expect(staging.prestaging).toBe(true)
    expect(staging.readyToRestart).toBe(false)
    expect(staging.line).toBe(en.updates.updatePreparingBackground)

    const ready = derive({
      supported: true,
      updateAvailable: true,
      preparedVersion: '0.24.0',
      prestageStatus: 'ready',
      prestageSupported: true
    })

    expect(ready.readyToRestart).toBe(true)
    expect(ready.prestaging).toBe(false)
    expect(ready.line).toBe(en.updates.updateStagedReady)
  })

  it('hides the client status card while a bundle restart is pending', () => {
    $updateApply.set(IDLE_APPLY)
    $updateStatus.set({ supported: true, error: 'check-failed', message: 'ECONNREFUSED' })
    const version = { appVersion: '0.19.0', bundleSwapPending: false } as DesktopVersionInfo
    const { rerender, unmount } = render(<UpdateStatusCard target="client" version={version} />)

    expect(screen.getByText(en.updates.cantReach)).toBeTruthy()
    rerender(<UpdateStatusCard target="client" version={{ ...version, bundleSwapPending: true }} />)
    expect(screen.queryByText(en.updates.cantReach)).toBeNull()
    expect(screen.queryByText('ECONNREFUSED', { exact: false })).toBeNull()
    expect(screen.queryByRole('button')).toBeNull()
    rerender(<UpdateStatusCard target="client" version={version} />)
    expect(screen.getByText(en.updates.cantReach)).toBeTruthy()
    expect(screen.getByRole('button', { name: en.updates.checkNow })).toBeTruthy()
    unmount()
    $updateStatus.set(null)
  })

  it('keeps the independent backend status visible during a client restart', () => {
    $backendUpdateApply.set(IDLE_APPLY)
    $backendUpdateStatus.set({ supported: true, error: 'backend-check-failed' })

    const { unmount } = render(
      <UpdateStatusCard target="backend" version={{ appVersion: '0.19.0', bundleSwapPending: true } as DesktopVersionInfo} />
    )

    expect(screen.getByText(en.updates.cantReach)).toBeTruthy()
    unmount()
    $backendUpdateStatus.set(null)
  })

  it('backend target says the backend is current, not "you"', () => {
    const view = deriveUpdateStatus({
      apply: IDLE_APPLY,
      checking: false,
      status: { supported: true, behind: 0 },
      target: 'backend',
      u: en.updates
    })

    expect(view.line).toBe(en.updates.latestBodyBackend)
  })

  it('shows the backend update track when up to date and falls back cleanly for older backends', () => {
    const deriveBackend = (status: DesktopUpdateStatus) =>
      deriveUpdateStatus({
        apply: IDLE_APPLY,
        checking: false,
        held: en.settings.about.channel.heldBody,
        latestRelease: en.settings.about.channel.latestRelease,
        status,
        target: 'backend',
        u: en.updates
      })

    expect(
      deriveBackend({
        supported: true,
        behind: 0,
        channel: 'stable',
        sourceVersion: '0.23.6',
        aheadOfRelease: false
      }).line
    ).toBe('The backend is running the latest version (Stable v0.23.6).')

    expect(
      deriveBackend({
        supported: true,
        behind: 0,
        channel: 'stable',
        sourceVersion: '0.23.6',
        aheadOfRelease: true
      }).line
    ).toBe('The backend is ahead of the latest release (Stable v0.23.6).')

    expect(
      deriveBackend({
        supported: true,
        behind: 0,
        channel: 'stable',
        sourceVersion: '0.23.6'
      }).line
    ).toBe('The backend is running the latest version (Stable).')

    expect(deriveBackend({ supported: true, behind: 0, branch: 'main' }).line).toBe(
      'The backend is running the latest version (main).'
    )

    expect(deriveBackend({ supported: true, behind: 0, branch: 'feat/custom-track' }).line).toBe(
      'The backend is running the latest version (feat/custom-track).'
    )

    expect(
      deriveBackend({
        supported: true,
        behind: 0,
        channel: 'canary',
        sourceVersion: '0.24.0',
        aheadOfRelease: false
      }).line
    ).toBe('The backend is running the latest version (Canary v0.24.0).')

    expect(
      deriveBackend({
        supported: true,
        behind: 0,
        channel: 'canary',
        branch: 'canary'
      }).line
    ).toBe('The backend is running the latest version (Canary).')

    expect(
      deriveBackend({
        supported: true,
        behind: 0,
        channel: 'canary',
        branch: 'release/0.24'
      }).line
    ).toBe('The backend is running the latest version (Canary, release/0.24).')

    expect(
      deriveBackend({
        supported: true,
        behind: 0,
        channel: 'pm-preview',
        sourceVersion: '0.24.0',
        aheadOfRelease: false
      }).line
    ).toBe('The backend is running the latest version (pm-preview v0.24.0).')

    expect(deriveBackend({ supported: true, behind: 0 }).line).toBe(en.updates.latestBodyBackend)
    expect(deriveBackend({ supported: true, behind: 0, channel: '   ', branch: '' }).line).toBe(
      en.updates.latestBodyBackend
    )
  })

  it.each(Object.entries(TRANSLATIONS) as [Locale, Translations][])(
    'localizes backend track and ahead-of-release copy in %s',
    (_locale: Locale, copy: Translations): void => {
      const stable = deriveUpdateStatus({
        apply: IDLE_APPLY,
        checking: false,
        status: {
          supported: true,
          behind: 0,
          channel: 'stable',
          sourceVersion: '0.23.6',
          aheadOfRelease: false
        },
        target: 'backend',
        u: copy.updates
      })

      expect(stable.line).toBe(copy.updates.latestBodyBackendTrack(`${copy.updates.channels.stable} v0.23.6`))

      const ahead = deriveUpdateStatus({
        apply: IDLE_APPLY,
        checking: false,
        status: {
          supported: true,
          behind: 0,
          channel: 'stable',
          sourceVersion: '0.23.6',
          aheadOfRelease: true
        },
        target: 'backend',
        u: copy.updates
      })

      expect(ahead.line).toBe(copy.updates.latestBodyBackendAhead(`${copy.updates.channels.stable} v0.23.6`))

      const main = deriveUpdateStatus({
        apply: IDLE_APPLY,
        checking: false,
        status: { supported: true, behind: 0, branch: 'main' },
        target: 'backend',
        u: copy.updates
      })

      expect(main.line).toBe(copy.updates.latestBodyBackendTrack('main'))
    }
  )
})

describe('VersionHero bundle banners', () => {
  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
  })

  const version = (over: Partial<DesktopVersionInfo>): DesktopVersionInfo =>
    ({ appVersion: '0.19.0', ...over }) as DesktopVersionInfo

  const stubRelaunch = () => {
    const relaunchApp = vi.fn().mockResolvedValue(undefined)
    const original = window.hermesDesktop
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { ...original, openExternal: vi.fn(), relaunchApp }
    })

    return relaunchApp
  }

  it('shows an R2 channel name that is not a built-in translated label', (): void => {
    render(<VersionHero version={version({ channel: 'pm-preview' })} />)

    expect(screen.getByText(`${en.updates.version('0.19.0')} · pm-preview`)).toBeTruthy()
  })

  it.each(Object.entries(TRANSLATIONS) as [Locale, Translations][])(
    'localizes version channels in %s',
    (locale: Locale, copy: Translations): void => {
      for (const channel of ['stable', 'canary'] as const) {
        const label: string = copy.updates.channels[channel]

        expect(label).toBeTypeOf('string')

        const { unmount }: { unmount: () => void } = render(
          <I18nProvider configClient={null} initialLocale={locale}>
            <VersionHero version={version({ channel })} />
          </I18nProvider>
        )

        expect(screen.getByText(`${copy.updates.version('0.19.0')} · ${label}`)).toBeTruthy()
        unmount()
      }
    }
  )

  // FAIL-BEFORE (C19): the shared About extraction dropped the swap-pending
  // restart affordance even though main still produces bundleSwapPending and
  // exposes the relaunchApp IPC — users could no longer finish an applied
  // update from the UI.
  it('swap-pending: restart banner wired to relaunchApp, not the installer link', () => {
    const relaunchApp = stubRelaunch()

    render(<VersionHero version={version({ bundleSwapPending: true })} />)

    expect(screen.getByText(en.updates.bundleSwapPending)).toBeTruthy()
    expect(screen.queryByText(en.updates.bundleOutOfSync)).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: en.updates.bundleSwapPendingAction }))
    expect(relaunchApp).toHaveBeenCalledTimes(1)
  })

  const sourceBuild = version({
    bundleOutOfSync: true,
    distribution: 'desktop-app',
    payload: 'bootstrap',
    platform: 'darwin',
    source: 'local',
    updateMechanism: 'self'
  })

  it('shows the checkout rebuild command for a stale source build', () => {
    render(<VersionHero version={sourceBuild} />)

    expect(screen.getByText(en.updates.bundleOutOfSync)).toBeTruthy()
    expect(screen.getByText(en.boot.updateHold.quit)).toBeTruthy()
    expect(screen.getByText('hermes desktop --force-build')).toBeTruthy()
    expect(screen.queryByRole('link')).toBeNull()
  })

  it.each([
    { channel: 'stable', payload: 'bundled' },
    { channel: 'canary', payload: 'bootstrap' }
  ] as const)('opens the $channel downloads for a released $payload build', ({ channel, payload }) => {
    stubRelaunch()
    const url = `https://hermes-assets.nousresearch.com/releases/${channel}/index.html`
    render(<VersionHero version={version({ bundleOutOfSync: true, channel, payload, source: 'ci' })} />)

    const link = screen.getByRole('link', { name: en.updates.bundleOutOfSyncAction })
    expect(link.getAttribute('href')).toBe(url)
    fireEvent.click(link)
    expect(window.hermesDesktop?.openExternal).toHaveBeenCalledWith(url)
  })

  it('a pending swap wins over the out-of-sync banner — restart, not reinstall', () => {
    stubRelaunch()

    render(<VersionHero version={{ ...sourceBuild, bundleSwapPending: true }} />)

    expect(screen.getByText(en.updates.bundleSwapPending)).toBeTruthy()
    expect(screen.queryByText(en.updates.bundleOutOfSync)).toBeNull()
    expect(screen.queryByText('hermes desktop --force-build')).toBeNull()
  })

  it('no flags: no banner at all', () => {
    render(<VersionHero version={version({})} />)

    expect(screen.queryByText(en.updates.bundleOutOfSync)).toBeNull()
    expect(screen.queryByText(en.updates.bundleSwapPending)).toBeNull()
  })
})

it('shows a check error as a selectable log, and the retirement notice as prose', () => {
  const failed = derive({ behind: 0, commits: [], error: 'Traceback\nyaml.ScannerError', supported: true })
  expect(failed.errorIsLog).toBe(true)

  const retired = derive({
    behind: 0,
    commits: [],
    error: 'Traceback',
    retirement: { destination: 'stable', state: 'discontinued', version: '1.0.0' },
    supported: true
  })
  expect(retired.error).toBe(en.updates.discontinuedBody)
  expect(retired.errorIsLog).toBeUndefined()
})
