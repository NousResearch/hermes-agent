import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection, setApiRequestProfile } from '@/api/client'
import type {
  DesktopUpdatePrestagePreference,
  DesktopUpdateStatus,
  DesktopVersionInfo,
  HermesConnection
} from '@/global'
import { I18nProvider } from '@/i18n'
import { en } from '@/i18n/en'
import { $confirmRequest, settleConfirm } from '@/store/confirm'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { notifyError } from '@/store/notifications'
import type * as SessionStore from '@/store/session'
import { $connection } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import {
  $backendUpdateStatus,
  $desktopVersion,
  $prestageUpdates,
  $updateStatus,
  checkBackendUpdates,
  checkUpdates,
  openUpdateOverlayFor,
  refreshDesktopVersion,
  refreshPrestagePreference,
  setBackendUpdateChannel,
  setPrestagePreference,
  setUpdateChannel,
  startActiveUpdate,
  type UpdateApplyState
} from '@/store/updates'

import { AboutSettings } from './about-settings'
import { settingsPagesCopy } from './settings-pages-copy'

vi.mock('@/store/notifications', () => ({
  notifyError: vi.fn()
}))

vi.mock('@/store/session', async (importOriginal): Promise<Record<string, unknown>> => {
  const actual = await importOriginal<typeof SessionStore>()
  const { atom } = await import('nanostores')

  return { ...actual, $connection: atom<HermesConnection | null>(null) }
})

vi.mock('@/store/updates', async (): Promise<Record<string, unknown>> => {
  const { atom } = await import('nanostores')

  const idle: UpdateApplyState = {
    applying: false,
    stage: 'idle',
    message: '',
    percent: null,
    error: null,
    command: null,
    log: []
  }

  return {
    $desktopVersion: atom<DesktopVersionInfo | null>(null),
    $prestageUpdates: atom<DesktopUpdatePrestagePreference | null>(null),
    $backendUpdateApply: atom<UpdateApplyState>(idle),
    $backendUpdateChecking: atom<boolean>(false),
    $backendUpdateStatus: atom<DesktopUpdateStatus | null>(null),
    $updateApply: atom<UpdateApplyState>(idle),
    $updateChecking: atom<boolean>(false),
    $updateStatus: atom<DesktopUpdateStatus | null>(null),
    checkBackendUpdates: vi.fn<() => Promise<DesktopUpdateStatus | null>>().mockResolvedValue(null),
    checkUpdates: vi.fn<() => Promise<DesktopUpdateStatus | null>>().mockResolvedValue(null),
    refreshDesktopVersion: vi.fn<() => Promise<DesktopVersionInfo | null>>().mockResolvedValue(null),
    refreshPrestagePreference: vi.fn<() => Promise<DesktopUpdatePrestagePreference | null>>().mockResolvedValue(null),
    setBackendUpdateChannel: vi.fn<() => Promise<DesktopUpdateStatus | null>>().mockResolvedValue(null),
    setPrestagePreference: vi
      .fn<(enabled: boolean) => Promise<DesktopUpdatePrestagePreference | null>>()
      .mockResolvedValue(null),
    setUpdateChannel: vi.fn<() => Promise<DesktopUpdateStatus | null>>().mockResolvedValue(null),
    openUpdateOverlayFor: vi.fn(),
    openUpdatesWindow: vi.fn(),
    startActiveUpdate: vi.fn()
  }
})

function connection(mode: 'local' | 'remote'): HermesConnection {
  return {
    baseUrl: 'http://gateway:9119',
    isFullscreen: false,
    mode,
    nativeOverlayWidth: 0,
    token: 'test-token',
    wsUrl: 'ws://gateway:9119',
    logs: [],
    windowButtonPosition: null
  }
}

describe('AboutSettings', (): void => {
  beforeEach((): void => {
    // The classic page; the redesign's Version rows are covered below.
    $shellChoice.set(false)
    vi.clearAllMocks()
    $connection.set(connection('local'))
    $desktopVersion.set({
      appVersion: '1.2.3',
      electronVersion: '40',
      nodeVersion: '26',
      platform: 'linux',
      hermesRoot: '/test/hermes',
      installId: 'test-install'
    })
    $updateStatus.set({ supported: true, behind: 0 })
    $backendUpdateStatus.set({ supported: true, behind: 0 })
  })

  afterEach((): void => {
    cleanup()
    $shellChoice.set(null)
  })

  it('shows shared version details and refreshes each remote gateway independently', (): void => {
    const { rerender } = render(<AboutSettings />)

    expect(screen.getByRole('heading', { name: en.updates.appName })).toBeTruthy()
    expect(screen.getByText(en.updates.versionDetailsInstallId)).toBeTruthy()
    expect(screen.getByText(en.updates.latestBody)).toBeTruthy()
    expect(screen.queryByText(en.updates.latestBodyBackend)).toBeNull()
    expect(refreshDesktopVersion).toHaveBeenCalledTimes(1)
    expect(checkBackendUpdates).not.toHaveBeenCalled()

    $connection.set(connection('remote'))
    rerender(<AboutSettings />)

    expect(screen.getByText(en.updates.latestBodyBackend)).toBeTruthy()
    expect(checkBackendUpdates).toHaveBeenCalledTimes(1)
    expect(screen.getAllByRole('link', { name: en.updates.releaseNotes })).toHaveLength(1)

    $connection.set({ ...connection('remote'), baseUrl: 'http://other-gateway:9119' })
    rerender(<AboutSettings />)

    expect(refreshDesktopVersion).toHaveBeenCalledTimes(3)
    expect(checkBackendUpdates).toHaveBeenCalledTimes(2)
  })

  it('hides the Hermes Cloud backend update card and never checks it', (): void => {
    $connection.set({ ...connection('remote'), baseUrl: 'https://lab.agents.nousresearch.com', remoteKind: 'cloud' })
    render(<AboutSettings />)

    expect(screen.getByText(en.updates.latestBody)).toBeTruthy()
    expect(screen.queryByText(en.updates.latestBodyBackend)).toBeNull()
    expect(checkBackendUpdates).not.toHaveBeenCalled()
  })

  it('shows the fixed package channel with no selector', (): void => {
    $desktopVersion.set({ ...$desktopVersion.get()!, channel: 'canary' })
    render(<AboutSettings />)
    expect(screen.getByText(`${en.updates.version('1.2.3')} · ${en.updates.channels.canary}`)).toBeTruthy()
    expect(screen.queryByRole('combobox')).toBeNull()
  })

  it('keeps Classic About’s version details beside this device and the backend', (): void => {
    $desktopVersion.set({
      ...$desktopVersion.get()!,
      backendVersion: '1.2.4',
      clientVersion: '1.2.3+7.gabcdef12',
      commit: 'abcdef1234567890'
    })
    render(<AboutSettings />)

    expect(screen.getByRole('heading', { name: en.updates.appName })).toBeTruthy()
    expect(screen.getByText(en.updates.versionDetailsVersion)).toBeTruthy()
    expect(screen.getByText(en.updates.versionDetailsClient)).toBeTruthy()
    expect(screen.getByText(en.updates.versionDetailsBackend)).toBeTruthy()
    // The redesign's participant labels never leak into Classic.
    expect(screen.queryByText(settingsPagesCopy('en').about.app)).toBeNull()
  })

  it('lets a source checkout pick its channel and confirms the move to stable releases', async (): Promise<void> => {
    const about = en.settings.about.channel
    const source = { supported: true, behind: 0, mechanism: 'posix-handoff', channelSelectable: true } as const
    // The save resolves only when released, so the in-flight paint is observable.
    let release!: () => void
    vi.mocked(setUpdateChannel).mockImplementationOnce(
      () => new Promise(resolve => (release = () => resolve({ ...source, channel: 'stable' })))
    )
    $updateStatus.set({ ...source, branch: 'main' })
    render(<AboutSettings />)
    expect(screen.getByRole('button', { name: about.main }).getAttribute('aria-pressed')).toBe('true')

    fireEvent.click(screen.getByRole('button', { name: about.stable }))
    await waitFor((): void => {
      expect($confirmRequest.get()?.title).toBe(about.stableConfirmTitle)
    })
    expect(setUpdateChannel).not.toHaveBeenCalled()
    settleConfirm(true)
    await waitFor((): void => {
      expect(setUpdateChannel).toHaveBeenCalledWith('stable')
    })
    // The confirmed choice shows while the save + check is still running.
    expect(screen.getByRole('button', { name: about.stable }).getAttribute('aria-pressed')).toBe('true')
    release()

    // Back to every commit is never older code, so it needs no confirmation.
    $updateStatus.set({ ...source, channel: 'stable' })
    await waitFor((): void => {
      expect(screen.getByRole('button', { name: about.stable }).getAttribute('aria-pressed')).toBe('true')
    })
    fireEvent.click(screen.getByRole('button', { name: en.updates.channels.canary }))
    await waitFor((): void => {
      expect(setUpdateChannel).toHaveBeenCalledWith('canary')
    })
    expect($confirmRequest.get()).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: about.main }))
    await waitFor((): void => {
      expect(setUpdateChannel).toHaveBeenCalledWith('main')
    })
    expect($confirmRequest.get()).toBeNull()

    // An older source runtime cannot save a channel.
    $updateStatus.set({ ...source, channel: 'stable', channelSelectable: undefined })
    await waitFor((): void => {
      expect(screen.queryByText(about.title)).toBeNull()
    })

    // A packaged build renders its baked channel read-only with a side-by-side download link.
    $updateStatus.set({ ...source, mechanism: 'electron-updater', channel: 'stable' })
    await waitFor((): void => {
      expect(screen.getByText(about.title)).toBeTruthy()
    })
    expect(screen.getByText(en.updates.channels.stable)).toBeTruthy()
    expect(screen.queryByRole('button', { name: about.stable })).toBeNull()
    expect(screen.queryByRole('button', { name: about.main })).toBeNull()
    expect(screen.getByRole('link', { name: about.downloadCanary }).getAttribute('href')).toBe(
      'https://hermes-assets.nousresearch.com/releases/canary/index.html'
    )
  })

  it('shows read-only packaged channel and side-by-side links across standalone Stable, Store, Canary, and custom builds', (): void => {
    const about = en.settings.about.channel
    const openExternal = vi.fn<(url: string) => Promise<void>>().mockResolvedValue(undefined)
    vi.stubGlobal('hermesDesktop', { openExternal })

    try {
      $desktopVersion.set({
        ...$desktopVersion.get()!,
        payload: 'bundled',
        updateMechanism: 'app-installer',
        channel: 'stable'
      })
      $updateStatus.set({ supported: true, mechanism: 'app-installer', updateAvailable: false })
      const { rerender } = render(<AboutSettings />)

      expect(screen.getByText(about.title)).toBeTruthy()
      expect(screen.getByText(en.updates.channels.stable)).toBeTruthy()
      expect(screen.getByText(about.packagedStableDescription)).toBeTruthy()
      const canaryLink = screen.getByRole('link', { name: about.downloadCanary })
      expect(canaryLink.getAttribute('href')).toBe('https://hermes-assets.nousresearch.com/releases/canary/index.html')
      fireEvent.click(canaryLink)
      expect(openExternal).toHaveBeenCalledWith('https://hermes-assets.nousresearch.com/releases/canary/index.html')

      $desktopVersion.set({
        ...$desktopVersion.get()!,
        payload: 'bundled',
        updateMechanism: 'microsoft-store',
        channel: 'stable'
      })
      $updateStatus.set({ supported: true, mechanism: 'microsoft-store', updateAvailable: false })
      rerender(<AboutSettings />)

      expect(screen.getByText(en.updates.channels.stable)).toBeTruthy()
      expect(screen.getByText(about.packagedStoreDescription)).toBeTruthy()
      expect(screen.queryByRole('link', { name: about.downloadCanary })).toBeNull()
      const storeCanaryLink = screen.getByRole('link', { name: about.aboutCanary })
      expect(storeCanaryLink.getAttribute('href')).toBe(
        'https://hermesagent.com/docs/getting-started/updating#canary-nightly-builds'
      )
      fireEvent.click(storeCanaryLink)
      expect(openExternal).toHaveBeenCalledWith(
        'https://hermesagent.com/docs/getting-started/updating#canary-nightly-builds'
      )

      $desktopVersion.set({
        ...$desktopVersion.get()!,
        payload: 'bundled',
        updateMechanism: 'app-installer',
        channel: 'canary'
      })
      $updateStatus.set({ supported: true, mechanism: 'app-installer', updateAvailable: false })
      rerender(<AboutSettings />)

      expect(screen.getByText(en.updates.channels.canary)).toBeTruthy()
      expect(screen.getByText(about.packagedCanaryDescription)).toBeTruthy()
      const stableLink = screen.getByRole('link', { name: about.downloadStable })
      expect(stableLink.getAttribute('href')).toBe('https://hermesagent.com/')
      fireEvent.click(stableLink)
      expect(openExternal).toHaveBeenCalledWith('https://hermesagent.com/')

      $desktopVersion.set({
        ...$desktopVersion.get()!,
        payload: 'bundled',
        updateMechanism: 'electron-updater',
        channel: 'beta'
      })
      $updateStatus.set({ supported: true, mechanism: 'electron-updater', channel: 'beta' })
      rerender(<AboutSettings />)

      expect(screen.getByText('beta')).toBeTruthy()
      expect(screen.getByText(about.packagedChannelDescription('beta'))).toBeTruthy()
      const customStableLink = screen.getByRole('link', { name: about.downloadStable })
      expect(customStableLink.getAttribute('href')).toBe('https://hermesagent.com/')
      fireEvent.click(customStableLink)
      expect(openExternal).toHaveBeenLastCalledWith('https://hermesagent.com/')
      expect(setUpdateChannel).not.toHaveBeenCalled()
    } finally {
      vi.unstubAllGlobals()
    }
  })

  it('a commit client refuses updates without hiding an unrelated backend update', (): void => {
    const message: string = "This build doesn't get updates. Ask the developer who gave it to you for a new build."
    $connection.set(connection('remote'))
    $desktopVersion.set({ ...$desktopVersion.get()!, source: 'commit-build' })
    $updateStatus.set({ supported: false, mechanism: 'external', reason: 'commit-build', message })
    $backendUpdateStatus.set({ supported: true, behind: 3 })
    render(<AboutSettings />)
    expect(screen.getByText(message)).toBeTruthy()
    expect(screen.getAllByRole('button', { name: en.updates.checkNow })).toHaveLength(1)
    fireEvent.click(screen.getByRole('button', { name: en.updates.updateNow }))
    expect(startActiveUpdate).toHaveBeenCalledWith('backend')
  })

  it('forces a fresh check only for the card the user checks', async (): Promise<void> => {
    $connection.set(connection('remote'))
    render(<AboutSettings />)
    vi.mocked(checkBackendUpdates).mockClear()

    const buttons = screen.getAllByRole('button', { name: en.updates.checkNow })
    fireEvent.click(buttons[0])
    await waitFor((): void => {
      expect(checkUpdates).toHaveBeenCalledWith({ force: true })
    })
    expect(checkBackendUpdates).not.toHaveBeenCalled()

    fireEvent.click(buttons[1])
    await waitFor((): void => {
      expect(checkBackendUpdates).toHaveBeenCalledWith({ force: true })
    })
    expect(checkUpdates).toHaveBeenCalledTimes(1)
  })

  it('shows the backend update track in Classic About when up to date and falls back on older backends', (): void => {
    $connection.set(connection('remote'))
    $backendUpdateStatus.set({
      supported: true,
      behind: 0,
      currentVersion: '0.23.6+5',
      channel: 'stable',
      sourceVersion: '0.23.6',
      aheadOfRelease: true
    })
    const { rerender } = render(<AboutSettings />)

    expect(screen.getByText('The backend is ahead of the latest release (Stable v0.23.6).')).toBeTruthy()

    $backendUpdateStatus.set({ supported: true, behind: 0, currentVersion: '0.23.6+5', branch: 'main' })
    rerender(<AboutSettings />)
    expect(screen.getByText('The backend is running the latest version (main).')).toBeTruthy()

    $backendUpdateStatus.set({ supported: true, behind: 0 })
    rerender(<AboutSettings />)
    expect(screen.getByText(en.updates.latestBodyBackend)).toBeTruthy()
  })

  describe('in the redesign', (): void => {
    const pages = settingsPagesCopy('en')

    beforeEach((): void => {
      $shellChoice.set(true)
    })

    afterEach((): void => {
      $shellChoice.set(null)
    })

    it('folds each target into a Version row: the app opens What’s new, the gateway checks itself', async () => {
      $connection.set(connection('remote'))
      render(<AboutSettings />)

      expect(screen.getByRole('heading', { name: pages.version })).toBeTruthy()
      fireEvent.click(screen.getByRole('button', { name: pages.about.whatsNew }))
      expect(openUpdateOverlayFor).toHaveBeenCalledWith('client')

      // A remote gateway carries the only re-check; the app row leaves it to that row.
      const checks = screen.getAllByRole('button', { name: pages.about.checkForUpdates })
      expect(checks).toHaveLength(1)
      fireEvent.click(checks[0])
      await waitFor((): void => {
        expect(checkBackendUpdates).toHaveBeenCalledWith({ force: true })
      })
      expect(checkUpdates).not.toHaveBeenCalled()
    })

    it('keeps the window’s own machine on its live row (with its own check) beside the other saved machines', () => {
      $connection.set({ ...connection('remote'), connectionId: 'homelab' })
      $connectionsRegistry.set({
        connections: [
          { id: 'local', kind: 'local', label: 'This device', tokenPreview: null, tokenSet: false },
          {
            id: 'homelab',
            kind: 'remote',
            label: 'Homelab',
            tokenPreview: null,
            tokenSet: true,
            url: 'http://homelab:9119'
          }
        ],
        primary: 'local',
        version: 2
      } as never)
      render(<AboutSettings />)

      expect(screen.getAllByRole('button', { name: pages.about.checkForUpdates })).toHaveLength(1)
      const others = screen.getByRole('heading', { name: 'Machines' }).closest('section')!
      expect(within(others).getByText('This device')).toBeTruthy()
      expect(within(others).queryByText('Homelab')).toBeNull()
      // The window's own row says which machine it is.
      expect(screen.getByText('Homelab')).toBeTruthy()
      expect(screen.queryByText(pages.about.connectedMachine)).toBeNull()
      $connectionsRegistry.set(null)
    })

    it('keeps a Hermes Cloud window’s own machine in the Machines list, since no Version row stands for it', () => {
      $connection.set({
        ...connection('remote'),
        baseUrl: 'https://lab.agents.nousresearch.com',
        connectionId: 'lab',
        remoteKind: 'cloud'
      })
      $connectionsRegistry.set({
        connections: [
          { id: 'local', kind: 'local', label: 'This device', tokenPreview: null, tokenSet: false },
          {
            id: 'lab',
            kind: 'cloud',
            label: 'Lab',
            tokenPreview: null,
            tokenSet: true,
            url: 'https://lab.agents.nousresearch.com'
          }
        ],
        primary: 'local',
        version: 2
      } as never)
      render(<AboutSettings />)

      const machines = screen.getByRole('heading', { name: 'Machines' }).closest('section')!
      expect(within(machines).getByText('Lab')).toBeTruthy()
      $connectionsRegistry.set(null)
    })

    it('surfaces backend version and track in the redesign Machine row without misreporting target release as installed version', (): void => {
      $connection.set(connection('remote'))
      $backendUpdateStatus.set({
        supported: true,
        behind: 0,
        currentVersion: '0.23.6+5.gabcdef12',
        channel: 'stable',
        sourceVersion: '0.23.6',
        aheadOfRelease: true
      })
      const { rerender } = render(<AboutSettings />)

      expect(
        screen.getByText('v0.23.6+5 · The backend is ahead of the latest release (Stable v0.23.6) · Last checked never')
      ).toBeTruthy()

      $backendUpdateStatus.set({
        supported: true,
        behind: 0,
        currentVersion: '0.24.0',
        channel: 'canary',
        sourceVersion: '0.24.0',
        aheadOfRelease: false
      })
      rerender(<AboutSettings />)
      expect(
        screen.getByText('v0.24.0 · The backend is running the latest version (Canary v0.24.0) · Last checked never')
      ).toBeTruthy()

      $backendUpdateStatus.set({ supported: true, behind: 0 })
      rerender(<AboutSettings />)
      expect(screen.getByText('The backend is running the latest version · Last checked never')).toBeTruthy()
    })

    it('names the desktop app and does not repeat the local agent’s identical release', (): void => {
      $desktopVersion.set({
        ...$desktopVersion.get()!,
        appVersion: '0.22.0',
        backendVersion: '0.22.0+19.gabcdef12',
        clientVersion: '0.22.0+19.gabcdef12',
        commit: 'abcdef1234567890'
      })
      render(<AboutSettings />)

      expect(screen.getByText(pages.about.app)).toBeTruthy()
      expect(screen.queryByText(pages.about.agentThisComputer)).toBeNull()
      expect(screen.queryByText(pages.about.connectedMachine)).toBeNull()
      // One labelled release, not the same number repeated as Version / This device / Connected backend.
      expect(screen.getAllByText(/^Version 0\.22\.0/)).toHaveLength(1)
      expect(screen.queryByText('v0.22.0')).toBeNull()

      // Build provenance stays under Advanced without a second copy of the version.
      const details = screen.getByText(en.updates.versionDetailsCommit).closest('dl')!
      expect(within(details).queryByText(en.updates.versionDetailsVersion)).toBeNull()
      expect(within(details).queryByText(en.updates.versionDetailsClient)).toBeNull()
      expect(within(details).queryByText(en.updates.versionDetailsBackend)).toBeNull()
    })

    it('names this computer’s Hermes agent when it runs a different build from the app', (): void => {
      $desktopVersion.set({ ...$desktopVersion.get()!, appVersion: '0.22.0', backendVersion: '0.25.0' })
      render(<AboutSettings />)

      expect(screen.getByText(pages.about.app)).toBeTruthy()
      expect(screen.getByText(pages.about.agentThisComputer)).toBeTruthy()
      expect(screen.getByText(en.updates.version('0.25.0'))).toBeTruthy()
      expect(screen.getByText(/^Version 0\.22\.0/)).toBeTruthy()
      expect(screen.queryByText(pages.about.connectedMachine)).toBeNull()
    })

    it('names the connected machine instead of a local agent when the gateway is remote', (): void => {
      $connection.set(connection('remote'))
      $desktopVersion.set({ ...$desktopVersion.get()!, appVersion: '0.22.0', backendVersion: '0.25.0' })
      $backendUpdateStatus.set({ supported: true, behind: 0, currentVersion: '0.70.0' })
      render(<AboutSettings />)

      expect(screen.getByText(pages.about.app)).toBeTruthy()
      expect(screen.getByText(pages.about.connectedMachine)).toBeTruthy()
      expect(screen.queryByText(pages.about.agentThisComputer)).toBeNull()
      expect(screen.getByText(/^Version 0\.22\.0/)).toBeTruthy()
      expect(screen.getByText(/^v0\.70\.0/)).toBeTruthy()
    })

    it('does not label a Cloud-owned remote backend as this computer', (): void => {
      $connection.set({
        ...connection('remote'),
        baseUrl: 'https://lab.agents.nousresearch.com',
        remoteKind: 'cloud'
      })
      $desktopVersion.set({ ...$desktopVersion.get()!, appVersion: '0.22.0', backendVersion: '0.70.0' })
      render(<AboutSettings />)

      expect(screen.getByText(pages.about.app)).toBeTruthy()
      expect(screen.queryByText(pages.about.agentThisComputer)).toBeNull()
      expect(screen.queryByText(pages.about.connectedMachine)).toBeNull()
      expect(screen.queryByText(/^Version 0\.70\.0/)).toBeNull()
    })

    it('hides the Advanced disclosure when the description would have no build rows', (): void => {
      const bare: DesktopVersionInfo = {
        appVersion: '1.2.3',
        electronVersion: '40',
        nodeVersion: '26',
        platform: 'linux',
        hermesRoot: '/test/hermes'
      }
      $desktopVersion.set(bare)
      const { rerender } = render(<AboutSettings />)

      expect(screen.queryByText(en.settings.sections.advanced)).toBeNull()

      $desktopVersion.set({ ...bare, commit: 'abcdef1234567890' })
      rerender(<AboutSettings />)
      expect(screen.getByText(en.settings.sections.advanced)).toBeTruthy()
      expect(screen.getByText(en.updates.versionDetailsCommit)).toBeTruthy()

      // A channel row alone also keeps the disclosure.
      $desktopVersion.set(bare)
      $updateStatus.set({ supported: true, behind: 0, mechanism: 'posix-handoff', branch: 'main' })
      rerender(<AboutSettings />)
      expect(screen.getByText(en.settings.sections.advanced)).toBeTruthy()
      expect(screen.getByText(en.settings.about.channel.detailsLabel)).toBeTruthy()
    })

    it('skips the unknown backend sentinel and names the local agent from the client version', (): void => {
      $desktopVersion.set({
        ...$desktopVersion.get()!,
        appVersion: '0.22.0',
        backendVersion: 'unknown',
        clientVersion: '0.25.0'
      })
      const { rerender } = render(<AboutSettings />)

      expect(screen.getByText(pages.about.agentThisComputer)).toBeTruthy()
      expect(screen.getByText(en.updates.version('0.25.0'))).toBeTruthy()
      expect(screen.queryByText(en.updates.version('unknown'))).toBeNull()

      // Neither side answered: no row rather than a "Version unknown" row.
      $desktopVersion.set({ ...$desktopVersion.get()!, clientVersion: 'unknown' })
      rerender(<AboutSettings />)
      expect(screen.queryByText(pages.about.agentThisComputer)).toBeNull()
    })

    it('falls back to the reported backend version when the update check has none', (): void => {
      $connection.set(connection('remote'))
      $desktopVersion.set({ ...$desktopVersion.get()!, appVersion: '0.22.0', backendVersion: '0.25.0+4.gabcdef12' })
      // The check wins while it names a version…
      $backendUpdateStatus.set({ supported: true, behind: 0, currentVersion: '0.23.6+5.gabcdef12' })
      const { rerender } = render(<AboutSettings />)

      expect(screen.getByText(/^v0\.23\.6\+5/)).toBeTruthy()

      // …and a failed or older backend check still names the version the install reported.
      $backendUpdateStatus.set({ supported: true, behind: 0 })
      rerender(<AboutSettings />)
      expect(screen.getByText(/^v0\.25\.0\+4/)).toBeTruthy()

      $backendUpdateStatus.set(null)
      rerender(<AboutSettings />)
      expect(screen.getByText(/^v0\.25\.0\+4/)).toBeTruthy()
    })

    it('offers Update now on the row whose target has one waiting', (): void => {
      $updateStatus.set({ supported: true, behind: 2 })
      render(<AboutSettings />)

      fireEvent.click(screen.getByRole('button', { name: en.updates.updateNow }))
      expect(startActiveUpdate).toHaveBeenCalledWith('client')
    })

    it('flips the action to Restart to update when pre-staged and shows the background-prepare toggle when supported', (): void => {
      $prestageUpdates.set({ enabled: true, supported: true })
      $updateStatus.set({
        supported: true,
        updateAvailable: true,
        preparedVersion: '0.24.0',
        prestageStatus: 'ready',
        prestageSupported: true
      })
      render(<AboutSettings />)

      expect(refreshPrestagePreference).toHaveBeenCalled()
      fireEvent.click(screen.getByRole('button', { name: en.updates.restartToUpdate }))
      expect(startActiveUpdate).toHaveBeenCalledWith('client')

      const toggle = screen.getByRole('switch', { name: en.settings.about.prestageTitle })
      fireEvent.click(toggle)
      expect(setPrestagePreference).toHaveBeenCalledWith(false)
    })

    it('surfaces an error notification and re-reads preference when saving the pre-stage toggle fails', async (): Promise<void> => {
      $prestageUpdates.set({ enabled: true, supported: true })
      const diskError = new Error('EACCES: read-only updates.json')
      vi.mocked(setPrestagePreference).mockRejectedValueOnce(diskError)
      render(<AboutSettings />)
      vi.mocked(refreshPrestagePreference).mockClear()

      fireEvent.click(screen.getByRole('switch', { name: en.settings.about.prestageTitle }))

      await waitFor((): void => {
        expect(notifyError).toHaveBeenCalledWith(diskError, en.settings.about.prestageFailed)
        expect(refreshPrestagePreference).toHaveBeenCalledTimes(1)
      })
    })

    it('renders the read-only packaged channel row with side-by-side links in the Version card', (): void => {
      const about = en.settings.about.channel
      $desktopVersion.set({
        ...$desktopVersion.get()!,
        payload: 'bundled',
        updateMechanism: 'electron-updater',
        channel: 'stable'
      })
      $updateStatus.set({ supported: true, mechanism: 'electron-updater', channel: 'stable' })
      const { rerender } = render(<AboutSettings />)

      expect(screen.getByText(about.title)).toBeTruthy()
      expect(screen.getByText(en.updates.channels.stable)).toBeTruthy()
      expect(screen.getByText(about.packagedStableDescription)).toBeTruthy()
      expect(screen.getByRole('link', { name: about.downloadCanary }).getAttribute('href')).toBe(
        'https://hermes-assets.nousresearch.com/releases/canary/index.html'
      )

      $desktopVersion.set({
        ...$desktopVersion.get()!,
        payload: 'bundled',
        updateMechanism: 'microsoft-store',
        channel: 'stable'
      })
      $updateStatus.set({ supported: true, mechanism: 'microsoft-store' })
      rerender(<AboutSettings />)

      expect(screen.getByText(about.packagedStoreDescription)).toBeTruthy()
      expect(screen.queryByRole('link', { name: about.downloadCanary })).toBeNull()
      expect(screen.getByRole('link', { name: about.aboutCanary }).getAttribute('href')).toBe(
        'https://hermesagent.com/docs/getting-started/updating#canary-nightly-builds'
      )

      $desktopVersion.set({
        ...$desktopVersion.get()!,
        payload: 'bundled',
        updateMechanism: 'electron-updater',
        channel: 'canary'
      })
      $updateStatus.set({ supported: true, mechanism: 'electron-updater', channel: 'canary' })
      rerender(<AboutSettings />)

      expect(screen.getByText(en.updates.channels.canary)).toBeTruthy()
      expect(screen.getByText(about.packagedCanaryDescription)).toBeTruthy()
      expect(screen.getByRole('link', { name: about.downloadStable }).getAttribute('href')).toBe(
        'https://hermesagent.com/'
      )

      $desktopVersion.set({
        ...$desktopVersion.get()!,
        payload: 'bundled',
        updateMechanism: 'electron-updater',
        channel: 'beta'
      })
      $updateStatus.set({ supported: true, mechanism: 'electron-updater', channel: 'beta' })
      rerender(<AboutSettings />)

      expect(screen.getByText('beta')).toBeTruthy()
      expect(screen.getByText(about.packagedChannelDescription('beta'))).toBeTruthy()
      expect(screen.getByRole('link', { name: about.downloadStable }).getAttribute('href')).toBe(
        'https://hermesagent.com/'
      )

      $desktopVersion.set({
        ...$desktopVersion.get()!,
        payload: 'bundled',
        source: 'commit-build',
        updateMechanism: 'external',
        channel: null
      })
      $updateStatus.set({ supported: false, mechanism: 'external', reason: 'commit-build' })
      rerender(<AboutSettings />)

      expect(screen.queryByText(about.title)).toBeNull()
    })

    it('lets Webapp users switch a remote source host between Stable, Canary, and Every commit', async (): Promise<void> => {
      const about = en.settings.about.channel
      setApiRequestConnection('box-a')
      setApiRequestProfile('work')
      $connection.set({ ...connection('remote'), connectionId: 'box-a' })
      $desktopVersion.set({ ...$desktopVersion.get()!, platform: 'browser', backendVersion: '1.2.3' })
      $updateStatus.set({ supported: false, reason: 'browser-hosted' })
      $backendUpdateStatus.set({ supported: true, behind: 0, branch: 'main', channelSelectable: true })

      try {
        render(<AboutSettings />)

        expect(screen.getByText(about.title)).toBeTruthy()
        expect(screen.getByRole('button', { name: about.main }).getAttribute('aria-pressed')).toBe('true')

        // Switching to Canary saves immediately without a downgrade confirm dialog.
        fireEvent.click(screen.getByRole('button', { name: en.updates.channels.canary }))
        await waitFor((): void => {
          expect(setBackendUpdateChannel).toHaveBeenCalledWith('canary', { connectionId: 'box-a', profile: 'work' })
        })
        expect($confirmRequest.get()).toBeNull()
        expect(setUpdateChannel).not.toHaveBeenCalled()

        // Moving to Stable releases asks for confirmation first.
        $backendUpdateStatus.set({ supported: true, behind: 0, channel: 'canary', channelSelectable: true })
        await waitFor((): void => {
          expect(screen.getByRole('button', { name: en.updates.channels.canary }).getAttribute('aria-pressed')).toBe(
            'true'
          )
        })
        fireEvent.click(screen.getByRole('button', { name: about.stable }))
        await waitFor((): void => {
          expect($confirmRequest.get()?.title).toBe(about.stableConfirmTitle)
        })
        settleConfirm(true)
        await waitFor((): void => {
          expect(setBackendUpdateChannel).toHaveBeenCalledWith('stable', { connectionId: 'box-a', profile: 'work' })
        })

        // Older backends omitting channelSelectable hide the selector cleanly.
        $backendUpdateStatus.set({ supported: true, behind: 0, channel: 'canary', channelSelectable: undefined })
        await waitFor((): void => {
          expect(screen.queryByText(about.title)).toBeNull()
        })
      } finally {
        setApiRequestConnection(null)
        setApiRequestProfile(null)
      }
    })

    it('cancels a pending Stable switch if the active machine changes while the confirm dialog is open', async (): Promise<void> => {
      const about = en.settings.about.channel
      setApiRequestConnection('box-a')
      setApiRequestProfile(null)
      $connection.set({ ...connection('remote'), connectionId: 'box-a', baseUrl: 'http://box-a:9119' })
      $desktopVersion.set({ ...$desktopVersion.get()!, platform: 'browser', backendVersion: '1.2.3' })
      $updateStatus.set({ supported: false, reason: 'browser-hosted' })
      $backendUpdateStatus.set({ supported: true, behind: 0, channel: 'canary', channelSelectable: true })

      try {
        render(<AboutSettings />)

        fireEvent.click(screen.getByRole('button', { name: about.stable }))
        await waitFor((): void => {
          expect($confirmRequest.get()?.title).toBe(about.stableConfirmTitle)
        })

        // Switch to another remote machine before confirming the dialog.
        setApiRequestConnection('box-b')
        $connection.set({ ...connection('remote'), connectionId: 'box-b', baseUrl: 'http://box-b:9119' })
        settleConfirm(true)

        await waitFor((): void => {
          expect($confirmRequest.get()).toBeNull()
        })
        expect(setBackendUpdateChannel).not.toHaveBeenCalled()
      } finally {
        setApiRequestConnection(null)
        setApiRequestProfile(null)
      }
    })

    it('distinguishes a packaged Desktop channel from a connected remote source machine channel', (): void => {
      const about = en.settings.about.channel
      $connection.set(connection('remote'))
      $desktopVersion.set({
        ...$desktopVersion.get()!,
        commit: 'd233b6d7a9c5b79288e48dfb3b29e2ead106ac73',
        payload: 'bundled',
        updateMechanism: 'electron-updater',
        channel: 'stable'
      })
      $updateStatus.set({ supported: true, mechanism: 'electron-updater', channel: 'stable' })
      $backendUpdateStatus.set({ supported: true, behind: 0, channel: 'canary', channelSelectable: true })

      render(
        <I18nProvider>
          <AboutSettings />
        </I18nProvider>
      )

      // Client keeps read-only packaged channel row; remote machine gets its own interactive selector.
      expect(screen.getByText(about.title)).toBeTruthy()
      expect(screen.getByRole('link', { name: about.downloadCanary })).toBeTruthy()
      expect(screen.getByText('Machine update channel')).toBeTruthy()
      expect(screen.getByRole('button', { name: en.updates.channels.canary }).getAttribute('aria-pressed')).toBe('true')

      // Advanced build details describe the local packaged Desktop only — never mix the remote host's channel in.
      expect(screen.getByText('d233b6d7a9c5b7')).toBeTruthy()
      expect(screen.queryByText(about.detailsLabel)).toBeNull()
    })
  })
})
