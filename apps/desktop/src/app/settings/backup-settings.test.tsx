import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { createProfile, deleteProfile } from '@/api/profiles'
import type { DesktopCloudAgent, DesktopCloudDiscoverResult } from '@/global'
import type * as AgentTransfer from '@/lib/agent-transfer'
import { RestoreUnknown, type TransferOptions } from '@/lib/agent-transfer'
import { discoverCloudAgents, transferRequest } from '@/lib/hermes-cloud-agents'
import {
  $agentTransfers,
  dismissTransfer,
  retryTransfer,
  startTransfer as runTransfer,
  transferKey,
  TransferSourceChanged,
  undoAgentTransfer
} from '@/store/agent-transfer'
import type * as Connections from '@/store/connections'
import { $settingsScopeOverride } from '@/store/settings-scope'
import { $shellChoice } from '@/store/shell-variant'

import { BackupSettings } from './backup-settings'

const connection = atom<null | string>(null)

vi.mock('@/store/user-device', () => ({ forgetUserDeviceAgent: vi.fn() }))

vi.mock('@/store/connections', async importOriginal => ({
  ...(await importOriginal<typeof Connections>()),
  get $activeConnectionId() {
    return connection
  }
}))

const AGENT: DesktopCloudAgent = {
  dashboardGatewayState: 'active',
  dashboardUrl: 'https://agent-1.cloud.example',
  id: 'agent-1',
  name: 'Agent One',
  status: 'running'
}

const mocks = vi.hoisted(() => ({
  backup: vi.fn(),
  cloudStatus: vi.fn(),
  configFile: true,
  connectCloudAgent: vi.fn(async () => 'cloud-conn'),
  pending: false,
  signedIn: true,
  transferAgent: vi.fn(),
  undoTransfer: vi.fn(async () => undefined)
}))

vi.mock('../hooks/use-host-support', () => ({
  useHostSupport: () => ({ configFile: mocks.configFile, pending: mocks.pending, realBrowserProfile: true })
}))

vi.mock('@/lib/hermes-cloud-agents', () => ({
  backup: mocks.backup,
  cloudLogin: vi.fn(),
  cloudStatus: async () => {
    mocks.cloudStatus()

    return { portalBaseUrl: '', signedIn: mocks.signedIn }
  },
  connectCloudAgent: mocks.connectCloudAgent,
  discoverCloudAgents: vi.fn(async () => ({ agents: [AGENT], needsOrgSelection: false, org: null, orgs: [] })),
  PORTAL_AGENTS_URL: 'https://portal.example/agents',
  transferAvailable: () => true,
  transferRequest: vi.fn()
}))

vi.mock('@/lib/agent-transfer', async importOriginal => ({
  ...(await importOriginal<typeof AgentTransfer>()),
  transferAgent: mocks.transferAgent,
  undoTransfer: mocks.undoTransfer
}))

afterEach(() => {
  cleanup()
  $agentTransfers.set({})
  connection.set(null)
  $settingsScopeOverride.set(null)
  vi.mocked(discoverCloudAgents).mockReset()
  mocks.transferAgent.mockReset()
  mocks.undoTransfer.mockClear()
  mocks.signedIn = true
  mocks.configFile = true
  mocks.pending = false
  mocks.cloudStatus.mockReset()
  mocks.connectCloudAgent.mockClear()
  mocks.backup.mockReset()
  $shellChoice.set(null)
  window.document.documentElement.removeAttribute('data-hermes-desktop-host')
})

const renderPage = () =>
  render(
    <MemoryRouter initialEntries={['/settings?tab=backup']}>
      <BackupSettings />
    </MemoryRouter>
  )

async function startTransfer() {
  fireEvent.click(await screen.findByRole('button', { name: /Agent One/ }))
  fireEvent.click(screen.getByRole('checkbox'))
  fireEvent.click(screen.getByRole('button', { name: 'Replace Agent One' }))
}

const team: DesktopCloudDiscoverResult = {
  agents: [AGENT, { ...AGENT, id: 'two', name: 'Agent Two' }],
  needsOrgSelection: false,
  org: { id: 'org', isPersonal: false, name: 'Team', role: 'OWNER', slug: 'team' }
}

describe('Transfer to Hermes Cloud', () => {
  const source = { connectionId: null, profile: 'default' }
  const other = { connectionId: null, profile: 'work' }

  it.each([0, 1])('checks an orphaned restore without attaching Undo to a reused profile (exit %i)', async exit => {
    const original = window.hermesDesktop
    window.hermesDesktop = {
      api: async () => ({ ok: true }),
      connections: {
        list: async () => ({ connections: [{ id: 'cloud-conn', kind: 'cloud', url: AGENT.dashboardUrl }] })
      }
    } as unknown as Window['hermesDesktop']
    try {
      mocks.transferAgent.mockRejectedValueOnce(new RestoreUnknown('import', 0, '/before.zip', undefined))
      $settingsScopeOverride.set('work')
      const page = renderPage()
      await startTransfer()
      await screen.findByRole('button', { name: 'Check again' })
      page.unmount()
      await deleteProfile('work')
      await createProfile({ name: 'work' })
      const recreated = renderPage()
      fireEvent.click(await screen.findByRole('button', { name: /Agent One/ }))
      vi.mocked(transferRequest).mockResolvedValueOnce({ exit_code: exit, lines: [], running: false })
      fireEvent.click(screen.getByRole('button', { name: 'Check again' }))
      await waitFor(() => expect($agentTransfers.get()).toEqual({}), { timeout: 3000 })
      expect(transferRequest).toHaveBeenCalledTimes(1)
      expect(transferRequest).toHaveBeenCalledWith(
        { connectionId: 'cloud-conn', profile: 'default' },
        expect.objectContaining({
          expectedTransferUrl: `${AGENT.dashboardUrl}/`,
          path: '/api/actions/import/status?lines=40'
        })
      )
      recreated.unmount()
      renderPage()
      await screen.findByRole('button', { name: /Agent One/ })
      expect(screen.queryByRole('button', { name: 'Undo' })).toBeNull()
    } finally {
      window.hermesDesktop = original
      vi.mocked(transferRequest).mockReset()
    }
  })

  it('pauses restore polling when Settings closes and offers Check again on return', async () => {
    mocks.transferAgent.mockImplementationOnce((_request, _source, _target, progress, options) => {
      progress({ phase: 'restore' })
      options.onRestoreAccepted()
      return new Promise((_, reject) =>
        options.polling.addEventListener('abort', () => reject(new RestoreUnknown('import', 0, null, undefined)))
      )
    })
    const page = renderPage()
    await startTransfer()
    await waitFor(() => expect(mocks.transferAgent).toHaveBeenCalled())
    await act(async () => page.unmount())
    renderPage()
    expect(await screen.findByRole('button', { name: 'Check again' })).toBeTruthy()
    expect(screen.getByText('Agent One status: unknown')).toBeTruthy()
    expect(screen.getByText(/stays reserved.*Check again/)).toBeTruthy()
    expect(screen.queryByText('Restoring on Agent One')).toBeNull()
  })

  it('finishes a restore whose backup was still running when Settings closed', async () => {
    const original = window.hermesDesktop
    window.hermesDesktop = {
      api: async () => ({ ok: true }),
      connections: {
        list: async () => ({ connections: [{ id: 'cloud-conn', kind: 'cloud', url: AGENT.dashboardUrl }] })
      }
    } as unknown as Window['hermesDesktop']
    try {
      const actual = await vi.importActual<typeof AgentTransfer>('@/lib/agent-transfer')
      const backupDone = Promise.withResolvers<void>()
      const unmountedRead = vi.fn()
      mocks.transferAgent.mockImplementationOnce(async (_request, _source, target, progress, options) => {
        progress({ phase: 'backup' })
        await backupDone.promise
        progress({ phase: 'restore' })
        options.onRestoreAccepted()
        return actual.pollRestore(unmountedRead, target, 'import', 0, () => undefined, options, null, 10)
      })
      const page = renderPage()
      await startTransfer()
      await waitFor(() => expect(mocks.transferAgent).toHaveBeenCalled())
      await act(async () => page.unmount())
      await act(async () => backupDone.resolve())
      vi.mocked(transferRequest).mockResolvedValueOnce({
        exit_code: 0,
        lines: [],
        running: false,
        undo_archive: '/before.zip'
      })
      renderPage()
      expect(await screen.findByRole('button', { name: 'Undo' }, { timeout: 3000 })).toBeTruthy()
      expect(unmountedRead).not.toHaveBeenCalled()
      expect(transferRequest).toHaveBeenCalledTimes(1)
      expect($agentTransfers.get()[transferKey(source)]?.status.kind).toBe('done')
    } finally {
      window.hermesDesktop = original
      vi.mocked(transferRequest).mockReset()
    }
  })

  it('explains why a changed source needs fresh confirmation on remount', async () => {
    mocks.transferAgent.mockRejectedValueOnce(new TransferSourceChanged())
    const page = renderPage()
    await startTransfer()
    await screen.findByRole('button', { name: 'Start again' })
    page.unmount()
    renderPage()
    expect(screen.getByText(/source address.*confirm/i)).toBeTruthy()
    expect(screen.getAllByText('Start again')).toHaveLength(1)
  })

  it('reserves the same target across sources during connection but lets another target run', async () => {
    const connecting = Promise.withResolvers<string>()
    mocks.connectCloudAgent.mockReturnValueOnce(connecting.promise).mockResolvedValueOnce('other-conn')
    mocks.transferAgent.mockReturnValue(new Promise(() => undefined))
    runTransfer(source, AGENT)
    runTransfer(other, AGENT)
    runTransfer(other, { ...AGENT, id: 'reassigned', dashboardUrl: 'https://AGENT-1.cloud.example///' })
    // The source's route is read first; the other two were refused before that, synchronously.
    await waitFor(() => expect(mocks.connectCloudAgent).toHaveBeenCalledOnce())
    runTransfer(other, { ...AGENT, id: 'two', dashboardUrl: 'https://two.cloud.example' })
    await waitFor(() => expect(mocks.transferAgent).toHaveBeenCalledOnce())
    connecting.resolve('cloud-conn')
    await waitFor(() => expect(mocks.transferAgent).toHaveBeenCalledTimes(2))
    expect(mocks.transferAgent.mock.calls.map(call => call[2].connectionId)).toEqual(['other-conn', 'cloud-conn'])
  })

  it.each([
    ['https://AGENT-1.cloud.example:443/', true],
    ['https://agent-1.cloud.example?x=1', true],
    ['https://agent-1.cloud.example#f', true],
    ['http://agent-1.cloud.example', false],
    ['https://agent-1.cloud.example:8443', false]
  ] as const)('checks Retry and Undo before %s finishes connecting', async (dashboardUrl, busy) => {
    mocks.transferAgent.mockImplementationOnce(async (...args: unknown[]) => {
      ;(args[4] as TransferOptions).onUndoArchive?.('/first.zip')
      throw new Error('restore failed')
    })
    const page = renderPage()
    await startTransfer()
    await screen.findByRole('button', { name: 'Undo' })
    page.unmount()
    mocks.connectCloudAgent.mockReturnValueOnce(new Promise<string>(() => undefined))
    runTransfer(other, { ...AGENT, dashboardUrl, id: 'new' })
    renderPage()
    expect(screen.getByRole('button', { name: 'Retry' })).toHaveProperty('disabled', busy)
    expect(screen.getByRole('button', { name: 'Undo' })).toHaveProperty('disabled', busy)
    expect(Boolean(screen.queryByText('Backing up…'))).toBe(busy)
  })

  it('does not release a newer target reservation when a canceled attempt settles', async () => {
    const old = Promise.withResolvers<AgentTransfer.TransferResult>()
    mocks.transferAgent.mockReturnValueOnce(old.promise).mockReturnValue(new Promise(() => undefined))
    runTransfer(source, AGENT)
    await waitFor(() => expect(mocks.transferAgent).toHaveBeenCalledOnce())
    dismissTransfer($agentTransfers.get()[transferKey(source)])
    runTransfer(source, AGENT)
    await waitFor(() => expect(mocks.transferAgent).toHaveBeenCalledTimes(2))
    old.reject(new Error('late cancellation'))
    await old.promise.catch(() => undefined)
    runTransfer(other, AGENT)
    expect(mocks.connectCloudAgent).toHaveBeenCalledTimes(2)
  })

  it.each([
    { ...AGENT, dashboardUrl: 'https://renamed.cloud.example' },
    { ...AGENT, id: 'reassigned', dashboardUrl: 'https://AGENT-1.cloud.example/' },
    { ...AGENT, id: 'alias', dashboardUrl: 'https://alias.cloud.example' }
  ])('blocks Retry and Undo while $id owns the target and reattaches to the first archive', async agent => {
    const active = Promise.withResolvers<AgentTransfer.TransferResult>()
    mocks.transferAgent
      .mockImplementationOnce(async (...args: unknown[]) => {
        ;(args[4] as TransferOptions).onUndoArchive?.('/first.zip')
        throw new Error('restore failed')
      })
      .mockReturnValueOnce(active.promise)
    const page = renderPage()
    await startTransfer()
    await screen.findByRole('button', { name: 'Undo' })
    page.unmount()
    const recovery = $agentTransfers.get()[transferKey(source)]
    if (agent.id !== 'alias') {
      mocks.connectCloudAgent.mockResolvedValueOnce('new-conn')
    }
    runTransfer(other, agent)
    await waitFor(() => expect(mocks.transferAgent).toHaveBeenCalledTimes(2))
    retryTransfer(recovery)
    await undoAgentTransfer(recovery)
    expect(mocks.transferAgent).toHaveBeenCalledTimes(2)
    expect(mocks.undoTransfer).not.toHaveBeenCalled()
    renderPage()
    expect(screen.getByRole('button', { name: 'Retry' })).toHaveProperty('disabled', true)
    expect(screen.getByRole('button', { name: 'Undo' })).toHaveProperty('disabled', true)
    await act(async () => {
      active.reject(new Error('backup failed'))
    })
    fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
    await screen.findByText('Undone')
    expect(mocks.undoTransfer.mock.calls[0]).toContain('/first.zip')
  })

  it('shows a busy target during Undo, then allows replacement when Undo finishes', async () => {
    const undo = Promise.withResolvers<undefined>()
    mocks.undoTransfer.mockReturnValueOnce(undo.promise)
    mocks.transferAgent.mockResolvedValueOnce({
      gatewayDown: false,
      messagingOff: [],
      routinesPaused: 0,
      undoArchive: '/first.zip'
    })
    runTransfer(other, AGENT)
    await waitFor(() => expect(mocks.transferAgent).toHaveBeenCalledOnce())
    const finished = undoAgentTransfer($agentTransfers.get()[transferKey(other)])
    runTransfer(source, AGENT)
    expect(mocks.connectCloudAgent).toHaveBeenCalledOnce()
    renderPage()
    await startTransfer()
    expect(screen.getByText('Undoing…')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Replace Agent One' })).toHaveProperty('disabled', true)
    await act(async () => {
      undo.resolve(undefined)
      await finished
    })
    expect(screen.getByRole('button', { name: 'Replace Agent One' })).toHaveProperty('disabled', false)
  })

  it('does not start discovery if Settings closes during the sign-in check', async () => {
    const page = renderPage()
    expect(mocks.cloudStatus).toHaveBeenCalledOnce()
    page.unmount()
    await Promise.resolve()
    expect(discoverCloudAgents).not.toHaveBeenCalled()
  })

  it('keeps a completed list on confirmation Cancel without rediscovering offline', async () => {
    vi.mocked(discoverCloudAgents).mockResolvedValueOnce(team).mockRejectedValueOnce(new Error('offline'))
    renderPage()
    fireEvent.click(await screen.findByRole('button', { name: /Agent One/ }))
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    })
    expect(discoverCloudAgents).toHaveBeenCalledOnce()
    expect(screen.getByRole('button', { name: /Agent One/ })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull()
  })

  it.each(['confirmation', 'failed refresh', 'transfer'])(
    'ignores late discovery after canceling %s and picking another agent',
    async stage => {
      const late = Promise.withResolvers<DesktopCloudDiscoverResult>()
      const first = Promise.withResolvers<DesktopCloudDiscoverResult>()
      const discovery = vi.mocked(discoverCloudAgents).mockResolvedValueOnce(team)
      if (stage === 'failed refresh') {
        discovery.mockReturnValueOnce(first.promise)
      }
      discovery.mockReturnValueOnce(late.promise)
      mocks.transferAgent.mockReturnValueOnce(new Promise(() => undefined))
      renderPage()
      await startTransfer()
      if (stage !== 'transfer') {
        fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
        await waitFor(() => expect(discovery).toHaveBeenCalledTimes(2))
        fireEvent.click(screen.getByRole('button', { name: /Agent One/ }))
        if (stage === 'failed refresh') {
          await act(async () => {
            first.reject(new Error('offline'))
          })
          expect(screen.getByRole('button', { name: 'Replace Agent One' })).toBeTruthy()
        }
      }
      fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
      await waitFor(() => expect(discovery).toHaveBeenCalledTimes(stage === 'failed refresh' ? 3 : 2))
      fireEvent.click(await screen.findByRole('button', { name: /Agent Two/ }))
      await act(async () => {
        late.reject(new Error('stale discovery'))
        await late.promise.catch(() => undefined)
      })
      expect(screen.getByRole('button', { name: 'Replace Agent Two' })).toBeTruthy()
      expect(discoverCloudAgents).toHaveBeenLastCalledWith('team')
    }
  )

  it.each([
    ['Cancel', 'before'],
    ['Cancel', 'after'],
    ['Start again', 'before'],
    ['Start again', 'after']
  ])('keeps the refresh from %s when it finishes %s confirmation Cancel', async (action, timing) => {
    const refresh = Promise.withResolvers<DesktopCloudDiscoverResult>()
    const updated = { ...team, agents: [{ ...AGENT, name: 'Updated' }] }
    vi.mocked(discoverCloudAgents)
      .mockResolvedValueOnce(team)
      .mockReturnValueOnce(refresh.promise)
      .mockRejectedValue(new Error('offline'))
    if (action === 'Cancel') {
      mocks.transferAgent.mockReturnValueOnce(new Promise(() => undefined))
    } else {
      mocks.transferAgent.mockResolvedValueOnce({
        gatewayDown: false,
        messagingOff: [],
        routinesPaused: 0,
        undoArchive: '/first.zip'
      })
    }
    renderPage()
    await startTransfer()
    fireEvent.click(await screen.findByRole('button', { name: action }))
    await waitFor(() => expect(discoverCloudAgents).toHaveBeenCalledTimes(2))
    fireEvent.click(screen.getByRole('button', { name: /Agent One/ }))
    const finish = () =>
      act(async () => {
        refresh.resolve(updated)
      })
    if (timing === 'before') {
      await finish()
    }
    expect(screen.getByRole('button', { name: 'Replace Agent One' })).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    if (timing === 'after') {
      await finish()
    }
    expect(await screen.findByRole('button', { name: /Updated/ }, { timeout: 1000 })).toBeTruthy()
    expect(discoverCloudAgents).toHaveBeenCalledTimes(2)
    expect(discoverCloudAgents).toHaveBeenLastCalledWith('team')
  })

  it('ignores a resumed refresh once another transfer has triggered a newer discovery', async () => {
    const old = Promise.withResolvers<DesktopCloudDiscoverResult>()
    vi.mocked(discoverCloudAgents)
      .mockResolvedValueOnce(team)
      .mockReturnValueOnce(old.promise)
      .mockResolvedValueOnce({ ...team, agents: [{ ...AGENT, name: 'Newest' }] })
    mocks.transferAgent.mockReturnValue(new Promise(() => undefined))
    renderPage()
    await startTransfer()
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(discoverCloudAgents).toHaveBeenCalledTimes(2))
    fireEvent.click(screen.getByRole('button', { name: /Agent One/ }))
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    await startTransfer()
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    await screen.findByRole('button', { name: /Newest/ })
    await act(async () => {
      old.resolve(team)
    })
    expect(screen.getByRole('button', { name: /Newest/ })).toBeTruthy()
    expect(discoverCloudAgents).toHaveBeenCalledTimes(3)
  })

  it('keeps the first Undo point when a retry is canceled', async () => {
    mocks.transferAgent
      .mockImplementationOnce(async (...args: unknown[]) => {
        ;(args[4] as TransferOptions).onUndoArchive?.('/first.zip')
        throw new Error('restore failed')
      })
      .mockReturnValueOnce(new Promise(() => undefined))
    renderPage()
    await startTransfer()
    fireEvent.click(await screen.findByRole('button', { name: 'Retry' }))
    await waitFor(() => expect(mocks.transferAgent).toHaveBeenCalledTimes(2))
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
    await screen.findByText('Undone')
    expect(mocks.undoTransfer.mock.calls[0]).toContain('/first.zip')
  })

  it('returns to the list when canceling a retry without a recovery point', async () => {
    mocks.transferAgent
      .mockRejectedValueOnce(new Error('backup failed'))
      .mockReturnValueOnce(new Promise(() => undefined))
    renderPage()
    await startTransfer()
    fireEvent.click(await screen.findByRole('button', { name: 'Retry' }))
    await waitFor(() => expect(mocks.transferAgent).toHaveBeenCalledTimes(2))
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(screen.getByRole('button', { name: /Agent One/ })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull()
  })

  it('offers Cancel on both transfer and Undo failures', async () => {
    mocks.transferAgent.mockImplementationOnce(async (...args: unknown[]) => {
      ;(args[4] as TransferOptions).onUndoArchive?.('/first.zip')
      throw new Error('transfer failed')
    })
    mocks.undoTransfer.mockRejectedValueOnce(new Error('undo failed'))
    renderPage()
    await startTransfer()
    const undo = await screen.findByRole('button', { name: 'Undo' })
    expect(screen.getByRole('button', { name: 'Cancel' })).toBeTruthy()
    fireEvent.click(undo)
    await screen.findByText('undo failed')
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    expect(await screen.findByRole('button', { name: /Agent One/ })).toBeTruthy()
  })

  it('ignores a canceled transfer completing during another agent’s run', async () => {
    const first = Promise.withResolvers<AgentTransfer.TransferResult>()
    vi.mocked(discoverCloudAgents).mockResolvedValue(team)
    mocks.transferAgent.mockReturnValueOnce(first.promise).mockReturnValueOnce(new Promise(() => undefined))
    renderPage()
    await startTransfer()
    await waitFor(() => expect(mocks.transferAgent).toHaveBeenCalledOnce())
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    fireEvent.click(await screen.findByRole('button', { name: /Agent Two/ }))
    fireEvent.click(screen.getByRole('checkbox'))
    fireEvent.click(screen.getByRole('button', { name: 'Replace Agent Two' }))
    await waitFor(() => expect(mocks.transferAgent).toHaveBeenCalledTimes(2))
    await act(async () => {
      first.resolve({ gatewayDown: false, messagingOff: [], routinesPaused: 0, undoArchive: '/first.zip' })
    })
    expect(screen.getByRole('button', { name: 'Cancel' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Undo' })).toBeNull()
  })

  it('retains Undo when the restore fails away from Settings', async () => {
    let fail!: (e: Error) => void
    mocks.transferAgent.mockImplementationOnce((...args: unknown[]) => {
      ;(args[3] as (progress: AgentTransfer.TransferProgress) => void)({ phase: 'restore' })
      ;(args[4] as TransferOptions).onUndoArchive?.('/cloud/first.zip')
      return new Promise((_, reject) => {
        fail = reject
      })
    })
    const page = renderPage()
    await startTransfer()
    await waitFor(() => expect(mocks.transferAgent).toHaveBeenCalledOnce())
    page.unmount()
    const pending = renderPage()
    expect(screen.queryByRole('button', { name: 'Cancel' })).toBeNull()
    pending.unmount()
    fail(new Error('disk full'))
    await Promise.resolve()
    const recovery = renderPage()
    const undo = await screen.findByRole('button', { name: 'Undo' })
    expect(mocks.cloudStatus).toHaveBeenCalledOnce()
    expect(screen.getByText(/disk full/)).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Retry' })).toBeTruthy()
    fireEvent.click(undo)
    await waitFor(() => expect(mocks.undoTransfer.mock.calls[0]).toContain('/cloud/first.zip'))
    await screen.findByText('Undone')
    recovery.unmount()
    renderPage()
    await screen.findByRole('button', { name: /Agent One/ })
  })

  it('retires the old Undo only when another profile replaces the same destination', async () => {
    const result = { gatewayDown: false, messagingOff: [], routinesPaused: 0 }
    mocks.transferAgent
      .mockResolvedValueOnce({ ...result, undoArchive: '/before-1.zip' })
      .mockImplementationOnce(async (_request, _source, _target, _progress, options) => {
        options.onRestoreAccepted()
        return { ...result, undoArchive: '/before-2.zip' }
      })
    const page = renderPage()
    await startTransfer()
    await screen.findByRole('button', { name: 'Undo' })
    page.unmount()
    $settingsScopeOverride.set('work')
    const work = renderPage()
    await startTransfer()
    await screen.findByRole('button', { name: 'Undo' })
    work.unmount()
    $settingsScopeOverride.set(null)
    const original = renderPage()
    expect(screen.queryByRole('button', { name: 'Undo' })).toBeNull()
    original.unmount()
    $settingsScopeOverride.set('work')
    renderPage()
    fireEvent.click(screen.getByRole('button', { name: 'Undo' }))
    await screen.findByText('Undone')
    expect(mocks.undoTransfer.mock.calls[0]).toContain('/before-2.zip')
  })

  it('retires another profile’s failed attempt without an Undo point once a newer restore is accepted', async () => {
    mocks.transferAgent
      .mockRejectedValueOnce(new Error('The backup failed'))
      .mockImplementationOnce(async (_request, _source, _target, _progress, options) => {
        options.onRestoreAccepted()
        return { gatewayDown: false, messagingOff: [], routinesPaused: 0, undoArchive: '/before-2.zip' }
      })
    const page = renderPage()
    await startTransfer()
    await screen.findByRole('button', { name: 'Retry' })
    page.unmount()
    $settingsScopeOverride.set('work')
    const work = renderPage()
    await startTransfer()
    await screen.findByRole('button', { name: 'Undo' })
    work.unmount()
    $settingsScopeOverride.set(null)
    renderPage()
    await screen.findByRole('button', { name: /Agent One/ })
    expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull()
    expect($agentTransfers.get()[transferKey(source)]).toBeUndefined()
  })

  it('lets another profile check a restore whose outcome is unknown without taking it over', async () => {
    const original = window.hermesDesktop
    window.hermesDesktop = {
      api: async () => ({ ok: true }),
      connections: {
        list: async () => ({ connections: [{ id: 'cloud-conn', kind: 'cloud', url: AGENT.dashboardUrl }] })
      }
    } as unknown as Window['hermesDesktop']
    try {
      mocks.transferAgent.mockRejectedValueOnce(new RestoreUnknown('import', 0, '/before.zip', undefined))
      const page = renderPage()
      await startTransfer()
      await screen.findByRole('button', { name: 'Check again' })
      page.unmount()
      $settingsScopeOverride.set('work')
      renderPage()
      fireEvent.click(await screen.findByRole('button', { name: /Agent One/ }))
      vi.mocked(transferRequest).mockResolvedValueOnce({
        exit_code: 0,
        lines: [],
        running: false,
        undo_archive: '/before.zip'
      })
      fireEvent.click(await screen.findByRole('button', { name: 'Check again' }))
      await waitFor(() => expect($agentTransfers.get()[transferKey(source)]?.status.kind).toBe('done'))
      expect(transferRequest).toHaveBeenCalledTimes(1)
      expect($agentTransfers.get()[transferKey(other)]).toBeUndefined()
    } finally {
      window.hermesDesktop = original
      vi.mocked(transferRequest).mockReset()
    }
  })

  it('keeps recovery scoped to the source connection and profile until Start again', async () => {
    mocks.transferAgent.mockResolvedValueOnce({
      gatewayDown: false,
      messagingOff: [],
      routinesPaused: 0,
      undoArchive: '/cloud/first.zip'
    })
    const page = renderPage()
    await startTransfer()
    await screen.findByRole('button', { name: 'Undo' })
    page.unmount()

    for (const [id, profile] of [
      [null, 'work'],
      ['other', null]
    ] as const) {
      connection.set(id)
      $settingsScopeOverride.set(profile)
      const other = renderPage()
      await screen.findByRole('button', { name: /Agent One/ })
      expect(screen.queryByRole('button', { name: 'Undo' })).toBeNull()
      other.unmount()
    }

    connection.set(null)
    const original = renderPage()
    expect(screen.getByRole('button', { name: 'Undo' })).toBeTruthy()
    fireEvent.click(await screen.findByRole('button', { name: 'Start again' }))
    await screen.findByRole('button', { name: /Agent One/ })
    original.unmount()
    renderPage()
    await screen.findByRole('button', { name: /Agent One/ })
    expect(screen.queryByRole('button', { name: 'Undo' })).toBeNull()
  })

  it('keeps uploading away from Settings until explicitly canceled', async () => {
    mocks.transferAgent.mockImplementationOnce((...args: unknown[]) => {
      ;(args[3] as (progress: AgentTransfer.TransferProgress) => void)({ fraction: 0.5, phase: 'upload' })
      return new Promise(() => undefined)
    })
    const page = renderPage()
    await startTransfer()
    await waitFor(() => expect(mocks.transferAgent).toHaveBeenCalledOnce())
    const { signal } = mocks.transferAgent.mock.calls[0][4] as TransferOptions
    page.unmount()
    expect(signal?.aborted).toBe(false)
    renderPage()
    fireEvent.click(await screen.findByRole('button', { name: 'Cancel' }))
    expect(signal?.aborted).toBe(true)
    await screen.findByRole('button', { name: /Agent One/ })
  })

  it('Undo after a retried failed restore puts back the FIRST undo point, not the half-restored one', async () => {
    const { TransferRestoreError } = await vi.importActual<typeof AgentTransfer>('@/lib/agent-transfer')

    for (const archive of ['/cloud/first.zip', '/cloud/half-restored.zip']) {
      mocks.transferAgent.mockImplementationOnce(async (...args: unknown[]) => {
        ;(args[4] as TransferOptions).onUndoArchive?.(archive)

        throw new TransferRestoreError('Error: disk full', archive)
      })
    }

    renderPage()
    await startTransfer()
    await screen.findByText(/may be partly replaced/)
    expect(screen.getByRole('button', { name: 'Undo' })).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    await waitFor(() => expect(mocks.transferAgent).toHaveBeenCalledTimes(2))
    expect(mocks.connectCloudAgent).toHaveBeenCalledOnce()
    fireEvent.click(await screen.findByRole('button', { name: 'Undo' }))

    await waitFor(() => expect(mocks.undoTransfer).toHaveBeenCalledTimes(1))
    expect(mocks.undoTransfer.mock.calls[0]).toEqual(
      expect.arrayContaining([{ connectionId: 'cloud-conn', profile: 'default' }, '/cloud/first.zip'])
    )
  })

  it('offers Cancel while copying but not once the restore was requested', async () => {
    let report: (progress: AgentTransfer.TransferProgress) => void = () => undefined
    mocks.transferAgent.mockImplementationOnce((...args: unknown[]) => {
      report = args[3] as typeof report

      return new Promise(() => undefined)
    })

    renderPage()
    await startTransfer()
    await waitFor(() => expect(mocks.transferAgent).toHaveBeenCalled())

    report({ fraction: 0.9, phase: 'upload' })
    expect(await screen.findByRole('button', { name: 'Cancel' })).toBeTruthy()

    report({ phase: 'restore' })
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Cancel' })).toBeNull())
  })

  it('sends a signed-out Webapp to Settings ▸ Providers instead of a portal window', async () => {
    window.document.documentElement.dataset.hermesDesktopHost = 'browser'
    mocks.signedIn = false

    renderPage()

    expect(await screen.findByText(/Settings ▸ Providers/)).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Open Providers' })).toBeTruthy()
  })
})

describe('Back up this agent', () => {
  it('is off, with the reason, on an agent whose settings live in remote configuration', async () => {
    mocks.configFile = false
    renderPage()

    const button = screen.getByRole('button', { name: 'Back up' })
    expect(button).toHaveProperty('disabled', true)
    expect(screen.getAllByText(/remote configuration/).length).toBe(2) // backup and transfer
    fireEvent.click(button)
    expect(mocks.backup).not.toHaveBeenCalled()
    // The transfer, whose first step is that same backup, never starts its cloud sign-in flow.
    await new Promise(resolve => setTimeout(resolve, 20))
    expect(screen.queryByRole('button', { name: /Agent One/ })).toBeNull()
  })

  it('waits for the machine to say what it supports before offering Back up or Transfer', async () => {
    mocks.pending = true
    renderPage()

    expect(screen.getByRole('button', { name: 'Back up' })).toHaveProperty('disabled', true)
    await new Promise(resolve => setTimeout(resolve, 20))
    expect(mocks.cloudStatus).not.toHaveBeenCalled()
    expect(screen.queryByRole('button', { name: /Agent One/ })).toBeNull()
  })

  it('stays available on a machine with a config file', () => {
    renderPage()

    expect(screen.getByRole('button', { name: 'Back up' })).toHaveProperty('disabled', false)
    expect(screen.queryByText(/remote configuration/)).toBeNull()
  })
})

describe('Portal shell layout & functionality', () => {
  it('renders Backup and Transfer inside Portal settings cards and runs backup + transfer end-to-end', async () => {
    $shellChoice.set(true)
    mocks.backup.mockResolvedValueOnce({ archive: '/tmp/backup.tar.gz', saved: true })
    mocks.transferAgent.mockResolvedValueOnce({
      gatewayDown: false,
      messagingOff: [],
      routinesPaused: 0,
      undoArchive: '/tmp/undo.tar.gz'
    })

    const { container } = renderPage()

    expect(container.querySelectorAll('.global-settings-card')).toHaveLength(2)

    fireEvent.click(screen.getByRole('button', { name: 'Back up' }))
    await waitFor(() => expect(mocks.backup).toHaveBeenCalledTimes(1))
    expect(await screen.findByText('Saved.')).toBeTruthy()

    const agentRow = await screen.findByRole('button', { name: /Agent One/ })
    expect(agentRow.classList.contains('portal-row-bleed-hover')).toBe(true)
    fireEvent.click(agentRow)
    fireEvent.click(screen.getByRole('checkbox'))
    fireEvent.click(screen.getByRole('button', { name: /Replace Agent One/ }))

    await waitFor(() => expect(mocks.transferAgent).toHaveBeenCalledTimes(1))
    expect(await screen.findByRole('button', { name: 'Open agent' })).toBeTruthy()
  })
})
