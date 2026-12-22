import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { DesktopCloudAgent } from '@/global'
import type * as AgentTransferProfiles from '@/lib/agent-transfer-profiles'
import { $webappOauthPending } from '@/lib/browser-saved-connection-oauth'
import { $agentTransfers } from '@/store/agent-transfer'
import type * as Connections from '@/store/connections'
import { $settingsScopeOverride } from '@/store/settings-scope'
import { $shellChoice } from '@/store/shell-variant'

import { BackupSettings } from './backup-settings'

// Settings ▸ Backup & Transfer. Transfer copies this computer's agents into a Hermes Cloud machine
// beside the agents there; the Replace-the-whole-agent flow is gone from Desktop.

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
  cloudAgentNames: vi.fn(async () => ['default', 'alpha']),
  cloudStatus: vi.fn(),
  configFile: true,
  localAgents: vi.fn(async () => ({
    agents: [
      { displayName: 'Work Laptop', name: 'default' },
      { displayName: '', name: 'alpha' },
      { displayName: '', name: 'beta' }
    ],
    host: 'mybox'
  })),
  machines: undefined as unknown,
  pending: false,
  signedIn: true,
  ensureGatewayAgent: vi.fn(async () => undefined),
  transferAgents: vi.fn(),
  undoAgentsTransfer: vi.fn(async () => undefined)
}))

vi.mock('@/store/profile', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  ensureGatewayAgent: mocks.ensureGatewayAgent
}))

vi.mock('./cloud-machines-state', () => ({ cloudMachinesBridge: () => mocks.machines }))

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
  connectCloudAgent: vi.fn(async () => 'cloud-conn'),
  discoverCloudAgents: vi.fn(async () => ({ agents: [AGENT], needsOrgSelection: false, org: null, orgs: [] })),
  PORTAL_AGENTS_URL: 'https://portal.example/agents',
  transferAvailable: () => true,
  transferRequest: vi.fn()
}))

vi.mock('@/lib/agent-transfer-profiles', async importOriginal => ({
  ...(await importOriginal<typeof AgentTransferProfiles>()),
  cloudAgentNames: mocks.cloudAgentNames,
  localAgents: mocks.localAgents,
  transferAgents: mocks.transferAgents,
  undoAgentsTransfer: mocks.undoAgentsTransfer
}))

afterEach(() => {
  cleanup()
  $agentTransfers.set({})
  $webappOauthPending.set(null)
  connection.set(null)
  $settingsScopeOverride.set(null)
  mocks.transferAgents.mockReset()
  mocks.undoAgentsTransfer.mockClear()
  mocks.ensureGatewayAgent.mockClear()
  mocks.signedIn = true
  mocks.machines = undefined
  mocks.configFile = true
  mocks.pending = false
  mocks.cloudStatus.mockReset()
  mocks.backup.mockReset()
  $shellChoice.set(null)
  window.document.documentElement.removeAttribute('data-hermes-desktop-host')
})

const renderPage = (entry = '/settings?tab=backup') =>
  render(
    <MemoryRouter initialEntries={[entry]}>
      <BackupSettings />
    </MemoryRouter>
  )

const RESULT = {
  actionId: 'run-1',
  created: ['work-laptop', 'alpha-mybox', 'beta'],
  failed: [],
  messagingOff: { beta: ['Telegram'] },
  routinesPaused: { beta: 1 },
  signIns: { 'work-laptop': ['openai-codex'] }
}

async function openPick() {
  fireEvent.click(await screen.findByRole('button', { name: /Agent One/ }))
  await screen.findByText('Agents to copy')
}

const copyButton = () => screen.getByRole('button', { name: /^Copy \d+ agents? to Agent One$/ })

describe('Transfer to Hermes Cloud', () => {
  it('pitches the move to Hermes Cloud, mobile app included, above the transfer', async () => {
    renderPage()

    expect(screen.getByText('Why move to Hermes Cloud?')).toBeTruthy()
    expect(screen.getByText(/Seamless on the mobile app: .*from your phone/)).toBeTruthy()
    expect(await screen.findByRole('button', { name: /Agent One/ })).toBeTruthy()
    expect(screen.queryByRole('button', { name: /Replace/ })).toBeNull()
  })

  it('lists every local agent ticked, with a prefilled rename on each collision', async () => {
    renderPage()
    await openPick()

    const boxes = screen.getAllByRole('checkbox')
    expect(boxes).toHaveLength(3)
    expect(boxes.every(box => box.getAttribute('aria-checked') === 'true' || (box as HTMLInputElement).checked)).toBe(
      true
    )
    expect((screen.getByLabelText('New name for Work Laptop') as HTMLInputElement).value).toBe('work-laptop')
    expect((screen.getByLabelText('New name for alpha') as HTMLInputElement).value).toBe('alpha-mybox')
    expect(screen.queryByLabelText('New name for beta')).toBeNull()
    expect(copyButton().textContent).toBe('Copy 3 agents to Agent One')
    expect(copyButton()).toHaveProperty('disabled', false)
  })

  it('keeps Copy off while a chosen name is taken on the cloud machine, and sends the free names', async () => {
    mocks.transferAgents.mockResolvedValueOnce(RESULT)
    renderPage()
    await openPick()

    const alpha = screen.getByLabelText('New name for alpha')
    fireEvent.change(alpha, { target: { value: 'alpha' } })
    expect(screen.getByText('Agent One already has an agent called alpha. Pick a new name for this one.')).toBeTruthy()
    expect(copyButton()).toHaveProperty('disabled', true)
    fireEvent.change(alpha, { target: { value: 'beta' } })
    expect(screen.getAllByText('Another agent here already gets this name.')).toHaveLength(2) // both rows
    expect(copyButton()).toHaveProperty('disabled', true)

    fireEvent.change(alpha, { target: { value: 'alpha-two' } })
    fireEvent.click(copyButton())

    await waitFor(() => expect(mocks.transferAgents).toHaveBeenCalledTimes(1))
    const choices = mocks.transferAgents.mock.calls[0][3] as { agent: { name: string }; name: string }[]
    expect(choices.map(choice => [choice.agent.name, choice.name])).toEqual([
      ['default', 'work-laptop'],
      ['alpha', 'alpha-two'],
      ['beta', 'beta']
    ])
  })

  it('copies only the ticked agents', async () => {
    mocks.transferAgents.mockResolvedValueOnce(RESULT)
    renderPage()
    await openPick()

    fireEvent.click(screen.getAllByRole('checkbox')[0])
    expect(copyButton().textContent).toBe('Copy 2 agents to Agent One')
    fireEvent.click(copyButton())

    await waitFor(() => expect(mocks.transferAgents).toHaveBeenCalledTimes(1))
    expect((mocks.transferAgents.mock.calls[0][3] as { agent: { name: string } }[]).map(c => c.agent.name)).toEqual([
      'alpha',
      'beta'
    ])
  })

  it('says where the agents went, which sign-ins to redo, and Undo removes exactly that run', async () => {
    mocks.transferAgents.mockImplementationOnce(async (_request, _source, _target, _choices, _progress, options) => {
      options.onAccepted('run-1')
      return RESULT
    })
    renderPage()
    await openPick()
    fireEvent.click(copyButton())

    expect(await screen.findByText(/3 agents are now on Agent One, beside the ones already there\./)).toBeTruthy()
    expect(screen.getByText(/Telegram came over switched off on Agent One/)).toBeTruthy()
    expect(screen.getByText(/Sign in again on Agent One to openai-codex/)).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Undo' }))

    await waitFor(() => expect(mocks.undoAgentsTransfer).toHaveBeenCalledTimes(1))
    expect(mocks.undoAgentsTransfer.mock.calls[0].slice(1)).toEqual([
      { connectionId: 'cloud-conn', profile: 'default' },
      'run-1'
    ])
    expect(await screen.findByText(/The agents this transfer added to Agent One are removed/)).toBeTruthy()
  })

  it("uses this Hermes's own Nous login: no sign-in card, its machines listed straight away", async () => {
    mocks.signedIn = false // the desktop's own portal session is absent: it must not be asked for
    const account = { id: 'acct', label: 'me@example.com' }
    mocks.machines = {
      snapshot: async () => ({
        accounts: [
          {
            account,
            error: null,
            errorCode: null,
            listedAt: 1,
            machines: [
              {
                ...AGENT,
                accountId: 'acct',
                connectionId: 'cloud-conn',
                disconnected: false,
                health: 'HEALTHY',
                isSleeping: false,
                missing: false,
                self: false
              }
            ],
            state: 'ready'
          }
        ],
        portalBaseUrl: '',
        self: { machineId: null }
      })
    }
    renderPage()

    expect(await screen.findByRole('button', { name: /Agent One/ })).toBeTruthy()
    expect(screen.queryByText('Sign in to Hermes Cloud')).toBeNull()
    expect(mocks.cloudStatus).not.toHaveBeenCalled()
  })

  it('asks a login without the Hermes Cloud scope for that access, not for a sign-in', async () => {
    mocks.machines = {
      snapshot: async () => ({
        accounts: [
          {
            account: { id: 'acct' },
            error: 'scope',
            errorCode: 'cloud_scope_required',
            listedAt: null,
            machines: [],
            state: 'error'
          }
        ],
        portalBaseUrl: '',
        self: { machineId: null }
      })
    }
    renderPage()

    expect(await screen.findByRole('button', { name: 'Allow access to your Hermes Cloud machines' })).toBeTruthy()
    expect(screen.queryByText('Sign in to Hermes Cloud')).toBeNull()
  })

  it('offers to finish a Webapp sign-in the pick step started, before anything is copied', async () => {
    $webappOauthPending.set({ connectionId: 'cloud-conn' } as never)
    renderPage()
    await openPick()

    expect(screen.getByRole('textbox', { name: 'Finish signing in' })).toBeTruthy()
  })

  it('shows a failed machine listing as an error with Retry, never as an account with no machines', async () => {
    const failed = {
      accounts: [
        {
          account: { id: 'acct' },
          error: 'Nous Portal is unreachable',
          errorCode: 'portal_unreachable',
          listedAt: null,
          machines: [],
          state: 'error'
        }
      ],
      portalBaseUrl: '',
      self: { machineId: null }
    }
    mocks.machines = { refresh: async () => failed, snapshot: async () => failed }
    renderPage()

    expect(await screen.findByText('Nous Portal is unreachable')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Retry' })).toBeTruthy()
    expect(screen.queryByText('No cloud machines yet')).toBeNull()
  })

  it('leaves the error behind once Retry lists the machines', async () => {
    const failed = {
      accounts: [
        {
          account: { id: 'acct' },
          error: 'Nous Portal is unreachable',
          errorCode: 'portal_unreachable',
          listedAt: null,
          machines: [],
          state: 'error'
        }
      ],
      portalBaseUrl: '',
      self: { machineId: null }
    }
    const listed = {
      ...failed,
      accounts: [
        {
          ...failed.accounts[0],
          error: null,
          errorCode: null,
          listedAt: 1,
          state: 'ready',
          machines: [
            {
              ...AGENT,
              accountId: 'acct',
              connectionId: 'cloud-conn',
              disconnected: false,
              health: 'HEALTHY',
              isSleeping: false,
              missing: false,
              self: false
            }
          ]
        }
      ]
    }
    let current: unknown = failed
    mocks.machines = { refresh: async () => current, snapshot: async () => current }
    renderPage()
    const retry = await screen.findByRole('button', { name: 'Retry' })
    current = listed
    fireEvent.click(retry)

    expect(await screen.findByRole('button', { name: /Agent One/ })).toBeTruthy()
    expect(screen.queryByText('Nous Portal is unreachable')).toBeNull()
  })

  it("opens the one agent a copy added, not the machine's own default", async () => {
    mocks.transferAgents.mockImplementationOnce(async () => ({ ...RESULT, created: ['beta'] }))
    renderPage()
    await openPick()
    fireEvent.click(copyButton())
    fireEvent.click(await screen.findByRole('button', { name: 'Open agent' }))

    await waitFor(() =>
      expect(mocks.ensureGatewayAgent).toHaveBeenCalledWith('cloud-conn', 'beta', { rejectIfNotActivated: true })
    )
  })

  it('stays on the done screen with the reason and a Retry when the agent cannot be activated', async () => {
    mocks.transferAgents.mockImplementationOnce(async () => ({ ...RESULT, created: ['beta'] }))
    mocks.ensureGatewayAgent.mockRejectedValueOnce(
      new Error('Could not activate profile "beta" on connection "cloud-conn"')
    )
    renderPage()
    await openPick()
    fireEvent.click(copyButton())
    fireEvent.click(await screen.findByRole('button', { name: 'Open agent' }))

    expect(await screen.findByText(/Could not activate profile "beta"/)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    await waitFor(() => expect(mocks.ensureGatewayAgent).toHaveBeenCalledTimes(2))
  })

  it('refuses a cloud agent too old to receive agents side by side, never replacing it', async () => {
    mocks.cloudAgentNames.mockRejectedValueOnce(
      new Error('This cloud machine needs a Hermes update to receive agents side by side.')
    )
    renderPage()
    fireEvent.click(await screen.findByRole('button', { name: /Agent One/ }))

    expect(await screen.findByText(/needs a Hermes update to receive agents side by side/)).toBeTruthy()
    expect(mocks.transferAgents).not.toHaveBeenCalled()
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
  it('renders Backup, the pitch and Transfer inside Portal settings cards and runs a copy end-to-end', async () => {
    $shellChoice.set(true)
    mocks.backup.mockResolvedValueOnce({ archive: '/tmp/backup.tar.gz', saved: true })
    mocks.transferAgents.mockResolvedValueOnce(RESULT)

    const { container } = renderPage()

    expect(container.querySelectorAll('.global-settings-card')).toHaveLength(3)

    fireEvent.click(screen.getByRole('button', { name: 'Back up' }))
    await waitFor(() => expect(mocks.backup).toHaveBeenCalledTimes(1))
    expect(await screen.findByText('Saved.')).toBeTruthy()

    const agentRow = await screen.findByRole('button', { name: /Agent One/ })
    expect(agentRow.classList.contains('portal-row-bleed-hover')).toBe(true)
    fireEvent.click(agentRow)
    await screen.findByText('Agents to copy')
    fireEvent.click(copyButton())

    await waitFor(() => expect(mocks.transferAgents).toHaveBeenCalledTimes(1))
    expect(await screen.findByRole('button', { name: 'Open agent' })).toBeTruthy()
  })

  it('lands on Transfer to Hermes Cloud, scrolled to and focused, when opened with section=transfer', async () => {
    $shellChoice.set(true)
    // jsdom has no layout: give the scroll a body to observe.
    Element.prototype.scrollIntoView ??= () => undefined
    const scrolled = vi.spyOn(Element.prototype, 'scrollIntoView').mockImplementation(() => undefined)

    renderPage('/settings?tab=backup&section=transfer')

    await waitFor(() =>
      expect((window.document.activeElement as HTMLElement | null)?.id).toBe('backup-transfer-to-cloud')
    )
    const section = window.document.activeElement as HTMLElement
    expect(within(section).getByText('Transfer to Hermes Cloud')).toBeTruthy()
    expect(within(section).getByText('Choose the cloud machine')).toBeTruthy()
    expect(scrolled.mock.contexts).toContain(section)
    scrolled.mockRestore()
  })
})
