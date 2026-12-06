// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { StrictMode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry } from '@/global'
import { $shellChoice } from '@/store/shell-variant'

import type {
  CloudAccountSnapshot,
  CloudMachine,
  CloudMachineEligibility,
  CloudMachinesSnapshot
} from '../../../electron/cloud-machines-types'

import { CREATE_POLL_INTERVAL_MS } from './cloud-create-machine-dialog'
import { cloudMachinesCopy } from './cloud-machines-copy'
import { ConnectionsRegistrySection } from './connections-registry'

const copy = cloudMachinesCopy('en')

const registry: DesktopConnectionsRegistry = {
  connections: [
    { id: 'local', kind: 'local', label: 'This device', tokenPreview: null, tokenSet: false },
    {
      authMode: 'oauth',
      id: 'conn-alpha',
      kind: 'cloud',
      label: 'Alpha',
      tokenPreview: null,
      tokenSet: false,
      url: 'https://alpha.example'
    }
  ],
  primary: 'local',
  secureTokenStorage: true,
  version: 2
}

function machine(overrides: Partial<CloudMachine> & Pick<CloudMachine, 'id' | 'name'>): CloudMachine {
  return {
    accountId: 'u1:org-a',
    connectionId: null,
    dashboardGatewayState: 'active',
    dashboardUrl: null,
    health: 'HEALTHY',
    isSleeping: null,
    missing: false,
    status: 'RUNNING',
    ...overrides
  }
}

function account(
  id: string,
  team: string,
  source: 'desktop' | 'provider',
  machines: CloudMachine[],
  extra: Partial<CloudAccountSnapshot['account']> = {}
): CloudAccountSnapshot {
  return {
    account: {
      canConnect: true,
      canCreate: true,
      id,
      label: `${team.toLowerCase()}@example.com`,
      org: { id: `org-${team}`, isPersonal: false, name: team, role: 'OWNER', slug: null },
      source,
      userId: id.split(':')[0],
      ...extra
    },
    error: null,
    listedAt: 1,
    machines,
    state: 'ready'
  }
}

const eligibility: CloudMachineEligibility = {
  blockedReason: null,
  canCreate: true,
  capacityReached: false,
  minBalanceUsd: null,
  options: {
    models: [
      { isDefault: false, label: 'Hermes 4 70B', value: 'h4-70b' },
      { isDefault: true, label: 'Hermes 4 405B', value: 'h4-405b' }
    ],
    sizes: [
      {
        available: true,
        description: '',
        diskGb: 20,
        includedInPlan: true,
        isDefault: false,
        label: 'Small',
        priceUsdPerDay: { running: 1, stopped: 0.1 },
        ramGb: 2,
        unavailableReason: null,
        value: 'small',
        vcpu: 1
      },
      {
        available: true,
        description: '',
        diskGb: 40,
        includedInPlan: false,
        isDefault: true,
        label: 'Medium',
        priceUsdPerDay: { running: 2.5, stopped: 0.2 },
        ramGb: 4,
        unavailableReason: null,
        value: 'medium',
        vcpu: 2
      },
      {
        available: false,
        description: '',
        diskGb: 80,
        includedInPlan: false,
        isDefault: false,
        label: 'Large',
        priceUsdPerDay: { running: 5, stopped: 0.4 },
        ramGb: 8,
        unavailableReason: 'insufficient_balance',
        value: 'large',
        vcpu: 4
      }
    ]
  },
  waitlisted: false
}

const listeners = new Set<(snapshot: CloudMachinesSnapshot) => void>()
const emitChanged = (snapshot: CloudMachinesSnapshot) => listeners.forEach(listener => listener(snapshot))

const machines = {
  addAccount: vi.fn(),
  createMachine: vi.fn(),
  eligibility: vi.fn(),
  getMachine: vi.fn(),
  // Like the preload: every subscriber gets each change; unsubscribing removes only itself.
  onChanged: vi.fn((callback: (snapshot: CloudMachinesSnapshot) => void) => {
    listeners.add(callback)

    return () => void listeners.delete(callback)
  }),
  refresh: vi.fn(),
  removeAccount: vi.fn(),
  snapshot: vi.fn(),
  startMachine: vi.fn()
}

function install(snapshot: CloudMachinesSnapshot) {
  machines.snapshot.mockResolvedValue(snapshot)
  machines.refresh.mockResolvedValue(snapshot)
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: {
      cloud: { machines },
      connections: {
        list: vi.fn().mockResolvedValue(registry),
        remove: vi.fn(),
        save: vi.fn(),
        setLaunchMode: vi.fn(),
        setPrimary: vi.fn(),
        test: vi.fn()
      }
    }
  })
}

function renderPage() {
  // StrictMode like main.tsx: its simulated remount is what a dev build runs.
  const view = render(
    <StrictMode>
      <ConnectionsRegistrySection />
    </StrictMode>
  )

  const cloud = async () => {
    await screen.findByText(copy.desc)

    return within(view.container.querySelector('[data-slot="cloud-machines"]') as HTMLElement)
  }

  return { ...view, cloud }
}

beforeEach(() => {
  $shellChoice.set(true)
})

afterEach(() => {
  vi.useRealTimers()
  $shellChoice.set(null)
  cleanup()
  vi.clearAllMocks()
  listeners.clear()
})

describe('Hermes Cloud machines on the Machines page', () => {
  it('offers only a sign-in with no account, and signing in goes through the browser bridge', async () => {
    install({ accounts: [], portalBaseUrl: 'https://portal' })
    machines.addAccount.mockResolvedValue({ account: null, cancelled: true })
    const { cloud } = renderPage()
    const area = await cloud()

    expect(area.getByText(copy.signInHint)).toBeTruthy()
    expect(area.queryByText(copy.createMachine)).toBeNull()
    expect(area.queryByText(copy.addAccount)).toBeNull()

    fireEvent.click(area.getByRole('button', { name: copy.signIn }))
    await waitFor(() => expect(machines.addAccount).toHaveBeenCalledWith(undefined))
  })

  it('groups two accounts with their own machines and statuses', async () => {
    install({
      accounts: [
        account('u1:org-a', 'Alpha', 'provider', [
          machine({ connectionId: 'conn-alpha', dashboardUrl: 'https://alpha.example', id: 'm1', name: 'Hermes 1' })
        ]),
        account('u2:org-b', 'Beta', 'desktop', [
          machine({ accountId: 'u2:org-b', id: 'm2', name: 'Night owl', status: 'STOPPED' }),
          machine({ accountId: 'u2:org-b', id: 'm3', isSleeping: true, name: 'Dozer' })
        ])
      ],
      portalBaseUrl: 'https://portal'
    })
    const { container } = renderPage()

    await screen.findByText('Night owl')
    const alpha = within(container.querySelector('[data-account="u1:org-a"]') as HTMLElement)
    const beta = within(container.querySelector('[data-account="u2:org-b"]') as HTMLElement)

    expect(alpha.getByText('Hermes 1')).toBeTruthy()
    expect(alpha.getByText(copy.saved)).toBeTruthy()
    expect(alpha.getByText(copy.accountProvider, { exact: false })).toBeTruthy()
    expect(alpha.queryByText('Night owl')).toBeNull()
    expect(beta.getByText(copy.status.stopped)).toBeTruthy()
    expect(beta.getByText(copy.status.sleeping)).toBeTruthy()
    expect(beta.getByRole('button', { name: copy.start })).toBeTruthy()
    expect(beta.getByText(copy.accountDesktop, { exact: false })).toBeTruthy()
    // The auto-saved row under Saved connections carries its team, not its URL.
    expect(screen.getByText(copy.rowTeam('Alpha'), { exact: false })).toBeTruthy()
  })

  it('never offers Sign out for the provider account, and does for an added one', async () => {
    install({
      accounts: [account('u1:org-a', 'Alpha', 'provider', []), account('u2:org-b', 'Beta', 'desktop', [])],
      portalBaseUrl: 'https://portal'
    })
    renderPage()

    fireEvent.pointerDown(await screen.findByRole('button', { name: copy.accountMenu('Alpha') }), {
      button: 0,
      ctrlKey: false
    })
    expect(await screen.findByText(copy.providerSignOutHint)).toBeTruthy()
    expect(screen.queryByRole('menuitem', { name: copy.signOut })).toBeNull()
    fireEvent.keyDown(screen.getByRole('menu'), { key: 'Escape' })

    fireEvent.pointerDown(screen.getByRole('button', { name: copy.accountMenu('Beta') }), { button: 0, ctrlKey: false })
    expect(await screen.findByRole('menuitem', { name: copy.signOut })).toBeTruthy()
  })

  it('updates in place when the main process reports a change, without a spinner', async () => {
    install({ accounts: [account('u1:org-a', 'Alpha', 'desktop', [])], portalBaseUrl: 'https://portal' })
    renderPage()

    await screen.findByText(copy.noMachines)
    const reads = machines.snapshot.mock.calls.length
    act(() =>
      emitChanged({
        accounts: [
          account('u1:org-a', 'Alpha', 'desktop', [machine({ id: 'm9', name: 'Fresh one', status: 'STARTING' })])
        ],
        portalBaseUrl: 'https://portal'
      })
    )

    expect(screen.getByText('Fresh one')).toBeTruthy()
    expect(screen.getByText(copy.status.starting)).toBeTruthy()
    expect(screen.queryByLabelText(copy.loading)).toBeNull()
    expect(machines.snapshot).toHaveBeenCalledTimes(reads)
  })

  it('creates a machine with the default size preselected and polls until it is running', async () => {
    install({
      accounts: [account('u1:org-a', 'Alpha', 'desktop', [machine({ id: 'm1', name: 'Hermes 1' })])],
      portalBaseUrl: 'https://portal'
    })
    machines.eligibility.mockResolvedValue(eligibility)
    const started = machine({ id: 'new', name: 'Hermes 2', status: 'STARTING' })
    machines.createMachine.mockResolvedValue(started)
    machines.getMachine
      .mockResolvedValueOnce(started)
      .mockResolvedValueOnce({ ...started, dashboardUrl: 'https://new.example', status: 'RUNNING' })
    renderPage()

    fireEvent.click(await screen.findByText(copy.createMachine))
    const dialog = await screen.findByRole('dialog')

    await within(dialog).findByText('Medium')
    expect(within(dialog).getByDisplayValue('Hermes 2')).toBeTruthy()
    expect(
      within(dialog)
        .getByRole('radio', { name: /Medium/ })
        .getAttribute('aria-checked')
    ).toBe('true')
    expect((within(dialog).getByRole('radio', { name: /Large/ }) as HTMLButtonElement).disabled).toBe(true)
    expect(within(dialog).getByText(copy.create.included)).toBeTruthy()

    fireEvent.click(within(dialog).getByRole('radio', { name: /Small/ }))
    vi.useFakeTimers({ shouldAdvanceTime: true })
    fireEvent.click(within(dialog).getByRole('button', { name: copy.create.submit }))

    await waitFor(() =>
      expect(machines.createMachine).toHaveBeenCalledWith({
        accountId: 'u1:org-a',
        model: 'h4-405b',
        name: 'Hermes 2',
        size: 'small'
      })
    )
    expect(await screen.findByText(copy.create.provisioningTitle('Hermes 2'))).toBeTruthy()

    await act(() => vi.advanceTimersByTimeAsync(CREATE_POLL_INTERVAL_MS))
    expect(machines.getMachine).toHaveBeenCalledTimes(1)
    await act(() => vi.advanceTimersByTimeAsync(CREATE_POLL_INTERVAL_MS))
    expect(await screen.findByText(copy.create.readyTitle)).toBeTruthy()
    expect(machines.getMachine).toHaveBeenCalledWith('u1:org-a', 'new')
  })

  it('names the minimum balance when the create is refused for credits', async () => {
    install({ accounts: [account('u1:org-a', 'Alpha', 'desktop', [])], portalBaseUrl: 'https://portal' })
    machines.eligibility.mockResolvedValue(eligibility)
    machines.createMachine.mockRejectedValue({ code: 'insufficient_balance', message: '402', minBalanceUsd: 5 })
    renderPage()

    fireEvent.click(await screen.findByText(copy.createMachine))
    const dialog = await screen.findByRole('dialog')

    fireEvent.click(await within(dialog).findByRole('button', { name: copy.create.submit }))
    expect((await within(dialog).findByRole('alert')).textContent).toContain('$5.00')
    expect(within(dialog).getByRole('button', { name: copy.create.addCredits })).toBeTruthy()
  })

  it('shows the blocked-by-balance state with the minimum and a way to add credits', async () => {
    install({ accounts: [account('u1:org-a', 'Alpha', 'desktop', [])], portalBaseUrl: 'https://portal' })
    machines.eligibility.mockResolvedValue({
      ...eligibility,
      blockedReason: 'insufficient_balance',
      canCreate: false,
      minBalanceUsd: 10
    })
    renderPage()

    fireEvent.click(await screen.findByText(copy.createMachine))
    const dialog = await screen.findByRole('dialog')

    expect(await within(dialog).findByText(copy.create.balanceDesc('$10.00'))).toBeTruthy()
    expect(within(dialog).getByRole('button', { name: copy.create.addCredits })).toBeTruthy()
    expect(within(dialog).queryByRole('button', { name: copy.create.submit })).toBeNull()
  })

  it('turns the add editor Cloud tab into a sign-in instead of a URL form', async () => {
    install({ accounts: [], portalBaseUrl: 'https://portal' })
    renderPage()

    fireEvent.click(await screen.findByText('Add connection'))
    fireEvent.click(await screen.findByRole('button', { name: 'Hermes Cloud' }))

    expect(screen.getAllByRole('button', { name: copy.signIn })).toHaveLength(1)
    expect(screen.queryByText(/^Extra .* headers$/)).toBeNull()
    expect(screen.queryByRole('button', { name: 'Save connection' })).toBeNull()
  })
  it('edits only the name of an auto-saved machine and warns that removal is not permanent', async () => {
    install({
      accounts: [
        account('u1:org-a', 'Alpha', 'desktop', [
          machine({ connectionId: 'conn-alpha', dashboardUrl: 'https://alpha.example', id: 'm1', name: 'Hermes 1' })
        ])
      ],
      portalBaseUrl: 'https://portal'
    })
    renderPage()

    fireEvent.pointerDown(await screen.findByRole('button', { name: 'Manage: Alpha' }), { button: 0, ctrlKey: false })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Edit' }))

    expect(await screen.findByDisplayValue('Alpha')).toBeTruthy()
    expect(screen.queryByDisplayValue('https://alpha.example')).toBeNull()
    expect(screen.queryByText(/^Extra .* headers$/)).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    fireEvent.pointerDown(screen.getByRole('button', { name: 'Manage: Alpha' }), { button: 0, ctrlKey: false })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Remove' }))

    expect(await screen.findByText(copy.removeAutoDesc('Alpha', 'Alpha'))).toBeTruthy()
  })
})
