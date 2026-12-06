// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { StrictMode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry, DesktopRegistryConnection, HermesApiRequest } from '@/global'
import { CLOUD_SNAPSHOT_POLL_MS } from '@/lib/cloud-machines-client'
import { $shellChoice } from '@/store/shell-variant'

import type {
  CloudAccountSnapshot,
  CloudMachine,
  CloudMachineEligibility,
  CloudMachinesSnapshot
} from '../../../electron/cloud-machines-types'

import { CREATE_POLL_INTERVAL_MS } from './cloud-create-machine-dialog'
import { cloudMachinesCopy } from './cloud-machines-copy'
import { CloudModePanel } from './cloud-mode-panel'
import { ConnectionsRegistrySection } from './connections-registry'

const copy = cloudMachinesCopy('en')

const alphaRow: DesktopRegistryConnection = {
  authMode: 'oauth',
  autoDiscovered: true,
  cloudAccountId: 'u1:org-a',
  cloudMachineId: 'm1',
  id: 'conn-alpha',
  kind: 'cloud',
  label: 'Alpha',
  tokenPreview: null,
  tokenSet: false,
  url: 'https://alpha.example'
}

let registry: DesktopConnectionsRegistry = {
  connections: [{ id: 'local', kind: 'local', label: 'This device', tokenPreview: null, tokenSet: false }, alphaRow],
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
    self: false,
    status: 'RUNNING',
    ...overrides
  }
}

function account(
  id: string,
  team: string,
  source: 'added' | 'install',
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
    errorCode: null,
    listedAt: 1,
    machines,
    state: 'ready'
  }
}

const snap = (accounts: CloudAccountSnapshot[], selfId: null | string = null): CloudMachinesSnapshot => ({
  accounts,
  portalBaseUrl: 'https://portal',
  self: { machineId: selfId }
})

const size = (value: string, label: string, extra: object) => ({
  available: true,
  description: '',
  diskGb: 20,
  includedInPlan: false,
  isDefault: false,
  label,
  priceUsdPerDay: { running: 1, stopped: 0.1 },
  ramGb: 2,
  unavailableReason: null,
  value,
  vcpu: 1,
  ...extra
})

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
      size('small', 'Small', { includedInPlan: true }),
      size('medium', 'Medium', { isDefault: true }),
      size('large', 'Large', { available: false, unavailableReason: 'insufficient_balance' })
    ]
  },
  waitlisted: false
}

/** The gateway's `/api/cloud/*` routes, faked behind `window.hermesDesktop.api`. */
const gateway = {
  cancelSignIn: vi.fn(),
  create: vi.fn(),
  eligibility: vi.fn(),
  get: vi.fn(),
  pollSignIn: vi.fn(),
  refresh: vi.fn(),
  removeAccount: vi.fn(),
  signIn: vi.fn(),
  snapshot: vi.fn(),
  start: vi.fn()
}

const ROUTES: [string, RegExp, keyof typeof gateway][] = [
  ['GET', /^\/api\/cloud\/machines$/, 'snapshot'],
  ['POST', /^\/api\/cloud\/machines\/refresh$/, 'refresh'],
  ['POST', /^\/api\/cloud\/accounts\/sign-in$/, 'signIn'],
  ['GET', /^\/api\/cloud\/accounts\/sign-in\/[^/]+$/, 'pollSignIn'],
  ['DELETE', /^\/api\/cloud\/accounts\/sign-in\/[^/]+$/, 'cancelSignIn'],
  ['DELETE', /^\/api\/cloud\/accounts\/[^/]+$/, 'removeAccount'],
  ['GET', /^\/api\/cloud\/agents\/eligibility$/, 'eligibility'],
  ['POST', /^\/api\/cloud\/agents$/, 'create'],
  ['POST', /^\/api\/cloud\/agents\/[^/]+\/start$/, 'start'],
  ['GET', /^\/api\/cloud\/agents\/[^/]+$/, 'get']
]

const api = vi.fn(async (request: HermesApiRequest) => {
  const path = request.path.split('?')[0]
  const route = ROUTES.find(([method, pattern]) => method === (request.method ?? 'GET') && pattern.test(path))

  if (!route) {
    throw new Error(`404: ${request.path}`)
  }

  return gateway[route[2]](request)
})

const openExternal = vi.fn()

function install(snapshot: CloudMachinesSnapshot) {
  gateway.snapshot.mockResolvedValue(snapshot)
  gateway.refresh.mockResolvedValue(snapshot)
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: {
      // A fresh transport per test: the bridge resolver builds one client per api.
      api: (request: HermesApiRequest) => api(request),
      connections: {
        list: vi.fn().mockResolvedValue(registry),
        remove: vi.fn(),
        save: vi.fn(),
        setLaunchMode: vi.fn(),
        setPrimary: vi.fn(),
        test: vi.fn()
      },
      openExternal
    }
  })
}

const onUse = vi.fn()

function renderPanel(saved: DesktopRegistryConnection[] = [alphaRow]) {
  // StrictMode like main.tsx: its simulated remount is what a dev build runs.
  return render(
    <StrictMode>
      <CloudModePanel activeConnectionId={null} connectingId={null} connections={saved} onUse={onUse} />
    </StrictMode>
  )
}

const signInStart = {
  expiresIn: 600,
  flowId: 'flow-1',
  interval: 1,
  userCode: 'WXYZ-1234',
  verificationUri: 'https://portal.example/device',
  verificationUriComplete: 'https://portal.example/device?code=WXYZ-1234'
}

beforeEach(() => {
  $shellChoice.set(true)
})

afterEach(() => {
  vi.useRealTimers()
  $shellChoice.set(null)
  cleanup()
  vi.clearAllMocks()
})

describe('Hermes Cloud on the Machines page', () => {
  it('offers only Sign in with no account; the device code lands the account and its machines', async () => {
    install(snap([]))
    gateway.signIn.mockResolvedValue(signInStart)
    gateway.pollSignIn.mockResolvedValueOnce({ status: 'pending' })
    const added = account('u2:org-b', 'Beta', 'added', [
      machine({ accountId: 'u2:org-b', id: 'm2', name: 'Night owl' })
    ])
    gateway.pollSignIn.mockResolvedValueOnce({ account: added.account, status: 'done' })
    renderPanel()

    expect(await screen.findByText(copy.page.signInDesc)).toBeTruthy()
    expect(screen.queryByText(copy.createMachine)).toBeNull()
    expect(screen.queryByText(copy.addAccount)).toBeNull()

    gateway.refresh.mockResolvedValue(snap([added]))
    vi.useFakeTimers({ shouldAdvanceTime: true })
    fireEvent.click(screen.getByRole('button', { name: copy.signIn }))
    const dialog = await screen.findByRole('dialog')

    expect(await within(dialog).findByText('WXYZ-1234')).toBeTruthy()
    // The three actions sit in one wrapping row, so a narrow dialog wraps them instead of clipping.
    const actions = [copy.device.cancel, copy.device.copyCode, copy.device.openPage].map(
      name => within(dialog).getByRole('button', { name }).parentElement
    )
    expect(new Set(actions).size).toBe(1)
    expect(actions[0]?.classList.contains('flex-wrap')).toBe(true)
    fireEvent.click(within(dialog).getByRole('button', { name: copy.device.openPage }))
    expect(openExternal).toHaveBeenCalledWith(signInStart.verificationUriComplete)

    await act(() => vi.advanceTimersByTimeAsync(2_100))
    expect(await screen.findByText(copy.device.doneTitle)).toBeTruthy()
    expect(gateway.refresh).toHaveBeenCalledWith(expect.objectContaining({ body: { accountId: 'u2:org-b' } }))
    expect(screen.getByText('Night owl')).toBeTruthy()
    // Native Desktop asks its own gateway, never the connection this window is on.
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({ connectionId: 'local', path: '/api/cloud/accounts/sign-in' })
    )
  })

  it.each([
    ['denied', copy.device.deniedTitle],
    ['expired', copy.device.expiredTitle]
  ] as const)('a %s sign-in says so and offers Try again', async (status, title) => {
    install(snap([]))
    gateway.signIn.mockResolvedValue(signInStart)
    gateway.pollSignIn.mockResolvedValue({ status })
    renderPanel()

    vi.useFakeTimers({ shouldAdvanceTime: true })
    fireEvent.click(await screen.findByRole('button', { name: copy.signIn }))
    await screen.findByText('WXYZ-1234')
    await act(() => vi.advanceTimersByTimeAsync(1_100))

    expect(await screen.findByText(title)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: copy.device.tryAgain }))
    await waitFor(() => expect(gateway.signIn).toHaveBeenCalledTimes(2))
  })

  it('says in its own words when this person already has the most sign-ins open', async () => {
    install(snap([]))
    gateway.signIn.mockRejectedValue(
      new Error('429: {"detail":{"code":"too_many_sign_ins","message":"3 sign-ins are already open."}}')
    )
    renderPanel()

    fireEvent.click(await screen.findByRole('button', { name: copy.signIn }))
    const dialog = await screen.findByRole('dialog')

    expect(await within(dialog).findByText(copy.device.tooManyDesc)).toBeTruthy()
    expect(within(dialog).queryByText('3 sign-ins are already open.')).toBeNull()
  })

  it('cancels a pending sign-in on the gateway when the dialog closes', async () => {
    install(snap([]))
    gateway.signIn.mockResolvedValue(signInStart)
    gateway.pollSignIn.mockResolvedValue({ status: 'pending' })
    gateway.cancelSignIn.mockResolvedValue({})
    renderPanel()

    fireEvent.click(await screen.findByRole('button', { name: copy.signIn }))
    await screen.findByText('WXYZ-1234')
    fireEvent.click(screen.getByRole('button', { name: copy.device.cancel }))

    await waitFor(() => expect(gateway.cancelSignIn).toHaveBeenCalledTimes(1))
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('groups two accounts with their own machines and statuses', async () => {
    install(
      snap([
        account('u1:org-a', 'Alpha', 'install', [
          machine({ connectionId: 'conn-alpha', dashboardUrl: 'https://alpha.example', id: 'm1', name: 'Hermes 1' })
        ]),
        account('u2:org-b', 'Beta', 'added', [
          machine({ accountId: 'u2:org-b', id: 'm2', name: 'Night owl', status: 'STOPPED' }),
          machine({ accountId: 'u2:org-b', id: 'm3', isSleeping: true, name: 'Dozer' }),
          machine({ accountId: 'u2:org-b', id: 'm4', missing: true, name: 'Moved away' })
        ])
      ])
    )
    const { container } = renderPanel()

    await screen.findByText('Night owl')
    const alpha = within(container.querySelector('[data-account="u1:org-a"]') as HTMLElement)
    const beta = within(container.querySelector('[data-account="u2:org-b"]') as HTMLElement)

    expect(alpha.getByText('Hermes 1')).toBeTruthy()
    expect(alpha.getByText(copy.accountProvider, { exact: false })).toBeTruthy()
    expect(alpha.queryByText('Night owl')).toBeNull()
    expect(beta.getByText(copy.status.stopped)).toBeTruthy()
    expect(beta.getByText(copy.status.sleeping)).toBeTruthy()
    expect(beta.getByText(copy.missing)).toBeTruthy()
    // Stopped and asleep machines not saved yet are started from their row.
    expect(beta.getAllByRole('button', { name: copy.start })).toHaveLength(2)
    expect(beta.getByText(copy.accountDesktop, { exact: false })).toBeTruthy()

    // The auto-saved machine is used from its account row, not listed again as a saved copy.
    fireEvent.click(alpha.getByRole('button', { name: copy.page.useMachine }))
    expect(onUse).toHaveBeenCalledWith('conn-alpha', 'https://alpha.example')
    expect(screen.queryByText(copy.page.savedTitle)).toBeNull()
  })

  it("uses this window's own saved row for a machine, never the answering gateway's connection id", async () => {
    install(
      snap([
        account('u1:org-a', 'Alpha', 'install', [
          // A remote gateway answered: its ids name rows of ITS registry.
          machine({ connectionId: 'remote-7', dashboardUrl: 'https://alpha.example', id: 'm1', name: 'Hermes 1' }),
          machine({ connectionId: 'conn-alpha', dashboardUrl: 'https://elsewhere.example', id: 'm5', name: 'Theirs' })
        ])
      ])
    )
    const { container } = renderPanel()
    const row = (id: string) => within(container.querySelector(`[data-machine="${id}"]`) as HTMLElement)

    fireEvent.click(await waitFor(() => row('m1').getByRole('button', { name: copy.page.useMachine })))
    expect(onUse).toHaveBeenCalledWith('conn-alpha', 'https://alpha.example')
    // Saved only on the answering gateway: nothing here to select.
    expect(row('m5').queryByRole('button', { name: copy.page.useMachine })).toBeNull()
  })

  it('hands the switch a wake for a sleeping saved machine, which starts it and re-reads the list', async () => {
    const asleep = machine({ dashboardUrl: 'https://alpha.example', id: 'm1', isSleeping: true, name: 'Dozer' })
    install(snap([account('u1:org-a', 'Alpha', 'install', [asleep])]))
    const order: string[] = []
    gateway.start.mockImplementation(async () => {
      order.push('start')

      return { agent: { ...asleep, isSleeping: false } }
    })
    gateway.refresh.mockImplementation(async () => {
      order.push('refresh')

      return snap([account('u1:org-a', 'Alpha', 'install', [{ ...asleep, isSleeping: false }])])
    })
    renderPanel()

    await screen.findByText('Dozer')
    await waitFor(() => expect(gateway.snapshot).toHaveBeenCalledTimes(2))
    const use = await screen.findByRole('button', { name: copy.page.useMachine })
    fireEvent.click(use)
    // The panel never switches on its own after waking: the wake runs inside the shared switch.
    expect(order).toEqual([])
    expect(onUse).toHaveBeenCalledWith('conn-alpha', 'https://alpha.example', expect.any(Function))
    const wake = onUse.mock.calls.at(-1)?.[2] as () => Promise<boolean>
    await expect(wake()).resolves.toBe(true)
    expect(order).toEqual(['start', 'refresh'])
    expect(api).toHaveBeenCalledWith(
      expect.objectContaining({ method: 'POST', path: expect.stringContaining('/m1/start') })
    )
  })

  it('shows the machine serving this window as This device, never as a saved copy to use', async () => {
    const selfRow: DesktopRegistryConnection = { ...alphaRow, id: 'conn-self', label: 'Me', url: 'https://me.example/' }
    const handRow: DesktopRegistryConnection = {
      ...alphaRow,
      id: 'conn-hand',
      label: 'Lab box',
      url: 'https://lab.example'
    }
    install(
      snap(
        [
          account('u1:org-a', 'Alpha', 'install', [
            machine({ dashboardUrl: 'https://me.example', id: 'm-self', name: 'Me' }),
            machine({ connectionId: 'conn-other', dashboardUrl: 'https://other.example', id: 'm2', name: 'Other' })
          ])
        ],
        'm-self'
      )
    )
    const { container } = renderPanel([selfRow, handRow])

    const selfNode = await waitFor(() => {
      const node = container.querySelector('[data-machine="m-self"]')
      expect(node).toBeTruthy()

      return node as HTMLElement
    })
    expect(within(selfNode).getByText(copy.page.thisDevice)).toBeTruthy()
    expect(within(selfNode).queryByRole('button', { name: copy.page.useMachine })).toBeNull()

    const saved = [...container.querySelectorAll('[data-slot="saved-cloud-gateway"]')].map(node => node.textContent)
    expect(saved).toEqual([expect.stringContaining('Lab box')])
  })

  it('never offers Sign out for the install account, and does for an added one', async () => {
    install(snap([account('u1:org-a', 'Alpha', 'install', []), account('u2:org-b', 'Beta', 'added', [])]))
    gateway.removeAccount.mockResolvedValue({})
    renderPanel()

    fireEvent.pointerDown(await screen.findByRole('button', { name: copy.accountMenu('Alpha') }), {
      button: 0,
      ctrlKey: false
    })
    expect(await screen.findByText(copy.providerSignOutHint)).toBeTruthy()
    expect(screen.queryByRole('menuitem', { name: copy.signOut })).toBeNull()
    fireEvent.keyDown(screen.getByRole('menu'), { key: 'Escape' })

    fireEvent.pointerDown(screen.getByRole('button', { name: copy.accountMenu('Beta') }), { button: 0, ctrlKey: false })
    fireEvent.click(await screen.findByRole('menuitem', { name: copy.signOut }))
    fireEvent.click(await screen.findByRole('button', { name: copy.signOut }))
    await waitFor(() =>
      expect(api).toHaveBeenCalledWith(
        expect.objectContaining({ method: 'DELETE', path: '/api/cloud/accounts/u2%3Aorg-b' })
      )
    )
  })

  it('updates in place when the gateway lists a change, without a spinner', async () => {
    install(snap([account('u1:org-a', 'Alpha', 'added', [])]))
    vi.useFakeTimers({ shouldAdvanceTime: true })
    renderPanel()

    await screen.findByText(copy.noMachines)
    gateway.snapshot.mockResolvedValue(
      snap([account('u1:org-a', 'Alpha', 'added', [machine({ id: 'm9', name: 'Fresh one', status: 'STARTING' })])])
    )
    await act(() => vi.advanceTimersByTimeAsync(CLOUD_SNAPSHOT_POLL_MS))

    expect(screen.getByText('Fresh one')).toBeTruthy()
    expect(screen.getByText(copy.status.starting)).toBeTruthy()
    expect(screen.queryByLabelText(copy.loading)).toBeNull()
  })

  it('creates a machine with the default size preselected and polls until it is running', async () => {
    install(snap([account('u1:org-a', 'Alpha', 'added', [machine({ id: 'm1', name: 'Hermes 1' })])]))
    gateway.eligibility.mockResolvedValue({ eligibility })
    const started = machine({ id: 'new', name: 'Hermes 2', status: 'STARTING' })
    gateway.create.mockResolvedValue({ agent: started })
    gateway.get
      .mockResolvedValueOnce({ agent: started })
      .mockResolvedValueOnce({ agent: { ...started, dashboardUrl: 'https://new.example', status: 'RUNNING' } })
    renderPanel()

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

    await waitFor(() => expect(gateway.create).toHaveBeenCalledTimes(1))
    const [request] = gateway.create.mock.calls[0] as [HermesApiRequest]
    expect(request.path).toBe('/api/cloud/agents?account=u1%3Aorg-a')
    expect(request.body).toEqual({
      idempotencyKey: expect.any(String),
      model: 'h4-405b',
      name: 'Hermes 2',
      size: 'small'
    })
    expect(await screen.findByText(copy.create.provisioningTitle('Hermes 2'))).toBeTruthy()

    await act(() => vi.advanceTimersByTimeAsync(CREATE_POLL_INTERVAL_MS))
    expect(gateway.get).toHaveBeenCalledTimes(1)
    await act(() => vi.advanceTimersByTimeAsync(CREATE_POLL_INTERVAL_MS))
    expect(await screen.findByText(copy.create.readyTitle)).toBeTruthy()
  })

  it('names the minimum balance when the create is refused for credits', async () => {
    install(snap([account('u1:org-a', 'Alpha', 'added', [])]))
    gateway.eligibility.mockResolvedValue({ eligibility })
    gateway.create.mockRejectedValue(
      new Error('402: {"detail":{"code":"insufficient_balance","message":"Low balance","minBalanceUsd":5}}')
    )
    renderPanel()

    fireEvent.click(await screen.findByText(copy.createMachine))
    const dialog = await screen.findByRole('dialog')

    fireEvent.click(await within(dialog).findByRole('button', { name: copy.create.submit }))
    expect((await within(dialog).findByRole('alert')).textContent).toContain('$5.00')
    expect(within(dialog).getByRole('button', { name: copy.create.addCredits })).toBeTruthy()
  })

  it('shows the blocked-by-balance state with the minimum and a way to add credits', async () => {
    install(snap([account('u1:org-a', 'Alpha', 'added', [])]))
    gateway.eligibility.mockResolvedValue({
      eligibility: { ...eligibility, blockedReason: 'insufficient_balance', canCreate: false, minBalanceUsd: 10 }
    })
    renderPanel()

    fireEvent.click(await screen.findByText(copy.createMachine))
    const dialog = await screen.findByRole('dialog')

    expect(await within(dialog).findByText(copy.create.balanceDesc('$10.00'))).toBeTruthy()
    expect(within(dialog).getByRole('button', { name: copy.create.addCredits })).toBeTruthy()
    expect(within(dialog).queryByRole('button', { name: copy.create.submit })).toBeNull()
  })
})

describe('Hermes Cloud in Saved connections', () => {
  const renderRegistry = () =>
    render(
      <StrictMode>
        <ConnectionsRegistrySection />
      </StrictMode>
    )

  it('turns the add editor Cloud tab into a device sign-in instead of a URL form', async () => {
    install(snap([]))
    gateway.signIn.mockResolvedValue(signInStart)
    gateway.pollSignIn.mockResolvedValue({ status: 'pending' })
    renderRegistry()

    fireEvent.click(await screen.findByText('Add connection'))
    fireEvent.click(await screen.findByRole('button', { name: 'Hermes Cloud' }))

    expect(screen.queryByText(/^Extra .* headers$/)).toBeNull()
    expect(screen.queryByRole('button', { name: 'Save connection' })).toBeNull()
    fireEvent.click(await screen.findByRole('button', { name: copy.signIn }))
    expect(await screen.findByText('WXYZ-1234')).toBeTruthy()
  })

  it('edits only the name of an auto-saved machine and warns that removal is not permanent', async () => {
    install(
      snap([
        account('u1:org-a', 'Alpha', 'added', [
          machine({ connectionId: 'conn-alpha', dashboardUrl: 'https://alpha.example', id: 'm1', name: 'Hermes 1' })
        ])
      ])
    )
    renderRegistry()

    // The auto-saved row carries its team, not its URL.
    expect(await screen.findByText(copy.rowTeam('Alpha'), { exact: false })).toBeTruthy()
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

  it('keeps the address and sign-in fields of a hand-saved connection the sync adopted', async () => {
    const { autoDiscovered: _auto, ...adopted } = alphaRow
    const saved = registry

    registry = { ...saved, connections: [saved.connections[0], adopted] }

    try {
      install(
        snap([
          account('u1:org-a', 'Alpha', 'added', [
            machine({ connectionId: 'conn-alpha', dashboardUrl: 'https://alpha.example', id: 'm1', name: 'Hermes 1' })
          ])
        ])
      )
      renderRegistry()

      fireEvent.pointerDown(await screen.findByRole('button', { name: 'Manage: Alpha' }), { button: 0, ctrlKey: false })
      fireEvent.click(await screen.findByRole('menuitem', { name: 'Edit' }))

      expect(await screen.findByDisplayValue('https://alpha.example')).toBeTruthy()
    } finally {
      registry = saved
    }
  })
})
