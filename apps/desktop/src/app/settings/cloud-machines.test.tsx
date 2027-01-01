// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { StrictMode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry, DesktopRegistryConnection, HermesApiRequest } from '@/global'
import { CLOUD_SNAPSHOT_POLL_MS } from '@/lib/cloud-machines-client'
import { $onlyAgent } from '@/store/ask-hermes'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $shellChoice } from '@/store/shell-variant'

import type { CloudAccountSnapshot, CloudMachine, CloudMachinesSnapshot } from '../../../electron/cloud-machines-types'

import { cloudMachinesCopy } from './cloud-machines-copy'
import { actionErrorMessage } from './cloud-machines-state'
import { CloudModePanel } from './cloud-mode-panel'
import { ConnectionsRegistrySection } from './connections-registry'
import { SettingsPageHeaderActionsHost, SettingsPageHeaderSlot } from './page-header-slot'

const copy = cloudMachinesCopy('en')
const ACCOUNT_REFUSALS = ['insufficient_balance', 'portal_signin_required']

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
    disconnected: false,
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
      source: 'install',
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
  canDisconnect: true,
  portalBaseUrl: 'https://portal',
  self: { machineId: selfId }
})

/** The gateway's `/api/cloud/*` routes, faked behind `window.hermesDesktop.api`. */
const gateway = {
  connect: vi.fn(),
  refresh: vi.fn(),
  snapshot: vi.fn(),
  start: vi.fn()
}

const ROUTES: [string, RegExp, keyof typeof gateway][] = [
  ['GET', /^\/api\/cloud\/machines$/, 'snapshot'],
  ['POST', /^\/api\/cloud\/machines\/refresh$/, 'refresh'],
  ['POST', /^\/api\/cloud\/agents\/[^/]+\/start$/, 'start'],
  ['POST', /^\/api\/cloud\/agents\/[^/]+\/connect$/, 'connect']
]

const api = vi.fn(async (request: HermesApiRequest) => {
  const path = request.path.split('?')[0]
  const route = ROUTES.find(([method, pattern]) => method === (request.method ?? 'GET') && pattern.test(path))

  if (!route) {
    throw new Error(`404: ${request.path}`)
  }

  return gateway[route[2]](request)
})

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
      }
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

beforeEach(() => {
  $shellChoice.set(true)
})

afterEach(() => {
  $onlyAgent.set(null)
  vi.useRealTimers()
  $shellChoice.set(null)
  clearNotifications()
  cleanup()
  vi.clearAllMocks()
})

describe('Hermes Cloud on the Machines page', () => {
  it('offers the native Portal picker on Light without asking a local gateway', async () => {
    install(snap([]))
    const cloud = {
      status: vi.fn().mockResolvedValue({ signedIn: true }),
      discover: vi.fn().mockResolvedValue({ agents: [] })
    }
    Object.assign(window.hermesDesktop, { remoteOnlyBackend: true, cloud })
    renderPanel([])
    expect(api).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Sign in with Nous Portal' }))
    expect(await screen.findByText('No cloud machines yet')).toBeTruthy()
    expect(cloud.discover).toHaveBeenCalledOnce()
    expect(api).not.toHaveBeenCalled()
  })

  it('disconnects the last gateway-linked machine on Light without a local snapshot', async () => {
    install(snap([]))
    const remove = vi.fn().mockResolvedValue({ ok: true, registry: { ...registry, primary: '', connections: [] } })
    Object.assign(window.hermesDesktop, {
      connections: { ...window.hermesDesktop.connections, remove },
      remoteOnlyBackend: true
    })
    render(
      <CloudModePanel activeConnectionId={alphaRow.id} connectingId={null} connections={[alphaRow]} onUse={onUse} />
    )

    fireEvent.click(screen.getByRole('button', { name: copy.disconnect }))
    const dialog = within(await screen.findByRole('dialog'))
    expect(dialog.getByText(copy.disconnectConfirmDesc(alphaRow.label, false))).toBeTruthy()
    expect(remove).not.toHaveBeenCalled()
    fireEvent.click(dialog.getByRole('button', { name: copy.disconnect }))

    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    expect(remove).toHaveBeenCalledExactlyOnceWith(alphaRow.id)
    expect(api).not.toHaveBeenCalled()
  })

  it('says how to sign in with no account, and offers neither Create machine nor another account', async () => {
    install(snap([]))
    renderPanel()

    expect(await screen.findByText(copy.page.signInDesc)).toBeTruthy()
    expect(screen.queryByRole('button', { name: /Create machine|Add another account/ })).toBeNull()
    // Native Desktop asks its own gateway, never the connection this window is on.
    expect(api).toHaveBeenCalledWith(expect.objectContaining({ connectionId: 'local', path: '/api/cloud/machines' }))
  })

  it("lists the account's machines with their statuses", async () => {
    install(
      snap([
        account('u1:org-a', 'Alpha', [
          machine({ connectionId: 'conn-alpha', dashboardUrl: 'https://alpha.example', id: 'm1', name: 'Hermes 1' }),
          machine({ id: 'm2', name: 'Night owl', status: 'STOPPED' }),
          machine({ id: 'm3', isSleeping: true, name: 'Dozer' }),
          machine({ id: 'm4', missing: true, name: 'Moved away' })
        ])
      ])
    )
    const { container } = renderPanel()

    await screen.findByText('Night owl')
    const alpha = within(container.querySelector('[data-account="u1:org-a"]') as HTMLElement)

    expect(alpha.getByText('Hermes 1')).toBeTruthy()
    expect(alpha.getByText(copy.accountProvider, { exact: false })).toBeTruthy()
    expect(alpha.getByText(copy.status.stopped)).toBeTruthy()
    expect(alpha.getByText(copy.status.sleeping)).toBeTruthy()
    expect(alpha.getByText(copy.missing)).toBeTruthy()
    // Stopped and asleep machines not saved yet are started from their row.
    expect(alpha.getAllByRole('button', { name: copy.start })).toHaveLength(2)

    // The auto-saved machine is used from its account row, not listed again as a saved copy.
    fireEvent.click(alpha.getByRole('button', { name: copy.page.useMachine }))
    expect(onUse).toHaveBeenCalledWith('conn-alpha', 'https://alpha.example')
    expect(screen.queryByText(copy.page.savedTitle)).toBeNull()
  })

  it("uses this window's own saved row for a machine, never the answering gateway's connection id", async () => {
    install(
      snap([
        account('u1:org-a', 'Alpha', [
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

  it('Use machine on a sleeping or stopped saved machine just switches: the dial itself wakes it', async () => {
    const asleep = machine({ dashboardUrl: 'https://alpha.example', id: 'm1', isSleeping: true, name: 'Dozer' })
    install(snap([account('u1:org-a', 'Alpha', [asleep])]))
    renderPanel()

    await screen.findByText('Dozer')
    await waitFor(() => expect(gateway.snapshot).toHaveBeenCalledTimes(2))
    fireEvent.click(await screen.findByRole('button', { name: copy.page.useMachine }))
    expect(onUse).toHaveBeenCalledWith('conn-alpha', 'https://alpha.example')
    expect(onUse.mock.calls.at(-1)).toHaveLength(2) // no start-then-dial step rides along
    expect(gateway.start).not.toHaveBeenCalled()
    expect(gateway.refresh).not.toHaveBeenCalled()
  })

  it('says the Hermes is too old, with no Retry, when it has no /api/cloud/machines route', async () => {
    install(snap([]))
    gateway.snapshot.mockRejectedValue(new Error('404: {"detail":"Not Found"}'))
    renderPanel()

    expect(await screen.findByText(copy.tooOld)).toBeTruthy()
    expect(screen.queryByRole('button', { name: copy.retry })).toBeNull()
    expect(screen.queryByText(copy.loadFailed)).toBeNull()
  })

  it('keeps the generic failure (with Retry) for a 404 the route itself answers with a code', async () => {
    install(snap([]))
    gateway.snapshot.mockRejectedValue(new Error('404: {"detail":{"code":"unknown_account","message":"No"}}'))
    renderPanel()

    expect(await screen.findByText(copy.loadFailed)).toBeTruthy()
    expect(screen.getByRole('button', { name: copy.retry })).toBeTruthy()
    expect(screen.queryByText(copy.tooOld)).toBeNull()
  })

  it.each([
    [
      'insufficient_balance',
      '402: {"detail":{"code":"insufficient_balance","message":"Low balance","minBalanceUsd":5}}',
      copy.errors.insufficient_balance(5)
    ],
    [
      'insufficient_scope',
      '403: {"detail":{"code":"insufficient_scope","message":"No"}}',
      copy.errors.insufficient_scope
    ],
    [
      'portal_signin_required',
      '409: {"detail":{"code":"portal_signin_required","message":"Expired"}}',
      copy.errors.portal_signin_required
    ],
    ['busy', '503: {"detail":{"code":"busy","message":"Locked","retryAfterSeconds":5}}', copy.errors.busy]
  ])('tells what to do when Start is refused with %s', async (code, failure, message) => {
    $onlyAgent.set({ connectionId: 'local', profile: 'default' })
    install(snap([account('u1:org-a', 'Alpha', [machine({ id: 'm9', name: 'Napper', status: 'STOPPED' })])]))
    gateway.start.mockRejectedValue(new Error(failure))
    renderPanel([])

    fireEvent.click(await screen.findByRole('button', { name: copy.start }))

    await waitFor(() =>
      expect($notifications.get().at(-1)).toMatchObject({ kind: 'error', message, title: copy.startFailed })
    )
    expect(message).not.toBe(copy.errors.unknown)
    // Hermes cannot pay or sign in for them; it can look into the rest.
    expect(Boolean($notifications.get().at(-1)?.origin)).toBe(!ACCOUNT_REFUSALS.includes(code))
  })

  it('offers no Ask Hermes when Reconnect is refused for a payment', async () => {
    $onlyAgent.set({ connectionId: 'local', profile: 'default' })
    install(
      snap([
        account('u1:org-a', 'Alpha', [
          machine({ dashboardUrl: 'https://alpha.example', disconnected: true, id: 'm1', name: 'Napper' })
        ])
      ])
    )
    gateway.connect.mockRejectedValue(new Error('402: {"detail":{"code":"insufficient_balance","minBalanceUsd":5}}'))
    renderPanel([])
    fireEvent.click(await screen.findByRole('button', { name: copy.reconnect }))

    await waitFor(() => expect($notifications.get().at(-1)?.title).toBe(copy.reconnectFailed))
    expect($notifications.get().at(-1)?.origin).toBeUndefined()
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
          account('u1:org-a', 'Alpha', [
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

  it('points the install account to Model settings for signing out, and says when it must sign in again', async () => {
    install(snap([account('u1:org-a', 'Alpha', [], { canConnect: false, canCreate: false })]))
    gateway.snapshot.mockResolvedValue(
      snap([
        {
          ...account('u1:org-a', 'Alpha', [], { canConnect: false, canCreate: false }),
          errorCode: 'cloud_scope_required',
          state: 'error'
        }
      ])
    )
    renderPanel()

    expect(await screen.findByText(copy.scopeRequiredHint)).toBeTruthy()
    expect(screen.getByText(copy.signInAgain)).toBeTruthy()
    fireEvent.pointerDown(await screen.findByRole('button', { name: copy.accountMenu('Alpha') }), {
      button: 0,
      ctrlKey: false
    })
    expect(await screen.findByText(copy.providerSignOutHint)).toBeTruthy()
    expect(screen.queryByRole('menuitem', { name: 'Sign out' })).toBeNull()
  })

  it('updates in place when the gateway lists a change, without a spinner', async () => {
    install(snap([account('u1:org-a', 'Alpha', [])]))
    vi.useFakeTimers({ shouldAdvanceTime: true })
    renderPanel()

    await screen.findByText(copy.noMachines)
    gateway.snapshot.mockResolvedValue(
      snap([account('u1:org-a', 'Alpha', [machine({ id: 'm9', name: 'Fresh one', status: 'STARTING' })])])
    )
    await act(() => vi.advanceTimersByTimeAsync(CLOUD_SNAPSHOT_POLL_MS))

    expect(screen.getByText('Fresh one')).toBeTruthy()
    expect(screen.getByText(copy.status.starting)).toBeTruthy()
    expect(screen.queryByLabelText(copy.loading)).toBeNull()
  })

  it('disconnects a single connected Cloud machine after confirmation without signing out of Hermes Cloud', async () => {
    const betaRow: DesktopRegistryConnection = {
      ...alphaRow,
      cloudMachineId: 'm2',
      id: 'conn-beta',
      label: 'Beta',
      url: 'https://beta.example'
    }
    const cloudLogout = vi.fn()
    const remove = vi.fn().mockResolvedValue({
      ok: true,
      registry: { ...registry, connections: [registry.connections[0], betaRow] }
    })
    install(
      snap([
        account('u1:org-a', 'Alpha', [
          machine({ connectionId: 'conn-alpha', dashboardUrl: 'https://alpha.example', id: 'm1', name: 'Hermes 1' }),
          machine({ connectionId: 'conn-beta', dashboardUrl: 'https://beta.example', id: 'm2', name: 'Hermes 2' })
        ])
      ])
    )
    Object.assign(window.hermesDesktop, {
      cloud: { logout: cloudLogout },
      connections: { ...window.hermesDesktop.connections, remove }
    })

    const { container } = renderPanel([alphaRow, betaRow])
    const row1 = await waitFor(() => {
      const node = container.querySelector('[data-machine="m1"]')
      expect(node).toBeTruthy()

      return node as HTMLElement
    })

    fireEvent.click(within(row1).getByRole('button', { name: 'Disconnect' }))
    const dialog = await screen.findByRole('dialog')
    fireEvent.click(within(dialog).getByRole('button', { name: 'Disconnect' }))

    await waitFor(() => expect(remove).toHaveBeenCalledExactlyOnceWith('conn-alpha'))
    expect(cloudLogout).not.toHaveBeenCalled()
  })

  it('hides persistent Disconnect on gateway-discovered machines when an older runtime omits canDisconnect', async () => {
    install({
      accounts: [
        account('u1:org-a', 'Alpha', [
          machine({ connectionId: 'conn-alpha', dashboardUrl: 'https://alpha.example', id: 'm1', name: 'Hermes 1' })
        ])
      ],
      portalBaseUrl: 'https://portal',
      self: { machineId: null }
    })

    const { container } = renderPanel([alphaRow])
    const row1 = await waitFor(() => {
      const node = container.querySelector('[data-machine="m1"]')
      expect(node).toBeTruthy()

      return node as HTMLElement
    })

    expect(within(row1).getByRole('button', { name: copy.page.useMachine })).toBeTruthy()
    expect(within(row1).queryByRole('button', { name: 'Disconnect' })).toBeNull()
  })

  it('requires canDisconnect for linked rows in Saved Cloud machines while keeping unlinked rows removable', async () => {
    const unlinkedRow: DesktopRegistryConnection = {
      authMode: 'oauth',
      id: 'conn-hand',
      kind: 'cloud',
      label: 'Hand saved',
      tokenPreview: null,
      tokenSet: false,
      url: 'https://hand.example'
    }
    install(snap([]))
    // Keep snapshot pending so snapshot is null and handSavedCloudRows includes both rows.
    gateway.snapshot.mockReturnValue(new Promise(() => undefined))

    renderPanel([alphaRow, unlinkedRow])

    const linkedCard = (await screen.findByText('Alpha')).closest('[data-slot="saved-cloud-gateway"]') as HTMLElement
    const handCard = (await screen.findByText('Hand saved')).closest('[data-slot="saved-cloud-gateway"]') as HTMLElement
    expect(within(linkedCard).queryByRole('button', { name: 'Disconnect' })).toBeNull()
    expect(within(handCard).getByRole('button', { name: 'Disconnect' })).toBeTruthy()
  })

  it('still offers Disconnect on a saved Cloud machine whose latest listing has no dashboard URL', async () => {
    install(
      snap([
        account('u1:org-a', 'Alpha', [
          machine({ connectionId: 'conn-alpha', dashboardUrl: null, id: 'm1', name: 'Hermes 1', status: 'STARTING' })
        ])
      ])
    )

    const { container } = renderPanel([alphaRow])
    const row1 = await waitFor(() => {
      const node = container.querySelector('[data-machine="m1"]')
      expect(node).toBeTruthy()

      return node as HTMLElement
    })

    expect(within(row1).queryByRole('button', { name: copy.page.useMachine })).toBeNull()
    expect(within(row1).getByRole('button', { name: 'Disconnect' })).toBeTruthy()
  })

  it('does not overwrite a newer snapshot when an earlier reconnect finishes refreshing the registry late', async () => {
    const initialSnap = snap([
      account('u1:org-a', 'Alpha', [
        machine({
          connectionId: null,
          dashboardUrl: 'https://alpha.example',
          disconnected: true,
          id: 'm1',
          name: 'Hermes 1'
        }),
        machine({
          connectionId: null,
          dashboardUrl: 'https://beta.example',
          disconnected: true,
          id: 'm2',
          name: 'Hermes 2'
        })
      ])
    ])
    const afterM1Snap = snap([
      account('u1:org-a', 'Alpha', [
        machine({
          connectionId: 'conn-alpha',
          dashboardUrl: 'https://alpha.example',
          disconnected: false,
          id: 'm1',
          name: 'Hermes 1'
        }),
        machine({
          connectionId: null,
          dashboardUrl: 'https://beta.example',
          disconnected: true,
          id: 'm2',
          name: 'Hermes 2'
        })
      ])
    ])
    const afterBothSnap = snap([
      account('u1:org-a', 'Alpha', [
        machine({
          connectionId: 'conn-alpha',
          dashboardUrl: 'https://alpha.example',
          disconnected: false,
          id: 'm1',
          name: 'Hermes 1'
        }),
        machine({
          connectionId: 'conn-beta',
          dashboardUrl: 'https://beta.example',
          disconnected: false,
          id: 'm2',
          name: 'Hermes 2'
        })
      ])
    ])
    let releaseFirstList!: () => void
    let listCalls = 0
    install(initialSnap)
    Object.assign(window.hermesDesktop, {
      connections: {
        ...window.hermesDesktop.connections,
        list: vi.fn().mockImplementation(
          () =>
            new Promise(resolve => {
              listCalls += 1
              if (listCalls === 1) {
                releaseFirstList = () => resolve(registry)
              } else {
                resolve(registry)
              }
            })
        )
      }
    })
    gateway.connect.mockResolvedValueOnce(afterM1Snap).mockResolvedValueOnce(afterBothSnap)

    const { container } = renderPanel([])
    const row1 = await waitFor(() => {
      const node = container.querySelector('[data-machine="m1"]')
      expect(node).toBeTruthy()

      return node as HTMLElement
    })
    const row2 = container.querySelector('[data-machine="m2"]') as HTMLElement

    fireEvent.click(within(row1).getByRole('button', { name: 'Reconnect' }))
    await waitFor(() => expect(listCalls).toBe(1))

    fireEvent.click(within(row2).getByRole('button', { name: 'Reconnect' }))
    await waitFor(() => expect(within(row2).queryByRole('button', { name: 'Reconnect' })).toBeNull())

    releaseFirstList()
    await waitFor(() => expect(listCalls).toBe(2))
    // Flush microtasks so the late publish(afterM1Snap) would have fired if still present.
    await act(() => Promise.resolve())
    expect(within(row2).queryByRole('button', { name: 'Reconnect' })).toBeNull()
    expect(within(row2).queryByText('Disconnected')).toBeNull()
  })

  it('maps reconnect refusal codes agent_not_found and not_connectable to actionable copy', () => {
    expect(actionErrorMessage({ code: 'agent_not_found' }, copy)).toBe(copy.errors.agent_not_found)
    expect(actionErrorMessage({ code: 'not_connectable' }, copy)).toBe(copy.errors.not_connectable)
    expect(copy.errors.not_connectable).not.toBe(copy.errors.unknown)
  })

  it('renders Reconnect for a disconnected Cloud machine and reconnects it on click', async () => {
    const disconnectedSnap = snap([
      account('u1:org-a', 'Alpha', [
        machine({
          connectionId: null,
          dashboardUrl: 'https://alpha.example',
          disconnected: true,
          id: 'm1',
          name: 'Hermes 1'
        })
      ])
    ])
    const reconnectedSnap = snap([
      account('u1:org-a', 'Alpha', [
        machine({ connectionId: 'conn-alpha', dashboardUrl: 'https://alpha.example', id: 'm1', name: 'Hermes 1' })
      ])
    ])
    install(disconnectedSnap)
    gateway.connect.mockResolvedValue(reconnectedSnap)

    const { container } = renderPanel([])
    const row1 = await waitFor(() => {
      const node = container.querySelector('[data-machine="m1"]')
      expect(node).toBeTruthy()

      return node as HTMLElement
    })

    expect(within(row1).getByText('Disconnected')).toBeTruthy()
    expect(within(row1).queryByRole('button', { name: copy.page.useMachine })).toBeNull()
    expect(within(row1).queryByRole('button', { name: 'Disconnect' })).toBeNull()

    fireEvent.click(within(row1).getByRole('button', { name: 'Reconnect' }))
    await waitFor(() =>
      expect(gateway.connect).toHaveBeenCalledWith(
        expect.objectContaining({
          connectionId: 'local',
          method: 'POST',
          path: '/api/cloud/agents/m1/connect?account=u1%3Aorg-a'
        })
      )
    )
  })
})

describe('Hermes Cloud in Saved connections', () => {
  const renderRegistry = () =>
    render(
      <StrictMode>
        <SettingsPageHeaderActionsHost>
          <SettingsPageHeaderSlot />
          <ConnectionsRegistrySection />
        </SettingsPageHeaderActionsHost>
      </StrictMode>
    )

  it('turns the add editor Cloud tab into how machines are saved instead of a URL form', async () => {
    install(snap([]))
    renderRegistry()

    fireEvent.click(await screen.findByText('Add connection'))
    fireEvent.click(await screen.findByRole('button', { name: 'Hermes Cloud' }))

    expect(screen.queryByText(/^Extra .* headers$/)).toBeNull()
    expect(screen.queryByRole('button', { name: 'Save connection' })).toBeNull()
    expect(await screen.findByText(copy.page.signInDesc)).toBeTruthy()
  })

  it('edits only the name of an auto-saved machine and warns that removal is not permanent', async () => {
    install(
      snap([
        account('u1:org-a', 'Alpha', [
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

  it('shows the legacy re-add warning in Saved connections when an older runtime lacks canDisconnect', async () => {
    install({
      accounts: [
        account('u1:org-a', 'Alpha', [
          machine({ connectionId: 'conn-alpha', dashboardUrl: 'https://alpha.example', id: 'm1', name: 'Hermes 1' })
        ])
      ],
      portalBaseUrl: 'https://portal',
      self: { machineId: null }
    })
    renderRegistry()

    fireEvent.pointerDown(await screen.findByRole('button', { name: 'Manage: Alpha' }), { button: 0, ctrlKey: false })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Remove' }))

    expect(await screen.findByText(/adds it back the next time it lists Alpha/i)).toBeTruthy()
  })

  it('keeps the address and sign-in fields of a hand-saved connection the sync adopted', async () => {
    const { autoDiscovered: _auto, ...adopted } = alphaRow
    const saved = registry

    registry = { ...saved, connections: [saved.connections[0], adopted] }

    try {
      install(
        snap([
          account('u1:org-a', 'Alpha', [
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
