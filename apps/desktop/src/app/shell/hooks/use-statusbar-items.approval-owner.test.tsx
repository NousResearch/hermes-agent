import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { StatusbarControls } from '@/app/shell/statusbar-controls'
import { $approvalModes } from '@/store/approval-mode'
import type * as Gateway from '@/store/gateway'
import { noteGatewaySocketState } from '@/store/gateway-socket-states'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $selectedStoredSessionId, $sessions } from '@/store/session'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { useStatusbarItems } from './use-statusbar-items'

// Two gateways each serve a `default` agent: This device runs it with approvals
// Off, the Box gateway with Smart. Every RPC names the gateway it reached.
const configured: Record<string, string> = { 'box::default': 'smart', 'local::default': 'off' }
const calls: { connectionId: null | string; method: string; params?: Record<string, unknown> }[] = []

function answer(connectionId: null | string, profile: string, method: string, params?: Record<string, unknown>) {
  calls.push({ connectionId, method, params })

  if (connectionId === 'box' && boxSocket.connectionState !== 'open') {
    return Promise.reject(new Error('Hermes gateway unavailable'))
  }

  if (connectionId === 'box' && boxReads.held) {
    return new Promise(resolve => boxReads.pending.push(() => resolve({ value: configured[`box::${profile}`] })))
  }

  const key = `${connectionId || 'local'}::${profile}`

  if (method === 'config.set') {
    configured[key] = String(params?.value)
  }

  return Promise.resolve({ value: configured[key] })
}

// Box reads that a test holds in flight, to see what the chip shows before they land.
const boxReads = { held: false, pending: [] as (() => void)[] }

// Box's own socket. Its state reports reach route-state readers the way the real registry's do
// (reportGatewayState), and gatewayRouteState hands out a socket only while it is open.
const boxSocket = {
  connectionState: 'open',
  emit(state: string) {
    this.connectionState = state
    noteGatewaySocketState()
  }
}

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof Gateway>()),
  activeGatewayConnectionId: () => 'local',
  gatewayRouteState: (connectionId: null | string) => {
    const open = connectionId === 'box' ? boxSocket.connectionState === 'open' : true

    return { gateway: open ? {} : null, key: String(connectionId), open }
  },
  activeGatewayProfileKey: () => 'default',
  requestGatewayForAgent: (
    connectionId: null | string,
    profile: string,
    method: string,
    params?: Record<string, unknown>
  ) => answer(connectionId, profile, method, params),
  requestGatewayForProfile: (profile: string, method: string, params?: Record<string, unknown>) =>
    answer(null, profile, method, params)
}))

const wrapper = ({ children }: { children: ReactNode }) => <MemoryRouter>{children}</MemoryRouter>

function ApprovalChip() {
  const { statusbarItems } = useStatusbarItems({
    agentsOpen: false,
    changeSessionCwd: async () => {},
    chatOpen: true,
    commandCenterOpen: false,
    extraLeftItems: [],
    extraRightItems: [],
    freshDraftReady: false,
    gatewayState: 'open',
    inferenceStatus: null,
    openAgents: () => {},
    openCommandCenterSection: () => {},
    requestGateway: async () => undefined as never,
    statusSnapshot: null,
    toggleCommandCenter: () => {}
  })

  const item = statusbarItems.find(entry => entry.id === 'approval-mode')

  return item ? <StatusbarControls items={[{ ...item, hidden: false }]} /> : null
}

beforeAll(() => {
  stubResizeObserver()
  stubMenuDomApis()
})

beforeEach(() => {
  configured['box::default'] = 'smart'
  configured['local::default'] = 'off'
  calls.length = 0
  boxSocket.connectionState = 'open'
  boxReads.held = false
  boxReads.pending.length = 0
  $approvalModes.set({})
  $activeGatewayProfile.set('default')
  $connection.set({ connectionId: 'local', mode: 'local' } as never)
  $sessions.set([
    { connection_id: 'local', id: 'local-chat', profile: 'default' },
    { connection_id: 'box', id: 'box-chat', profile: 'default' }
  ] as never)
})

afterEach(() => {
  cleanup()
  $selectedStoredSessionId.set(null)
  $sessions.set([])
  $connection.set(null)
  $approvalModes.set({})
})

describe("approval chip follows the selected chat's own gateway (#166589)", () => {
  it("shows the Box agent's mode while a Box chat is selected, though This device is in front", async () => {
    act(() => $selectedStoredSessionId.set('local-chat'))
    render(<ApprovalChip />, { wrapper })
    await waitFor(() => expect(screen.getByRole('button', { name: /^off$/i })).toBeTruthy())

    act(() => $selectedStoredSessionId.set('box-chat'))
    await waitFor(() => expect(screen.getByRole('button', { name: /^smart$/i })).toBeTruthy())
    expect(calls.filter(call => call.method === 'config.get').map(call => call.connectionId)).toContain('box')

    act(() => $selectedStoredSessionId.set('local-chat'))
    await waitFor(() => expect(screen.getByRole('button', { name: /^off$/i })).toBeTruthy())
  })

  it("writes a pick to the selected chat's gateway and leaves the same-named agent elsewhere alone", async () => {
    act(() => $selectedStoredSessionId.set('box-chat'))
    render(<ApprovalChip />, { wrapper })
    await waitFor(() => expect(screen.getByRole('button', { name: /^smart$/i })).toBeTruthy())

    fireEvent.pointerDown(screen.getByRole('button', { name: /^smart$/i }), { button: 0 })
    fireEvent.click(await screen.findByRole('menuitemradio', { name: /manual/i }))

    await waitFor(() => expect(screen.getByRole('button', { name: /^manual$/i })).toBeTruthy())
    expect(calls.filter(call => call.method === 'config.set')).toEqual([
      {
        connectionId: 'box',
        method: 'config.set',
        params: { key: 'approvals.mode', profile: 'default', value: 'manual' }
      }
    ])
    expect(configured['local::default']).toBe('off')

    act(() => $selectedStoredSessionId.set('local-chat'))
    await waitFor(() => expect(screen.getByRole('button', { name: /^off$/i })).toBeTruthy())
  })

  it("re-reads when the selected chat's gateway reconnects, and shows no mode while it is down", async () => {
    act(() => $selectedStoredSessionId.set('box-chat'))
    render(<ApprovalChip />, { wrapper })
    await waitFor(() => expect(screen.getByRole('button', { name: /^smart$/i })).toBeTruthy())

    // Box restarts with approvals off; only its own socket drops and reopens.
    act(() => boxSocket.emit('closed'))
    expect(screen.getByRole('button', { name: /^unknown$/i })).toBeTruthy()

    // Back up, but the re-read is still in flight: the Smart it read before the drop is gone.
    configured['box::default'] = 'off'
    boxReads.held = true
    act(() => boxSocket.emit('open'))
    await waitFor(() => expect(boxReads.pending.length).toBeGreaterThan(0))
    expect(screen.getByRole('button', { name: /^unknown$/i })).toBeTruthy()

    act(() => boxReads.pending.splice(0).forEach(land => land()))
    await waitFor(() => expect(screen.getByRole('button', { name: /^off$/i })).toBeTruthy())
  })

  it("reads once the selected chat's gateway comes up after it was down when selected", async () => {
    boxSocket.connectionState = 'closed'
    act(() => $selectedStoredSessionId.set('box-chat'))
    render(<ApprovalChip />, { wrapper })
    await waitFor(() => expect(calls.some(call => call.connectionId === 'box')).toBe(true))
    // Never read: neither the optimistic Smart nor This device's Off.
    expect(screen.getByRole('button', { name: /^unknown$/i })).toBeTruthy()

    configured['box::default'] = 'off'
    act(() => boxSocket.emit('connecting'))
    act(() => boxSocket.emit('open'))

    await waitFor(() => expect(screen.getByRole('button', { name: /^off$/i })).toBeTruthy())
  })
})
