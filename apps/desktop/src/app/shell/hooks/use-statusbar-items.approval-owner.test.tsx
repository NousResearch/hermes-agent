import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { StatusbarControls } from '@/app/shell/statusbar-controls'
import { $approvalModes } from '@/store/approval-mode'
import type * as Gateway from '@/store/gateway'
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

  const key = `${connectionId || 'local'}::${profile}`

  if (method === 'config.set') {
    configured[key] = String(params?.value)
  }

  return Promise.resolve({ value: configured[key] })
}

// Box's own socket, so a test can drop and reopen it.
const boxSocket = {
  connectionState: 'open',
  listeners: new Set<(state: string) => void>(),
  onState(listener: (state: string) => void) {
    this.listeners.add(listener)

    return () => this.listeners.delete(listener)
  },
  emit(state: string) {
    this.connectionState = state

    for (const listener of [...this.listeners]) {
      listener(state)
    }
  }
}

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof Gateway>()),
  activeGatewayConnectionId: () => 'local',
  gatewayRouteState: (connectionId: null | string) => ({
    gateway: connectionId === 'box' ? boxSocket : null,
    key: String(connectionId),
    open: connectionId === 'box'
  }),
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
  boxSocket.listeners.clear()
  boxSocket.connectionState = 'open'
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

  it("re-reads when the selected chat's gateway reconnects, though the window's gateway never moved", async () => {
    act(() => $selectedStoredSessionId.set('box-chat'))
    render(<ApprovalChip />, { wrapper })
    await waitFor(() => expect(screen.getByRole('button', { name: /^smart$/i })).toBeTruthy())
    await waitFor(() => expect(boxSocket.listeners.size).toBe(1))

    // Box restarts with approvals off; only its own socket drops and reopens.
    configured['box::default'] = 'off'
    act(() => boxSocket.emit('closed'))
    act(() => boxSocket.emit('open'))

    await waitFor(() => expect(screen.getByRole('button', { name: /^off$/i })).toBeTruthy())
  })

  it("reads once the selected chat's gateway comes up after a read that found it down", async () => {
    boxSocket.connectionState = 'closed'
    act(() => $selectedStoredSessionId.set('box-chat'))
    render(<ApprovalChip />, { wrapper })
    await waitFor(() => expect(boxSocket.listeners.size).toBe(1))

    configured['box::default'] = 'manual'
    act(() => boxSocket.emit('open'))

    await waitFor(() => expect(screen.getByRole('button', { name: /^manual$/i })).toBeTruthy())
  })
})
