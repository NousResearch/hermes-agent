import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ConfirmHost } from '@/components/confirm-host'
import { group } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import { I18nProvider } from '@/i18n'
import { createClientSessionState } from '@/lib/chat-runtime'
import { confirmStandaloneMcpReload } from '@/lib/standalone-mcp-reload'
import { $confirmRequest, settleConfirm } from '@/store/confirm'
import type * as GatewayStore from '@/store/gateway'
import type * as NotificationsStore from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import {
  $activeSessionId,
  $selectedStoredSessionId,
  _resetSessionOwnerHintsForTests,
  setSessionOwnerHint
} from '@/store/session'
import { $sessionStates, $sessionTiles } from '@/store/session-states'
import { stubResizeObserver } from '@/test/jsdom'

import { SessionActionsMenu } from './session-actions-menu'

const mocks = vi.hoisted(() => ({
  ambient: { request: vi.fn() },
  ownerRequest: vi.fn(),
  notify: vi.fn(),
  notifyError: vi.fn()
}))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  $gateway: atom(mocks.ambient),
  activeGateway: () => mocks.ambient,
  requestGatewayForAgent: mocks.ownerRequest
}))
vi.mock('@/store/notifications', async importOriginal => ({
  ...(await importOriginal<typeof NotificationsStore>()),
  notify: mocks.notify,
  notifyError: mocks.notifyError
}))
stubResizeObserver()
const RUNTIME = 'runtime-target'
const STORED = 'stored-target'
const OWNER = { connectionId: 'local', profile: 'research' }

beforeEach(() => {
  vi.clearAllMocks()
  mocks.ambient.request.mockRejectedValue(new Error('ambient route must never be used'))
  mocks.ownerRequest.mockResolvedValue({ status: 'reloaded', session: 'applied', session_servers: ['selected'] })
  $activeGatewayProfile.set('default')
  $activeSessionId.set(RUNTIME)
  $selectedStoredSessionId.set(STORED)
  $sessionStates.set({ [RUNTIME]: createClientSessionState(STORED) })
  setSessionOwnerHint(STORED, OWNER)
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('network denied in candidate UI tests')))
})
afterEach(async () => {
  cleanup()
  settleConfirm(false)
  await Promise.resolve()
  $confirmRequest.set(null)
  _resetSessionOwnerHintsForTests()
  $layoutTree.set(null)
  noteActiveTreeGroup(null)
  $sessionTiles.set([])
  $sessionStates.set({})
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  vi.unstubAllGlobals()
})

function mount() {
  return render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <I18nProvider>
        <ConfirmHost />
        <SessionActionsMenu profile="research" renameable={false} sessionId={STORED} title="Target chat">
          <button aria-label="Session actions" type="button">
            Menu
          </button>
        </SessionActionsMenu>
      </I18nProvider>
    </QueryClientProvider>
  )
}

async function chooseReload() {
  const trigger = screen.getByRole('button', { name: 'Session actions' })
  fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
  fireEvent.pointerUp(trigger, { button: 0, pointerType: 'mouse' })
  fireEvent.click(trigger)
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Reload MCP tools…' }))
  await waitFor(() =>
    expect(
      Boolean($confirmRequest.get()) || mocks.notify.mock.calls.length > 0 || mocks.notifyError.mock.calls.length > 0
    ).toBe(true)
  )
}

describe('standalone owner-session MCP reload surface', () => {
  it('targets the focused canonical Bot Chat tile rather than the unrelated primary runtime', async () => {
    $activeSessionId.set('primary-unrelated')
    $selectedStoredSessionId.set('primary-stored')
    $sessionTiles.set([{ storedSessionId: STORED, runtimeId: RUNTIME } as never])
    $layoutTree.set(
      group(['workspace', `session-tile:${STORED}`], { id: 'target-group', active: `session-tile:${STORED}` })
    )
    noteActiveTreeGroup('target-group')
    mount()
    await chooseReload()
    expect(await screen.findByRole('dialog')).toBeTruthy()
    expect(screen.getByText(RUNTIME)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Reload once' }))
    await waitFor(() => expect(mocks.ownerRequest).toHaveBeenCalledTimes(1))
    expect(mocks.ownerRequest).toHaveBeenCalledWith('local', 'research', 'reload.mcp', {
      confirm: true,
      session_id: RUNTIME
    })
    expect(mocks.ambient.request).not.toHaveBeenCalled()
  })
  it('rejects switching away from the focused Bot Chat tile during confirmation', async () => {
    $activeSessionId.set('primary-unrelated')
    $selectedStoredSessionId.set('primary-stored')
    $sessionTiles.set([{ storedSessionId: STORED, runtimeId: RUNTIME } as never])
    $layoutTree.set(
      group(['workspace', `session-tile:${STORED}`], { id: 'target-group', active: `session-tile:${STORED}` })
    )
    noteActiveTreeGroup('target-group')
    mount()
    await chooseReload()
    await screen.findByRole('dialog')
    act(() => {
      $layoutTree.set(group(['workspace', `session-tile:${STORED}`], { id: 'target-group', active: 'workspace' }))
    })
    fireEvent.click(screen.getByRole('button', { name: 'Reload once' }))
    await waitFor(() => expect(mocks.notify).toHaveBeenCalledWith(expect.objectContaining({ kind: 'warning' })))
    expect(mocks.ownerRequest).not.toHaveBeenCalled()
    expect(mocks.ambient.request).not.toHaveBeenCalled()
  })

  it('confirms once and uses the existing wrapper to dispatch exactly one owner RPC', async () => {
    mount()
    await chooseReload()
    const button = await screen.findByRole('button', { name: 'Reload once' })
    fireEvent.click(button)
    fireEvent.click(button)
    await waitFor(() => expect(mocks.ownerRequest).toHaveBeenCalledTimes(1))
    expect(mocks.ownerRequest).toHaveBeenCalledWith('local', 'research', 'reload.mcp', {
      confirm: true,
      session_id: RUNTIME
    })
    expect(mocks.ambient.request).not.toHaveBeenCalled()
    expect(mocks.notify).not.toHaveBeenCalledWith(expect.objectContaining({ kind: 'success' }))
  })
  it('never retargets a confirmation after session navigation', async () => {
    mount()
    await chooseReload()
    await screen.findByRole('dialog')
    act(() => {
      $activeSessionId.set('another-runtime')
    })
    fireEvent.click(screen.getByRole('button', { name: 'Reload once' }))
    await waitFor(() =>
      expect(mocks.notify).toHaveBeenCalledWith(
        expect.objectContaining({
          kind: 'warning',
          message: expect.stringContaining('target changed')
        })
      )
    )
    expect(mocks.ownerRequest).not.toHaveBeenCalled()
  })

  it.each([
    ['stored selection navigation', () => $selectedStoredSessionId.set('another-stored')],
    ['profile navigation', () => $activeGatewayProfile.set('another-profile')],
    ['owner profile change', () => setSessionOwnerHint(STORED, { ...OWNER, profile: 'other' })],
    ['owner connection change', () => setSessionOwnerHint(STORED, { ...OWNER, connectionId: 'other' })],
    ['new running turn', () => $sessionStates.set({ [RUNTIME]: { ...createClientSessionState(STORED), busy: true } })],
    [
      'new queued turn',
      () => $sessionStates.set({ [RUNTIME]: { ...createClientSessionState(STORED), awaitingResponse: true } })
    ],
    ['runtime rebind', () => $sessionStates.set({ [RUNTIME]: createClientSessionState('another-stored') })]
  ])('refuses %s during confirmation without any RPC', async (_label, change) => {
    mount()
    await chooseReload()
    await screen.findByRole('dialog')
    act(change)
    fireEvent.click(screen.getByRole('button', { name: 'Reload once' }))
    await waitFor(() => expect(mocks.notify).toHaveBeenCalledWith(expect.objectContaining({ kind: 'warning' })))
    expect(mocks.ownerRequest).not.toHaveBeenCalled()
    expect(mocks.ambient.request).not.toHaveBeenCalled()
  })

  it.each([
    { status: 'reloaded', session: 'busy', session_servers: ['selected'] },
    { status: 'reloaded', session: 'applied', session_servers: ['selected'], unavailable: ['broken'] },
    { status: 'reloaded' },
    { status: 'reloaded', session_servers: ['selected'] },
    { status: 'confirm_required', session: 'applied', session_servers: ['selected'] }
  ])('does not announce completion for incomplete reply %j', async response => {
    mocks.ownerRequest.mockResolvedValue(response)
    mount()
    await chooseReload()
    fireEvent.click(await screen.findByRole('button', { name: 'Reload once' }))
    await waitFor(() => expect(mocks.ownerRequest).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(mocks.notify).toHaveBeenCalled())
    expect(mocks.notify.mock.calls.some(([notice]) => String(notice.message).includes('MCP reload acknowledged'))).toBe(
      false
    )
    expect(mocks.notify).not.toHaveBeenCalledWith(expect.objectContaining({ kind: 'success' }))
  })

  it('reports an RPC refusal without completion or automatic retry', async () => {
    mocks.ownerRequest.mockRejectedValue(new Error('permission_denied'))
    mount()
    await chooseReload()
    fireEvent.click(await screen.findByRole('button', { name: 'Reload once' }))
    await waitFor(() => expect(mocks.notifyError).toHaveBeenCalled())
    expect(mocks.ownerRequest).toHaveBeenCalledTimes(1)
    expect(mocks.notify).not.toHaveBeenCalled()
    expect(screen.queryByRole('dialog')).toBeNull()
  })

  it('refuses an unproven idle state before confirmation', async () => {
    $sessionStates.set({ [RUNTIME]: { storedSessionId: STORED } as never })
    mount()
    await chooseReload()
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(mocks.ownerRequest).not.toHaveBeenCalled()
  })

  it.each([
    ['busy', () => $sessionStates.set({ [RUNTIME]: { ...createClientSessionState(STORED), busy: true } })],
    [
      'optimistically queued',
      () => $sessionStates.set({ [RUNTIME]: { ...createClientSessionState(STORED), turnStartedAt: 123 } })
    ],
    [
      'waiting for input',
      () => $sessionStates.set({ [RUNTIME]: { ...createClientSessionState(STORED), needsInput: true } })
    ],
    ['wrong profile', () => setSessionOwnerHint(STORED, { ...OWNER, profile: 'other' })],
    ['unknown owner', () => _resetSessionOwnerHintsForTests()]
  ])('does not even ask for confirmation when %s', async (_label, change) => {
    act(change)
    mount()
    await chooseReload()
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(mocks.ownerRequest).not.toHaveBeenCalled()
    expect(mocks.ambient.request).not.toHaveBeenCalled()
  })

  it('allows no second operation while the first owner RPC is in flight and never retargets its result', async () => {
    let finish!: (value: unknown) => void
    mocks.ownerRequest.mockReturnValue(
      new Promise(resolve => {
        finish = resolve
      })
    )
    mount()
    await chooseReload()
    fireEvent.click(await screen.findByRole('button', { name: 'Reload once' }))
    await waitFor(() => expect(mocks.ownerRequest).toHaveBeenCalledTimes(1))
    await act(async () => {
      await confirmStandaloneMcpReload(STORED, 'research')
    })
    expect(screen.queryByRole('dialog')).toBeNull()
    expect(mocks.ownerRequest).toHaveBeenCalledTimes(1)
    await act(async () => {
      $activeSessionId.set('other-chat')
      $activeGatewayProfile.set('other-profile')
      finish({ status: 'reloaded', session: 'applied', session_servers: ['selected'] })
    })
    await waitFor(() =>
      expect(mocks.notify).toHaveBeenCalledWith(
        expect.objectContaining({
          kind: 'info',
          message: expect.stringContaining('research / runtime-target')
        })
      )
    )
    expect(mocks.ownerRequest).toHaveBeenCalledWith('local', 'research', 'reload.mcp', {
      confirm: true,
      session_id: RUNTIME
    })
    expect(mocks.ownerRequest).toHaveBeenCalledTimes(1)
  })

  it('Escape cancels without a backend call', async () => {
    mount()
    await chooseReload()
    await screen.findByRole('dialog')
    fireEvent.keyDown(window.document, { key: 'Escape' })
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    expect(mocks.ownerRequest).not.toHaveBeenCalled()
  })

  it('renders in the real session menu and cancellation performs no RPC', async () => {
    mount()
    await chooseReload()
    expect(await screen.findByRole('dialog')).toBeTruthy()
    expect(screen.getByText('research')).toBeTruthy()
    expect(screen.getByText(RUNTIME)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    expect(mocks.ownerRequest).not.toHaveBeenCalled()
    expect(mocks.ambient.request).not.toHaveBeenCalled()
  })
})
