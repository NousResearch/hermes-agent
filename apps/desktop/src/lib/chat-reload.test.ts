import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as GatewayStore from '@/store/gateway'
import { $notifications, dismissNotification } from '@/store/notifications'
import { $activeSessionId, _resetSessionOwnerHintsForTests, setSessionOwnerHint } from '@/store/session'
import { $sessionStates } from '@/store/session-states'

const mocks = vi.hoisted(() => ({
  ambient: {
    request: vi.fn(async () => {
      throw new Error('not_found')
    })
  },
  invalidateSlashCompletions: vi.fn(),
  refreshToolMediaOwners: vi.fn(),
  requestGatewayForAgent: vi.fn()
}))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  $gateway: atom(mocks.ambient),
  activeGateway: () => mocks.ambient as never,
  requestGatewayForAgent: mocks.requestGatewayForAgent
}))

vi.mock('@/lib/slash-completion-cache', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  invalidateSlashCompletions: mocks.invalidateSlashCompletions
}))

vi.mock('@/store/tool-media-owners', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  refreshToolMediaOwners: mocks.refreshToolMediaOwners
}))

const { reloadActiveChatFromPalette, reloadChat } = await import('./chat-reload')

const RUNTIME = 'rt-research-reload'
const STORED = 'stored-research-reload'

beforeEach(() => {
  for (const n of $notifications.get()) {
    dismissNotification(n.id)
  }
  $sessionStates.set({ [RUNTIME]: { storedSessionId: STORED } as never })
  setSessionOwnerHint(STORED, { connectionId: 'local', profile: 'research' })
  $activeSessionId.set(RUNTIME)
})

afterEach(() => {
  _resetSessionOwnerHintsForTests()
  $sessionStates.set({})
  $activeSessionId.set(null)
  vi.clearAllMocks()
})

describe('reloadChat + ⌘K Reload tools, MCP and skills (#159205)', () => {
  it('routes reload.all to the session owner and refreshes completions + tool media on reload', async () => {
    mocks.requestGatewayForAgent.mockResolvedValue({
      output: '  .env: 1 var(s) updated\n  This chat: 12 tool(s) — added: probe_tool',
      status: 'reloaded'
    })

    const result = await reloadChat(mocks.ambient as never, RUNTIME, { answer: 'now' })

    expect(result.status).toBe('reloaded')
    expect(mocks.ambient.request).not.toHaveBeenCalled()
    expect(mocks.requestGatewayForAgent).toHaveBeenCalledWith('local', 'research', 'reload.all', {
      answer: 'now',
      session_id: RUNTIME
    })
    expect(mocks.refreshToolMediaOwners).toHaveBeenCalledTimes(1)
    expect(mocks.invalidateSlashCompletions).toHaveBeenCalledTimes(1)
  })

  it('does not invalidate caches when reload.all asks for confirmation', async () => {
    mocks.requestGatewayForAgent.mockResolvedValue({
      message: 'Reply `/reload now` to proceed',
      status: 'confirm_required'
    })

    await reloadChat(mocks.ambient as never, RUNTIME)

    expect(mocks.refreshToolMediaOwners).not.toHaveBeenCalled()
    expect(mocks.invalidateSlashCompletions).not.toHaveBeenCalled()
  })

  it('reloads the active chat from the ⌘K palette with confirm: true and announces the summary', async () => {
    mocks.requestGatewayForAgent.mockResolvedValue({
      output: '  Plugins: 2 loaded, code re-imported — changed: probe',
      status: 'reloaded'
    })

    await reloadActiveChatFromPalette()

    expect(mocks.requestGatewayForAgent).toHaveBeenCalledWith('local', 'research', 'reload.all', {
      confirm: true,
      session_id: RUNTIME
    })
    expect($notifications.get().some((n: { id: string; message: string }) => n.id === 'chat-reload' && n.message.includes('changed: probe'))).toBe(true)
  })

  it('explains cleanly when invoked from ⌘K without an active chat', async () => {
    $activeSessionId.set(null)

    await reloadActiveChatFromPalette()

    expect(mocks.requestGatewayForAgent).not.toHaveBeenCalled()
    expect($notifications.get().some((n: { id: string }) => n.id === 'chat-reload-no-session')).toBe(true)
  })
})
