/**
 * openBotChatSession opens exactly the session it is given, through the same
 * Bot Mode open as the by-name door (owner route, bots workspace, forced
 * resume), and never consults the registry: a chat that took the title since
 * the caller looked cannot be opened instead, and nothing is ever minted.
 */
import { beforeEach, describe, expect, it, vi } from 'vitest'

const { hostMock, requestForBotMock } = vi.hoisted(() => ({
  hostMock: { focusOpenWorkspaceSession: vi.fn(), openSession: vi.fn() } as any,
  requestForBotMock: vi.fn()
}))

vi.mock('@hermes/plugin-sdk', () => ({
  BOT_CHAT_SESSION_HYDRATION_TIMEOUT_MS: 15_000,
  host: hostMock
}))

vi.mock('./routing', () => ({
  backendTargetProfile: (route: { targetProfile?: string } | null, name: string) => route?.targetProfile ?? name,
  botConnectionRoute: () => null,
  botRosterMeta: () => ({}),
  botWorkspaceOwnerKey: (bot: { name?: string } | null) => `bot:${bot?.name || 'default'}`,
  requestForBot: requestForBotMock
}))

vi.mock('./data', () => ({
  $botMeta: { get: () => ({}), set: vi.fn() },
  botMetaKey: (bot: { name?: string }) => bot?.name ?? '',
  botOwner: (owner: string) => ({ bot: { name: owner }, key: owner, name: owner, route: null }),
  persistBotMetaSnapshot: vi.fn()
}))

vi.mock('./shared', () => ({ getPluginCtx: () => null }))

beforeEach(() => {
  vi.clearAllMocks()
  hostMock.openSession.mockResolvedValue(undefined)
  // The registry now names a different chat (renamed original, new Bot Chat took the title).
  requestForBotMock.mockImplementation(async (_bot: unknown, method: string) =>
    method === 'session.list' ? { sessions: [{ id: 'replacement', root_title: 'Bot Chat', title: 'Bot Chat' }] } : {}
  )
})

describe('openBotChatSession', () => {
  it('opens exactly the given session with Bot Mode semantics and never reads the registry', async () => {
    const { openBotChatSession } = await import('./canonical-chat')

    expect(
      await openBotChatSession('ops', 'old-tip', { id: 'old-root', message_count: 0, resolved_id: 'old-tip' })
    ).toBe('old-tip')
    expect(requestForBotMock).not.toHaveBeenCalled()
    expect(hostMock.openSession).toHaveBeenCalledTimes(1)
    expect(hostMock.openSession).toHaveBeenCalledWith(
      'old-tip',
      expect.objectContaining({
        expectHistory: false,
        forceResume: true,
        profile: 'ops',
        tabTitle: 'Bot Chat',
        workspaceMode: 'bots',
        workspaceOwnerKey: 'bot:ops'
      })
    )
  })

  it('rejects when the open fails (a session deleted meanwhile), opening nothing else', async () => {
    const { openBotChatSession } = await import('./canonical-chat')
    hostMock.openSession.mockRejectedValue(new Error('session not found'))

    await expect(openBotChatSession('ops', 'old-tip')).rejects.toThrow('session not found')
    expect(hostMock.openSession.mock.calls.map((call: unknown[]) => call[0])).toEqual(['old-tip'])
    expect(requestForBotMock).not.toHaveBeenCalled()
  })
})
