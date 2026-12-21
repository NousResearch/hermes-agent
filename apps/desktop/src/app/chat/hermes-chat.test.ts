import { atom } from 'nanostores'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const { openBotCanonicalChat, openSession, requestGatewayForAgent } = vi.hoisted(() => ({
  openBotCanonicalChat: vi.fn(),
  openSession: vi.fn(),
  requestGatewayForAgent: vi.fn()
}))

vi.mock('@/contrib/plugins-store', async () => {
  const { atom: makeAtom } = await import('nanostores')

  return { $pluginRecords: makeAtom<Record<string, { status: string }>>({}) }
})
vi.mock('@/plugins/hermes-bots/shared', () => ({ ID: 'hermes-bots' }))
vi.mock('@/plugins/hermes-bots/canonical-chat', () => ({ CANONICAL_CHAT_TITLE: 'Bot Chat', openBotCanonicalChat }))
vi.mock('@/store/connections', () => ({ $activeConnectionId: atom('local') }))
vi.mock('@/store/gateway', () => ({ requestGatewayForAgent }))
vi.mock('@/store/profile', () => ({ resolveActiveSourceOwnerRoute: () => null }))
vi.mock('@/app/open-session', () => ({ openSession }))

import { $pluginRecords } from '@/contrib/plugins-store'

import { MAIN_HERMES_PROFILE, openHermesChat } from './hermes-chat'

const pluginRecords = $pluginRecords as unknown as ReturnType<typeof atom<Record<string, { status: string }>>>

const navigate = vi.fn()

beforeEach(() => {
  pluginRecords.set({})
  openBotCanonicalChat.mockReset()
  openSession.mockReset()
  requestGatewayForAgent.mockReset()
})

describe("main Hermes's one ongoing chat before Bot Mode's door is loaded", () => {
  it('opens the registry row found by its name, at its live tip, never minting another', async () => {
    requestGatewayForAgent.mockResolvedValue({
      sessions: [{ id: 'bot-chat', resolved_id: 'bot-chat-2', title: 'Bot Chat' }]
    })

    expect(await openHermesChat(MAIN_HERMES_PROFILE, navigate)).toBe('bot-chat-2')
    expect(requestGatewayForAgent).toHaveBeenCalledTimes(1)
    expect(requestGatewayForAgent).toHaveBeenCalledWith('local', 'default', 'session.list', {
      include_hidden: true,
      limit: 20,
      title: 'Bot Chat'
    })
    expect(openSession).toHaveBeenCalledWith('bot-chat-2', navigate, 'in-place', {
      ownerRoute: undefined,
      workspaceMode: 'sessions'
    })
  })

  it('mints it hidden and titled when there is none, then opens the row holding the title', async () => {
    // Looked up first (adopt before mint), then again after the title write: a racing writer's row wins.
    const listings = [{ sessions: [] }, { sessions: [{ id: 'won', title: 'Bot Chat' }] }]
    requestGatewayForAgent.mockImplementation(async (_c, _p, method) =>
      method === 'session.list' ? listings.shift() : method === 'session.create' ? { session_id: 'rt', stored_session_id: 'mine' } : {}
    )

    expect(await openHermesChat(MAIN_HERMES_PROFILE, navigate)).toBe('won')
    expect(requestGatewayForAgent).toHaveBeenCalledWith('local', 'default', 'session.create', {
      follow_profile_config: true,
      hidden: true,
      title: 'Bot Chat'
    })
    expect(requestGatewayForAgent).toHaveBeenCalledWith('local', 'default', 'session.title', { session_id: 'rt', title: 'Bot Chat' })
    expect(openSession.mock.calls[0]![0]).toBe('won')
  })

  it("is Bot Mode's own door when Bot Mode is loaded, so both modes open the same chat", async () => {
    pluginRecords.set({ 'hermes-bots': { status: 'loaded' } })
    openBotCanonicalChat.mockResolvedValue({ openedId: 'bot-chat-2', registryId: 'bot-chat' })

    expect(await openHermesChat(MAIN_HERMES_PROFILE, navigate)).toBe('bot-chat-2')
    expect(openBotCanonicalChat).toHaveBeenCalledWith('default')
    expect(requestGatewayForAgent).not.toHaveBeenCalled()
    expect(openSession).not.toHaveBeenCalled()
  })
})
