/**
 * First-click home bounce (community report, Aug 2026): clicking a bot whose
 * canonical Bot Chat had been COMPRESSED landed on the Bots home instead of
 * the chat, and only a second click got through.
 *
 * Root cause: openRosterBot claimed the center with the durable registry id,
 * but the session-focus edge that the open itself fired reports the
 * compression-lineage TIP. releaseStaleOpenBotChat compared tip !== registry
 * id, called the claim stale, released it, and the home reasserted over the
 * freshly opened chat. The second click "worked" only because the tip was
 * already focused, so no new focus edge fired to sabotage it.
 *
 * The fix is to carry BOTH identities: openBotCanonicalChat returns
 * registryId + openedId, the claim stores both, and focus on either one keeps
 * it.
 *
 * Ported from tests/bot-open-focus-identity.test.mjs.
 */

import type * as HermesSdk from '@hermes/plugin-sdk'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { RosterRow } from './types'

const { ackStoredSessionId, openBotCanonicalChat, prepareBotSource } = vi.hoisted(() => ({
  ackStoredSessionId: vi.fn(),
  openBotCanonicalChat: vi.fn(),
  prepareBotSource: vi.fn(async () => undefined)
}))

vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof HermesSdk>()

  return { ...sdk, ackStoredSessionId }
})

vi.mock('./canonical-chat', () => ({
  CANONICAL_CHAT_TITLE: 'Bot Chat',
  ensureBotMetadata: vi.fn(async () => ({})),
  notifyBotOpenFailure: vi.fn(),
  openBotCanonicalChat,
  prepareBotSource,
  PROFILE_SESSION_LIST_LIMIT: 200
}))

const { $openBotChat } = await import('./bot-state')
const { $lastRoster } = await import('./data')
const { openRosterBot } = await import('./roster-actions')
const { releaseStaleOpenBotChat } = await import('./roster-pane')

beforeEach(() => {
  vi.clearAllMocks()
  prepareBotSource.mockResolvedValue(undefined)
  $openBotChat.set(null)
  $lastRoster.set([])
})

describe('an open claims both identities of the chat it opened', () => {
  it('records the registry row and the lineage tip it actually navigated to', async () => {
    openBotCanonicalChat.mockResolvedValue({ openedId: 'tip-9', registryId: 'reg-1' })

    await openRosterBot({ connectionId: 'local', name: 'ops' } as RosterRow)

    expect($openBotChat.get()).toMatchObject({ openedRegistryId: 'reg-1', openedSessionId: 'tip-9' })
  })

  it('acks both resolved canonical identities under the owning profile even when the caller omitted canonical_session', async () => {
    openBotCanonicalChat.mockResolvedValue({ openedId: 'tip-9', registryId: 'reg-1' })

    await openRosterBot({
      connectionId: 'remote-a',
      name: 'alias-ops',
      sourceScoped: true,
      targetProfile: 'backend-ops'
    } as RosterRow)

    expect(ackStoredSessionId).toHaveBeenCalledWith('reg-1', 'backend-ops')
    expect(ackStoredSessionId).toHaveBeenCalledWith('tip-9', 'backend-ops')
  })

  it('hydrates canonical_session from the live roster when a Portal caller passes a bare RosterRow', async () => {
    $lastRoster.set([
      {
        canonical_session: { id: 'reg-1', resolved_id: 'tip-9', last_active: 100 },
        name: 'home'
      } as RosterRow
    ])
    openBotCanonicalChat.mockResolvedValue({ openedId: 'tip-9', registryId: 'reg-1' })

    await openRosterBot({ connectionId: 'local', name: 'home', sourceScoped: true, targetProfile: 'home' } as RosterRow)

    expect(ackStoredSessionId).toHaveBeenCalledWith('tip-9', 'home')
    expect(ackStoredSessionId).toHaveBeenCalledWith('reg-1', 'home')
    expect(openBotCanonicalChat).toHaveBeenCalledWith(
      expect.objectContaining({
        canonical_session: { id: 'reg-1', resolved_id: 'tip-9', last_active: 100 }
      }),
      expect.any(Object)
    )
  })

  it('does not ack unread markers when source activation fails before the Bot Chat opens', async () => {
    $lastRoster.set([
      {
        canonical_session: { id: 'reg-1', resolved_id: 'tip-9', last_active: 100 },
        name: 'home'
      } as RosterRow
    ])
    prepareBotSource.mockRejectedValueOnce(new Error('gateway unreachable'))

    const ok = await openRosterBot({
      connectionId: 'local',
      name: 'home',
      sourceScoped: true,
      targetProfile: 'home'
    } as RosterRow)

    expect(ok).toBe(false)
    expect(ackStoredSessionId).not.toHaveBeenCalled()
  })
})

describe('focus on either owned identity keeps the claim', () => {
  it('survives the tip focus edge the open itself fires', () => {
    $openBotChat.set({ key: 'k', openedRegistryId: 'reg-1', openedSessionId: 'tip-9' })

    releaseStaleOpenBotChat('tip-9')

    expect($openBotChat.get()).not.toBeNull()
  })

  it('survives focus reported as the durable registry id', () => {
    $openBotChat.set({ key: 'k', openedRegistryId: 'reg-1', openedSessionId: 'tip-9' })

    releaseStaleOpenBotChat('reg-1')

    expect($openBotChat.get()).not.toBeNull()
  })

  it('releases on a genuinely foreign session', () => {
    $openBotChat.set({ key: 'k', openedRegistryId: 'reg-1', openedSessionId: 'tip-9' })

    releaseStaleOpenBotChat('other-session')

    expect($openBotChat.get()).toBeNull()
  })

  it('releases a legacy draft claim as soon as any session takes focus', () => {
    // The newChat fallback has no registry id to compare against, so it only
    // yields once something is actually focused.
    $openBotChat.set({ key: 'k', openedRegistryId: '' })

    releaseStaleOpenBotChat('any')

    expect($openBotChat.get()).toBeNull()
  })
})
