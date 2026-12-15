// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { group, split } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import { $reviewOpen, $reviewScopeCwd, $reviewScopeTarget, closeReview, openReview } from '@/store/review'
import { $selectedStoredSessionId, $sessions } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'

import { handleDesktopBridgeEvent } from './desktop-bridge'
import type { GatewayEventContext } from './types'

vi.mock('@/app/right-sidebar/terminal/agent-terminal-stream', () => ({ writeAgentTerminalChunk: vi.fn() }))
vi.mock('@/app/right-sidebar/terminal/terminals', () => ({ closeAgentTerminalByProc: vi.fn() }))
vi.mock('@/store/composer-status', () => ({ ensureBackgroundProcessListed: vi.fn() }))
vi.mock('@/store/coding-status', async () => ({
  $repoStatusByCwd: (await import('nanostores')).atom({}),
  refreshRepoStatus: vi.fn(),
  repoStatusForCwd: () => ({ get: () => null })
}))

// The agent's focus_pane tool arrives as a pane.reveal event routed to the calling chat's session.
const reveal = (sessionId: string, isActiveEvent: boolean) =>
  handleDesktopBridgeEvent({
    event: { type: 'pane.reveal' },
    isActiveEvent,
    payload: { pane: 'review' },
    sessionId
  } as unknown as GatewayEventContext)

describe('focus_pane review from a split tile', () => {
  beforeEach(() => {
    ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = {
      git: { review: { list: vi.fn(async () => ({ files: [] })), shipInfo: vi.fn(async () => ({ ghReady: false })) } }
    }
    $selectedStoredSessionId.set('chat-a')
    $sessions.set([{ cwd: '/repo-a', id: 'chat-a' } as never, { cwd: '/repo-b', id: 'chat-b' } as never])
    $sessionTiles.set([{ runtimeId: 'rt-b', storedSessionId: 'chat-b' } as never])
    // Main chat and tile B side by side, both on screen.
    $layoutTree.set(
      split('row', [group(['workspace'], { id: 'g-main' }), group(['session-tile:chat-b'], { id: 'g-tile' })])
    )
    noteActiveTreeGroup('g-tile')
  })

  afterEach(() => {
    closeReview()
    $layoutTree.set(null)
    $sessionTiles.set([])
    $sessions.set([])
    $selectedStoredSessionId.set(null)
  })

  it("opens Review on the tile's repo, shipping to the tile's composer", () => {
    reveal('rt-b', false)

    expect($reviewOpen.get()).toBe(true)
    expect($reviewScopeCwd.get()).toBe('/repo-b')
    expect($reviewScopeTarget.get()).toBe('tile:chat-b')
  })

  it("keeps a Review pinned to the tile when the main chat's agent asks for Review", () => {
    openReview('/repo-b', 'tile:chat-b')

    reveal('rt-a', true)

    expect($reviewScopeCwd.get()).toBe('/repo-b')
    expect($reviewScopeTarget.get()).toBe('tile:chat-b')
  })

  // Closing the pinned tile drops its composer: the next request must not keep Review on that
  // closed chat's repo, where "Ask the agent to open PR" would post to nothing.
  it('drops a pin to a tile that has closed and opens Review for the asking chat', () => {
    openReview('/repo-b', 'tile:chat-b')
    $sessionTiles.set([])
    $layoutTree.set(group(['workspace'], { id: 'g-main' }))

    reveal('rt-a', true)

    expect($reviewScopeCwd.get()).toBeNull()
    expect($reviewScopeTarget.get()).toBe('main')
  })
})
