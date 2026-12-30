// @vitest-environment jsdom
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { type OpenPreviewOwnerInput, resolveOpenPreviewOwner } from './preview-tab-owner'
import { $activeSessionId, $connection, $selectedStoredSessionId, $sessions } from './session'
import type * as SessionFocus from './session-focus'

// The focused-tile flag is derived from the layout tree; drive it directly.
const tileFocused = vi.hoisted(() => ({ atom: null as null | { set: (value: boolean) => void } }))

vi.mock('./session-focus', async importOriginal => {
  const actual = await importOriginal<typeof SessionFocus>()
  const $focusedSessionIsTile = atom(false)

  tileFocused.atom = $focusedSessionIsTile

  return { ...actual, $focusedSessionIsTile }
})

function input(overrides: Partial<OpenPreviewOwnerInput> = {}): OpenPreviewOwnerInput {
  return {
    activeRuntimeId: 'runtime-1',
    existing: undefined,
    explicitConnectionId: undefined,
    explicitProfile: undefined,
    focusedOwner: 'chat-1',
    owner: 'chat-1',
    runtimeId: 'runtime-1',
    viewedProfile: 'default',
    ...overrides
  }
}

/** The primary chat on screen is `chat-1`, bound to a runtime, on the viewed connection `local`. */
function primaryOnScreen() {
  $selectedStoredSessionId.set('chat-1')
  $activeSessionId.set('runtime-1')
  $connection.set({ connectionId: 'local' } as never)
}

afterEach(() => {
  $sessions.set([])
  $connection.set(null)
  $selectedStoredSessionId.set(null)
  $activeSessionId.set(null)
  tileFocused.atom?.set(false)
})

describe('resolveOpenPreviewOwner records only an owner route it can vouch for', () => {
  it('stamps the primary chat on screen with the viewed connection and profile', () => {
    primaryOnScreen()

    expect(resolveOpenPreviewOwner(input())).toEqual({ connectionId: 'local', ownerProfile: 'default' })
  })

  it('stamps no profile for a focused tile, a chat still loading, or an offscreen owner', () => {
    primaryOnScreen()
    tileFocused.atom!.set(true)
    // The connection rules are unchanged: the viewed one in front.
    expect(resolveOpenPreviewOwner(input())).toEqual({ connectionId: 'local' })

    tileFocused.atom!.set(false)
    $activeSessionId.set(null)
    expect(resolveOpenPreviewOwner(input())).toEqual({ connectionId: 'local' })

    $activeSessionId.set('runtime-1')
    expect(resolveOpenPreviewOwner(input({ focusedOwner: 'chat-1', owner: 'chat-9', runtimeId: 'runtime-9' }))).toEqual(
      {}
    )
  })

  it('takes one unambiguous session record, and none when rows of the id name two backends', () => {
    $sessions.set([{ connection_id: 'gateway-b', id: 'chat-1', profile: 'Work' }] as never)
    expect(resolveOpenPreviewOwner(input())).toEqual({ connectionId: 'gateway-b', ownerProfile: 'Work' })

    $sessions.set([
      { connection_id: 'gateway-b', id: 'chat-1', profile: 'Work' },
      { connection_id: 'gateway-c', id: 'chat-1', profile: 'Work' }
    ] as never)
    // The connection still follows the first row (unchanged); the profile is not vouched for.
    expect(resolveOpenPreviewOwner(input())).toEqual({ connectionId: 'gateway-b' })
  })

  it('never pairs a profile with a connection from another source', () => {
    primaryOnScreen()
    $sessions.set([
      { connection_id: 'gateway-b', id: 'chat-1', profile: 'default' },
      { connection_id: 'gateway-c', id: 'chat-1', profile: 'default' }
    ] as never)

    // Connection from the first row, primary-on-screen route on `local`: they disagree.
    expect(resolveOpenPreviewOwner(input())).toEqual({ connectionId: 'gateway-b' })
  })

  it('takes an explicit owner, with the viewed profile when it names none', () => {
    expect(resolveOpenPreviewOwner(input({ explicitConnectionId: 'gateway-c', explicitProfile: 'Research' }))).toEqual({
      connectionId: 'gateway-c',
      ownerProfile: 'Research'
    })
    expect(resolveOpenPreviewOwner(input({ explicitConnectionId: 'gateway-c', viewedProfile: 'bot-q' }))).toEqual({
      connectionId: 'gateway-c',
      ownerProfile: 'bot-q'
    })
  })

  it('keeps an existing stamp only for the same owner', () => {
    const existing = { connectionId: 'gateway-b', ownerProfile: 'work', sessionId: 'chat-1' }

    expect(resolveOpenPreviewOwner(input({ existing, focusedOwner: null }))).toEqual({
      connectionId: 'gateway-b',
      ownerProfile: 'work'
    })
    expect(
      resolveOpenPreviewOwner(input({ existing: { ...existing, sessionId: 'chat-0' }, focusedOwner: null }))
    ).toEqual({
      connectionId: 'gateway-b'
    })
  })
})
