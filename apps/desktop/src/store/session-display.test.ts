import { atom, type WritableAtom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'

// The focused pane is the layout's answer; drive it directly (main pane = the selection, or a tile).
const focus = vi.hoisted(() => ({ isTile: null as unknown, storedId: null as unknown }))

vi.mock('./session-focus', () => {
  focus.storedId = atom<null | string>(null)
  focus.isTile = atom(false)

  return { $focusedSessionIsTile: focus.isTile, $focusedStoredSessionId: focus.storedId, TILE_PANE_PREFIX: 'session-tile:' }
})

vi.mock('@/hermes', () => ({ setApiRequestProfile: () => {}, setSessionUnreadRemote: () => Promise.resolve({ ok: true }) }))

import { $activeSessionId, $sessions } from './session'
import { whenSessionDisplayed } from './session-display'
import { $sessionStates, $sessionTiles, publishSessionState } from './session-states'

const focused = () => focus.storedId as WritableAtom<null | string>
const onTile = () => focus.isTile as WritableAtom<boolean>
const flush = () => new Promise<void>(resolve => queueMicrotask(resolve))

/** The main pane shows `storedId` through runtime `runtimeId` (a resume that loaded its transcript). */
function showInMain(storedId: string, runtimeId: string, profile?: string) {
  publishSessionState(runtimeId, { ...createClientSessionState(storedId), ...(profile ? { owner: profile } : {}) })
  $activeSessionId.set(runtimeId)
}

beforeEach(() => {
  $sessions.set([])
  $sessionTiles.set([])
  $sessionStates.set({})
  onTile().set(false)
  focused().set('previous')
  showInMain('previous', 'rt-previous')
})

afterEach(() => {
  $sessionStates.set({})
  $activeSessionId.set(null)
})

describe('whenSessionDisplayed', () => {
  it('waits for the transcript, not the click: the previous chat still on screen is not it', async () => {
    const then = vi.fn()
    whenSessionDisplayed('a', then)

    focused().set('a') // selected; the previous chat's runtime is still the active one
    await flush()
    $activeSessionId.set(null) // the resume dropped it
    await flush()
    expect(then).not.toHaveBeenCalled()

    showInMain('a', 'rt-a')
    await flush()
    expect(then).toHaveBeenCalledTimes(1)
  })

  it('never fires for an open that fails or that the user leaves before it loads', async () => {
    const then = vi.fn()
    whenSessionDisplayed('a', then)
    focused().set('a')
    $activeSessionId.set(null) // resume refused / connection dropped: no runtime binds
    await flush()

    focused().set('b')
    showInMain('b', 'rt-b')
    await flush()
    focused().set('a')
    showInMain('a', 'rt-a')
    await flush()
    expect(then).not.toHaveBeenCalled()
  })

  it('lets the Inbox receipt and the sidebar clear for the same chat wait side by side', async () => {
    const sidebar = vi.fn()
    const inbox = vi.fn()
    whenSessionDisplayed('a', inbox, { purpose: 'inbox' })
    whenSessionDisplayed('a', sidebar)
    focused().set('a')
    showInMain('a', 'rt-a')
    await flush()
    expect([inbox.mock.calls.length, sidebar.mock.calls.length]).toEqual([1, 1])
  })

  it('counts a focused tile only once its own runtime is bound', async () => {
    const then = vi.fn()
    whenSessionDisplayed('t', then)
    $sessionTiles.set([{ storedSessionId: 't' }])
    onTile().set(true)
    focused().set('t')
    await flush()
    expect(then).not.toHaveBeenCalled()

    $sessionTiles.set([{ runtimeId: 'rt-t', storedSessionId: 't' }])
    await flush()
    expect(then).toHaveBeenCalledTimes(1)
  })

  it("does not take another profile's same-id session for the one that was opened", async () => {
    const then = vi.fn()
    whenSessionDisplayed('a', then, { owner: { profile: 'work' } })
    focused().set('a')
    showInMain('a', 'rt-home', 'home')
    await flush()
    expect(then).not.toHaveBeenCalled()

    showInMain('a', 'rt-work', 'work')
    await flush()
    expect(then).toHaveBeenCalledTimes(1)
  })

  it('counts an already-open chat as displayed at once', async () => {
    const then = vi.fn()
    focused().set('a')
    showInMain('a', 'rt-a')
    whenSessionDisplayed('a', then)
    await flush()
    expect(then).toHaveBeenCalledTimes(1)
  })
})
