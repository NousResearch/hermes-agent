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

const remote = vi.hoisted(() => ({ setUnread: vi.fn(() => Promise.resolve({ ok: true })) }))

vi.mock('@/hermes', () => ({ setApiRequestProfile: () => {}, setSessionUnreadRemote: remote.setUnread }))

import { $activeGatewayProfile } from './profile'
import { $activeSessionId, $sessions, setSelectedStoredSessionId } from './session'
import { $chatViewCover, watchOpenedSessionReads, whenSessionDisplayed } from './session-display'
import { noteUserSessionOpen } from './session-open-intent'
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
  $chatViewCover.set('none')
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

  it('counts a focused tile only once its own runtime is bound to that chat', async () => {
    const then = vi.fn()
    whenSessionDisplayed('t', then, { owner: { profile: 'work' } })
    $sessionTiles.set([{ ownerProfile: 'work', storedSessionId: 't' }])
    onTile().set(true)
    focused().set('t')
    await flush()
    $sessionTiles.set([{ ownerProfile: 'work', runtimeId: 'rt-t', storedSessionId: 't' }])
    await flush()
    expect(then).not.toHaveBeenCalled() // a runtime id, but no transcript mirror yet

    publishSessionState('rt-t', createClientSessionState('other'))
    await flush()
    expect(then).not.toHaveBeenCalled() // that runtime shows another chat

    publishSessionState('rt-t', createClientSessionState('t'))
    await flush()
    expect(then).toHaveBeenCalledTimes(1)
  })

  it("does not take a tile showing another profile's same-id chat for the one opened", async () => {
    const then = vi.fn()
    whenSessionDisplayed('t', then, { owner: { profile: 'work' } })
    $sessionTiles.set([{ ownerProfile: 'home', runtimeId: 'rt-t', storedSessionId: 't' }])
    publishSessionState('rt-t', createClientSessionState('t'))
    onTile().set(true)
    focused().set('t')
    await flush()
    expect(then).not.toHaveBeenCalled()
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

  it("never clears the sidebar's unread flag for a chat opened in a profile the window has since left", async () => {
    remote.setUnread.mockClear()
    $activeGatewayProfile.set('work')
    $sessions.set([{ id: 'a', unread: true } as never])
    const stop = watchOpenedSessionReads()
    setSelectedStoredSessionId('a')
    focused().set('a')
    await flush()

    $activeGatewayProfile.set('home') // switched before the transcript came: home's list may hold its own 'a'
    showInMain('a', 'rt-a')
    await flush()
    await flush()
    expect(remote.setUnread).not.toHaveBeenCalled()

    $activeGatewayProfile.set('work')
    setSelectedStoredSessionId('a')
    showInMain('a', 'rt-a2', 'work')
    await flush()
    await flush()
    expect(remote.setUnread).toHaveBeenCalledTimes(1)
    stop()
    setSelectedStoredSessionId(null)
  })
})

describe('whenSessionDisplayed: owner, cover and the versioned receipt (PR #170300 review)', () => {
  it('does not take the same profile name served by another connection for the one opened', async () => {
    const then = vi.fn()
    whenSessionDisplayed('a', then, { owner: { connectionId: 'laptop', profile: 'default' } })
    focused().set('a')
    publishSessionState('rt-a', { ...createClientSessionState('a'), owner: { connectionId: 'server', profile: 'default' } })
    $activeSessionId.set('rt-a')
    await flush()
    expect(then).not.toHaveBeenCalled()

    publishSessionState('rt-a', { ...createClientSessionState('a'), owner: { connectionId: 'laptop', profile: 'default' } })
    await flush()
    expect(then).toHaveBeenCalledTimes(1)
  })

  it('does not count a transcript that loads under an overlay as seen', async () => {
    const then = vi.fn()
    whenSessionDisplayed('a', then)
    focused().set('a')
    $chatViewCover.set('overlay') // the user left the loading chat for Settings
    showInMain('a', 'rt-a')
    await flush()
    expect(then).not.toHaveBeenCalled()

    $chatViewCover.set('none')
    await flush()
    expect(then).toHaveBeenCalledTimes(1)
  })

  it('leaves an Inbox result to its versioned receipt: the sidebar never clears it unversioned', async () => {
    remote.setUnread.mockClear()
    $sessions.set([{ id: 'a', unread: true } as never])
    const stop = watchOpenedSessionReads()
    const inbox = vi.fn()
    whenSessionDisplayed('a', inbox, { purpose: 'inbox', versioned: true })
    setSelectedStoredSessionId('a')
    focused().set('a')
    showInMain('a', 'rt-a')
    await flush()
    await flush()
    expect(inbox).toHaveBeenCalledTimes(1)
    expect(remote.setUnread).not.toHaveBeenCalled()
    stop()
    setSelectedStoredSessionId(null)
  })
  it('asks for a fresh versioned receipt when the chat is selected again after its receipt fired', async () => {
    remote.setUnread.mockClear()
    $sessions.set([{ id: 'a', unread: true } as never])
    const stop = watchOpenedSessionReads()
    const reopen = vi.fn()
    whenSessionDisplayed('a', vi.fn(), { onReopen: reopen, purpose: 'inbox', versioned: true })
    setSelectedStoredSessionId('a') // the original open: its own selection is not a reopen
    expect(reopen).not.toHaveBeenCalled()
    focused().set('a')
    showInMain('a', 'rt-a')
    await flush()
    await flush()

    noteUserSessionOpen('a') // the user clicks the same chat again (the receipt failed)
    setSelectedStoredSessionId('a')
    await flush()
    expect(reopen).toHaveBeenCalledTimes(1)
    expect(remote.setUnread).not.toHaveBeenCalled() // never the unversioned clear

    focused().set('previous') // leaving the chat ends that open
    noteUserSessionOpen('a')
    setSelectedStoredSessionId('a')
    expect(reopen).toHaveBeenCalledTimes(1)
    stop()
    setSelectedStoredSessionId(null)
  })

  it('takes a fresh versioned receipt only from a deliberate open, never from a reconnect re-selecting the chat', async () => {
    remote.setUnread.mockClear()
    $sessions.set([{ id: 'a', unread: true } as never])
    const stop = watchOpenedSessionReads()
    const reopen = vi.fn()
    whenSessionDisplayed('a', vi.fn(), { onReopen: reopen, purpose: 'inbox', versioned: true })
    setSelectedStoredSessionId('a')
    focused().set('a')
    showInMain('a', 'rt-a')
    await flush()
    await flush()

    // The receipt was refused (another client marked the result unread). A reconnect resumes the open
    // chat, which selects it again with no click: that keeps the other client's choice.
    setSelectedStoredSessionId('a')
    await flush()
    expect(reopen).not.toHaveBeenCalled()
    expect(remote.setUnread).not.toHaveBeenCalled()

    noteUserSessionOpen('a') // the user opens it again (sidebar, Inbox, tab focus)
    setSelectedStoredSessionId('a')
    await flush()
    expect(reopen).toHaveBeenCalledTimes(1)
    expect(remote.setUnread).not.toHaveBeenCalled()

    noteUserSessionOpen('other') // a deliberate open of another chat is not this one's
    expect(reopen).toHaveBeenCalledTimes(1)
    stop()
    setSelectedStoredSessionId(null)
  })
})

describe('whenSessionDisplayed: a window nobody is looking at has not shown the transcript', () => {
  let visibility: DocumentVisibilityState = 'visible'
  let hasFocus = true

  // The window as the OS reports it: minimised = hidden; behind another app = visible, unfocused.
  class FakeDocument extends EventTarget {
    get visibilityState() {
      return visibility
    }

    hasFocus() {
      return hasFocus
    }
  }

  beforeEach(() => {
    visibility = 'visible'
    hasFocus = true
    vi.stubGlobal('document', new FakeDocument())
    vi.stubGlobal('window', new EventTarget())
  })

  afterEach(() => {
    vi.unstubAllGlobals()
    vi.useRealTimers()
  })

  it('holds the receipt while minimised, past the load timeout, and sends it once the window is viewed', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
    const then = vi.fn()
    whenSessionDisplayed('a', then, { purpose: 'inbox', versioned: true })
    focused().set('a')
    visibility = 'hidden' // minimised while the transcript loads
    hasFocus = false
    document.dispatchEvent(new Event('visibilitychange'))
    showInMain('a', 'rt-a')
    await flush()
    vi.advanceTimersByTime(5 * 60_000) // the transcript is there; only the user is not
    await flush()
    expect(then).not.toHaveBeenCalled()

    visibility = 'visible' // restored, but another app is still in front
    document.dispatchEvent(new Event('visibilitychange'))
    await flush()
    expect(then).not.toHaveBeenCalled()

    hasFocus = true
    window.dispatchEvent(new Event('focus'))
    await flush()
    expect(then).toHaveBeenCalledTimes(1)
  })

  it("never clears the sidebar's unread flag from a background window", async () => {
    remote.setUnread.mockClear()
    $sessions.set([{ id: 'a', unread: true } as never])
    hasFocus = false // behind another app (still "visible" on macOS)
    const stop = watchOpenedSessionReads()
    setSelectedStoredSessionId('a')
    focused().set('a')
    showInMain('a', 'rt-a')
    await flush()
    await flush()
    expect(remote.setUnread).not.toHaveBeenCalled()

    hasFocus = true
    window.dispatchEvent(new Event('focus'))
    await flush()
    await flush()
    expect(remote.setUnread).toHaveBeenCalledTimes(1)
    stop()
    setSelectedStoredSessionId(null)
  })
})
