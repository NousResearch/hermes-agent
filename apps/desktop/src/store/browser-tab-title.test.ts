// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'
import type { SessionInfo } from '@/types/hermes'

import { makeSessionInfo } from '../test/session-info'

import { type BrowserTabStatus, browserTabTitle, installBrowserTabTitle } from './browser-tab-title'
import { $selectedStoredSessionId, $sessions, $unreadFinishedSessionIds, setSessions } from './session'
import { clearAllSessionStates, publishSessionState } from './session-states'
import { $sessionSeenCounts, $unreadFinishedMarkers } from './session-unread'

const row = (over: Partial<SessionInfo>): SessionInfo => makeSessionInfo({ message_count: 3, ...over })

const state = (storedId: string, over: { busy?: boolean; needsInput?: boolean } = {}) => ({
  ...createClientSessionState(storedId),
  ...over
})

const tabTitle = (over: Partial<BrowserTabStatus> = {}) =>
  browserTabTitle({ caption: 'Fix login', needsInput: false, unread: 0, working: false, ...over })

let uninstall = () => {}

function reset() {
  uninstall()

  uninstall = () => {}
  clearAllSessionStates()
  $sessions.set([])
  $selectedStoredSessionId.set(null)
  $sessionSeenCounts.set({})
  $unreadFinishedMarkers.set({})
  $unreadFinishedSessionIds.set([])
  delete document.documentElement.dataset.hermesDesktopHost
  document.title = 'Hermes'
}

describe('browserTabTitle', () => {
  it('names the tab after the chat, letting a blocking prompt speak over a running turn', () => {
    const idle = tabTitle()
    const working = tabTitle({ working: true })
    const blocked = tabTitle({ needsInput: true, working: true })

    // The chat names the tab; the app name is not appended to it.
    expect(idle).toBe('Fix login')
    // Each status marks the front of the idle title; a blocking prompt replaces
    // the running mark rather than joining it.
    expect(working).toBe('● Fix login')
    expect(blocked).toBe('⚠ Fix login')
    expect(blocked).toBe(tabTitle({ needsInput: true }))

    expect(tabTitle({ needsInput: true, unread: 2 })).toBe('(2) ⚠ Fix login')

    // Without a caption the title falls back to the app name alone.
    const bare = tabTitle({ caption: '' })
    expect(bare).toBe('Hermes')
    expect(tabTitle({ caption: '', unread: 1 })).toBe('(1) Hermes')
    expect(tabTitle({ caption: '', working: true })).toBe('● Hermes')
  })
})

describe('installBrowserTabTitle', () => {
  beforeEach(reset)
  afterEach(reset)

  it('follows the focused session and background status in a browser host', () => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    setSessions([row({ id: 's1', title: 'Fix login' }), row({ id: 's2', profile: 'writer', title: 'Draft essay' })])
    $selectedStoredSessionId.set('s1')
    uninstall = installBrowserTabTitle()

    expect(document.title).toBe(tabTitle())

    publishSessionState('r1', state('s1', { busy: true }))
    expect(document.title).toBe(tabTitle({ working: true }))

    // Another session blocks on an approval: the whole window needs the user.
    publishSessionState('r2', state('s2', { busy: true, needsInput: true }))
    expect(document.title).toBe(tabTitle({ needsInput: true, working: true }))

    // It finishes unwatched; the focused turn ends too, while being looked at.
    publishSessionState('r2', state('s2'))
    publishSessionState('r1', state('s1'))
    expect(document.title).toBe(tabTitle({ unread: 1 }))

    // Opening it reads it; a non-default profile names its owner.
    $selectedStoredSessionId.set('s2')
    $unreadFinishedSessionIds.set([])
    // Nothing is left to mark ahead of the caption, which names the owner.
    expect(document.title.startsWith('Draft essay')).toBe(true)
    expect(document.title).toContain('writer')
  })

  it('never puts unsent or untitled text in the tab', () => {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
    setSessions([row({ id: 's1', preview: 'my bank password is', title: null })])
    $selectedStoredSessionId.set('s1')
    uninstall = installBrowserTabTitle()

    expect(document.title).toBe('Hermes')
  })

  it('leaves the native window title alone', () => {
    setSessions([row({ id: 's1', title: 'Fix login' })])
    $selectedStoredSessionId.set('s1')
    uninstall = installBrowserTabTitle()
    publishSessionState('r1', state('s1', { busy: true }))

    expect(document.title).toBe('Hermes')
  })
})
