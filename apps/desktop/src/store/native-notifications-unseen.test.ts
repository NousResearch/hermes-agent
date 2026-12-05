import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createClientSessionState } from '@/lib/chat-runtime'

import {
  dispatchNativeNotification,
  NATIVE_NOTIFICATION_KINDS,
  setNativeNotifyEnabled,
  setNativeNotifyKind
} from './native-notifications'
import { __resetNativeNotifyBaselineForTests } from './notify-baseline'
import { $unreadFinishedSessionIds, setActiveSessionId, setSelectedStoredSessionId } from './session'
import { dropSessionState, publishSessionState } from './session-states'

// A chat that finishes while the user looks at another one lights its sidebar
// unread dot. The OS notification fires at that same edge, focused or not,
// so a background result in a chat left behind is not silent.

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
const initialHermesDesktop = desktopWindow.hermesDesktop
const notify = vi.fn().mockResolvedValue(true)
const published: string[] = []

function setWindowState({ focused, hidden }: { focused: boolean; hidden: boolean }) {
  Object.defineProperty(document, 'hidden', { configurable: true, value: hidden })
  Object.defineProperty(document, 'hasFocus', { configurable: true, value: () => focused })
}

let counter = 0

/** A fresh chat id per test dodges the per-(kind, session) throttle. */
function freshChat(): string {
  counter += 1

  return `chat-${counter}`
}

function view(storedSessionId: string) {
  setSelectedStoredSessionId(storedSessionId)
  setActiveSessionId(`rt-${storedSessionId}`)
}

function finishTurn(storedSessionId: string) {
  const runtimeId = `rt-${storedSessionId}`
  const working = { ...createClientSessionState(storedSessionId), busy: true }
  published.push(runtimeId)
  publishSessionState(runtimeId, working)
  publishSessionState(runtimeId, { ...working, busy: false })
}

beforeEach(() => {
  notify.mockClear()
  desktopWindow.hermesDesktop = { notify } as unknown as Window['hermesDesktop']
  setNativeNotifyEnabled(true)

  for (const kind of NATIVE_NOTIFICATION_KINDS) {
    setNativeNotifyKind(kind, true)
  }

  $unreadFinishedSessionIds.set([])
  setWindowState({ focused: true, hidden: false })
  __resetNativeNotifyBaselineForTests()
})

afterEach(() => {
  while (published.length > 0) {
    dropSessionState(published.pop()!)
  }

  setSelectedStoredSessionId(null)
  setActiveSessionId(null)

  if (initialHermesDesktop) {
    desktopWindow.hermesDesktop = initialHermesDesktop
  } else {
    delete desktopWindow.hermesDesktop
  }
})

describe('a chat that finishes out of view', () => {
  it('notifies while Hermes is focused on another chat', () => {
    const onScreen = freshChat()
    const behind = freshChat()
    view(onScreen)

    finishTurn(behind)

    expect($unreadFinishedSessionIds.get()).toEqual([behind])
    expect(notify).toHaveBeenCalledTimes(1)
    // The body names the chat (its short id here: the test loads no sidebar row) and a click opens it.
    expect(notify).toHaveBeenCalledWith(
      expect.objectContaining({
        body: `#${behind}`,
        focusSessionId: behind,
        kind: 'turnDone',
        sessionId: `rt-${behind}`
      })
    )
  })

  it('notifies while Hermes is in the background', () => {
    const onScreen = freshChat()
    const behind = freshChat()
    view(onScreen)
    setWindowState({ focused: false, hidden: true })

    finishTurn(behind)

    expect(notify).toHaveBeenCalledTimes(1)
  })

  it('stays silent for the chat on screen', () => {
    const onScreen = freshChat()
    view(onScreen)

    finishTurn(onScreen)

    expect($unreadFinishedSessionIds.get()).toEqual([])
    expect(notify).not.toHaveBeenCalled()
  })

  it('respects the Response ready switch', () => {
    const onScreen = freshChat()
    const behind = freshChat()
    view(onScreen)
    setNativeNotifyKind('turnDone', false)

    finishTurn(behind)

    expect($unreadFinishedSessionIds.get()).toEqual([behind])
    expect(notify).not.toHaveBeenCalled()
  })

  it('still settles the chat when the notification bridge fails', () => {
    const onScreen = freshChat()
    const behind = freshChat()
    view(onScreen)
    // A host without a working notify must not break the busy-to-idle transition.
    desktopWindow.hermesDesktop = {} as unknown as Window['hermesDesktop']
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)

    try {
      expect(() => finishTurn(behind)).not.toThrow()
      expect($unreadFinishedSessionIds.get()).toEqual([behind])
    } finally {
      warn.mockRestore()
    }
  })

  it('leaves the active chat behind an unfocused window to the turn-complete notification', () => {
    const active = freshChat()
    view(active)
    setWindowState({ focused: false, hidden: true })

    // The active chat out of focus (a tile in front, say) keeps one alert: the
    // turn-complete one, which carries the reply.
    dispatchNativeNotification({ kind: 'turnDone', sessionId: `rt-${active}`, title: 'done', unseen: true })

    expect(notify).not.toHaveBeenCalled()
  })
})
