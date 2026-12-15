// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { SessionInfo } from '@/hermes'
import type { ChatMessage } from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'

import {
  dispatchNativeNotification,
  NATIVE_NOTIFICATION_KINDS,
  noteDesktopChatSession,
  setNativeNotifyEnabled,
  setNativeNotifyKind
} from './native-notifications'
import { __resetNativeNotifyBaselineForTests } from './notify-baseline'
import { $projectTree } from './project-tree'
import { $cronSessions, $unreadFinishedSessionIds, setActiveSessionId, setSelectedStoredSessionId } from './session'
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

function finishTurn(storedSessionId: string, messages: ChatMessage[] = []) {
  const runtimeId = `rt-${storedSessionId}`
  const working = { ...createClientSessionState(storedSessionId), busy: true }
  published.push(runtimeId)
  publishSessionState(runtimeId, working)
  publishSessionState(runtimeId, { ...working, busy: false, messages })
}

/** What `failAssistantMessage` leaves behind: the user's prompt, then an error card. */
function failedTurnMessages(error = 'The provider returned an error'): ChatMessage[] {
  return [
    { id: 'u1', parts: [{ text: 'build it', type: 'text' }], role: 'user' },
    { error, id: 'a1', parts: [], pending: false, role: 'assistant' }
  ] as ChatMessage[]
}

beforeEach(() => {
  notify.mockClear()
  desktopWindow.hermesDesktop = { notify } as unknown as Window['hermesDesktop']
  setNativeNotifyEnabled(true)

  for (const kind of NATIVE_NOTIFICATION_KINDS) {
    setNativeNotifyKind(kind, true)
  }

  $unreadFinishedSessionIds.set([])
  $cronSessions.set([])
  $projectTree.set([])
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
    // The title names the chat (its short id here: the test loads no sidebar row) and a click opens it.
    expect(notify).toHaveBeenCalledWith(
      expect.objectContaining({
        focusSessionId: behind,
        kind: 'turnDone',
        sessionId: `rt-${behind}`,
        title: expect.stringMatching(new RegExp(` — #${behind.slice(-6)}$`))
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

describe('a chat that failed out of view', () => {
  it('says the turn failed, not that a response is ready', () => {
    const onScreen = freshChat()
    const behind = freshChat()
    view(onScreen)

    finishTurn(behind, failedTurnMessages())

    expect($unreadFinishedSessionIds.get()).toEqual([behind])
    expect(notify).toHaveBeenCalledTimes(1)
    expect(notify).toHaveBeenCalledWith(
      expect.objectContaining({
        kind: 'turnError',
        title: expect.stringMatching(new RegExp(`^Turn failed — #${behind.slice(-6)}$`))
      })
    )
  })

  it('follows the Turn failed switch, not Response ready', () => {
    const onScreen = freshChat()
    const behind = freshChat()
    view(onScreen)
    setNativeNotifyKind('turnError', false)

    finishTurn(behind, failedTurnMessages())

    expect(notify).not.toHaveBeenCalled()
  })

  it('still alerts for a failure when Response ready is off', () => {
    const onScreen = freshChat()
    const behind = freshChat()
    view(onScreen)
    setNativeNotifyKind('turnDone', false)

    finishTurn(behind, failedTurnMessages())

    expect(notify).toHaveBeenCalledWith(expect.objectContaining({ kind: 'turnError' }))
  })

  it('alerts once when the stream already raised the error alert for this chat', () => {
    const onScreen = freshChat()
    const behind = freshChat()
    view(onScreen)
    setWindowState({ focused: false, hidden: true })
    noteDesktopChatSession(`rt-${behind}`)

    // status.ts raises its own turnError (with the error text) just before failAssistantMessage
    // settles the chat; the edge's alert for the same chat lands inside the throttle window.
    dispatchNativeNotification({
      body: 'The provider returned an error',
      kind: 'turnError',
      sessionId: `rt-${behind}`,
      title: 'Turn failed'
    })
    finishTurn(behind, failedTurnMessages())

    // Only the stream's alert (with the error text) went out; the edge's for the same chat was throttled.
    expect(notify).toHaveBeenCalledTimes(1)
    expect(notify).toHaveBeenCalledWith(expect.objectContaining({ body: 'The provider returned an error' }))
  })

  it('reports a reply that follows an earlier failed turn as a response', () => {
    const onScreen = freshChat()
    const behind = freshChat()
    view(onScreen)
    const earlierFailure = failedTurnMessages()
    const retried = [
      ...earlierFailure,
      { id: 'u2', parts: [{ text: 'try again', type: 'text' }], role: 'user' },
      { id: 'a2', parts: [{ text: 'done', type: 'text' }], role: 'assistant' }
    ] as ChatMessage[]

    finishTurn(behind, retried)

    expect(notify).toHaveBeenCalledWith(expect.objectContaining({ kind: 'turnDone' }))
  })
})

describe('a cron run that finishes out of view', () => {
  it('lights its dot but raises no alert', () => {
    const onScreen = freshChat()
    const run = freshChat()
    view(onScreen)
    $cronSessions.set([{ id: run, source: 'cron' } as SessionInfo])

    finishTurn(run)

    expect($unreadFinishedSessionIds.get()).toEqual([run])
    expect(notify).not.toHaveBeenCalled()
  })

  it('stays silent when only the live poll names the source', async () => {
    const { noteLiveSessionSource } = await import('./session-unread')
    const onScreen = freshChat()
    const run = freshChat()
    view(onScreen)
    noteLiveSessionSource(run, 'cron', null)

    finishTurn(run)

    expect(notify).not.toHaveBeenCalled()
  })
})

describe('a focused chat that is not the primary pane', () => {
  it('gets the turn-complete alert while Hermes is in the background', () => {
    const primary = freshChat()
    const tile = freshChat()
    // A focused tile: its stored id is the focus, while the active runtime id stays on the primary pane.
    publishSessionState(`rt-${tile}`, createClientSessionState(tile))
    published.push(`rt-${tile}`)
    setSelectedStoredSessionId(tile)
    setActiveSessionId(`rt-${primary}`)
    setWindowState({ focused: false, hidden: true })

    // Not tracked via noteDesktopChatSession: the focus alone makes it the chat on screen.
    dispatchNativeNotification({ kind: 'turnDone', sessionId: `rt-${tile}`, title: 'done' })

    expect(notify).toHaveBeenCalledTimes(1)
  })

  it('does not alert for another untracked chat', () => {
    const primary = freshChat()
    const tile = freshChat()
    const other = freshChat()
    publishSessionState(`rt-${other}`, createClientSessionState(other))
    published.push(`rt-${other}`)
    setSelectedStoredSessionId(tile)
    setActiveSessionId(`rt-${primary}`)
    setWindowState({ focused: false, hidden: true })

    dispatchNativeNotification({ kind: 'turnDone', sessionId: `rt-${other}`, title: 'done' })

    expect(notify).not.toHaveBeenCalled()
  })
})

describe('naming and opening the chat that finished', () => {
  it('names a chat held only in a project tree', () => {
    const onScreen = freshChat()
    const behind = freshChat()
    view(onScreen)
    $projectTree.set([
      {
        id: 'p1',
        name: 'app',
        path: '/work/app',
        previewSessions: [{ id: behind, title: 'Ship the invoice export' } as SessionInfo],
        repos: []
      }
    ] as never)

    finishTurn(behind)

    expect(notify).toHaveBeenCalledWith(
      expect.objectContaining({ title: expect.stringMatching(/ — Ship the invoice export$/) })
    )
  })

  it('opens the chat by its stored id when the runtime has no binding', () => {
    const onScreen = freshChat()
    view(onScreen)

    dispatchNativeNotification({
      kind: 'turnDone',
      sessionId: 'rt-dropped',
      storedSessionId: 'stored-dropped',
      title: 'done',
      unseen: true
    })

    expect(notify).toHaveBeenCalledWith(expect.objectContaining({ focusSessionId: 'stored-dropped' }))
  })
})
