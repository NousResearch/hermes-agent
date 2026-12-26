import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { ChatMessage } from '@/lib/chat-messages'
import { $remoteLaunchActive, $remoteLaunchPicture } from '@/store/remote-launch'
import {
  $messages,
  $selectedStoredSessionId,
  $sessionResumeRequest,
  _resetSessionOwnerHintsForTests,
  requestSessionResume,
  setMessages,
  setSelectedStoredSessionId,
  setSessionOwnerHint,
  setSessions
} from '@/store/session'
import { saveTranscriptTail } from '@/store/transcript-tail-cache'

import { makeSessionInfo } from '../../../test/session-info'

import { showReopenedChat, useSavedChatPreview } from './use-saved-chat-preview'

const said = (text: string) => [{ id: text, role: 'user', parts: [{ type: 'text', text }] }] as ChatMessage[]
const shown = () => $messages.get().map(message => message.id)

function launch(localProfile: null | string) {
  vi.stubGlobal('hermesDesktop', { localProfile })
  const selected = { current: $selectedStoredSessionId.get() }

  const { rerender } = renderHook(({ chat, gateway }) => useSavedChatPreview(gateway, chat, selected), {
    initialProps: { chat: 'one' as null | string, gateway: 'connecting' }
  })

  return { go: (gateway: string, chat: null | string) => act(() => rerender({ chat, gateway })), selected }
}

beforeEach(() => {
  window.localStorage.clear()
  setSessions([makeSessionInfo({ id: 'one', profile: 'default' }), makeSessionInfo({ id: 'two', profile: 'default' })])
  saveTranscriptTail('one', said('first'), 'default')
  saveTranscriptTail('two', said('second'), 'default')
})

afterEach(() => {
  cleanup()
  setMessages([])
  setSelectedStoredSessionId(null)
  setSessions([])
  $remoteLaunchActive.set(false)
  $remoteLaunchPicture.set(null)
  $sessionResumeRequest.set(null)
  _resetSessionOwnerHintsForTests({ storage: true })
  window.history.replaceState(null, '', '/')
  vi.unstubAllGlobals()
})

it('shows the routed chat as it was saved until the gateway is up, then hands over an unopened chat', () => {
  showReopenedChat('one')
  const { go, selected } = launch('default')
  expect(shown()).toEqual(['first'])
  expect($selectedStoredSessionId.get()).toBe('one')

  // The user opens another chat, then a new one, while Hermes is still starting.
  go('connecting', 'two')
  expect(shown()).toEqual(['second'])
  go('connecting', null)
  expect(shown()).toEqual([])
  go('connecting', 'two')

  go('open', 'two')
  expect([shown(), $selectedStoredSessionId.get(), selected.current]).toEqual([[], null, null])

  // A dropped connection later is not a launch: the open chat keeps its live messages.
  setMessages(said('live'))
  go('closed', 'two')
  go('open', 'two')
  expect(shown()).toEqual(['live'])
})

it('shows nothing for a window that opens on another machine', () => {
  launch(null)
  expect(shown()).toEqual([])
  expect($selectedStoredSessionId.get()).toBeNull()
})

const alpha = { connectionId: 'local', profile: 'alpha' }
const beta = { connectionId: 'local', profile: 'beta' }

it.each([
  { expected: ['from beta'], name: 'the profile the launch reopens it through', open: () => requestSessionResume('twin', beta) },
  {
    expected: ['from beta'],
    name: 'the profile its route names',
    open: () => window.history.replaceState(null, '', '/#/twin?connection=local&profile=beta')
  },
  { expected: [], name: 'neither profile when nothing says which', open: () => undefined }
])('shows a chat id two profiles share from $name', ({ expected, open }) => {
  vi.stubGlobal('hermesDesktop', { localProfile: 'alpha' })
  setSessions([
    makeSessionInfo({ connection_id: 'local', id: 'twin', profile: 'alpha' }),
    makeSessionInfo({ connection_id: 'local', id: 'twin', profile: 'beta' })
  ])
  saveTranscriptTail('twin', said('from alpha'), alpha)
  saveTranscriptTail('twin', said('from beta'), beta)
  setSessionOwnerHint('twin', alpha)
  setSessionOwnerHint('twin', beta)

  open()
  showReopenedChat('twin')

  expect(shown()).toEqual(expected)
})

it('shows a compressed chat saved for a remote launch under any of its ids, and no other chat', () => {
  $remoteLaunchActive.set(true)
  $remoteLaunchPicture.set({
    lastMessages: said('saved'),
    lastSessionId: 'root',
    sessions: [makeSessionInfo({ _lineage_root_id: 'root', id: 'tip' }), makeSessionInfo({ id: 'two' })]
  } as never)

  const messagesFor = (id: string) => {
    showReopenedChat(id)

    return shown()
  }

  expect(['root', 'tip', 'two'].map(messagesFor)).toEqual([['saved'], ['saved'], []])
})
