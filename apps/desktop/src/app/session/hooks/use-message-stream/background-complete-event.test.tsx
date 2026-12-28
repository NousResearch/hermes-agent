import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { toChatMessages } from '@/lib/chat-messages'

import { type MessageStreamHarness, renderMessageStream } from './test-harness'

const SID = 'session-1'
const OTHER_SID = 'session-2'

let stream: MessageStreamHarness

function mountStream() {
  stream = renderMessageStream(SID)
}

function emit(type: GatewayEvent['type'], payload: GatewayEvent['payload'] = {}, sessionId = SID) {
  act(() => stream.handleEvent({ payload, session_id: sessionId, type }))
}

function lastMessage(id = SID) {
  return stream.state(id).messages.at(-1)
}

describe('background.complete event', () => {
  beforeEach(() => {
    mountStream()
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
  })

  // #97635: the finished background turn's response has to land in the
  // conversation that started it — the event carries the originating session
  // id, so the result is appended there instead of surfacing in an unlinked
  // bg_* session.
  it('appends the result to the originating session as a system message', () => {
    emit('background.complete', { task_id: 'bg_104613_385db3', text: 'the answer' })

    const message = lastMessage()

    expect(message?.role).toBe('system')
    expect(message?.id).toBe('background-complete-bg_104613_385db3')
    expect(stream.text()).toBe('[bg bg_104613_385db3]\nthe answer')
  })

  it('keeps another session untouched when the event targets this one', () => {
    emit('background.complete', { task_id: 'bg_1', text: 'for the other chat' }, OTHER_SID)

    expect(lastMessage()).toBeUndefined()
    expect(stream.text(OTHER_SID)).toBe('[bg bg_1]\nfor the other chat')
  })

  it('keeps a silent result readable in the background task’s own session', () => {
    const taskId = 'bg_quiet'
    const text = '[SILENT] No changes detected.'
    const messages = toChatMessages([{ role: 'assistant', content: text }])
    stream.states.set(taskId, { ...stream.state(taskId), messages })

    emit('background.complete', { task_id: taskId, text })

    expect(lastMessage()).toBeUndefined()
    expect(stream.text(taskId)).toBe(text)
  })

  it.each(['[SILENT]', '  [Silent] No changes detected.  ', 'Nothing changed.\r\n[SILENT]', 'SILENT', 'NO_REPLY'])(
    'keeps a silent completion (%j) out of the parent chat, including on replay',
    text => {
      const payload = Object.freeze({ task_id: 'bg_quiet', text })
      emit('background.complete', payload)
      emit('background.complete', { task_id: 'bg_visible', text: 'Build passed.' })
      act(() => stream.handleEvent({ payload, replayed: true, session_id: SID, type: 'background.complete' }))

      expect(stream.state(SID).messages.map(message => message.id)).toEqual(['background-complete-bg_visible'])
      expect(stream.text()).toBe('[bg bg_visible]\nBuild passed.')
    }
  )

  it.each(['Silent retry succeeded', 'The marker is [SILENT]', 'error: unexpected response\n[SILENT]'])(
    'keeps a normal result that mentions silence (%j)',
    text => {
      emit('background.complete', { task_id: 'bg_1', text })

      expect(stream.text()).toBe(`[bg bg_1]\n${text}`)
    }
  )

  it('appends without a task-id header when the backend omits the id', () => {
    emit('background.complete', { text: 'the answer' })

    expect(stream.text()).toBe('the answer')
  })

  it('drops an empty completion instead of appending a blank line', () => {
    emit('background.complete', { task_id: 'bg_1', text: '   ' })

    expect(lastMessage()).toBeUndefined()
  })
})
