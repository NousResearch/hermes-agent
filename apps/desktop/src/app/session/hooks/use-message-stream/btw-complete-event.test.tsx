import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { notePetAsk, resetPetAsks, takePetAsk } from '@/store/pet-ask'
import { $petChatBySession, resetPetChat } from '@/store/pet-chat'
import { $petPluginMessage, resetPetPluginMessages } from '@/store/pet-plugin-messages'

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

describe('btw.complete event', () => {
  beforeEach(() => {
    resetPetAsks()
    resetPetPluginMessages()
    resetPetChat()
    mountStream()
  })

  afterEach(() => {
    cleanup()
    resetPetAsks()
    resetPetPluginMessages()
    resetPetChat()
    vi.restoreAllMocks()
  })

  // #99065: prompt.btw delivers the answer here. The slash-worker route
  // printed it after the stdout capture window closed, so only the ack rendered.
  it('appends the answer to the originating session as a system message', () => {
    emit('btw.complete', { task_id: 'btw_ab12cd', question: 'which file was that error in?', text: 'src/main.ts' })

    const message = lastMessage()

    expect(message?.role).toBe('system')
    expect(message?.id).toBe('btw-complete-btw_ab12cd')
    expect(stream.text()).toContain('src/main.ts')
  })

  it('keeps another session untouched when the event targets this one', () => {
    emit('btw.complete', { task_id: 'btw_1', text: 'for the other chat' }, OTHER_SID)

    expect(lastMessage()).toBeUndefined()
    expect(stream.text(OTHER_SID)).toContain('for the other chat')
  })

  it('drops an empty completion instead of appending a blank line', () => {
    emit('btw.complete', { task_id: 'btw_1', question: 'q', text: '   ' })

    expect(lastMessage()).toBeUndefined()
  })

  // `/pet ask` rides prompt.btw; the noted task id is what makes THIS event
  // speak through the pet's bubble and into the session's companion thread.
  it('echoes a /pet ask answer to the bubble and the companion thread, consuming the task id', () => {
    notePetAsk('btw_ab12cd')
    emit('btw.complete', { task_id: 'btw_ab12cd', question: 'what did we do?', text: 'We refactored the parser.' })

    expect($petPluginMessage.get()?.text).toContain('We refactored the parser.')
    expect($petChatBySession.get()[SID]?.map(m => m.text)).toEqual(['We refactored the parser.'])
    expect($petChatBySession.get()[SID]?.[0]?.taskId).toBe('btw_ab12cd')
    expect(takePetAsk('btw_ab12cd')).toBe(false)
  })

  it('leaves a plain /btw answer out of the pet bubble', () => {
    emit('btw.complete', { task_id: 'btw_plain', text: 'transcript only' })

    expect($petPluginMessage.get()).toBeNull()
    expect($petChatBySession.get()).toEqual({})
  })
})
