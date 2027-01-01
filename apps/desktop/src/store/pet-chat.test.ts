import { beforeEach, describe, expect, it } from 'vitest'

import {
  $petChatBySession,
  $petChatFocus,
  appendPetChat,
  clearPetChat,
  mirrorPetChatThread,
  PET_CHAT_MAX_PER_SESSION,
  resetPetChat
} from './pet-chat'

describe('pet-chat store', () => {
  beforeEach(() => {
    resetPetChat()
  })

  it('stamps id and at on appended messages, keeping the payload fields', () => {
    appendPetChat('sess-a', { role: 'user', text: 'what happened?', taskId: 'btw_1' })

    const [msg] = $petChatBySession.get()['sess-a'] ?? []
    expect(msg?.role).toBe('user')
    expect(msg?.text).toBe('what happened?')
    expect(msg?.taskId).toBe('btw_1')
    expect(msg?.id).toBeTruthy()
    expect(msg?.at).toBeGreaterThan(0)
  })

  it('never mixes threads across sessions (the isolation contract)', () => {
    appendPetChat('sess-a', { role: 'user', text: 'about A' })
    appendPetChat('sess-b', { role: 'pet', text: 'about B' })
    appendPetChat('sess-a', { role: 'pet', text: 'A answer' })

    const bySession = $petChatBySession.get()
    expect(bySession['sess-a']?.map(m => m.text)).toEqual(['about A', 'A answer'])
    expect(bySession['sess-b']?.map(m => m.text)).toEqual(['about B'])
  })

  it('ignores blank session ids and blank text', () => {
    appendPetChat('  ', { role: 'user', text: 'orphan' })
    appendPetChat('sess-a', { role: 'user', text: '   ' })

    expect($petChatBySession.get()).toEqual({})
  })

  it('bounds each thread: oldest evicted, newest kept', () => {
    for (let i = 0; i < PET_CHAT_MAX_PER_SESSION + 5; i++) {
      appendPetChat('sess-a', { role: 'user', text: `msg ${i}` })
    }

    const thread = $petChatBySession.get()['sess-a'] ?? []
    expect(thread).toHaveLength(PET_CHAT_MAX_PER_SESSION)
    expect(thread[0]?.text).toBe('msg 5')
    expect(thread.at(-1)?.text).toBe(`msg ${PET_CHAT_MAX_PER_SESSION + 4}`)
  })

  it('clears one thread and no-ops on unknown keys', () => {
    appendPetChat('sess-a', { role: 'user', text: 'a' })
    appendPetChat('sess-b', { role: 'user', text: 'b' })

    clearPetChat('sess-a')
    clearPetChat('nope')

    expect($petChatBySession.get()['sess-a']).toBeUndefined()
    expect($petChatBySession.get()['sess-b']).toHaveLength(1)
  })

  it('mirrors the focused thread for the overlay panel (adopt, not merge)', () => {
    appendPetChat('s1', { role: 'user', text: 'main-side write' })

    mirrorPetChatThread('s1', [{ id: 'm1', role: 'pet', text: 'pushed answer', at: 2 }])

    expect($petChatFocus.get()).toBe('s1')
    expect($petChatBySession.get()['s1']?.map(m => m.text)).toEqual(['pushed answer'])
  })

  it('reset drops threads and the focus', () => {
    mirrorPetChatThread('s1', [])

    resetPetChat()

    expect($petChatFocus.get()).toBe('')
    expect($petChatBySession.get()).toEqual({})
  })
})