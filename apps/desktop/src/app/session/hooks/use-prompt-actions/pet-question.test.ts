import { beforeEach, describe, expect, it, vi } from 'vitest'

import { resetPetAsks, takePetAsk } from '@/store/pet-ask'
import { $petChatBySession, resetPetChat } from '@/store/pet-chat'

import { sendPetQuestion } from './pet-question'

describe('sendPetQuestion', () => {
  beforeEach(() => {
    resetPetAsks()
    resetPetChat()
  })

  it('asks through prompt.btw with the pet persona and notes the task for the echo', async () => {
    const requestGateway = vi.fn(async (_method: string, _params?: Record<string, unknown>) => ({ task_id: 'btw_9' }))

    const result = await sendPetQuestion(requestGateway, 'sess-a', 'what happened?')

    expect(result).toEqual({ ok: true, taskId: 'btw_9' })
    expect(requestGateway).toHaveBeenCalledWith('prompt.btw', {
      session_id: 'sess-a',
      text: 'what happened?',
      persona: 'pet'
    })
    expect(takePetAsk('btw_9')).toBe(true)
    expect($petChatBySession.get()['sess-a']?.map(m => m.text)).toEqual(['what happened?'])
  })

  it('surfaces gateway errors without touching the registry or the thread', async () => {
    const requestGateway = vi.fn(async (_method: string, _params?: Record<string, unknown>) => {
      throw new Error('gateway down')
    })

    const result = await sendPetQuestion(requestGateway, 'sess-a', 'q?')

    expect(result).toEqual({ ok: false, error: 'gateway down' })
    expect($petChatBySession.get()).toEqual({})
  })

  it('still records the thread row when an old gateway returns no task id', async () => {
    const requestGateway = vi.fn(async (_method: string, _params?: Record<string, unknown>) => ({}))

    const result = await sendPetQuestion(requestGateway, 'sess-a', 'q?')

    expect(result).toEqual({ ok: true, taskId: undefined })
    expect($petChatBySession.get()['sess-a']).toHaveLength(1)
  })

  it('refuses cleanly without calling the gateway when no session is open', async () => {
    const requestGateway = vi.fn(async (_method: string, _params?: Record<string, unknown>) => ({ task_id: 'btw_1' }))

    const result = await sendPetQuestion(requestGateway, '   ', 'hello?')

    expect(result).toEqual({ ok: false, error: 'open a chat session first' })
    expect(requestGateway).not.toHaveBeenCalled()
    expect($petChatBySession.get()).toEqual({})
  })
})