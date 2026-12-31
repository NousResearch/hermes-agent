// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { handleInputRequestEvent } from '@/app/session/hooks/use-message-stream/gateway-event/input-requests'
import type { GatewayEventContext } from '@/app/session/hooks/use-message-stream/gateway-event/types'
import { clearStoppedTurnPanels } from '@/app/session/hooks/use-prompt-actions/stop-turn'
import { createClientSessionState } from '@/lib/chat-runtime'
import type { SessionInfo } from '@/types/hermes'

import {
  type ClarifyQuestion,
  type ClarifyRequest,
  clearClarifyRequest,
  clearSettledClarifyRequest,
  finalizeClarify,
  releaseClarifyEdits,
  setClarifyRequest,
  skipClarify
} from './clarify'
import { $clarifyEdits, editClarifyStage } from './clarify-edits'
import { clearSessionDraft, stashSessionDraft, takeSessionDraft } from './composer'
import { $gateway } from './gateway'
import { answerParkedCard } from './parked-card-answers'
import { rememberServerRequest, resetServerRequestsForTests } from './server-requests'
import { $sessions } from './session'
import { $sessionStates, publishSessionState } from './session-states'

const RUNTIME = 'runtime-1'
const TIP = 'stored-tip'
const ROOT = 'stored-root'

const target: ClarifyQuestion = {
  choices: ['staging', 'eu (Recommended)', 'us'],
  multiSelect: true,
  qid: 'q0',
  question: 'Which targets?'
}

const notes: ClarifyQuestion = { choices: null, multiSelect: false, qid: 'q1', question: 'Any notes?\nBe specific.' }

const ask = (overrides: Partial<ClarifyRequest> = {}): ClarifyRequest => {
  const request = { questions: [target, notes], requestId: 'srq-1', sessionId: RUNTIME, ...overrides }
  setClarifyRequest(request)

  return request
}

const type = (request: ClarifyRequest, qid: string, draft: string) =>
  editClarifyStage(request, qid, stage => ({ ...stage, draft, other: true }))

const pick = (request: ClarifyRequest, qid: string, choices: string[]) =>
  editClarifyStage(request, qid, stage => ({ ...stage, choices }))

const draftOf = (scope: string) => takeSessionDraft(scope).text

const NOTE = '> Any notes?\n> Be specific.\n\nkeep the cache'

function gatewayEvent(type: string, payload: Record<string, unknown>): GatewayEventContext {
  return {
    deps: { flushQueuedDeltas: vi.fn(), updateSessionState: vi.fn() } as unknown as GatewayEventContext['deps'],
    event: { payload, session_id: RUNTIME, type } as unknown as GatewayEventContext['event'],
    explicitSid: RUNTIME,
    fromActiveSource: () => true,
    isActiveEvent: true,
    occurredAt: 1_700_000_000,
    payload: payload as unknown as GatewayEventContext['payload'],
    scheduleConfigRefresh: vi.fn(),
    sessionId: RUNTIME
  }
}

const cancelled = () => handleInputRequestEvent(gatewayEvent('request.cancel', { id: 'srq-1', reason: 'interrupted' }))
const settled = () => handleInputRequestEvent(gatewayEvent('clarify.settled', { prompt_id: 'srq-1' }))

const openOnServer = (id: string) =>
  rememberServerRequest({ fail: vi.fn(), id, method: 'clarify', params: {}, respond: vi.fn() })

type Gateway = Parameters<typeof finalizeClarify>[0]
const gatewayThat = (request: () => Promise<unknown>) => ({ request: vi.fn(request) }) as unknown as Gateway

function reset() {
  clearClarifyRequest()
  $gateway.set(null)
  resetServerRequestsForTests()
  $sessionStates.set({})
  $sessions.set([])

  for (const scope of [RUNTIME, 'runtime-2', TIP, ROOT]) {
    clearSessionDraft(scope)
  }
}

// A routed chat: the request names the runtime, the composer keys its draft by the lineage root.
beforeEach(() => {
  reset()
  publishSessionState(RUNTIME, createClientSessionState(TIP))
  $sessions.set([{ _lineage_root_id: ROOT, id: TIP } as SessionInfo])
})

afterEach(reset)

describe('recovering unsent clarify edits', () => {
  it('hands back every unsent question, picks and typed text together, under the durable draft key', () => {
    const request = ask()
    pick(request, 'q0', ['staging', 'eu (Recommended)'])
    type(request, 'q0', 'and the canary')
    type(request, 'q1', 'keep the cache')

    cancelled()

    expect(draftOf(ROOT)).toBe(`> Which targets?\n\nstaging, eu\nand the canary\n\n${NOTE}`)
    expect(draftOf(TIP)).toBe('')
    expect(draftOf(RUNTIME)).toBe('')
  })

  it.each([
    ['request.cancel', cancelled],
    ['clarify.settled', settled],
    ['Stop', () => clearStoppedTurnPanels(RUNTIME)],
    ['a turn that ended with the request gone', () => clearSettledClarifyRequest(RUNTIME)]
  ])('recovers on %s, and once when the later removal paths run too', (_name, remove) => {
    type(ask(), 'q1', 'keep the cache')

    remove()
    cancelled()
    settled()
    clearSettledClarifyRequest(RUNTIME)
    clearStoppedTurnPanels(RUNTIME)

    expect(draftOf(ROOT)).toBe(NOTE)
    expect($clarifyEdits.get()).toEqual({})
  })

  it('keeps the card and its edits at a turn boundary while the server still waits', () => {
    openOnServer('srq-1')
    type(ask(), 'q1', 'keep the cache')

    clearSettledClarifyRequest(RUNTIME)

    expect($clarifyEdits.get()['srq-1']?.staged.q1?.draft).toBe('keep the cache')
    expect(draftOf(ROOT)).toBe('')
  })

  it.each([
    ['hello', 'hello\n\n'],
    ['hello\n', 'hello\n\n'],
    ['hello\n\n', 'hello\n\n']
  ])('adds the answer once after the saved draft %j, keeping its attachments', (saved, kept) => {
    const attachment = { id: 'url-1', kind: 'url' as const, label: 'link' }
    stashSessionDraft(ROOT, saved, [attachment])
    type(ask(), 'q1', 'keep the cache')

    cancelled()
    clearSettledClarifyRequest(RUNTIME)

    expect(takeSessionDraft(ROOT)).toEqual({ attachments: [attachment], text: `${kept}${NOTE}` })
  })

  it('joins a draft still saved under the tip id, which migrates with it', () => {
    stashSessionDraft(TIP, 'half a message', [])
    type(ask(), 'q1', 'keep the cache')

    cancelled()

    expect(draftOf(TIP)).toBe(`half a message\n\n${NOTE}`)
    expect(draftOf(ROOT)).toBe('')
  })

  it('still finds the durable draft after a reclaim dropped the runtime mapping', () => {
    type(ask(), 'q1', 'keep the cache')
    $sessionStates.set({})

    clearClarifyRequest(undefined, RUNTIME)

    expect(draftOf(ROOT)).toBe(NOTE)
    expect(draftOf(RUNTIME)).toBe('')
  })
})

describe('whose edits they are', () => {
  it('does not carry edits to a different request with the same wording', () => {
    type(ask(), 'q1', 'keep the cache')
    ask({ requestId: 'srq-2' })

    expect($clarifyEdits.get()['srq-2']).toBeUndefined()
    expect(draftOf(ROOT)).toBe(NOTE)
  })

  it('follows one request re-delivered under a new runtime id', () => {
    type(ask(), 'q1', 'keep the cache')
    ask({ sessionId: 'runtime-2' })
    clearClarifyRequest(undefined, RUNTIME)

    expect($clarifyEdits.get()['srq-1']?.staged.q1?.draft).toBe('keep the cache')
    expect(draftOf(ROOT)).toBe('')
  })

  it('leaves server-locked answers out, and lets a newer lock replace an older edit', () => {
    const request = ask({ lockedAnswers: { q0: '["us"]' } })
    // Focus alone marks the question; its stage still says what the server holds.
    editClarifyStage(request, 'q0', stage => ({ ...stage }))
    type(request, 'q1', 'an older thought')
    ask({ lockedAnswers: { q0: '["us"]', q1: 'locked elsewhere' } })

    cancelled()

    expect(draftOf(ROOT)).toBe('')
  })

  it('recovers an edit made on top of a locked answer, also after the same lock is replayed', () => {
    const lockedAnswers = { q0: '["us"]' }
    pick(ask({ lockedAnswers }), 'q0', ['staging'])
    ask({ lockedAnswers: { ...lockedAnswers } })

    cancelled()

    expect(draftOf(ROOT)).toBe('> Which targets?\n\nstaging')
  })
})

describe('edits that were sent or thrown away', () => {
  it('Skip discards them', () => {
    const request = ask()
    type(request, 'q1', 'keep the cache')

    skipClarify(request)

    expect($clarifyEdits.get()).toEqual({})
    expect(draftOf(ROOT)).toBe('')
  })

  it('does not hand back an answer the server settled before its last reply landed', async () => {
    const request = ask()
    type(request, 'q1', 'keep the cache')

    await finalizeClarify(
      gatewayThat(async () => {
        settled()

        return { status: 'ok' }
      }),
      request,
      { q1: 'keep the cache' }
    )

    expect($clarifyEdits.get()).toEqual({})
    expect(draftOf(ROOT)).toBe('')
  })

  it('hands them back when the gateway no longer took the answer', async () => {
    const request = ask()
    type(request, 'q1', 'keep the cache')

    await finalizeClarify(
      gatewayThat(async () => ({ status: 'expired' })),
      request,
      { q1: 'keep the cache' }
    )
    clearClarifyRequest(request.requestId, request.sessionId)

    expect(draftOf(ROOT)).toBe(NOTE)
  })

  it('hands them back when the send failed and the card went away meanwhile', async () => {
    const request = ask()
    type(request, 'q1', 'keep the cache')

    await expect(
      finalizeClarify(
        gatewayThat(async () => {
          cancelled()
          throw new Error('socket down')
        }),
        request,
        { q1: 'keep the cache' }
      )
    ).rejects.toThrow('socket down')
    expect(draftOf(ROOT)).toBe('')

    releaseClarifyEdits(request)

    expect(draftOf(ROOT)).toBe(NOTE)
  })

  it('hands back a card edit after the composer restored the failed words that carried it', async () => {
    $gateway.set(gatewayThat(() => Promise.reject(new Error('socket down'))) as ReturnType<typeof $gateway.get>)
    type(ask({ lockedAnswers: { q1: 'an older thought' } }), 'q1', 'keep the cache')

    // The last open question answered from the composer; the restore replaces that chat's whole draft.
    const restored = vi.fn(() => stashSessionDraft(ROOT, 'staging', []))
    expect(answerParkedCard(RUNTIME, 'staging', restored)).toBe(true)

    await vi.waitFor(() => expect(draftOf(ROOT)).toBe(`staging\n\n${NOTE}`))
    expect(restored).toHaveBeenCalledOnce()
  })
})
