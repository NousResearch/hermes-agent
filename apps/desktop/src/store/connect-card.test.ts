// @vitest-environment jsdom
import type { ConnectionOperationTarget } from '@hermes/shared'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { openCardRevisions, restoreOpenCards } from '@/app/session/hooks/use-session-actions/restore-open-cards'

import { $cards, CARD_ARG, dismissCards, dropCards, openCards, parkCard, toolCard, updateCard } from './cards'
import { connectOffer, dropSupersededConnectCards, runTarget, skipTarget } from './connect-card'
import { $onboardingPhase } from './onboarding-phase'
import { $onboardingSession } from './onboarding-session'
import { answerParkedCard } from './parked-card-answers'
import { askReleased, releasedCard } from './released-connection-card'
import { hasOpenServerRequest, rememberServerRequest, resetServerRequestsForTests } from './server-requests'
import { $shellChoice, setPortalPreferred } from './shell-variant'

const linear: ConnectionOperationTarget = {
  action: 'install',
  kind: 'mcp',
  launch: { kind: 'stdio', target: 'npx -y linear-mcp' },
  name: 'linear',
  required_env: [{ default: '', name: 'TOKEN', required: true, secret: true }],
  state: 'pending'
}

const notion: ConnectionOperationTarget = {
  action: 'install',
  kind: 'mcp',
  name: 'notion',
  state: 'pending'
}

const respond = vi.fn()

const card = (rev: number, targets: ConnectionOperationTarget[], cardId = 'card-1') => ({
  ...releasedCard(
    {
      deadline_at: 9e9,
      op_id: 'op-1',
      seq: rev,
      targets: structuredClone(targets),
      tool_call_id: 'call_0'
    },
    's1'
  ),
  card_id: cardId
})

function ask(params: ReturnType<typeof card>, id = `srq-${params.rev}`) {
  rememberServerRequest({
    fail: vi.fn(),
    id,
    method: 'card',
    params: { ...params },
    respond
  })

  return parkCard(params, id)
}

const offer = (id = 'card-1') => connectOffer($cards.get()[id])!

afterEach(() => {
  $cards.set({})
  $onboardingSession.set(null)
  $shellChoice.set(null)
  resetServerRequestsForTests()
  vi.clearAllMocks()
})

describe('the Connect card in the store', () => {
  it('keeps the parts a newer frame repeats, so an open form is not drawn again', () => {
    ask(card(1, [linear, notion]))
    const [before, other] = offer().targets
    ask(card(2, [linear, { ...notion, state: 'initiated' }]))
    expect(offer().targets[0]).toBe(before)
    expect(offer().targets[1]).not.toBe(other)
  })

  it('sends a press made between two questions with the next one, and drops one that is no longer offered', () => {
    ask(card(1, [linear, notion]))
    runTarget(offer(), 'notion')
    runTarget(offer(), 'linear', { TOKEN: 'hunter2' })
    expect(respond).toHaveBeenCalledTimes(1)
    expect([offer().busy('linear'), offer().busy('notion')]).toEqual([true, true])
    expect(JSON.stringify($cards.get())).not.toContain('hunter2')

    ask(card(2, [linear, notion]))
    expect(respond).toHaveBeenLastCalledWith({
      action: 'run:linear',
      rev: 2,
      values: { 'TOKEN:linear': 'hunter2' }
    })

    skipTarget(offer(), 'notion')
    ask(card(3, [linear]))
    expect(respond).toHaveBeenCalledTimes(2)
  })

  it('drops a held consent when what the row would run changed under it', () => {
    ask(card(1, [linear, notion]))
    runTarget(offer(), 'notion')
    runTarget(offer(), 'linear', { TOKEN: 'hunter2' })
    ask(card(2, [{ ...linear, launch: { kind: 'stdio', target: 'npx -y other-mcp' } }, notion]))
    expect(respond).toHaveBeenCalledTimes(1)
    expect(offer().busy('linear')).toBe(false)
  })

  it('a sent message frees the tool even while a press is carried out', () => {
    ask(card(1, [notion]))
    runTarget(offer(), 'notion')
    dismissCards('s1')
    ask(card(2, [notion]))
    expect(respond).toHaveBeenLastCalledWith({
      action: null,
      rev: 2,
      values: {}
    })
  })

  it('a row that names its card draws that one only, though a model uses the call id again', () => {
    const named = (cardId: string) => toolCard('s1', 'call_0', { [CARD_ARG]: cardId }, true).get()?.card_id ?? null

    ask(card(1, [linear]))
    expect([named('card-1'), named('an-earlier-one')]).toEqual(['card-1', null])
  })

  it('a row without a name takes the only card of its call, never an earlier finished one', () => {
    const row = (running: boolean) => toolCard('s1', 'call_0', {}, running).get()?.card_id ?? null

    ask(card(1, [notion]))
    expect(row(true)).toBe('card-1')
    updateCard('s1', { ...card(2, [notion]), state: 'done' })
    expect([row(true), row(false)]).toEqual([null, 'card-1'])
    ask(card(1, [linear], 'card-2'), 'srq-b')
    expect(row(false)).toBeNull()
  })

  it('a finished row never takes the open card of a later call with its id', () => {
    ask(card(1, [notion]))
    expect(toolCard('s1', 'call_0', {}, false).get()).toBeNull()
  })

  it('a waiting press that could not be sent goes with the next question', () => {
    ask(card(1, [notion]))
    skipTarget(offer(), 'notion')
    dismissCards('s1')
    respond.mockReturnValueOnce(false)
    ask(card(2, [notion]))
    ask(card(2, [notion]), 'srq-replayed')
    expect(respond.mock.calls.map(([answer]) => [answer.action, answer.rev])).toEqual([
      ['skip:notion', 1],
      [null, 2],
      [null, 2]
    ])
  })

  it('a second connect call takes the finished card before it off its row, and leaves an install card', () => {
    updateCard('s1', { ...card(1, [notion]), state: 'done' })
    updateCard('s1', {
      ...card(1, [{ ...notion, kind: 'plugin' }], 'install'),
      state: 'done'
    })
    ask(card(1, [linear], 'card-2'))
    dropSupersededConnectCards($cards.get()['card-2'])
    expect(Object.keys($cards.get())).toEqual(['install', 'card-2'])
  })

  it('only a list of apps takes typed words as its answer', () => {
    setPortalPreferred(false)
    $onboardingPhase.set('shown')
    $onboardingSession.set({ connectionId: null, runId: 'run-1', runtimeId: 's1', storedId: 'stored-1' })
    ask(card(1, [notion]))
    expect(answerParkedCard('s1', 'skip them')).toBe(false)

    const list = releasedCard({ deadline_at: 9e9, display: { suggested: [] }, op_id: 'op-2', seq: 1, targets: [] }, 's1')
    ask({ ...list, card_id: 'list' }, 'srq-list')
    expect(answerParkedCard('s1', 'my calendar')).toBe(true)
    expect(respond.mock.calls).toEqual([[{ action: 'say', rev: 1, values: { said: 'my calendar' } }]])
  })
})

describe('after a resume', () => {
  it('keeps the card the backend still waits on and drops the one that settled meanwhile', () => {
    ask(card(1, [notion]))
    ask(card(1, [linear], 'card-2'), 'srq-b')
    const held = openCardRevisions()
    // SAFETY: only the ids are read.
    const waits = restoreOpenCards({ open_requests: [{ id: 'srq-b', method: 'card', params: {} }] }, 's1', held)

    expect([waits, openCards('s1').map(entry => entry.card_id)]).toEqual([true, ['card-2']])
  })

  it('takes the copy for clients without cards only from a gateway that has no cards', () => {
    const operation = { deadline_at: 9e9, op_id: 'op-1', seq: 1, targets: [notion] }

    expect(restoreOpenCards({ pending_connection: { ...operation, card_id: 'card_op-1' } }, 's1', new Map())).toBe(false)
    expect(restoreOpenCards({ pending_connection: operation }, 's1', new Map())).toBe(true)
  })

  it('leaves a card that opened after the resume was asked for', () => {
    ask(card(1, [notion]))
    expect(restoreOpenCards({}, 's1', new Map())).toBe(true)
    dropCards(['card-1'])
    expect(restoreOpenCards({}, 's1', new Map())).toBe(false)
  })

  it('keeps a card that is between two questions, and the press waiting for the next', () => {
    ask(card(1, [linear, notion]))
    skipTarget(offer(), 'linear')
    skipTarget(offer(), 'notion')
    const live = { card_id: 'card-1', deadline_at: 9e9, op_id: 'op-1', seq: 1, targets: [linear, notion] }

    expect(restoreOpenCards({ pending_connection: live }, 's1', openCardRevisions())).toBe(true)
    ask(card(2, [{ ...linear, state: 'skipped' }, notion]))
    expect(respond).toHaveBeenLastCalledWith({ action: 'skip:notion', rev: 2, values: {} })

    expect(restoreOpenCards({}, 's1', openCardRevisions())).toBe(false)
  })

  it('keeps the newer card of a gateway without cards when the list is older', () => {
    const operation = (seq: number) => ({ deadline_at: 9e9, op_id: 'op-1', seq, targets: [notion] })

    askReleased(operation(2), 's1')
    expect(restoreOpenCards({ pending_connection: operation(1) }, 's1', openCardRevisions())).toBe(true)
    expect(openCards('s1')).toMatchObject([{ requestId: 'connection:op-1:2', rev: 2 }])
    expect(hasOpenServerRequest('connection:op-1:1')).toBe(false)
  })

  it('keeps a card that was asked again while the older list was on its way', () => {
    ask(card(1, [notion]))
    const held = openCardRevisions()
    ask(card(2, [notion]))
    // SAFETY: only the ids are read.
    restoreOpenCards({ open_requests: [{ id: 'srq-1', method: 'card', params: {} }] }, 's1', held)

    expect(openCards('s1')).toMatchObject([{ requestId: 'srq-2', rev: 2 }])
  })
})
