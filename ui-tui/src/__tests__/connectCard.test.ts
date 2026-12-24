import type { CardUpdatePayload, ConnectData, ConnectionOperationTarget } from '@hermes/shared/gateway-events'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { reportSettledCard } from '../app/cardPrompt.js'
import {
  $connectCard,
  dismissConnectCard,
  dropSettledConnectCard,
  pressConnectCard,
  resetConnectCardForTests,
  withdrawConnectCard
} from '../app/connectCard.js'
import { createServerRequestHandler } from '../app/createServerRequestHandler.js'
import { getOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { resetServerRequestsForTests } from '../app/serverRequestStore.js'

const linear: ConnectionOperationTarget = { action: 'install', kind: 'mcp', name: 'linear', state: 'pending' }

const gmail: ConnectionOperationTarget = {
  action: 'connect',
  alias: 'work',
  kind: 'connector',
  name: 'gmail',
  state: 'initiated'
}

const card = (rev: number, targets: ConnectionOperationTarget[], more: Partial<ConnectData> = {}) => ({
  card: { data: { op_id: 'op-1', targets, ...more }, type: 'connect' },
  card_id: 'card_1',
  rev,
  session_id: 's1',
  state: 'open',
  view: { actions: [], title: 'Connect' }
})

describe('the Connect card in the terminal', () => {
  const lines: string[] = []
  const respond = vi.fn()
  const bell = vi.fn()
  let handle: ReturnType<typeof createServerRequestHandler>

  const ask = (params: ReturnType<typeof card>, id: string) =>
    handle({ fail: vi.fn(), id, method: 'card', params: { ...params }, respond })

  // SAFETY: the fields the store reads, as the backend sends them.
  const update = (params: ReturnType<typeof card>) =>
    reportSettledCard(params as unknown as CardUpdatePayload, text => void lines.push(text))

  beforeEach(() => {
    lines.length = 0
    vi.clearAllMocks()
    resetOverlayState()
    resetServerRequestsForTests()
    resetConnectCardForTests()
    handle = createServerRequestHandler({ focusedSessionId: () => 's1', ringPromptBell: bell, setStatus: () => undefined })
  })

  it('answers the open question once, and rings once for a card that is asked again', () => {
    ask(card(1, [linear]), 'srq-1')
    withdrawConnectCard('srq-1')
    pressConnectCard('run:linear')
    expect(respond).not.toHaveBeenCalled()

    ask(card(2, [linear, gmail]), 'srq-2')
    pressConnectCard('run:linear', { 'TOKEN:linear': 'x' })
    pressConnectCard('run:linear', { 'TOKEN:linear': 'x' })
    expect(respond.mock.calls).toEqual([[{ action: 'run:linear', rev: 2, values: { 'TOKEN:linear': 'x' } }]])
    expect($connectCard.get()).toMatchObject({ data: { targets: [linear, gmail] }, requestId: null })
    expect(bell).toHaveBeenCalledTimes(1)
  })

  it('closes when it settles and says how each app ended', () => {
    ask(card(1, [linear, gmail]), 'srq-1')
    update({ ...card(3, [{ ...linear, state: 'skipped' }, { ...gmail, state: 'connected' }]), state: 'done' })
    expect(lines).toEqual([
      'linear: skipped',
      'gmail (work): connected',
      'Hermes named this gmail account work. Rename it anytime.'
    ])
    ask(card(2, [linear, gmail]), 'srq-late')
    expect(getOverlayState().connection).toBeNull()
  })

  it('dismissed while it finishes, it stays away and still says how it ended', () => {
    ask(card(1, [linear]), 'srq-1')
    dismissConnectCard('card_1')
    ask(card(2, [linear]), 'srq-2')
    expect($connectCard.get()).toBeNull()
    update({ ...card(3, [{ ...linear, state: 'connected' }]), state: 'done' })
    expect(lines).toEqual(['linear: connected'])
  })

  it('leaves the cards only the desktop draws to the desktop', () => {
    expect(ask(card(1, [], { display: { suggested: [] } }), 'srq-1')).toBe(false)
    expect(ask(card(1, [{ ...linear, kind: 'plugin' }]), 'srq-2')).toBe(false)
  })

  it('takes the press again when it could not be sent', () => {
    ask(card(1, [linear]), 'srq-1')
    respond.mockReturnValueOnce(false)
    pressConnectCard('run:linear')
    expect($connectCard.get()?.requestId).toBe('srq-1')
    pressConnectCard('run:linear')
    expect(respond).toHaveBeenCalledTimes(2)
    expect($connectCard.get()?.requestId).toBeNull()
  })

  it('after a resume drops the card that settled meanwhile, and no other', () => {
    const listed = [{ params: { card_id: 'card_1' } }]

    ask(card(1, [linear]), 'srq-1')
    const before = $connectCard.get()
    dropSettledConnectCard(before, listed)
    expect($connectCard.get()).not.toBeNull()

    ask(card(3, [linear]), 'srq-3')
    ask(card(1, [linear]), 'srq-1')
    dropSettledConnectCard(before, [])
    expect($connectCard.get()).toMatchObject({ requestId: 'srq-3', rev: 3 })

    dropSettledConnectCard($connectCard.get(), [{ params: { card_id: 'a_grant' } }])
    expect(getOverlayState().connection).toBeNull()
  })
})
