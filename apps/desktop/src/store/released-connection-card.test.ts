// @vitest-environment jsdom
import type { ConnectionOperationTarget } from '@hermes/shared'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { handleInputRequestEvent } from '@/app/session/hooks/use-message-stream/gateway-event/input-requests'
import type { GatewayEventContext } from '@/app/session/hooks/use-message-stream/gateway-event/types'

import { $cards, isCardSettled, openCards } from './cards'
import { connectOffer, continueConnect, runTarget, skipRemainingTargets, skipTarget } from './connect-card'
import { connectionOwnerFor } from './connection-owner'
import { setPrimaryGateway, setPrimaryGatewayConnectionId } from './gateway'
import { $onboardingPhase } from './onboarding-phase'
import { $onboardingSession } from './onboarding-session'
import { answerParkedCard } from './parked-card-answers'
import { askReleased, type ReleasedOperation } from './released-connection-card'
import { resetServerRequestsForTests } from './server-requests'
import { _resetSessionOwnerHintsForTests, setSessionOwnerHint } from './session'
import { $sessionTiles } from './session-states'
import { $shellChoice, setPortalPreferred } from './shell-variant'

const linear: ConnectionOperationTarget = {
  action: 'install',
  kind: 'mcp',
  name: 'linear',
  required_env: [{ default: '', name: 'TOKEN', required: true, secret: true }],
  state: 'pending'
}

const gmail: ConnectionOperationTarget = {
  action: 'connect',
  kind: 'connector',
  name: 'gmail',
  state: 'failed'
}

const operation = (seq: number, targets: ConnectionOperationTarget[]): ReleasedOperation => ({
  deadline_at: 9e9,
  op_id: 'op-1',
  seq,
  targets,
  tool_call_id: 'call-1'
})

const rpc = vi.fn()
const card = () => $cards.get()['connection:op-1']
const offer = () => connectOffer(card())!

beforeEach(() => {
  rpc.mockResolvedValue({ status: 'ok' })
  setSessionOwnerHint('s1', { connectionId: 'local', profile: 'default' })
  // SAFETY: only `request` is called on the client.
  setPrimaryGateway({ request: rpc } as never)
  setPrimaryGatewayConnectionId('local')
})

afterEach(() => {
  $cards.set({})
  $onboardingSession.set(null)
  $sessionTiles.set([])
  $shellChoice.set(null)
  setPrimaryGateway(null)
  resetServerRequestsForTests()
  _resetSessionOwnerHintsForTests({ storage: true })
  vi.clearAllMocks()
})

const owner = { session_id: 's1', type: 'session' }

describe('a card of a gateway released before the card protocol', () => {
  // prettier-ignore
  it.each([
    ['consent with credentials', () => runTarget(offer(), 'linear', { TOKEN: 'x' }), 'connection.respond',
      { op_id: 'op-1', result: { targets: [{ env: { TOKEN: 'x' }, name: 'linear', status: 'approved' }] } }],
    ['a new link for a dead one', () => runTarget(offer(), 'gmail'), 'connectors.connect',
      { connectors: ['gmail'], reconnect: true }],
    ['one row skipped', () => skipTarget(offer(), 'linear'), 'connection.respond',
      { op_id: 'op-1', result: { targets: [{ name: 'linear', status: 'skipped' }] } }],
    ['not now', () => skipRemainingTargets(offer()), 'connection.respond',
      { op_id: 'op-1', result: { targets: [{ name: 'linear', status: 'skipped' }, { name: 'gmail', status: 'skipped' }] } }],
    ['continue', () => continueConnect(offer()), 'connection.respond', { op_id: 'op-1', result: { settled_by: 'continue' } }]
  ])('sends %s as the call that gateway takes', async (_name, press, method, params) => {
    askReleased(operation(1, [linear, gmail]), 's1')
    press()
    await vi.waitFor(() => expect(rpc).toHaveBeenCalledTimes(1))
    expect(rpc.mock.calls[0].slice(0, 2)).toEqual([method, { ...params, owner }])
  })

  it('can be answered again when the call fails or moves nothing', async () => {
    rpc.mockRejectedValueOnce(new Error('offline'))
    askReleased(operation(1, [linear]), 's1')
    skipTarget(offer(), 'linear')
    expect(card().requestId).toBeNull()
    await vi.waitFor(() => expect(card().requestId).not.toBeNull())
    expect(isCardSettled(card())).toBe(false)
    skipTarget(offer(), 'linear')
    await vi.waitFor(() => expect(rpc).toHaveBeenCalledTimes(2))
  })

  it('gives typed words back when the call that carries them fails', async () => {
    setPortalPreferred(false)
    $onboardingPhase.set('shown')
    $onboardingSession.set({ connectionId: null, runId: 'run-1', runtimeId: 's1', storedId: 'stored-1' })
    rpc.mockRejectedValueOnce(new Error('offline'))
    askReleased({ ...operation(1, []), display: { suggested: [] } }, 's1')
    const giveBack = vi.fn()
    expect(answerParkedCard('s1', 'my calendar', giveBack)).toBe(true)
    await vi.waitFor(() => expect(giveBack).toHaveBeenCalledTimes(1))
  })

  it('finds the gateway of a remote chat before any event named one for its runtime id', async () => {
    setSessionOwnerHint('stored-9', { connectionId: 'work', profile: 'default' })
    // SAFETY: only the two ids are read.
    $sessionTiles.set([{ runtimeId: 'rt-9', storedSessionId: 'stored-9' } as never])
    expect(await connectionOwnerFor('rt-9', 'connectors.connect')).toEqual({ connectionId: 'work', profile: 'default' })
  })
})

describe('the events of such a gateway', () => {
  const hear = (type: string, payload: ReleasedOperation) =>
    handleInputRequestEvent({
      deps: { sessionInterrupted: () => false, updateSessionState: vi.fn(), upsertToolCall: vi.fn() },
      event: { payload, type },
      payload,
      sessionId: 's1'
      // SAFETY: the parts the connection events read.
    } as unknown as GatewayEventContext)

  const update = (op_id: string, seq: number) =>
    hear('connection.update', { ...operation(seq, [linear]), op_id, owner } as ReleasedOperation)

  const open = () => openCards('s1').map(entry => [entry.card_id, entry.rev])

  it('move a card it asked for, and never open one it did not', () => {
    update('op-1', 1)
    expect(open()).toEqual([])
    hear('connection.request', operation(2, [linear]))
    update('op-1', 3)
    expect(open()).toEqual([['connection:op-1', 3]])
  })

  it('end the operation before, whose late update does not bring it back', () => {
    hear('connection.request', operation(1, [linear]))
    hear('connection.request', { ...operation(1, [gmail]), op_id: 'op-2' })
    update('op-1', 2)
    expect(open()).toEqual([['connection:op-2', 1]])
  })

  it('are ignored when they repeat a card this app holds', () => {
    hear('connection.request', { ...operation(1, [linear]), card_id: 'card_op-1' })
    expect(open()).toEqual([])
  })
})
