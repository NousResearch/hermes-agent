import { JsonRpcGatewayClient } from '@hermes/shared'
import type { GatewayEvent } from '@hermes/shared'
import { describe, expect, it } from 'vitest'

import { acceptExecutionEvent, executionAdmission, executionRejection } from './execution-authority'
import frames from './execution-authority.frames.json'

/**
 * `execution-authority.frames.json` is captured from the real owner
 * (`tests/gateway/fixtures/execution_frames_capture.py`): two successive
 * authority epochs each running one turn on the same session, then an idle
 * `rename` mutation. Nothing here fabricates a wire shape.
 */
interface ServerFrame {
  params: GatewayEvent & { seq?: number }
}


const owner1 = (frames as { epoch1: { frames: ServerFrame[] } }).epoch1.frames
const owner2 = (frames as { epoch2: { frames: ServerFrame[]; idle_mutation_frames: ServerFrame[]; paused_cancel_frames: ServerFrame[] } }).epoch2

class FakeWebSocket extends EventTarget {
  static OPEN = 1
  readyState = 1
  send(): void {}
  close(): void {}
}

function connectedClient(): { client: JsonRpcGatewayClient; socket: FakeWebSocket; received: GatewayEvent[] } {
  const socket = new FakeWebSocket()

  const client = new JsonRpcGatewayClient({
    socketFactory: () => socket as unknown as WebSocket,
    heartbeatIntervalMs: 0,
    heartbeatDeadlineMs: 0,
    connectTimeoutMs: 1000
  })

  const connecting = client.connect('ws://owner')
  socket.dispatchEvent(new Event('open'))
  void connecting
  const received: GatewayEvent[] = []
  client.onEvent(event => received.push(event))

  return { client, socket, received }
}

function deliver(socket: FakeWebSocket, frame: ServerFrame): void {
  socket.dispatchEvent(new MessageEvent('message', { data: JSON.stringify({ jsonrpc: '2.0', method: 'event', ...frame }) }))
}

function fence(authorities: Map<string, unknown>, event: GatewayEvent): boolean {
  return acceptExecutionEvent(authorities as never, 'session', event.type, event as unknown as Record<string, unknown>)
}

describe('execution authority fence over real owner frames', () => {
  it('accepts idle owner queue snapshots while rejecting retired owner snapshots', () => {
    const authorities = new Map()
    expect(acceptExecutionEvent(authorities, 's', 'message.complete', { authority_epoch: 2, execution_generation: 4 })).toBe(true)
    const snapshot = { payload: { authority_epoch: 2, execution_generation: 4, running: false, pending: [] } }
    expect(acceptExecutionEvent(authorities, 's', 'session.info', snapshot)).toBe(true)
    expect(acceptExecutionEvent(authorities, 's', 'session.info', { payload: { ...snapshot.payload, authority_epoch: 3 } })).toBe(true)
    expect(acceptExecutionEvent(authorities, 's', 'session.info', snapshot)).toBe(false)
  })

  it('ignores admission-only cancellations without retiring the current execution', () => {
    const authorities = new Map()
    acceptExecutionEvent(authorities, 's', 'message.start', { authority_epoch: 2, execution_generation: 4 })
    const before = authorities.get('s')
    expect(acceptExecutionEvent(authorities, 's', 'message.complete', {
      authority_epoch: 2, admission_id: 'queued', payload: { admission_id: 'queued', outcome: 'cancelled' }
    })).toBe(false)
    expect(authorities.get('s')).toBe(before)
    expect(before.terminal).toBe(false)
    expect(acceptExecutionEvent(authorities, 's', 'message.complete', {})).toBe(false)
  })
  it('installs authority from the first claimed frame and fences a retired epoch', () => {
    const { socket, received } = connectedClient()
    const authorities = new Map()
    const verdicts: Array<[string, boolean]> = []

    const stop = owner1.findIndex(frame => frame.params.type === 'message.complete')
    const retiredCompletion = owner1[stop]
    const owner1Live = owner1.slice(0, stop)
    const owner2Start = owner2.frames.findIndex(frame => frame.params.type === 'message.start')

    // Owner 1 starts a turn; owner 2 (a restarted gateway) takes the session over
    // before owner 1's completion reaches the viewer.
    for (const frame of [...owner1Live, ...owner2.frames.slice(owner2Start)]) { deliver(socket, frame) }
    deliver(socket, retiredCompletion)

    for (const event of received) { verdicts.push([event.type, fence(authorities, event)]) }

    const installed = authorities.get('session') as { epoch: string; generation: number; terminal: boolean; retiredEpochs: Set<string> }
    expect(installed).toBeDefined()
    expect(installed.epoch).toBe(String(owner2.frames[owner2Start].params.authority_epoch))
    expect(installed.generation).toBe(owner2.frames[owner2Start].params.execution_generation)
    expect(installed.retiredEpochs.has(String(owner1[1].params.authority_epoch))).toBe(true)
    // Every frame stamped by the live owners is admitted in order...
    expect(verdicts.slice(0, -1).every(([, ok]) => ok)).toBe(true)
    // ...and the retired owner's late completion is rejected and mutates nothing.
    expect(verdicts.at(-1)).toEqual(['message.complete', false])
    expect(authorities.get('session')).toBe(installed)
    expect(installed.terminal).toBe(true)
  })

  it('admits an idle session.updated after the terminal frame of the same owner', () => {
    const { socket, received } = connectedClient()
    const authorities = new Map()

    for (const frame of [...owner2.frames, ...owner2.idle_mutation_frames]) { deliver(socket, frame) }

    const verdicts = received.map(event => [event.type, fence(authorities, event)])
    expect(verdicts.at(-1)).toEqual(['session.updated', true])
    expect(verdicts.filter(([type]) => type === 'message.complete')).toEqual([['message.complete', true]])
  })

  it('keeps idle queue snapshots after a stamped turn; a queued cancellation is not a turn completion', () => {
    const { socket, received } = connectedClient()
    const authorities = new Map()

    // A viewer that watched owner 1's turn sees owner 2 admit its row (an idle snapshot), run it,
    // then cancel the head of a paused queue: owner snapshots, then the admission's own frame.
    for (const frame of [...owner1, ...owner2.frames, ...owner2.paused_cancel_frames]) { deliver(socket, frame) }

    const verdicts = received.map(event => [event.type, fence(authorities, event)])
    const tail = verdicts.slice(-owner2.paused_cancel_frames.length)
    expect(verdicts[owner1.length]).toEqual(['session.info', true])
    expect(tail).toEqual([['session.info', true], ['session.info', true], ['message.complete', false]])
    expect(authorities.get('session')).toMatchObject({ epoch: '2', generation: 2, terminal: true })
  })

  it("names a claimed execution's admission, never a queued row's cancellation", () => {
    const start = owner1.find(frame => frame.params.type === 'message.start')!.params
    const cancellation = owner2.paused_cancel_frames.at(-1)!.params

    expect(executionAdmission(start)).toBe(start.admission_id)
    expect(cancellation.admission_id).toEqual(expect.any(String))
    expect(executionAdmission(cancellation)).toBeNull()
  })

  it('names the fence reason that dropped a frame, and none for an admitted one', () => {
    const authorities = new Map()
    expect(acceptExecutionEvent(authorities, 's', 'message.start', { authority_epoch: 2, execution_generation: 4 })).toBe(true)
    expect(executionRejection(authorities, 's', 'message.start', { authority_epoch: 2, execution_generation: 4 })).toBeNull()
    expect(executionRejection(authorities, 's', 'message.complete', { authority_epoch: 2, execution_generation: 3 })).toBe('older_generation')
    expect(executionRejection(authorities, 's', 'session.info', { authority_epoch: 3, execution_generation: 1, payload: { running: true } })).toBeNull()
    expect(acceptExecutionEvent(authorities, 's', 'session.info', { authority_epoch: 3, execution_generation: 1, payload: { running: true } })).toBe(true)
    expect(executionRejection(authorities, 's', 'message.complete', { authority_epoch: 2, execution_generation: 4 })).toBe('retired_epoch')
    expect(acceptExecutionEvent(authorities, 's', 'message.complete', { authority_epoch: 3, execution_generation: 1 })).toBe(true)
    expect(executionRejection(authorities, 's', 'message.start', { authority_epoch: 3, execution_generation: 1 })).toBe('terminal_fence')
  })

  it('admits an unstamped idle session.info that names its generation, and strips one that does not', () => {
    const authorities = new Map()
    // A completed turn installs the fence baseline (stamped owner 2, generation 5).
    expect(acceptExecutionEvent(authorities, 's', 'message.start', { authority_epoch: 2, execution_generation: 5 })).toBe(true)
    expect(acceptExecutionEvent(authorities, 's', 'message.complete', { authority_epoch: 2, execution_generation: 5 })).toBe(true)

    // A committed model pick publishes its idle snapshot (gateway/_project_committed) with the
    // generation in the payload, not on the params: it must repaint the viewer, not be dropped
    // as a late straggler from a previous execution.
    expect(acceptExecutionEvent(authorities, 's', 'session.info', {
      payload: { execution_generation: 6, revision: 6, model: 'dogress-GLM-5.3-Flash' }
    })).toBe(true)

    // The pre-fix wire shape (unstamped, no generation) is exactly the late frame the fence
    // rejects, which is why a model pick never repainted after the first turn.
    expect(acceptExecutionEvent(authorities, 's', 'session.info', { payload: { model: 'dogress-GLM-5.3-Flash' } })).toBe(false)
  })
})
