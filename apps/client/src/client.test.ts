// HermesClient over the real shared transport, against a scripted gateway socket: a turn survives a
// dropped connection, approvals reach the callback, and an incompatible gateway is refused for good.
import { afterEach, expect, it, vi } from 'vitest'

import { HermesClient, IncompatibleGatewayError } from './index.js'

type Frame = { id: number; method: string; params: Record<string, unknown> }
type Answer = (params: Record<string, unknown>) => unknown

const CAPABILITIES = ['durable-admission-v1', 'event-replay-v1']

/** One gateway socket: answers each request from `answers`, records every frame. */
class GatewaySocket {
  static all: GatewaySocket[] = []
  static answers: Record<string, Answer> = {}
  readyState = 0
  sent: Frame[] = []
  private listeners = new Map<string, ((event: any) => void)[]>()

  constructor(readonly url: string) {
    GatewaySocket.all.push(this)
    queueMicrotask(() => { this.readyState = 1; this.emit('open', {}) })
  }

  addEventListener(type: string, callback: (event: any) => void) {
    this.listeners.set(type, [...(this.listeners.get(type) ?? []), callback])
  }

  send(text: string) {
    const frame = JSON.parse(text) as Frame

    this.sent.push(frame)
    const answer = GatewaySocket.answers[frame.method]

    if (answer) {
      queueMicrotask(() => this.message({ id: frame.id, jsonrpc: '2.0', result: answer(frame.params) }))
    }
  }

  close(code = 1006) {
    this.readyState = 3
    this.emit('close', { code })
  }

  event(params: Record<string, unknown>) {
    this.message({ jsonrpc: '2.0', method: 'event', params })
  }

  private message(body: unknown) {
    this.emit('message', { data: JSON.stringify(body) })
  }

  private emit(type: string, event: unknown) {
    for (const callback of this.listeners.get(type) ?? []) { callback(event) }
  }
}

const grant = async () => ({ instance_id: 'owner', profile_id: '/home/u/.hermes', protocols: [], url: 'ws://127.0.0.1:9/api/ws' })
const sentOf = (method: string) => GatewaySocket.all.flatMap(socket => socket.sent).filter(frame => frame.method === method)

function gateway(capabilities = CAPABILITIES) {
  vi.stubGlobal('WebSocket', GatewaySocket)
  GatewaySocket.answers = {
    'runtime.describe': () => ({ capabilities, session_create: { parameters: ['request_id', 'source', 'cwd'], sources: ['tool'] } }),
    'session.create': () => ({ authority_epoch: 1, messages: [], session_id: 'S1' }),
    'prompt.submit': () => ({ admission_id: 'A1', status: 'queued' }),
    'prompt.receipt': () => ({ admission_id: 'A1', status: 'started' }),
    'session.resume': () => ({ authority_epoch: 1, messages: [], session_id: 'S1' })
  }
}

afterEach(() => {
  vi.unstubAllGlobals()
  GatewaySocket.all = []
})

it('carries a running turn across a dropped connection and settles it from the receipt', async () => {
  gateway()
  const connect = vi.fn(grant)
  const client = await HermesClient.connect({ attach: connect })
  const thread = await client.startThread({ cwd: '/work' })
  const deltas: string[] = []
  const turn = thread.run('slow task', { onText: delta => deltas.push(delta) })

  await vi.waitFor(() => expect(sentOf('prompt.submit')).toHaveLength(1))
  expect(sentOf('session.create')[0]!.params).toMatchObject({ cwd: '/work', source: 'tool' })
  GatewaySocket.all[0]!.event({ admission_id: 'A1', payload: { text: 'work' }, session_id: 'S1', type: 'message.delta' })
  await vi.waitFor(() => expect(deltas).toEqual(['work']))

  // The turn ends while the socket is down; the redial resubscribes and reads the saved reply.
  GatewaySocket.answers['prompt.receipt'] = () => ({ admission_id: 'A1', outcome: 'completed', result: { final_response: 'work done' }, status: 'terminal' })
  GatewaySocket.all[0]!.close()
  await expect(turn).resolves.toEqual({ admissionId: 'A1', outcome: 'completed', text: 'work done' })

  expect(connect.mock.calls).toEqual([[true, false], [false, true]])
  expect(client.reconnects).toBe(1)
  expect(sentOf('session.resume')[0]!.params).toMatchObject({ session_id: 'S1' })
  expect(sentOf('prompt.submit')).toHaveLength(1)
  client.close()
}, 15_000)

it('asks the approval callback once per prompt and answers the gateway with its choice', async () => {
  gateway()
  GatewaySocket.answers['approval.respond'] = () => ({ prompt_id: 'P1', status: 'resolved' })
  const onApproval = vi.fn(() => 'once')
  const client = await HermesClient.connect({ attach: grant, onApproval })
  const thread = await client.startThread()

  void thread.run('remove build').catch(() => undefined)
  await vi.waitFor(() => expect(sentOf('prompt.submit')).toHaveLength(1))
  const ask = { execution_generation: 4, payload: { choices: ['once', 'deny'], command: 'rm -rf build', prompt_id: 'P1' }, session_id: 'S1', type: 'approval.request' }

  GatewaySocket.all[0]!.event(ask)
  GatewaySocket.all[0]!.event(ask)
  await vi.waitFor(() => expect(sentOf('approval.respond')).toHaveLength(1))
  expect(onApproval).toHaveBeenCalledOnce()
  expect(onApproval).toHaveBeenCalledWith({ choices: ['once', 'deny'], command: 'rm -rf build', description: undefined, promptId: 'P1', threadId: 'S1' })
  expect(sentOf('approval.respond')[0]!.params).toEqual({ choice: 'once', execution_generation: 4, prompt_id: 'P1', session_id: 'S1' })
  client.close()
})

it('refuses a gateway missing a required capability, with the fix, and never redials it', async () => {
  gateway(['event-replay-v1'])
  const connect = vi.fn(grant)
  const refused = HermesClient.connect({ attach: connect })

  await expect(refused).rejects.toThrow(IncompatibleGatewayError)
  await expect(refused).rejects.toThrow(/lacks durable-admission-v1.*Update Hermes to v0\.23\.1 or later/)
  await new Promise(resolve => setTimeout(resolve, 1500))
  expect(connect).toHaveBeenCalledOnce()
})
