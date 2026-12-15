// HermesClient over the real shared transport, against a scripted gateway socket: a turn survives a
// dropped connection, approvals reach the callback, and an incompatible gateway is refused for good.
import { afterEach, expect, it, vi } from 'vitest'

import { HermesClient, IncompatibleGatewayError, LostTurnError } from './index.js'

type Frame = { id: number; method: string; params: Record<string, unknown> }
type Answer = (params: Record<string, unknown>, socket: GatewaySocket) => unknown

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
      queueMicrotask(() => {
        try {
          this.message({ id: frame.id, jsonrpc: '2.0', result: answer(frame.params, this) })
        } catch (error) {
          this.message({ error, id: frame.id, jsonrpc: '2.0' })
        }
      })
    }
  }

  /** The gateway's rule: a prompt or control only reaches a session this socket is subscribed to. */
  subscribed(sessionId: unknown) {
    return this.sent.some(frame => ['session.create', 'session.resume'].includes(frame.method)
      && (frame.method === 'session.create' || frame.params.session_id === sessionId))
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
    'session.create': () => ({ authority_epoch: 1, messages: [], session_id: 'S1', subscription_id: 'sub-1' }),
    'prompt.submit': () => ({ admission_id: 'A1', status: 'queued' }),
    'prompt.receipt': () => ({ admission_id: 'A1', status: 'started' }),
    'session.resume': params => ({ authority_epoch: 1, messages: [], session_id: params.session_id, subscription_id: 'sub-1' })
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

it('denies a synchronous approval error and keeps the saved reply when Stop races completion', async () => {
  gateway()
  GatewaySocket.answers['approval.respond'] = () => ({ prompt_id: 'P1', status: 'resolved' })
  GatewaySocket.answers['prompt.cancel'] = () => ({ admission_id: 'A1', outcome: 'completed', status: 'terminal' })
  GatewaySocket.answers['prompt.receipt'] = () => ({ admission_id: 'A1', outcome: 'completed', result: { final_response: 'saved reply' }, status: 'terminal' })
  const client = await HermesClient.connect({ attach: grant, onApproval: () => { throw new Error('dialog unavailable') } })
  const thread = await client.startThread()
  const stop = new AbortController()
  const turn = thread.run('work', { signal: stop.signal })

  await vi.waitFor(() => expect(sentOf('prompt.submit')).toHaveLength(1))
  GatewaySocket.all[0]!.event({ payload: { choices: ['once', 'deny'], execution_generation: 3, prompt_id: 'P1' }, session_id: 'S1', type: 'approval.request' })
  await vi.waitFor(() => expect(sentOf('approval.respond')[0]?.params).toMatchObject({ choice: 'deny' }))
  stop.abort()
  await expect(turn).resolves.toMatchObject({ outcome: 'completed', text: 'saved reply' })
  client.close()
})

it('protects pending admission and refuses reuse of a released thread', async () => {
  gateway()
  GatewaySocket.answers['prompt.submit'] = () => ({ admission_id: 'A1', status: 'terminal' })
  GatewaySocket.answers['prompt.receipt'] = () => ({ admission_id: 'A1', outcome: 'completed', status: 'terminal' })
  const client = await HermesClient.connect({ attach: grant })
  const thread = await client.startThread()
  const turn = thread.run('work')

  expect(() => thread.release()).toThrow(/running/)
  await turn
  thread.release()
  await expect(thread.run('again')).rejects.toThrow(/released/)
  expect(sentOf('prompt.submit')).toHaveLength(1)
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

const refused = (code: number, message: string) => { throw { code, message } }
const onlySubscribed: Answer = (params, socket) => socket.subscribed(params.session_id)
  ? { admission_id: 'A1', status: 'queued' }
  : refused(4003, 'permission_denied: not subscribed')

it('resubscribes an idle thread and re-asks an approval opened while the connection was down', async () => {
  gateway()
  GatewaySocket.answers['prompt.submit'] = onlySubscribed
  GatewaySocket.answers['approval.respond'] = () => ({ prompt_id: 'P2', status: 'resolved' })
  const onApproval = vi.fn(() => 'deny')
  const client = await HermesClient.connect({ attach: grant, onApproval })
  const idle = await client.startThread()
  const busy = await client.resumeThread('S2')

  void busy.run('rm -rf build').catch(() => undefined)
  await vi.waitFor(() => expect(sentOf('prompt.submit')).toHaveLength(1))
  GatewaySocket.answers['session.resume'] = params => ({ authority_epoch: 2, messages: [], session_id: params.session_id,
    prompts: params.session_id === 'S2' ? [{ choices: ['once', 'deny'], command: 'rm -rf build', execution_generation: 7, kind: 'approval', prompt_id: 'P2' }] : [] })
  GatewaySocket.all[0]!.close()

  await vi.waitFor(() => expect(sentOf('approval.respond')).toHaveLength(1), { timeout: 5000 })
  expect(onApproval).toHaveBeenCalledWith(expect.objectContaining({ promptId: 'P2', threadId: 'S2' }))
  expect(sentOf('approval.respond')[0]!.params).toMatchObject({ choice: 'deny', execution_generation: 7, prompt_id: 'P2' })

  // The idle thread resubscribes on the new socket before its next prompt, so the gateway admits it.
  const next = idle.run('next').catch((error: unknown) => error)
  const second = GatewaySocket.all[1]!

  await vi.waitFor(() => expect(second.sent.filter(frame => frame.method === 'prompt.submit')).toHaveLength(1))
  const order = second.sent.map(frame => `${frame.method}:${String(frame.params.session_id ?? '')}`)

  expect(order.indexOf('session.resume:S1')).toBeLessThan(order.indexOf('prompt.submit:S1'))
  GatewaySocket.answers['prompt.receipt'] = () => ({ admission_id: 'A1', outcome: 'completed', result: { final_response: 'ok' }, status: 'terminal' })
  second.event({ admission_id: 'A1', session_id: 'S1', type: 'message.complete' })
  await expect(next).resolves.toMatchObject({ outcome: 'completed', text: 'ok' })
  client.close()
}, 15_000)

it('resends a stop and an approval answer that a dropped connection swallowed, asking once', async () => {
  gateway()
  let answer!: (choice: string) => void
  const onApproval = vi.fn(() => new Promise<string>(resolve => { answer = resolve }))
  const client = await HermesClient.connect({ attach: grant, onApproval })
  const thread = await client.startThread()
  const stop = new AbortController()
  const turn = thread.run('work', { signal: stop.signal })

  await vi.waitFor(() => expect(sentOf('prompt.submit')).toHaveLength(1))
  GatewaySocket.all[0]!.event({ payload: { choices: ['once', 'deny'], execution_generation: 3, prompt_id: 'P1' }, session_id: 'S1', type: 'approval.request' })
  await vi.waitFor(() => expect(onApproval).toHaveBeenCalledOnce())
  GatewaySocket.all[0]!.close()
  answer('once')
  stop.abort()
  GatewaySocket.answers['approval.respond'] = () => ({ prompt_id: 'P1', status: 'resolved' })
  GatewaySocket.answers['prompt.cancel'] = () => ({ admission_id: 'A1', outcome: 'interrupted', status: 'terminal' })
  GatewaySocket.answers['prompt.receipt'] = () => ({ admission_id: 'A1', outcome: 'interrupted', status: 'terminal' })

  await expect(turn).resolves.toMatchObject({ outcome: 'interrupted' })
  await vi.waitFor(() => expect(GatewaySocket.all[1]!.sent.map(frame => frame.method)).toEqual(expect.arrayContaining(['approval.respond', 'prompt.cancel'])))
  expect(onApproval).toHaveBeenCalledOnce()
  client.close()
}, 15_000)

it('reports a turn lost across a gateway restart, lets the caller discard it, and survives a failed receipt read', async () => {
  gateway()
  GatewaySocket.answers['prompt.resolve_unknown'] = () => ({ admission_id: 'A1', outcome: 'lost', status: 'terminal' })
  const client = await HermesClient.connect({ attach: grant })
  const thread = await client.startThread()
  const turn = thread.run('work')

  await vi.waitFor(() => expect(sentOf('prompt.submit')).toHaveLength(1))
  GatewaySocket.answers['prompt.receipt'] = () => ({ admission_id: 'A1', execution_generation: 5, outcome: null, status: 'unknown' })
  GatewaySocket.all[0]!.close()
  const lost = await turn.then(() => undefined, (error: unknown) => error)

  expect(lost).toBeInstanceOf(LostTurnError)
  expect(lost).toMatchObject({ admissionId: 'A1', executionGeneration: 5 })
  await thread.discardLostTurn(lost as LostTurnError)
  expect(sentOf('prompt.resolve_unknown')[0]!.params).toMatchObject({ admission_id: 'A1', execution_generation: 5, session_id: 'S1' })

  // A submit that settled at once, whose receipt read is refused: the run rejects instead of crashing the process.
  GatewaySocket.answers['prompt.submit'] = () => ({ admission_id: 'A2', status: 'terminal' })
  GatewaySocket.answers['prompt.receipt'] = () => refused(4004, 'not_found')
  await expect(thread.run('again')).rejects.toThrow(/not_found/)

  thread.release()
  await vi.waitFor(() => expect(sentOf('session.detach')).toHaveLength(1))
  expect((client as unknown as { threads: Map<string, unknown> }).threads.size).toBe(0)
  client.close()
}, 15_000)
