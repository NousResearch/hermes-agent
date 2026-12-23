import { JsonRpcGatewayClient } from '@hermes/shared'
import { afterEach, expect, test, vi } from 'vitest'

import { HermesGateway } from './client'

afterEach(() => vi.restoreAllMocks())

// Equal stored session IDs under two profiles: a frame with an epoch neither snapshot named
// cannot be routed until an authoritative owner probe answers.
async function equalIdClient(
  resume: (profile: string, params: Record<string, unknown> | undefined) => Promise<unknown>,
  onRequest?: (method: string, params: Record<string, unknown> | undefined) => Promise<unknown> | undefined
) {
  vi.spyOn(JsonRpcGatewayClient.prototype, 'connect').mockResolvedValue()
  const calls: string[] = []
  const resumeParams: Array<Record<string, unknown> | undefined> = []

  vi.spyOn(JsonRpcGatewayClient.prototype, 'request').mockImplementation(async (method, params) => {
    calls.push(`${method}:${params?.profile}`)

    if (method === 'session.resume') {
      resumeParams.push(params)

      return (await resume(String(params?.profile), params)) as never
    }

    const custom = onRequest ? await onRequest(method, params) : undefined

    return (custom !== undefined ? custom : { status: 'resolved' }) as never
  })
  const client = new HermesGateway()
  await client.connect('ws://localhost/api/ws?native_dial=fixture&ticket=first')

  return { calls, client, emit: (event: Record<string, unknown>) => (client as any).handleEvent(event), resumeParams }
}

const snapshot = (profile: string, epoch: string) => ({ session_id: 'same', revision: 1, execution_generation: 2, replay_epoch: epoch, prompts: [], info: { profile_name: profile } })

test('a failed owner reconciliation is probed again by the next frame', async () => {
  let down = false

  const { calls, client, emit } = await equalIdClient(async profile => {
    if (down) { throw new Error('owner unavailable') }

    return snapshot(profile, `epoch-${profile}`)
  })

  await client.request('session.resume', { session_id: 'same', profile: 'alpha' })
  await client.request('session.resume', { session_id: 'same', profile: 'beta' })
  client.onAny(() => undefined)
  down = true
  const probes = () => calls.filter(call => call.startsWith('session.resume')).length - 2
  emit({ type: 'message.delta', session_id: 'same', replay_epoch: 'restarted', payload: { text: 'a' } })
  await vi.waitFor(() => expect(probes()).toBe(2))
  await new Promise(resolve => setTimeout(resolve, 0))
  emit({ type: 'message.delta', session_id: 'same', replay_epoch: 'restarted', payload: { text: 'b' } })
  await vi.waitFor(() => expect(probes()).toBe(4))
  client.close()
})

test('the frame that triggered a successful reconciliation is delivered to its owner', async () => {
  let restarted = false

  const { client, emit } = await equalIdClient(async profile =>
    snapshot(profile, restarted && profile === 'beta' ? 'beta-restarted' : `epoch-${profile}`))

  await client.request('session.resume', { session_id: 'same', profile: 'alpha' })
  await client.request('session.resume', { session_id: 'same', profile: 'beta' })
  const named: any[] = []
  const wildcard: any[] = []
  client.on('message.complete', event => named.push(event))
  client.onAny(event => { if (event.type === 'message.complete') { wildcard.push(event) } })
  restarted = true
  emit({ type: 'message.complete', session_id: 'same', replay_epoch: 'beta-restarted', payload: { text: 'done' } })
  await vi.waitFor(() => expect(named).toHaveLength(1))
  expect(named[0].profile).toBe('beta')
  expect(wildcard.map(event => event.profile)).toEqual(['beta'])
  client.close()
})

test('a prompt declined locally is shown again while the authority still lists it', async () => {
  const prompt = { kind: 'approval', prompt_id: 'pending', execution_generation: 2, command: 'build', choices: ['once'] }
  const { calls, client } = await equalIdClient(async () => ({ session_id: 's', revision: 1, execution_generation: 2, prompts: [prompt] }))
  const shown: any[] = []

  client.onRequest(request => {
    shown.push(request)

    if (shown.length === 1) { request.fail(-32603, 'session interrupted') }
  })
  await client.request('session.resume', { session_id: 's' })
  await client.request('session.resume', { session_id: 's' })
  expect(shown).toHaveLength(2)
  expect(calls.filter(call => call.startsWith('approval.respond'))).toHaveLength(0)
  client.close()
})

const longHistory = () =>
  Array.from({ length: 2000 }, (_, index) => ({
    role: index % 2 === 0 ? 'user' : 'assistant',
    content: `turn ${index}`
  }))

test('recoverCanonicalPrompt passes omit_messages and still re-delivers an open question on a long chat', async () => {
  const clarify = {
    kind: 'clarify',
    prompt_id: 'q-1',
    execution_generation: 2,
    question: 'Deploy now?',
    choices: ['yes', 'no']
  }
  const { client, resumeParams } = await equalIdClient(
    async (_profile, params) => ({
      session_id: 'bench-long',
      revision: 3,
      execution_generation: 2,
      prompts: [clarify],
      ...(params?.omit_messages === true
        ? { messages: [], messages_omitted: true, message_count: 2000 }
        : { messages: longHistory() })
    }),
    async method => {
      if (method === 'clarify.respond') {
        throw new Error('reply lost in flight')
      }
    }
  )
  const shown: any[] = []
  client.onRequest(request => { shown.push(request) })

  await client.request('session.resume', { session_id: 'bench-long', profile: 'default', omit_messages: true })
  expect(shown).toHaveLength(1)
  shown[0].respond({ answer: 'yes' })

  await vi.waitFor(() => expect(shown).toHaveLength(2))
  expect(resumeParams).toHaveLength(2)
  expect(resumeParams[1]?.omit_messages).toBe(true)
  expect(shown[1].params.questions[0].question).toBe('Deploy now?')
  client.close()
})

test('reconcileAmbiguousEvent passes omit_messages for every colliding owner and delivers open prompts', async () => {
  const approval = { kind: 'approval', prompt_id: 'a-1', execution_generation: 5, command: 'rm -rf tmp', choices: ['once'] }
  let restarted = false
  const { client, emit, resumeParams } = await equalIdClient(async (profile, params) => ({
    session_id: 'same',
    revision: restarted && profile === 'beta' ? 4 : 1,
    execution_generation: restarted && profile === 'beta' ? 5 : 2,
    replay_epoch: restarted && profile === 'beta' ? 'beta-new' : `epoch-${profile}`,
    prompts: restarted && profile === 'beta' ? [approval] : [],
    info: { profile_name: profile },
    ...(params?.omit_messages === true
      ? { messages: [], messages_omitted: true, message_count: 2000 }
      : { messages: longHistory() })
  }))

  const shown: any[] = []
  const delivered: any[] = []
  client.onRequest(request => { shown.push(request) })
  client.on('message.complete', event => delivered.push(event))

  await client.request('session.resume', { session_id: 'same', profile: 'alpha' })
  await client.request('session.resume', { session_id: 'same', profile: 'beta' })
  restarted = true
  emit({ type: 'message.complete', session_id: 'same', replay_epoch: 'beta-new', payload: { text: 'done' } })

  await vi.waitFor(() => expect(delivered).toHaveLength(1))
  const probes = resumeParams.slice(2)
  expect(probes).toHaveLength(2)
  expect(probes.every(params => params?.omit_messages === true)).toBe(true)
  expect(delivered[0].profile).toBe('beta')
  expect(shown).toHaveLength(1)
  expect(shown[0].params.command).toBe('rm -rf tmp')
  client.close()
})

test('recoverCanonicalPrompt and reconcileAmbiguousEvent tolerate an old server that ignores omit_messages', async () => {
  const full = longHistory()
  const clarify = { kind: 'clarify', prompt_id: 'q-old', execution_generation: 2, question: 'Continue?' }
  let restarted = false
  const { client, emit, resumeParams } = await equalIdClient(
    async profile => ({
      session_id: 'same',
      revision: 2,
      execution_generation: 2,
      replay_epoch: restarted && profile === 'beta' ? 'beta-2' : `epoch-${profile}`,
      prompts: profile === 'beta' ? [clarify] : [],
      info: { profile_name: profile },
      // Old server ignores `omit_messages` and returns the full message list without `messages_omitted`.
      messages: full
    }),
    async method => {
      if (method === 'clarify.respond') {
        throw new Error('socket blip')
      }
    }
  )

  const shown: any[] = []
  const delivered: any[] = []
  client.onRequest(request => { shown.push(request) })
  client.on('message.complete', event => delivered.push(event))

  await client.request('session.resume', { session_id: 'same', profile: 'alpha' })
  await client.request('session.resume', { session_id: 'same', profile: 'beta' })
  expect(shown).toHaveLength(1)

  shown[0].respond({ answer: 'ok' })
  await vi.waitFor(() => expect(shown).toHaveLength(2))
  expect(resumeParams[2]?.omit_messages).toBe(true)

  restarted = true
  emit({ type: 'message.complete', session_id: 'same', replay_epoch: 'beta-2', payload: { text: 'ok' } })
  await vi.waitFor(() => expect(delivered).toHaveLength(1))
  expect(delivered[0].profile).toBe('beta')
  expect(resumeParams.slice(3).every(params => params?.omit_messages === true)).toBe(true)
  client.close()
})
