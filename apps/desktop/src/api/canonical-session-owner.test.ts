// @vitest-environment node
import { expect, test, vi } from 'vitest'

import { HermesGateway } from './client'

// Exercise the production client and JSON-RPC transport; only the authority is a fixture.
async function ownerFixture() {
  const wsPackage = 'ws'
  const { WebSocketServer } = await import(wsPackage)
  const server = new WebSocketServer({ host: '127.0.0.1', port: 0 })
  await new Promise<void>(resolve => server.once('listening', resolve))
  const calls: Array<{ method: string; params: Record<string, unknown> }> = []
  const attaches: Array<{
    profile: unknown
    accept: (name?: string, profileId?: string) => void
    reject: () => void
    event: () => void
  }> = []

  server.on(
    'connection',
    (socket: { on: (event: 'message', handler: (bytes: Buffer) => void) => void; send: (data: string) => void }) => {
      socket.on('message', (bytes: Buffer) => {
        const frame = JSON.parse(bytes.toString())
        const reply = (body: object) => socket.send(JSON.stringify({ jsonrpc: '2.0', id: frame.id, ...body }))
        calls.push(frame)

        if (frame.method === 'session.resume') {
          attaches.push({
            profile: frame.params.profile,
            accept: (name = frame.params.profile ?? 'default', profileId = name) =>
              reply({
                result: {
                  session_id: 'same',
                  revision: 4,
                  execution_generation: 2,
                  replay_epoch: `epoch-${name}`,
                  info: { profile_name: name, profile_id: profileId },
                  messages: [],
                  prompts: []
                }
              }),
            reject: () => reply({ error: { code: 4001, message: 'not_found' } }),
            event: () =>
              socket.send(
                JSON.stringify({
                  jsonrpc: '2.0',
                  method: 'event',
                  params: {
                    type: 'session.info',
                    session_id: 'same',
                    payload: { revision: 4, execution_generation: 2 }
                  }
                })
              )
          })
        } else {
          reply({
            result:
              frame.method === 'prompt.submit'
                ? {
                    admission_id: 'accepted',
                    ref: { profile_id: frame.params.profile, session_id: 'same' },
                    status: 'queued'
                  }
                : { server_requests: [] }
          })
        }
      })
    }
  )
  const client = new HermesGateway()
  const url = `ws://127.0.0.1:${(server.address() as { port: number }).port}/api/ws?native_dial=fixture&ticket=fixture`
  await client.connect(url)

  return {
    client,
    calls,
    url,
    async attach(profile: string, method = 'session.resume') {
      const index = attaches.length
      // Handle a rejection immediately, including a close racing the response.
      const result = client.request(method, { session_id: 'same', profile }).then(
        value => ({ value, error: undefined }),
        error => ({ value: undefined, error })
      )
      await vi.waitFor(() => expect(attaches.length).toBeGreaterThan(index))

      return { ...attaches[index], result }
    },
    async close() {
      client.close()
      for (const socket of server.clients) {
        socket.terminate()
      }
      await new Promise<void>(resolve => server.close(() => resolve()))
    }
  }
}

const submit = (client: HermesGateway) => client.request('prompt.submit', { session_id: 'same', text: 'hello' })

test.each(['session.resume', 'session.activate'])(
  'a refused %s does not become a second session owner',
  async method => {
    const f = await ownerFixture()
    try {
      const owner = await f.attach('work')
      owner.accept()
      expect((await owner.result).error).toBeUndefined()
      const alternate = await f.attach('other', method)
      alternate.reject()
      expect((await alternate.result).error?.message).toContain('not_found')
      await expect(submit(f.client)).resolves.toMatchObject({ status: 'queued' })
      expect(f.calls.at(-1)?.params.profile).toBe('work')
    } finally {
      await f.close()
    }
  }
)

test.each([true, false])(
  'overlapping attachments retire only their own tentative route (failure first: %s)',
  async failureFirst => {
    const f = await ownerFixture()
    try {
      const failed = await f.attach('other')
      const owner = await f.attach('work')
      const events: string[] = []
      f.client.on('session.info', event => events.push(event.profile!))
      if (failureFirst) {
        failed.reject()
        await failed.result
        owner.event()
        await vi.waitFor(() => expect(events).toEqual(['work']))
      }
      owner.accept()
      expect((await owner.result).error).toBeUndefined()
      if (!failureFirst) {
        failed.reject()
        await failed.result
      }
      await expect(submit(f.client)).resolves.toMatchObject({ status: 'queued' })
      expect(f.calls.at(-1)?.params.profile).toBe('work')
    } finally {
      await f.close()
    }
  }
)

test('a late failure cannot erase a concurrent successful owner or hide genuine ambiguity', async () => {
  const f = await ownerFixture()
  try {
    const first = await f.attach('work')
    first.accept()
    await first.result
    const failed = await f.attach('other')
    const other = await f.attach('other')
    other.accept()
    await other.result
    failed.reject()
    await failed.result
    await expect(submit(f.client)).rejects.toThrow('several profiles')
    expect(f.calls.some(call => call.method === 'prompt.submit')).toBe(false)
    await expect(
      f.client.request('prompt.submit', { session_id: 'same', profile: 'other', text: 'hello' })
    ).resolves.toBeDefined()
    expect(f.calls.at(-1)?.params.profile).toBe('other')
  } finally {
    await f.close()
  }
})

test('early events keep the pending route and profile aliases remain one owner after a failed alias attach', async () => {
  const f = await ownerFixture()
  const events: string[] = []
  f.client.on('session.info', event => events.push(event.profile!))
  try {
    const pending = await f.attach('work')
    pending.event()
    await vi.waitFor(() => expect(events).toEqual(['work']))
    pending.accept('work', 'home-id')
    await pending.result
    const alias = await f.attach('home-id')
    expect(alias.profile).toBe('work')
    alias.reject()
    await alias.result
    const other = await f.attach('other')
    other.reject()
    await other.result
    await expect(submit(f.client)).resolves.toBeDefined()
    expect(f.calls.at(-1)?.params.profile).toBe('work')
  } finally {
    await f.close()
  }
})

test('concurrent home-ID and named attachments normalize pending aliases without discarding the successful owner', async () => {
  const f = await ownerFixture()
  try {
    const alias = await f.attach('home-id')
    const named = await f.attach('work')
    named.accept('work', 'home-id')
    await named.result
    await expect(submit(f.client)).resolves.toBeDefined()
    expect(f.calls.at(-1)?.params.profile).toBe('work')
    alias.reject()
    await alias.result
    await expect(submit(f.client)).resolves.toBeDefined()
    expect(f.calls.at(-1)?.params.profile).toBe('work')
  } finally {
    await f.close()
  }
})

test('a disconnected pending attach cannot contaminate a new socket owner', async () => {
  const f = await ownerFixture()
  try {
    const old = await f.attach('other')
    f.client.close()
    await f.client.connect(f.url)
    const owner = await f.attach('work')
    owner.accept()
    await owner.result
    expect((await old.result).error).toBeDefined()
    await expect(submit(f.client)).resolves.toBeDefined()
    expect(f.calls.at(-1)?.params.profile).toBe('work')
  } finally {
    await f.close()
  }
})
