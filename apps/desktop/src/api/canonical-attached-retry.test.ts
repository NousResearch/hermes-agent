// @vitest-environment node
import { expect, test } from 'vitest'

import { HermesGateway } from './client'

// Attached /retry on the canonical owner, through the REAL client layer against a fixture owner.
// The owner's closed `prompt.submit` has no truncation keys, so a truncating submit is split by
// `canonicalRedirect` into `session.mutate rewind` THEN `prompt.submit`: the rewind lands before
// admission is known. The attached /retry therefore sends a plain submit and never a rewind.
const IMAGE = { path: '/tmp/a.png', mime: 'image/png' }

async function wire(params: Record<string, unknown>, refuseSubmit: boolean, staleRewinds = 0) {
  const wsPackage = 'ws'
  const { WebSocketServer } = await import(wsPackage)
  const server = new WebSocketServer({ host: '127.0.0.1', port: 0 })
  await new Promise<void>(resolve => server.once('listening', resolve))
  const sent: Array<{ method: string; params: Record<string, unknown> }> = []
  let revision = 4

  server.on('connection', (socket: any) => {
    socket.on('message', (bytes: Buffer) => {
      const frame = JSON.parse(bytes.toString())
      const reply = (body: Record<string, unknown>) => socket.send(JSON.stringify({ jsonrpc: '2.0', id: frame.id, ...body }))

      if (frame.method === 'client.capabilities') {
        return reply({ result: { server_requests: [] } })
      }

      sent.push(frame)

      if (frame.method === 'session.resume') {
        return reply({
          result: { session_id: 's', stored_session_id: 's', revision, execution_generation: 2, running: false, messages: [], prompts: [] }
        })
      }

      if (frame.method === 'session.mutate') {
        revision += 1

        if (staleRewinds-- > 0) {
          return reply({ error: { code: 4001, message: 'revision_conflict', data: { reason: 'revision_conflict', revision, execution_generation: 2 } } })
        }

        return reply({ result: { session_id: 's', revision, rewound_count: 2 } })
      }

      if (refuseSubmit) {
        return reply({ error: { code: 4009, message: 'admission refused', data: { reason: 'attachment_rejected' } } })
      }

      return reply({
        result: { admission_id: frame.params.submission_id, ref: { session_id: 's' }, sequence: 1, status: 'streaming', outcome: null, authority_epoch: 1, execution_generation: 2 }
      })
    })
  })

  const client = new HermesGateway()

  try {
    const address = server.address() as { port: number }
    await client.connect(`ws://127.0.0.1:${address.port}/api/ws?native_dial=fixture&ticket=one-use`)
    const outcome = await client.request('prompt.submit', params).then(() => 'admitted', () => 'refused')

    return { outcome, methods: sent.map(frame => frame.method).filter(name => name !== 'session.resume'), sent }
  } finally {
    client.close()

    for (const socket of server.clients) {
      socket.terminate()
    }

    await new Promise<void>(resolve => server.close(() => resolve()))
  }
}

test('the attached /retry resend reaches the owner as one plain submit: never a rewind', async () => {
  const run = await wire({ session_id: 's', submission_id: 'r1', text: 'second question', attachments: [IMAGE] }, false)

  expect(run.outcome).toBe('admitted')
  expect(run.methods).toEqual(['prompt.submit'])
  const submit = run.sent.find(frame => frame.method === 'prompt.submit')!.params
  expect(submit).toMatchObject({ session_id: 's', text: 'second question', attachments: [IMAGE] })
  expect(Object.keys(submit).filter(key => key.includes('truncate'))).toEqual([])
})

test('a refused attached /retry admission destroyed nothing on the owner', async () => {
  const run = await wire({ session_id: 's', submission_id: 'r2', text: 'second question', attachments: [IMAGE] }, true)

  expect(run.outcome).toBe('refused')
  expect(run.methods).toEqual(['prompt.submit'])
})

// Why /retry no longer rides a truncating submit: the canonical split rewinds BEFORE admission, so a
// refused admission has already cut the turn. Pinned so a future atomic owner op is a visible change.
test('a truncating canonical submit is not atomic: the rewind lands before a refused admission', async () => {
  const run = await wire(
    { session_id: 's', submission_id: 'r3', text: 'again', attachments: [IMAGE], confirm_truncate: true, truncate_before_row_id: 9 },
    true
  )

  expect(run.outcome).toBe('refused')
  expect(run.methods).toEqual(['session.mutate', 'prompt.submit'])
})

// Edit or Restore while a reply runs: the rewind leaves right after the stop, and the stopped turn commits before
// it arrives. Only the stopped reply was saved, so the edit must not fail. A pick that waited for that turn commits
// right after it, so the first retry can meet a newer revision too. It never loops.
test.each([
  [1, 'admitted', ['session.mutate', 'session.mutate', 'prompt.submit']],
  [2, 'admitted', ['session.mutate', 'session.mutate', 'session.mutate', 'prompt.submit']],
  [3, 'refused', ['session.mutate', 'session.mutate', 'session.mutate']]
])('a rewind that met a newer revision is sent again, twice at most (%i refused: %s)', async (staleRewinds, outcome, methods) => {
  const run = await wire({ session_id: 's', submission_id: 'r4', text: 'again', confirm_truncate: true, truncate_before_row_id: 9 }, false, staleRewinds)

  expect(run).toMatchObject({ outcome, methods })
})
