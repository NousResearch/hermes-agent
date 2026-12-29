import { JsonRpcGatewayClient } from '@hermes/shared'
import { afterEach, expect, test, vi } from 'vitest'

import { HermesGateway } from './client'

afterEach(() => vi.restoreAllMocks())

const JOBS = [
  { index: 1, name: 'Check-in', summary: 'a' },
  { index: 2, name: 'Pack', summary: 'b' }
]

async function answerBatchedCard(answer: Record<string, unknown>) {
  vi.spyOn(JsonRpcGatewayClient.prototype, 'connect').mockResolvedValue()
  const replies: Record<string, unknown>[] = []
  vi.spyOn(JsonRpcGatewayClient.prototype, 'request').mockImplementation(async (method, params) => {
    if (method === 'session.resume') {
      return {
        session_id: 's',
        revision: 1,
        execution_generation: 2,
        prompts: [
          {
            kind: 'approval',
            prompt_id: 'card',
            execution_generation: 2,
            approval_kind: 'schedule',
            command: '<cronjob_manage>',
            choices: ['once', 'deny'],
            jobs: JOBS
          }
        ]
      } as never
    }

    if (method === 'approval.respond') {
      replies.push(params!)
    }

    return { status: 'resolved' } as never
  })
  const client = new HermesGateway()
  const shown: { respond: (result: Record<string, unknown>) => boolean }[] = []
  client.onRequest(request => {
    shown.push(request as never)
  })
  await client.connect('ws://localhost/api/ws?native_dial=fixture&ticket=first')
  await client.request('session.resume', { session_id: 's', profile: 'alpha' })
  shown[0].respond(answer)
  await vi.waitFor(() => expect(replies).toHaveLength(1))
  client.close()

  return replies[0]
}

test('Allow on a batched schedule card sends the kept jobs, or the gateway saves every job', async () => {
  const reply = await answerBatchedCard({ choice: 'once', include: [2] })
  expect(reply.choice).toBe('once')
  expect(reply.include).toEqual([2])
})

test('an answer without a selection sends no include', async () => {
  expect(await answerBatchedCard({ choice: 'deny' })).not.toHaveProperty('include')
})
