import { describe, expect, it } from 'vitest'

import type { HermesApiRequest } from '@/global'

import { NO_GATEWAY_CODE, toLocalGateway } from './cloud-gateway-route'

describe('toLocalGateway', () => {
  it('asks only the local gateway, passively, and never another connection', async () => {
    const requests: HermesApiRequest[] = []

    const api = async <T>(request: HermesApiRequest): Promise<T> => {
      requests.push(request)

      if (request.method === 'POST') {
        throw new Error('Request timed out') // a Start with no answer: surfaced, never re-sent
      }

      return { from: request.connectionId } as T
    }

    const route = toLocalGateway(api)

    await expect(route({ path: '/api/cloud/machines' })).resolves.toEqual({ from: 'local' })
    await expect(route({ body: {}, method: 'POST', path: '/api/cloud/agents/m1/start' })).rejects.toMatchObject({
      code: NO_GATEWAY_CODE
    })
    expect(requests.map(({ connectionId, passive }) => [connectionId, passive])).toEqual([
      ['local', true],
      ['local', true]
    ])
  })

  it("passes a gateway's own refusal through as it is", async () => {
    const refusal = new Error('404: {"detail":"Not Found"}')

    const api = async <T>(_request: HermesApiRequest): Promise<T> => {
      throw refusal
    }

    await expect(toLocalGateway(api)({ path: '/api/cloud/machines' })).rejects.toBe(refusal)
  })
})
