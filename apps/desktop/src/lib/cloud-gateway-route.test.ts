import { afterEach, describe, expect, it, vi } from 'vitest'

import type { HermesApiRequest } from '@/global'

import { NO_GATEWAY_CODE, routeToAnsweringGateway } from './cloud-gateway-route'

function fakeApi(answers: Record<string, 'down' | 'ok' | 'refused'>) {
  const calls: string[] = []

  const api = async <T>(request: HermesApiRequest): Promise<T> => {
    const id = String(request.connectionId)
    calls.push(id)

    if (answers[id] === 'ok') {
      return { from: id } as T
    }

    throw new Error(answers[id] === 'refused' ? '409: {"detail":{"code":"install_account"}}' : 'connect ECONNREFUSED')
  }

  return { api, calls }
}

afterEach(() => vi.useRealTimers())

describe('routeToAnsweringGateway', () => {
  it('uses the local gateway when it answers', async () => {
    const { api, calls } = fakeApi({ local: 'ok', remote: 'ok' })

    await expect(routeToAnsweringGateway(api, () => 'remote')({ path: '/x' })).resolves.toEqual({ from: 'local' })
    expect(calls).toEqual(['local'])
  })

  it("falls back to the active connection's gateway when no local gateway answers", async () => {
    const { api, calls } = fakeApi({ local: 'down', remote: 'ok' })
    const route = routeToAnsweringGateway(api, () => 'remote')

    await expect(route({ path: '/x' })).resolves.toEqual({ from: 'remote' })
    await expect(route({ path: '/x' })).resolves.toEqual({ from: 'remote' })
    expect(calls).toEqual(['local', 'remote', 'remote'])
  })

  it('returns to the local gateway once the fallback is a minute old', async () => {
    const { api, calls } = fakeApi({ local: 'down', remote: 'ok' })
    let clock = 0
    const route = routeToAnsweringGateway(
      api,
      () => 'remote',
      () => clock
    )

    await route({ path: '/x' })
    clock = 61_000
    await route({ path: '/x' })
    expect(calls).toEqual(['local', 'remote', 'local', 'remote'])
  })

  it('lets a fallback expire under 30 s polling, so a local gateway that comes up wins again', async () => {
    vi.useFakeTimers()
    const answers: Record<string, 'down' | 'ok' | 'refused'> = { local: 'down', remote: 'ok' }
    const { api, calls } = fakeApi(answers)
    const route = routeToAnsweringGateway(api, () => 'remote')

    for (let poll = 0; poll < 6; poll += 1) {
      await route({ path: '/x' })
      vi.advanceTimersByTime(30_000)
    }

    // A fallback lasts a minute from when it was chosen, however often it is used: local is asked
    // again at 90 s (polls at 0, 30, ... 150 s), not never.
    expect(calls.filter(id => id === 'local')).toHaveLength(2)
    answers.local = 'ok'
    const seen: unknown[] = []

    for (let poll = 0; poll < 3; poll += 1) {
      seen.push(await route({ path: '/x' }))
      vi.advanceTimersByTime(30_000)
    }

    expect(seen.at(-1)).toEqual({ from: 'local' })
  })

  it('asks the local gateway passively, so reading Cloud accounts never starts a local runtime', async () => {
    const requests: HermesApiRequest[] = []

    const api = async <T>(request: HermesApiRequest): Promise<T> => {
      requests.push(request)

      if (request.connectionId === 'local') {
        throw new Error('no warm backend')
      }

      return { from: request.connectionId } as T
    }

    await expect(routeToAnsweringGateway(api, () => 'remote')({ path: '/x' })).resolves.toEqual({ from: 'remote' })
    expect(requests.map(({ connectionId, passive }) => [connectionId, passive ?? false])).toEqual([
      ['local', true],
      ['remote', false]
    ])
  })

  it("keeps a gateway's own refusal instead of asking another gateway", async () => {
    const { api, calls } = fakeApi({ local: 'refused', remote: 'ok' })

    await expect(routeToAnsweringGateway(api, () => 'remote')({ path: '/x' })).rejects.toThrow('409')
    expect(calls).toEqual(['local'])
  })

  it('says no gateway answered when neither does', async () => {
    const { api } = fakeApi({ local: 'down', remote: 'down' })

    await expect(routeToAnsweringGateway(api, () => 'remote')({ path: '/x' })).rejects.toMatchObject({
      code: NO_GATEWAY_CODE
    })
  })
})
