import { act, renderHook, waitFor } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { deferred } from '@/test/deferred'

import { useModelCatalog } from './use-model-catalog'

const getGlobalModelOptions = vi.hoisted(() => vi.fn())

vi.mock('@/hermes', () => ({ getGlobalModelOptions, profileScopeKey: () => 'default' }))

interface Options {
  providers: { models: string[]; name: string; slug: string }[]
}

const list = (...slugs: string[]): Options => ({ providers: slugs.map(slug => ({ models: [slug], name: slug, slug })) })

/** Each request waits until the test answers it, in the order it was sent. */
function setup() {
  const requests: ReturnType<typeof deferred<Options>>[] = []

  getGlobalModelOptions.mockImplementation(() => {
    const request = deferred<Options>()
    requests.push(request)

    return request.promise
  })

  const epoch = { current: 0 }
  const { result } = renderHook(() => useModelCatalog(undefined, epoch))
  const load = () => act(async () => void result.current.load().then(show => act(() => void show())))
  const refresh = () => act(async () => void result.current.refresh())

  return {
    answer: (index: number, options: Options) => act(async () => requests[index].resolve(options)),
    epoch,
    fail: (index: number, message: string) => act(async () => requests[index].reject(new Error(message))),
    load,
    refresh,
    requests,
    result,
    shown: () => result.current.providers.map(provider => provider.slug)
  }
}

beforeEach(() => {
  getGlobalModelOptions.mockReset()
})

describe('useModelCatalog', () => {
  it.each([
    ['last', [0, 1]],
    ['first', [1, 0]]
  ] as const)('keeps the live list when a cached list requested later answers %s', async (_label, order) => {
    const page = setup()
    await page.refresh()
    await page.load()

    for (const index of order) {
      await page.answer(index, list(index === 0 ? 'live' : 'cached'))
    }

    expect(page.shown()).toEqual(['live'])
  })

  it('shows a cached list requested after the live one arrived', async () => {
    const page = setup()
    await page.refresh()
    await page.answer(0, list('live'))
    await page.load()
    await page.answer(1, list('cached'))
    expect(page.shown()).toEqual(['cached'])
  })

  it.each(['cached', 'live'] as const)('ignores an earlier %s answer that arrives after a later one', async kind => {
    const page = setup()
    const request = kind === 'live' ? page.refresh : page.load
    await request()
    await request()
    await page.answer(1, list('newer'))
    await page.answer(0, list('older'))
    expect(page.shown()).toEqual(['newer'])
  })

  it('asks again when a provider key was saved during a refresh', async () => {
    const page = setup()
    await page.refresh()
    act(() => page.result.current.keySaved())
    await page.load()
    await page.answer(1, list('old', 'new-provider'))
    await page.answer(0, list('old'))
    expect(page.shown()).toEqual(['old', 'new-provider'])
    expect(page.result.current.refreshing).toBe(true)

    await waitFor(() => expect(page.requests).toHaveLength(3))
    expect(getGlobalModelOptions).toHaveBeenLastCalledWith({ refresh: true }, undefined)
    await page.answer(2, list('live', 'new-provider'))
    expect(page.shown()).toEqual(['live', 'new-provider'])
    expect(page.result.current.refreshing).toBe(false)
  })

  it('retries the live query if the old key failed after a new key was saved', async () => {
    const page = setup()
    await page.refresh()
    act(() => page.result.current.keySaved())
    await page.fail(0, 'key expired')
    expect(page.requests).toHaveLength(2)
    await page.answer(1, list('new'))
    expect(page.shown()).toEqual(['new'])
    expect(page.result.current.error).toBeNull()
  })

  it('clears a cached-list failure once a newer list arrives', async () => {
    const page = setup()
    await page.load()
    await page.load()
    await page.fail(0, 'offline')
    await page.answer(1, list('new'))
    expect(page.shown()).toEqual(['new'])
    expect(page.result.current.error).toBeNull()
  })

  it('drops answers and failures from before a profile switch', async () => {
    const page = setup()
    await page.refresh()
    page.epoch.current += 1
    act(() => page.result.current.cancelRefresh())
    await page.fail(0, 'old profile')
    expect(page.result.current.error).toBeNull()
    expect(page.shown()).toEqual([])
  })

  it('reports a failed refresh only while no later one has brought a list', async () => {
    const page = setup()
    await page.refresh()
    await page.refresh()
    await page.answer(1, list('newer'))
    await page.fail(0, 'late')
    expect(page.result.current.error).toBeNull()
    expect(page.shown()).toEqual(['newer'])
    expect(page.result.current.refreshing).toBe(false)

    await page.refresh()
    await page.fail(2, 'offline')
    expect(page.result.current.error).toEqual(new Error('offline'))
    expect(page.shown()).toEqual(['newer'])
  })

  it('reports a failed list until one arrives, but not when a newer list is already shown', async () => {
    const page = setup()
    await page.load()
    await page.fail(0, 'offline')
    expect(page.result.current.error).toEqual(new Error('offline'))

    await page.refresh()
    expect(page.result.current.error).toBeNull()
    await page.load()
    await page.answer(1, list('live'))
    await page.fail(2, 'late')
    expect(page.result.current.error).toBeNull()
    expect(page.shown()).toEqual(['live'])
  })
})
