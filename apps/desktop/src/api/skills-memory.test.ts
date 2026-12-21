// @vitest-environment jsdom
import { expect, it, vi } from 'vitest'

import { getStarmapGraph } from './skills'

it('completes legacy previews on the pinned gateway but never re-reads confirmed full entries', async () => {
  const scope = { connectionId: 'studio', profile: 'alpha' }
  const body = '🌱'.repeat(1200)
  const content = `${body} garage drive`
  const memory = [{ body: 'short' }, { body, fingerprint: 'a1b2', source: 'memory' }]
  const api = vi
    .fn()
    .mockResolvedValueOnce({ memory, stats: {} })
    .mockResolvedValueOnce({ ok: true, kind: 'memory', content })
    .mockResolvedValueOnce({ memory, stats: { full_memory: true } })
    .mockResolvedValueOnce({ memory, stats: {} })
    .mockResolvedValueOnce({ ok: false })
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { api } })
  const load = () => getStarmapGraph(scope, { fullMemory: true })
  expect((await load()).memory[1].body).toBe(content)
  expect(api).toHaveBeenNthCalledWith(
    2,
    expect.objectContaining({ ...scope, path: '/api/learning/node?id=memory%3Amemory%3A1%3Aa1b2' })
  )
  expect((await load()).memory[1].body).toBe(body)
  expect(api).toHaveBeenCalledTimes(3)
  await expect(load()).rejects.toThrow()
})
