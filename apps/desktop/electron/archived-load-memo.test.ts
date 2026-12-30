import assert from 'node:assert/strict'

import { afterEach, test, vi } from 'vitest'

import { type ArchivedLoad, createArchivedLoads } from './archived-load-memo'
import { isRemoteProfileScopeError } from './profile-session-routing'

afterEach(() => {
  vi.useRealTimers()
})

test('an Archived load never serves an earlier load, a failed read or a stale one', async () => {
  vi.useFakeTimers()
  const loads = createArchivedLoads(isRemoteProfileScopeError)
  const calls: string[] = []
  const reply: Record<string, () => Promise<unknown>> = {}

  const read = (load: ArchivedLoad, path: string, owner = 'studio') =>
    load.read(owner, path, () => {
      calls.push(`${owner} ${path}`)

      return (reply[path] ?? (async () => ({ sessions: [{ id: path }], total: 1 })))()
    })

  const pagePath = (offset: number) => `/api/profiles/sessions?archived=only&profile=all&limit=500&offset=${offset}`

  const page = async <T>(offset: number, work: (load: ArchivedLoad) => Promise<T>, scope = 'studio') => {
    loads.notePage(pagePath(offset), scope)

    return work(loads.begin(new URL(pagePath(offset), 'http://x').searchParams, scope)!)
  }

  const sub = (offset: number) => `/api/sessions?archived=only&limit=100&offset=${offset}`
  const sent = (path: string, owner = 'studio') => calls.filter(call => call === `${owner} ${path}`).length

  // Reads in flight are shared; hits come back as copies the caller may tag in place.
  await page(0, async load => {
    const [first, second] = (await Promise.all([read(load, sub(0)), read(load, sub(0))])) as Array<{ sessions: any[] }>
    first.sessions[0].connection_id = 'tagged'
    assert.equal(second.sessions[0].connection_id, undefined)
  })
  await page(500, load => read(load, sub(0)))
  await page(1_000, load => read(load, sub(0), 'laptop'))
  assert.equal(sent(sub(0)), 1)
  assert.equal(sent(sub(0), 'laptop'), 1)

  // A timeout and a scan error are retried; an older backend's scope rejection is replayed.
  const scopeRejection = Object.assign(new Error('unknown profile'), { statusCode: 400 })
  reply[sub(100)] = async () => {
    throw new Error('timed out')
  }
  reply[sub(200)] = async () => ({ sessions: [], total: 0, errors: [{ profile: 'work', error: 'database is locked' }] })
  reply[sub(300)] = async () => {
    throw scopeRejection
  }

  for (const offset of [1_500, 2_000]) {
    await page(offset, async load => {
      await assert.rejects(read(load, sub(100)))
      await read(load, sub(200))
      await assert.rejects(read(load, sub(300)), scopeRejection)
    })
  }

  assert.deepEqual([sent(sub(100)), sent(sub(200)), sent(sub(300))], [2, 2, 1])

  // A first page starts a new load even when another route answers it, and the merge still
  // holding the replaced load reads straight through instead of filling it.
  await page(2_500, async load => {
    loads.notePage(pagePath(0), 'studio')
    await read(load, sub(400))
    await read(load, sub(400))
  })
  assert.equal(sent(sub(400)), 2)
  await page(500, load => read(load, sub(0)))
  assert.equal(sent(sub(0)), 2)

  // Another pinned connection never shares a load; a load idle for a minute is gone.
  await page(1_000, load => read(load, sub(0)), 'laptop')
  await vi.advanceTimersByTimeAsync(60_000)
  await page(1_000, load => read(load, sub(0)))
  assert.equal(sent(sub(0)), 4)

  // One read slower than the idle window keeps its load: the next page takes its answer.
  let finish: (value: unknown) => void = () => {}
  reply[sub(500)] = () => new Promise(resolve => (finish = resolve))
  const slow = page(1_500, load => read(load, sub(500)))
  await vi.advanceTimersByTimeAsync(90_000)
  finish({ sessions: [], total: 0 })
  await slow
  await page(2_000, load => read(load, sub(500)))
  assert.equal(sent(sub(500)), 1)

  assert.doesNotThrow(() => loads.notePage('//[bad', ''))
  assert.equal(loads.begin(new URLSearchParams('archived=exclude&offset=500'), 'studio'), null)
})
