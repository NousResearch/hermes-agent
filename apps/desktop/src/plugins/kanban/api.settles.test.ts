// @vitest-environment jsdom
/**
 * Once everything is quiet, the board, the status-bar count and the board switcher's total equal the gateway,
 * without a poll: a read owed for a change is never lost to a board or gateway switch, a dropped socket, a
 * failed read, an edit or a plugin reload that comes first.
 */
import { type PluginStorage, queryClient } from '@hermes/plugin-sdk'
import { MutationObserver, QueryObserver } from '@tanstack/react-query'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { BoardsResponse, KanbanBoard, KanbanStats } from './types'

const routed = vi.hoisted(() => ({ id: null as null | string }))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  activeGatewayConnectionId: () => routed.id
}))
vi.mock('./completion-notify', () => ({ bindCompletionNotify: vi.fn(), onKanbanEventsFrame: vi.fn(async () => false) }))

const { setConnection } = await import('@/store/session')
const api = await import('./api')

const SEEDS = 300
const STEPS = 8
const SLUGS = ['ops', 'lab']

const wait = (ms: number) => vi.advanceTimersByTimeAsync(ms)
const sleep = (ms: number) => new Promise(resolve => setTimeout(resolve, ms))

beforeEach(() => void vi.useFakeTimers())
afterEach(() => void vi.useRealTimers())

/** mulberry32: a small seeded generator, so a failing seed replays. */
function random(seed: number) {
  let state = seed

  return () => {
    state = (state + 0x6d2b79f5) | 0
    let t = Math.imul(state ^ (state >>> 15), 1 | state)

    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t

    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

async function run(seed: number) {
  const rng = random(seed)
  const below = (n: number) => Math.floor(rng() * n)
  const scope = () => routed.id ?? 'local'

  /** gateway/board → its newest event, which is also its card count. */
  const latest = new Map<string, number>(
    ['local', 'spark'].flatMap(gateway => SLUGS.map(slug => [`${gateway}/${slug}`, 10]))
  )

  const change = (board: string) => void latest.set(board, latest.get(board)! + 1)
  const delay = { '/board': 20 + below(2_500), '/boards': 20 + below(1_500), '/stats': 20 + below(1_500) }
  const failing = new Set<string>()
  const failed = new Set<string>()

  // As the gateway does it: one board is built at a time, and an identical read joins the one waiting or running.
  const builds = new Map<string, Promise<number>>()
  let builder: Promise<unknown> = Promise.resolve()

  const build = (path: string, board: string) => {
    const joined = builds.get(path)

    if (joined) {
      return joined
    }

    const built = builder.then(async () => {
      const id = latest.get(board)!

      await sleep(delay['/board'])
      builds.delete(path)

      return id
    })

    builds.set(path, built)
    builder = built

    return built
  }

  const rest = async <T>(path: string, opts?: { method?: string }): Promise<T> => {
    const url = new URL(path, 'http://gateway')
    const gateway = scope()
    const board = `${gateway}/${url.searchParams.get('board')}`

    if (opts?.method === 'PATCH') {
      const refused = below(3) === 0

      await sleep(below(1_200))

      if (refused) {
        throw new Error('refused')
      }

      change(board)

      return {} as T
    }

    // The app tries a failed read once more, and that one works.
    if (!failed.delete(url.pathname) && failing.delete(url.pathname)) {
      failed.add(url.pathname)
      await sleep(below(400))
      throw new Error('gateway busy')
    }

    if (url.pathname === '/board') {
      return { columns: [], latest_event_id: await build(gateway + path, board) } as T
    }

    const totals = SLUGS.map(slug => ({ slug, total: latest.get(`${gateway}/${slug}`)! }))

    await sleep(delay[url.pathname as '/boards'] ?? 0)

    return (
      url.pathname === '/boards'
        ? { boards: totals, current: 'ops' }
        : { by_status: { ready: totals.find(({ slug }) => board.endsWith(slug))?.total } }
    ) as T
  }

  const stored = new Map<string, unknown>([
    ['boardSlug', 'ops'],
    ['boardSlug.spark', 'ops']
  ])

  const storage: PluginStorage = {
    get: <T>(key: string, fallback: T) => (stored.has(key) ? (stored.get(key) as T) : fallback),
    remove: vi.fn(),
    set: (key: string, value: unknown) => void stored.set(key, value)
  }

  let isUp = true
  let redial = () => undefined as void

  const bind = () =>
    api.bindApi(rest, storage, (path, onMessage) => {
      const { searchParams } = new URL(path, 'http://gateway')
      const board = `${scope()}/${searchParams.get('board')}`
      const since = Number(searchParams.get('since') ?? latest.get(board))
      let cursor = since

      // A socket that comes back dials the same address, so it replays from there.
      redial = () => void (cursor = since)

      const tail = setInterval(() => {
        const newest = latest.get(board)!

        if (isUp && newest > cursor) {
          cursor = newest
          onMessage({ cursor, events: [{ id: cursor, kind: 'edited', task_id: 't' }] })
        }
      }, 300)

      return () => clearInterval(tail)
    })

  let archived = false
  let unbind = bind()

  const view = () => api.boardKey(scope(), api.$boardSlug.get(), archived)

  const options = () => {
    const [slug, shown] = [api.$boardSlug.get(), archived]

    return {
      board: { queryFn: () => api.fetchBoard(shown, slug), queryKey: view() },
      count: { queryFn: () => api.fetchStats(slug), queryKey: api.statsKey(scope(), slug) },
      switcher: { queryFn: api.fetchBoards, queryKey: api.boardsKey(scope()), staleTime: 30_000 }
    }
  }

  const board = new QueryObserver<KanbanBoard>(queryClient, options().board)
  const count = new QueryObserver<KanbanStats>(queryClient, options().count)
  const switcher = new QueryObserver<BoardsResponse>(queryClient, options().switcher)
  const mount = () => [board, count, switcher].map(observer => observer.subscribe(() => undefined))
  let shownNow = mount()
  const unmount = () => shownNow.forEach(stop => stop())

  const show = () => {
    board.setOptions(options().board)
    count.setOptions(options().count)
    switcher.setOptions(options().switcher)
  }

  /** A card moved here, as the page does it. */
  const move = () => {
    const [edited, gateway] = [view(), scope()]

    if (!board.getCurrentResult().data) {
      return
    }

    const mutation = new MutationObserver<unknown, Error, void, { previous?: KanbanBoard }>(queryClient, {
      mutationFn: () => api.patchTask('t', { status: 'done' }),
      mutationKey: api.boardEditKey(edited),
      onError: (_error, _card, context) => api.undoEdit(edited, context?.previous),
      onMutate: async () => {
        await queryClient.cancelQueries({ queryKey: edited })
        const previous = queryClient.getQueryData<KanbanBoard>(edited)

        queryClient.setQueryData(edited, previous && { ...previous, latest_event_id: -1 })

        return { previous }
      },
      onSettled: () => void api.rereadBoards(gateway, edited)
    })

    void mutation.mutate().catch(() => undefined)
  }

  const switchGateway = () => {
    routed.id = routed.id ? null : 'spark'
    setConnection((routed.id ? { connectionId: routed.id, mode: 'remote' } : { mode: 'local' }) as never)
  }

  const steps: Array<() => void> = [
    ...Array.from({ length: 6 }, () => () => change(`${scope()}/${api.$boardSlug.get()}`)),
    () => change(`${scope()}/${SLUGS[below(2)]}`),
    () => api.$boardSlug.set(SLUGS[below(2)]!),
    switchGateway,
    () => void (archived = !archived),
    () => {
      isUp = !isUp
      redial()
    },
    () => void failing.add(['/board', '/boards', '/stats'][below(3)]!),
    move,
    () => {
      unmount()
      unbind()
      unbind = bind()
      shownNow = mount()
    }
  ]

  // Every board has been open once.
  const openLab = () => api.$boardSlug.set('lab')

  for (const visit of [() => undefined, openLab, switchGateway, openLab]) {
    visit()
    show()
    await wait(10_000)
  }

  for (let i = 0; i < STEPS; i += 1) {
    steps[below(steps.length)]!()
    show()
    await wait(below(3) ? below(500) : below(4_000))
  }

  isUp = true
  failing.clear()
  await wait(25_000)

  const truth = latest.get(`${scope()}/${api.$boardSlug.get()}`)

  const shown = {
    board: board.getCurrentResult().data?.latest_event_id,
    count: count.getCurrentResult().data?.by_status.ready,
    switcher: switcher.getCurrentResult().data?.boards.find(({ slug }) => slug === api.$boardSlug.get())?.total
  }

  unmount()
  unbind()
  queryClient.clear()
  routed.id = null
  setConnection(null)
  api.$boardSlug.set('')
  await wait(60_000)

  return { shown, truth }
}

it('shows what the gateway has once changes, switches, drops, failures and edits are over', async () => {
  const wrong: unknown[] = []

  for (let seed = 1; seed <= SEEDS; seed += 1) {
    const { shown, truth } = await run(seed)

    if (Object.values(shown).some(value => value !== truth)) {
      wrong.push({ seed, truth, ...shown })
    }
  }

  expect(wrong).toEqual([])
})
