import type { PluginRestOptions, PluginStorage } from '@hermes/plugin-sdk'
import { queryClient } from '@hermes/plugin-sdk'
import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

// Test harness supplies the host's locale registration, as plugin loading does.
import { registerPluginLocales } from '@/i18n/plugin-i18n'

import { $boardSlug, bindApi } from './api'
import { KanbanBoardPage } from './board'
import { en, KANBAN_LOCALES } from './i18n'

vi.mock('./completion-notify', () => ({ bindCompletionNotify: vi.fn(), onKanbanEventsFrame: vi.fn(async () => false) }))

const storage: PluginStorage = {
  get: <T,>(_key: string, fallback: T) => fallback,
  remove: vi.fn(),
  set: vi.fn()
}

interface Card {
  body: string
  id: string
  title: string
}

const SLUGS = ['ops', 'lab', 'home']
const WORDS = ['zanzibar', 'mauritius', 'reykjavik']
const POLL_MS = 60_000
const READ_MS = 40

// Past the preview, so only a whole description can match it.
const bodyWith = (word: string) => `${'ordinary text '.repeat(20)}${word}`

const disposers: Array<() => void> = []

beforeEach(() => {
  vi.useFakeTimers()
})

afterEach(() => {
  cleanup()
  disposers.splice(0).forEach(dispose => dispose())
  $boardSlug.set('')
  queryClient.clear()
  vi.useRealTimers()
})

const wait = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms))

/** A gateway holding three boards (or an older one that ignores `cards=compact`), and the page over it. */
async function openPage(knowsCompact: boolean) {
  const boards = new Map<string, Card[]>(SLUGS.map(slug => [slug, []]))
  const gateway = { current: SLUGS[0]!, failWhole: false }
  const sockets: Array<{ frame: (data: unknown) => void; slug: string }> = []
  const reads: string[] = []
  let made = 0
  let event = 1

  const rest = async <T,>(path: string, _opts?: PluginRestOptions): Promise<T> => {
    const url = new URL(path, 'http://gateway')

    if (url.pathname !== '/board') {
      return (
        url.pathname === '/boards'
          ? { boards: SLUGS.map(name => ({ name, slug: name })), current: gateway.current }
          : { by_status: {}, default_assignee: '', profiles: [] }
      ) as T
    }

    reads.push(path)
    const compact = knowsCompact && url.searchParams.get('cards') === 'compact'

    // The answer is what the board held when the read began.
    const tasks = boards.get(url.searchParams.get('board') || gateway.current)!.map(card => ({
      ...card,
      body: compact ? card.body.slice(0, 200) : card.body,
      status: 'todo'
    }))

    await new Promise(resolve => setTimeout(resolve, READ_MS))

    if (gateway.failWhole && !compact) {
      throw new Error('gateway went away')
    }

    return {
      assignees: [],
      columns: [{ name: 'todo', tasks }],
      latest_event_id: event,
      now: 0,
      tenants: [],
      ...(compact ? { cards: 'compact' } : {})
    } as T
  }

  const create = (slug: string, word: string) => {
    made += 1
    boards.get(slug)!.push({ body: bodyWith(word), id: `t_${made}`, title: `card ${made} of ${slug}` })
  }

  SLUGS.forEach((slug, i) => WORDS.forEach((_, n) => create(slug, WORDS[(i + n) % 2]!)))

  disposers.push(
    registerPluginLocales('kanban', KANBAN_LOCALES),
    bindApi(rest, storage, (path, frame) => {
      const socket = { frame, slug: new URL(path, 'http://gateway').searchParams.get('board') ?? '' }

      sockets.push(socket)

      return () => void sockets.splice(sockets.indexOf(socket), 1)
    })
  )
  render(
    <QueryClientProvider client={queryClient}>
      <KanbanBoardPage />
    </QueryClientProvider>
  )
  await wait(POLL_MS + READ_MS * 5)

  return {
    /** The board's change stream, when the app is connected to that board. */
    announce: (slug: string) => {
      event += 1

      for (const socket of sockets.filter(open => open.slug === slug)) {
        socket.frame({ cursor: event, events: [{ id: event, kind: 'edited', task_id: 't_1' }] })
      }
    },
    boards,
    create,
    /** What the full version of the board on screen answers for a filter. */
    expected: (text: string) =>
      boards
        .get($boardSlug.get() || gateway.current)!
        .filter(card => `${card.title} ${card.body} ${card.id}`.toLowerCase().includes(text.trim().toLowerCase()))
        .map(card => card.title)
        .sort(),
    filter: (text: string) =>
      act(async () => void fireEvent.change(screen.getByPlaceholderText(en.filterCards), { target: { value: text } })),
    gateway,
    takeReads: () => reads.splice(0)
  }
}

const shown = () =>
  screen
    .queryAllByText(/^card \d+ of /)
    .map(node => node.textContent!)
    .sort()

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

const STEPS = [
  'switch here',
  'switch outside',
  'follow current',
  'edit',
  'edit',
  'create',
  'delete',
  'filter',
  'filter'
] as const

// The filter's answer must be the full board's answer, whoever changed what and however the app heard of it.
it.each(Array.from({ length: 12 }, (_, seed) => seed))(
  'ends at what the full board answers, without retyping (seed %i)',
  async seed => {
    const page = await openPage(true)
    const next = random(seed)
    const pick = <T,>(from: readonly T[]): T => from[Math.floor(next() * from.length)]!
    const trail: string[] = []
    let text = ''

    for (let step = 0; step < 14; step += 1) {
      const kind = pick(STEPS)
      const slug = pick([$boardSlug.get() || page.gateway.current, ...SLUGS])
      const word = pick(WORDS)
      const cards = page.boards.get(slug)!

      if (kind === 'switch here') {
        await act(async () => $boardSlug.set(slug))
      } else if (kind === 'follow current') {
        await act(async () => $boardSlug.set(''))
      } else if (kind === 'switch outside') {
        page.gateway.current = slug
      } else if (kind === 'create') {
        page.create(slug, word)
      } else if (kind === 'delete') {
        cards.shift()
      } else if (kind === 'edit' && cards.length > 0) {
        pick(cards).body = bodyWith(word)
      } else if (kind === 'filter') {
        text = pick([word, word.toUpperCase(), '', 'card 1', 'nowhere'])
        await page.filter(text)
      }

      trail.push(`${kind} ${slug} ${word} [${text}]`)

      // Heard of by the event stream, or only by the next poll.
      if (next() < 0.5) {
        await act(async () => page.announce(slug))
      }

      // Sometimes the next step lands while a read is still open.
      if (next() < 0.3) {
        await wait(READ_MS / 2)

        continue
      }

      await wait(POLL_MS + READ_MS * 5)
      expect(shown(), trail.join('\n')).toEqual(page.expected(text))

      // The page is up to date now, so an empty result it calls final must be one.
      text = pick(WORDS)
      trail.push(`filter [${text}]`)
      await page.filter(text)

      for (let ms = 0; ms <= READ_MS * 3; ms += READ_MS / 2) {
        expect(screen.queryByText(en.noMatch) !== null && page.expected(text).length > 0, trail.join('\n')).toBe(false)
        await wait(READ_MS / 2)
      }

      expect(shown(), trail.join('\n')).toEqual(page.expected(text))
    }
  }
)

it('reads the compact board unless text is being filtered', async () => {
  const page = await openPage(true)

  page.takeReads()
  await wait(POLL_MS)
  expect(page.takeReads()).toEqual(['/board?cards=compact'])

  await page.filter('zanzibar')
  await wait(READ_MS * 2)
  // Another key over the same board needs no read.
  await page.filter('zanziba')
  await wait(READ_MS * 2)
  expect(page.takeReads()).toEqual(['/board'])

  await page.filter('')
  await wait(POLL_MS)
  expect(page.takeReads()).toEqual(['/board?cards=compact'])
})

it('says the descriptions could not be read instead of "no match", and recovers', async () => {
  const page = await openPage(true)

  page.gateway.failWhole = true
  await page.filter('zanzibar')
  await wait(10_000)
  expect(screen.queryByText(en.noMatch)).toBeNull()
  expect(screen.getByText(/gateway went away/)).toBeTruthy()

  page.gateway.failWhole = false
  await wait(POLL_MS * 2)
  expect(shown()).toEqual(page.expected('zanzibar'))
})

it('needs no extra read with a gateway that ignores the compact request', async () => {
  const page = await openPage(false)

  page.takeReads()
  await page.filter('zanzibar')
  await wait(READ_MS * 2)
  expect(shown()).toEqual(page.expected('zanzibar'))
  expect(page.takeReads()).toEqual([])
})
