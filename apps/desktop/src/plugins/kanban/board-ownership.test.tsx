/**
 * Work on one view of a board (connection, board, archived cards shown or not) must never delay, drop or
 * repaint another. The real page over a fake gateway where some views are read quickly and some very slowly,
 * with random switches, changes made elsewhere and cards dragged here.
 */
import { type PluginRestOptions, type PluginStorage, queryClient } from '@hermes/plugin-sdk'
import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

// Test harness supplies the host's locale registration, as plugin loading does.
import { registerPluginLocales } from '@/i18n/plugin-i18n'

const routed = vi.hoisted(() => ({ id: null as null | string }))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  activeGatewayConnectionId: () => routed.id
}))
vi.mock('./completion-notify', () => ({ bindCompletionNotify: vi.fn(), onKanbanEventsFrame: vi.fn(async () => false) }))

const { setConnection } = await import('@/store/session')
const { $boardSlug, bindApi } = await import('./api')
const { KanbanBoardPage } = await import('./board')
const { en, KANBAN_LOCALES } = await import('./i18n')

const CONNECTIONS = [null, 'spark'] as const
const SLUGS = ['ops', 'lab']
const COLUMNS = ['todo', 'ready']
const CARDS = 4
const FAST_MS = 40
const SLOW_MS = 20_000
const SAVE_MS = 700

const wait = (ms: number) => act(() => vi.advanceTimersByTimeAsync(ms))
const disposers: Array<() => void> = []

beforeEach(() => {
  vi.useFakeTimers()
})

afterEach(() => {
  cleanup()
  disposers.splice(0).forEach(dispose => dispose())
  routed.id = null
  setConnection(null)
  $boardSlug.set('')
  queryClient.clear()
  vi.useRealTimers()
})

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

const boardId = (connection: null | string, slug: string) => `${connection ?? 'local'}/${slug}`

/** A card's task id: its title, board included, as one path segment. */
const cardId = (title: string) => `t_${title.replace(/\W/g, '_')}`

async function openPage(isSlow: (view: string) => boolean, fails: () => boolean) {
  /** board → card title → column */
  const boards = new Map(
    CONNECTIONS.flatMap(connection =>
      SLUGS.map(slug => {
        const id = boardId(connection, slug)

        return [id, new Map(Array.from({ length: CARDS }, (_, n) => [`${id} card ${n}`, COLUMNS[n % 2]!]))] as const
      })
    )
  )

  const stored = new Map<string, unknown>([
    ['boardSlug', 'ops'],
    ['boardSlug.spark', 'ops']
  ])

  const storage: PluginStorage = {
    get: <T,>(key: string, fallback: T) => (stored.has(key) ? (stored.get(key) as T) : fallback),
    remove: vi.fn(),
    set: (key: string, value: unknown) => void stored.set(key, value)
  }

  let live: null | { board: string; frame: (data: unknown) => void } = null
  let event = 1
  /** board → its newest event */
  const latest = new Map<string, number>()
  let refuse = false
  const page = { archived: false }

  const rest = async <T,>(path: string, opts?: PluginRestOptions): Promise<T> => {
    const url = new URL(path, 'http://gateway')
    const board = boardId(routed.id, url.searchParams.get('board') || 'ops')

    if (url.pathname.startsWith('/tasks/') && opts?.method === 'PATCH') {
      const id = decodeURIComponent(url.pathname.slice('/tasks/'.length))
      const title = [...boards.get(board)!.keys()].find(known => cardId(known) === id)

      if (!title) {
        throw new Error(`no task ${id} on ${board}`)
      }

      const refused = refuse

      await new Promise(resolve => setTimeout(resolve, SAVE_MS))

      if (refused) {
        throw new Error('refused')
      }

      boards.get(board)!.set(title, (opts.body as { status: string }).status)
      announce(board)

      return {} as T
    }

    if (url.pathname !== '/board') {
      return (
        url.pathname === '/boards'
          ? { boards: SLUGS.map(name => ({ name, slug: name })), current: 'ops' }
          : { by_status: {}, default_assignee: '', profiles: [] }
      ) as T
    }

    const cards = [...boards.get(board)!]
    const tail = latest.get(board) ?? 1
    const archived = url.searchParams.has('include_archived')

    const slowly = isSlow(`${board} ${archived}`)

    await new Promise(resolve => setTimeout(resolve, slowly ? SLOW_MS : FAST_MS))

    // The app tries once more, by when the user may be looking at another board.
    if (slowly && fails()) {
      throw new Error('gateway busy')
    }

    return {
      assignees: [],
      columns: COLUMNS.map(name => ({
        name,
        tasks: cards
          .filter(([, column]) => column === name)
          .map(([title]) => ({ id: cardId(title), status: name, title }))
      })),
      latest_event_id: tail,
      now: 0,
      tenants: []
    } as T
  }

  function announce(board: string) {
    event += 1
    latest.set(board, event)

    if (live?.board === board) {
      live.frame({ cursor: event, events: [{ id: event, kind: 'edited', task_id: 't' }] })
    }
  }

  const bind = () =>
    bindApi(rest, storage, (path, frame) => {
      const { searchParams } = new URL(path, 'http://gateway')
      const board = boardId(routed.id, searchParams.get('board')!)
      const socket = { board, frame }

      live = socket

      // The stream resumes after `since`: what the snapshot missed comes first.
      if ((latest.get(board) ?? 1) > Number(searchParams.get('since') ?? Infinity)) {
        setTimeout(() => live === socket && announce(board), 5)
      }

      return () => {
        live = live === socket ? null : live
      }
    })

  let unbind = bind()

  disposers.push(registerPluginLocales('kanban', KANBAN_LOCALES), () => unbind())
  render(
    <QueryClientProvider client={queryClient}>
      <KanbanBoardPage />
    </QueryClientProvider>
  )
  await wait(SLOW_MS * 5)

  return {
    announce,
    boards,
    connect: (connection: null | string) =>
      act(async () => {
        routed.id = connection
        setConnection((connection ? { connectionId: connection, mode: 'remote' } : { mode: 'local' }) as never)
      }),
    drag: (title: string, column: string, refused: boolean) =>
      act(async () => {
        refuse = refused
        fireEvent.drop(lanes().find(lane => lane.name === column)!.element, {
          dataTransfer: { getData: () => cardId(title) }
        })
      }),
    /** Whether the board on screen has its change stream open. */
    isLive: () => live?.board === boardId(routed.id, $boardSlug.get()),
    onScreen: () => boardId(routed.id, $boardSlug.get()),
    rebind: () =>
      act(async () => {
        unbind()
        unbind = bind()
      }),
    switchTo: (slug: string) => act(async () => $boardSlug.set(slug)),
    toggleArchived: async () => {
      page.archived = !page.archived
      await act(async () => void fireEvent.keyDown(screen.getByLabelText(en.filters), { key: 'Enter' }))
      await act(async () => void fireEvent.click(screen.getByText(en.showArchived)))
    },
    view: () => `${boardId(routed.id, $boardSlug.get())} ${page.archived}`
  }
}

/** The expanded columns as drawn, by the name in their header. */
const lanes = () =>
  screen.queryAllByLabelText(/^Collapse /).map(button => {
    const header = button.closest('header')!

    return { element: header.parentElement!, name: header.children[1]!.textContent!.toLowerCase() }
  })

/** card title → the column it is drawn in */
const drawn = () =>
  new Map(
    lanes().flatMap(({ element, name }) =>
      [...element.querySelectorAll('[draggable="true"]')].map(
        card => [/\S+ card \d+/.exec(card.textContent!)![0], name] as const
      )
    )
  )

it.each(Array.from({ length: 24 }, (_, seed) => seed))('keeps every view to itself (seed %i)', async seed => {
  const next = random(seed)
  const pick = <T,>(from: readonly T[]): T => from[Math.floor(next() * from.length)]!
  const slow = new Map<string, boolean>()

  const isSlow = (view: string) => {
    if (!slow.has(view)) {
      slow.set(view, next() < 0.5)
    }

    return slow.get(view)!
  }

  let failures = 0

  // Never twice in a row: that is an error, not a slow view.
  const page = await openPage(isSlow, () => {
    failures = failures === 0 && next() < 0.3 ? 1 : 0

    return failures > 0
  })
  const trail: string[] = []
  /** Cards dragged here whose save has not come back: board, card, target. */
  const saving = new Set<{ board: string; column: string; title: string; view: string }>()

  // The rules that hold at every moment.
  const check = () => {
    const cards = drawn()
    const board = page.onScreen()

    expect(
      [...cards.keys()].filter(title => !title.startsWith(`${board} card`)),
      `cards of another board\n${trail.join('\n')}`
    ).toEqual([])

    for (const edit of saving) {
      if (edit.view === page.view() && cards.size > 0) {
        expect(cards.get(edit.title), `a dragged card jumped back\n${trail.join('\n')}`).toBe(edit.column)
      }
    }
  }

  const run = async (ms: number) => {
    for (let at = 0; at < ms; at += 20) {
      await wait(20)
      check()
    }
  }

  const isSaving = (title: string) => [...saving].some(edit => edit.title === title)

  /** What can happen. */
  const steps = {
    archived: async () => {
      if (screen.queryByLabelText(en.filters)) {
        await page.toggleArchived()
      }
    },
    connect: async () => {
      // Another gateway makes the app re-read everything it shows, so coming back before a save has returned
      // paints the board from before it. That is the app's switch, not the board's doing.
      for (const edit of saving) {
        edit.view = ''
      }

      await page.connect(pick(CONNECTIONS))
    },
    drag: async (title: string) => {
      const column = COLUMNS.find(name => name !== drawn().get(title))!

      // A column without cards folds up.
      if (!drawn().has(title) || isSaving(title) || ![...drawn().values()].includes(column)) {
        return
      }

      const edit = { board: page.onScreen(), column, title, view: page.view() }

      await page.drag(title, column, next() < 0.3)
      saving.add(edit)
      // Saved or refused after SAVE_MS; until then the card is where it was dropped.
      setTimeout(() => saving.delete(edit), SAVE_MS - 1)
    },
    outside: async (title: string) => {
      const board = page.onScreen()

      if (!isSaving(title)) {
        page.boards.get(board)!.set(title, COLUMNS.find(name => name !== page.boards.get(board)!.get(title))!)
        await act(async () => page.announce(board))
      }
    },
    rebind: async () => {
      await page.rebind()
      await wait(FAST_MS)
    },
    switch: () => page.switchTo(pick(SLUGS))
  }

  const kinds: ReadonlyArray<keyof typeof steps> = ['switch', 'archived', 'connect', 'rebind', 'outside', 'outside', 'drag']

  /** A change to the board on screen shows at once when that board is quick to read, whatever else is slow. */
  const checkShown = async () => {
    const view = page.view()

    if (page.isLive() && !isSlow(view) && drawn().size > 0 && saving.size === 0) {
      await run(FAST_MS * 6)
      expect(drawn(), `a change is not shown\n${trail.join('\n')}`).toEqual(page.boards.get(page.onScreen()))
    }
  }

  for (let step = 0; step < 20; step += 1) {
    const kind = pick(kinds)
    const title = `${page.onScreen()} card ${Math.floor(next() * CARDS)}`

    trail.push(`${kind} on ${page.view()} (${isSlow(page.view()) ? 'slow' : 'fast'}) ${title}`)

    if (kind === 'outside' && !page.isLive()) {
      continue
    }

    await steps[kind](title)
    await run(pick([0, 60, 100, 300]))

    if (kind === 'outside') {
      await checkShown()
    }
  }

  // Once everything is quiet, every view shows its own board.
  await run(SAVE_MS)
  await wait(SLOW_MS * 5)

  for (const connection of CONNECTIONS) {
    await page.connect(connection)

    for (const slug of SLUGS) {
      await page.switchTo(slug)
      await wait(SLOW_MS * 5)
      expect(drawn(), trail.join('\n')).toEqual(page.boards.get(page.onScreen()))
    }
  }
})
