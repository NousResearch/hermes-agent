import { act, cleanup, render, screen } from '@testing-library/react'
import type { ComponentProps } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

// A gateway can come back with another log for the same room: restored from a backup, cleared, re-hosted. Whenever
// that happens, the view must end on the gateway's log and never show a mix of two.
const request = vi.hoisted(() => vi.fn())
const shown = vi.hoisted(() => ({ logs: [] as { seq: number }[][] }))

vi.mock('./canonical-group-history', async original => ({
  ...(await original<object>()),
  CanonicalGroupHistory: ({ events }: { events: { seq: number }[] }) => {
    shown.logs.push(events)

    return null
  }
}))

vi.mock('@hermes/plugin-sdk', async () => {
  const { pluginSdkMock, createGroupGateway } = await import('./group-test-utils')
  const gateway = createGroupGateway()
  const { en } = await import('@/i18n/en')
  const { CANONICAL_GROUP_LOCALES } = await import('./canonical-group-locales')
  const { atom } = await import('nanostores')

  return {
    ...(await pluginSdkMock(gateway.host)),
    atom,
    useValue: (await import('@nanostores/react')).useStore,
    ConfirmDialog: (await import('@/components/ui/confirm-dialog')).ConfirmDialog,
    useQuery: (await import('@tanstack/react-query')).useQuery,
    useI18n: () => ({ t: en }),
    usePluginI18n: () => (key: string) =>
      CANONICAL_GROUP_LOCALES.en[key.replace('canonical.', '') as keyof typeof CANONICAL_GROUP_LOCALES.en] ?? key,
    Button: (p: ComponentProps<'button'>) => <button {...p} />,
    Input: (p: ComponentProps<'input'>) => <input {...p} />,
    RowButton: (p: ComponentProps<'button'>) => <button type="button" {...p} />,
    host: { ...gateway.host, requestProfile: request, onEvent: () => () => undefined }
  }
})

import { CanonicalGroupWorkspace } from './canonical-group-workspace'

interface Server {
  name: string
  epoch: number
  log: ReturnType<typeof stored>[]
}

const stored = (from: string, seq: number, at: number) => ({
  seq,
  event_id: `${from}${seq}`,
  kind: 'message.user',
  actor: { kind: 'user', id: 'u' },
  payload: { text: `${from}${seq}` },
  created_at: at
})

/** The first `same` events of the room everyone knows, then `total - same` that only this log has. */
const server = (name: string, same: number, total: number, epoch = 1): Server => ({
  name,
  epoch,
  log: Array.from({ length: total }, (_, i) => (i < same ? stored('a', i + 1, i) : stored(name, i + 1, i + 0.5)))
})

const A = server('a', 1200, 1200)

const REPLACEMENTS = [
  server('same-length', 300, 1200),
  server('same-length-in-tail', 1100, 1200),
  server('same-length-all-new', 0, 1200),
  server('longer', 700, 1230),
  server('shorter', 700, 1150),
  server('much-shorter', 300, 400),
  server('cut', 900, 900),
  server('new-epoch', 600, 1200, 2),
  server('cleared', 0, 0)
]

let live = A
let asked = 0
let before: (index: number) => void = () => undefined

// Answers like persistence/sqlite/gateway/hosted_rooms.py: each request reads one log, and a cursor past it is an error.
async function answer(_route: unknown, method: string, params: { since_seq: number; limit: number }) {
  if (method !== 'groups.state' && method !== 'groups.log') {
    return {}
  }
  before(asked++)
  const { epoch, log } = live
  await Promise.resolve()

  if (method === 'groups.state') {
    return {
      change_events: true,
      driver_status: {},
      room: {
        name: 'Room',
        members: [],
        authority_epoch: epoch,
        latest_seq: log.length,
        updated_at: log.at(-1)?.created_at ?? 0
      }
    }
  }

  if (params.since_seq > log.length) {
    throw new Error('since_seq is ahead of the hosted room log')
  }
  const events = structuredClone(log.slice(params.since_seq, params.since_seq + params.limit))

  return { events, has_more: params.since_seq + events.length < log.length }
}

/** Lets time pass in slices: one act draws only once, at its end, and what came between would go unseen. */
async function wait(ms: number, slice = 500) {
  for (let left = ms; left > 0; left -= slice) {
    await act(async () => {
      await vi.advanceTimersByTimeAsync(Math.min(slice, left))
    })
  }
}

const ids = (log: readonly { seq: number }[]) => log.map(event => (event as Server['log'][number]).event_id)
const partOf = (view: string[], whole: string[]) =>
  !view.length || whole.slice(whole.indexOf(view[0])).slice(0, view.length).join() === view.join()

/** Opens the room, replaces its log at the given requests, and returns what is wrong with what was shown. */
async function run(roomId: string, swaps: { at: number; to: Server }[], reopen: boolean) {
  const binding = { connectionId: 'local', profile: 'team', roomId, roomName: 'Room' }
  live = A
  before = () => undefined
  shown.logs = []
  const view = render(<CanonicalGroupWorkspace binding={binding} key="first" />)

  const plan = () => {
    asked = 0
    before = index => {
      live = swaps.find(swap => swap.at === index)?.to ?? live
    }
  }

  if (reopen) {
    await wait(100)
    plan()
    view.rerender(<CanonicalGroupWorkspace binding={binding} key="again" />)
  } else {
    plan()
  }

  await wait(20, 1)
  // A swap planned for a later request than an open makes happens while the room just stays open.
  live = swaps.at(-1)!.to
  before = () => undefined
  await wait(40_000)
  const wholes = [A, ...swaps.map(swap => swap.to)].map(({ log }) => ids(log))
  const mixed = [...new Set(shown.logs)].map(ids).some(log => !wholes.some(whole => partOf(log, whole)))
  const last = ids(shown.logs.at(-1) ?? [])
  const final = last.join() === ids(live.log).join()
  view.unmount()

  return [mixed && 'mixed', !final && `ends on ${last.length} events, ${last[0]}..${last.at(-1)}`]
    .filter(Boolean)
    .join(', ')
}

beforeEach(() => {
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, writable: true, value: undefined })
  vi.useFakeTimers()
  request.mockImplementation(answer)
})
afterEach(() => {
  cleanup()
  request.mockReset()
  localStorage.clear()
  vi.useRealTimers()
})

it.each([
  ['a first open', false],
  ['a return', true]
])(
  "ends on the gateway's log, never a mix, when it is replaced at any point of %s",
  async (_name, reopen) => {
    const wrong: string[] = []
    let room = 0

    for (const to of REPLACEMENTS) {
      for (let at = 0; at <= 7; at++) {
        const result = await run(`${reopen}-${room++}`, [{ at, to }], reopen)

        if (result) {
          wrong.push(`${to.name} at request ${at}: ${result}`)
        }
      }
    }

    // There and back again: an older page of the other log between two of the tail's own.
    for (const to of REPLACEMENTS) {
      for (let at = 1; at <= 5; at++) {
        const result = await run(
          `${reopen}-${room++}`,
          [
            { at, to },
            { at: at + 1, to: A }
          ],
          reopen
        )

        if (result) {
          wrong.push(`${to.name} for request ${at} only: ${result}`)
        }
      }
    }

    expect(wrong).toEqual([])
  },
  120_000
)

it('needs no more requests than pages, at any length', async () => {
  const counts: number[][] = []

  for (const total of [200, 500, 501, 699, 700, 701, 1000, 1199, 1200, 1201, 5000]) {
    live = server('a', total, total)
    asked = 0
    const view = render(
      <CanonicalGroupWorkspace
        binding={{ connectionId: 'local', profile: 'team', roomId: `n${total}`, roomName: 'Room' }}
      />
    )
    await wait(100)
    expect(shown.logs.at(-1)).toHaveLength(total)
    counts.push([total, asked - 1])
    view.unmount()
  }

  expect(counts).toEqual([
    [200, 1],
    [500, 1],
    [501, 2],
    [699, 2],
    [700, 2],
    [701, 3],
    [1000, 3],
    [1199, 3],
    [1200, 3],
    [1201, 4],
    [5000, 11]
  ])
})

it('keeps one steady notice while the older part fails, until it arrives or its log is replaced', async () => {
  let failing = true
  live = A
  asked = 0
  before = () => undefined
  request.mockImplementation(async (route, method, params) => {
    if (failing && method === 'groups.log' && params.limit === 500 && params.since_seq === 0) {
      before(asked++)
      await new Promise(resolve => {
        setTimeout(resolve, 300)
      })

      throw new Error('timed out')
    }

    return answer(route, method, params)
  })
  const { baseElement } = render(
    <CanonicalGroupWorkspace binding={{ connectionId: 'local', profile: 'team', roomId: 'steady', roomName: 'Room' }} />
  )
  const changes: boolean[] = [false]
  const watch = new MutationObserver(() => {
    const alert = !!baseElement.querySelector('[role=alert]')

    if (alert !== changes.at(-1)) {
      changes.push(alert)
    }
  })
  watch.observe(baseElement, { childList: true, subtree: true })

  await wait(60_000, 100)
  expect(changes).toEqual([false, true])
  expect(asked).toBeGreaterThan(45) // still on the fast poll: a state read and a try every 2.3 s

  // The room is replaced by one that loads in one page: the failure was the old log's.
  live = REPLACEMENTS.find(({ name }) => name === 'cut')!
  live = { ...live, epoch: 2, log: live.log.slice(0, 90) }
  request.mockImplementation(answer)
  await wait(3_000, 100)
  expect(changes).toEqual([false, true, false])
  watch.disconnect()
  cleanup()

  // And one whose older part arrives after all.
  live = A
  request.mockImplementation(async (route, method, params) => {
    if (failing && method === 'groups.log' && params.since_seq === 0) {
      throw new Error('timed out')
    }

    return answer(route, method, params)
  })
  render(
    <CanonicalGroupWorkspace binding={{ connectionId: 'local', profile: 'team', roomId: 'heals', roomName: 'Room' }} />
  )
  await wait(5_000)
  expect(screen.getByRole('alert')).toBeTruthy()
  failing = false
  await wait(3_000)
  expect(screen.queryByRole('alert')).toBeNull()
  expect(shown.logs.at(-1)).toHaveLength(1200)
})
