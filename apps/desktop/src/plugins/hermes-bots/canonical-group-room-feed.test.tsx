import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { atom } from 'nanostores'
import type { ComponentProps } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

// The room view follows the room log by this contract: it reads only after its cursor,
// applies a page only from cursor+1 (the view stays a prefix of the log), refreshes on groups.changed, and
// keeps a slow poll because a push can be lost.
const request = vi.hoisted(() => vi.fn())
const listeners = vi.hoisted(() => new Map<string, Set<(event: Record<string, unknown>) => void>>())
// The room's dictation runs the composer's recorder; the mic and the transcription are faked.
const mic = vi.hoisted(() => ({ gate: Promise.resolve(), owner: null as unknown, recording: false, transcript: 'hello from the mic' }))

vi.mock('@/app/chat/composer/hooks/use-mic-recorder', () => ({
  useMicRecorder: () => ({
    handle: {
      cancel: () => { mic.recording = false },
      start: async () => { mic.recording = true },
      stop: async () => {
        mic.recording = false

        return { audio: new Blob(['x'], { type: 'audio/webm' }) }
      }
    },
    levelStore: { get: () => 0, listen: () => () => {}, subscribe: () => () => {} },
    recording: mic.recording
  })
}))
vi.mock('@/app/chat/composer/transcribe-voice-clip', () => ({
  transcribeVoiceClip: async (_audio: Blob, owner: unknown) => {
    mic.owner = owner
    await mic.gate

    return mic.transcript
  }
}))
vi.mock('@/lib/stt-lease', () => ({ VOICE_INPUT_LEASE: 'voice', syncSttLease: async () => true }))

vi.mock('@hermes/plugin-sdk', async () => {
  const { pluginSdkMock, createGroupGateway } = await import('./group-test-utils')
  const gateway = createGroupGateway()
  const { en } = await import('@/i18n/en')
  const { CANONICAL_GROUP_LOCALES } = await import('./canonical-group-locales')
  const { ConfirmDialog } = await import('@/components/ui/confirm-dialog')

  const onEvent = (type: string, listener: (event: Record<string, unknown>) => void) => {
    const set = listeners.get(type) ?? new Set()
    set.add(listener)
    listeners.set(type, set)

    return () => set.delete(listener)
  }

  return { ...await pluginSdkMock(gateway.host), atom, useValue: useStore, ConfirmDialog,
    useQuery: (await import('@tanstack/react-query')).useQuery,
    useI18n: () => ({ t: en }),
    usePluginI18n: () => (key: string) => CANONICAL_GROUP_LOCALES.en[key.replace('canonical.', '') as keyof typeof CANONICAL_GROUP_LOCALES.en] ?? key,
    Button: (p: ComponentProps<'button'>) => <button {...p} />,
    Input: (p: ComponentProps<'input'>) => <input {...p} />,
    RowButton: (p: ComponentProps<'button'>) => <button type="button" {...p} />,
    host: { ...gateway.host, requestProfile: request, onEvent } }
})

import { clearCanonicalGroupDraft } from './canonical-group-draft'
import { keepRoomLog, keptLogs, roomLogPageAfter } from './canonical-group-log'
import { $groupOverviews, CanonicalGroupOverview } from './canonical-group-overview'
import { canonicalGroupKey } from './canonical-group-registry'
import { CanonicalGroupWorkspace } from './canonical-group-workspace'

const binding = { connectionId: 'local', profile: 'team', roomId: 'feed', roomName: 'Room' }
const message = (seq: number, text = `m${seq}`) => ({ seq, kind: 'message.user', actor: { kind: 'user', id: 'u' }, payload: { text } })

/** A scripted room: `log` is the server's log, groups.log pages it after since_seq like read_events. */
function serveRoom(room: { log: ReturnType<typeof message>[]; changeEvents?: boolean; pageSize?: number }) {
  request.mockImplementation(async (_route, method, params: { since_seq?: number; limit?: number }) => {
    if (method === 'groups.state') {
      return { room: { name: 'Room', members: [], latest_seq: room.log.at(-1)?.seq ?? 0 }, driver_status: {},
        ...(room.changeEvents ? { change_events: true } : {}) }
    }

    if (method === 'groups.log') {
      const since = params.since_seq ?? 0
      const after = room.log.filter(event => event.seq > since)
      const events = after.slice(0, room.pageSize ?? 100)

      return { events, has_more: events.length < after.length }
    }

    return {}
  })
}

const stateReads = () => request.mock.calls.filter(call => call[1] === 'groups.state').length
const logReads = () => request.mock.calls.filter(call => call[1] === 'groups.log').map(call => call[2].since_seq)
const emit = (type: string, event: Record<string, unknown> = {}) => act(() => { for (const listener of listeners.get(type) ?? []) {listener({ type, ...event })} })

beforeEach(() => { Object.defineProperty(window, 'hermesDesktop', { configurable: true, writable: true, value: undefined }) })
// Tests override host.retainProfile; put the shared mock's own back after each, so a failed assertion can't leak an
// override into the next test.
const sdkHost = async () => (await import('@hermes/plugin-sdk')).host as { retainProfile?: unknown }
const defaultRetain = sdkHost().then(host => host.retainProfile)
afterEach(async () => {
  cleanup(); clearCanonicalGroupDraft(canonicalGroupKey(binding, binding.roomId))
  vi.restoreAllMocks(); keptLogs.clear(); request.mockReset(); listeners.clear(); localStorage.clear(); vi.useRealTimers()
  Object.assign(await sdkHost(), { retainProfile: await defaultRetain })
})

it('bounds mounted history and lets the reader reveal older messages', async () => {
  const room = { log: Array.from({ length: 81 }, (_, i) => message(i + 1)), changeEvents: true }
  serveRoom(room)
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('m81')
  expect(screen.queryByText('m1')).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Show earlier messages' }))
  await screen.findByText('m1')
  expect(screen.getByText('m81')).toBeTruthy()
})

it('keeps revealed history mounted as new events arrive', async () => {
  const room = { log: Array.from({ length: 91 }, (_, i) => message(i + 1)), changeEvents: true }
  serveRoom(room)
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('m91')
  fireEvent.click(screen.getByRole('button', { name: 'Show earlier messages' }))
  expect(screen.queryByText('m1')).toBeNull()
  expect(screen.getByText('m2')).toBeTruthy()

  room.log.push(message(92), message(93))
  emit('groups.changed')
  await screen.findByText('m93')
  expect(screen.getByText('m2')).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Show earlier messages' }))
  expect(screen.getByText('m1')).toBeTruthy()
})

it('fills the mounted page with messages, not with bookkeeping events that draw nothing', async () => {
  const log = Array.from({ length: 70 }, (_, i) => [
    message(4 * i + 1, `said ${i + 1}`),
    ...[2, 3, 4].map(offset => ({ ...message(4 * i + offset, ''), kind: 'turn.settled' }))
  ]).flat()

  serveRoom({ log, changeEvents: true })
  const view = render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('said 70')
  expect(view.container.querySelectorAll('[data-room-message]')).toHaveLength(30)
})

it('drops old rows only while the reader is at the bottom, never the rows being read', async () => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
  const room = { log: Array.from({ length: 30 }, (_, i) => message(i + 1)), changeEvents: true }
  serveRoom(room)
  const view = render(<CanonicalGroupWorkspace binding={binding} />)
  await vi.waitFor(() => expect(screen.getByText('m30')).toBeTruthy())
  const scroller = view.container.querySelector('[data-room-transcript]')!
  let height = 2000
  Object.defineProperties(scroller, { clientHeight: { get: () => 500 }, scrollHeight: { get: () => height } })
  scroller.scrollTop = 100

  room.log.push(...Array.from({ length: 70 }, (_, i) => message(31 + i)))
  emit('groups.changed')
  await vi.waitFor(() => expect(screen.getByText('m100')).toBeTruthy())
  await act(async () => { await vi.advanceTimersByTimeAsync(1000) })
  expect(screen.getByText('m1')).toBeTruthy()

  height = 600
  room.log.push(message(101))
  emit('groups.changed')
  await vi.waitFor(() => expect(screen.getByText('m101')).toBeTruthy())
  await act(async () => { await vi.advanceTimersByTimeAsync(1000) })
  expect(screen.queryByText('m1')).toBeNull()
  expect(view.container.querySelectorAll('[data-room-message]')).toHaveLength(30)
})

it('keeps history out of draft edits but renders incoming events with the draft intact', async () => {
  const room = { log: [message(1)], changeEvents: true }
  const readText = vi.fn(() => 'm1')
  Object.defineProperty(room.log[0]!.payload, 'text', { get: readText })
  serveRoom(room)
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('m1')
  const composer = screen.getByRole('textbox') as HTMLTextAreaElement

  expect(readText).toHaveBeenCalled()
  readText.mockClear()
  fireEvent.change(composer, { target: { value: 'unsent' } })
  expect(readText).not.toHaveBeenCalled()
  room.log.push(message(2))
  emit('groups.changed')
  await screen.findByText('m2')
  expect(composer.value).toBe('unsent')
})

/** A room of `total` events: member failures, a pause of the first discussion and its count need events before the tail. */
function longRoom(total: number) {
  const event = (seq: number) => ({ ...message(seq), event_id: `e${seq}` })
  const log = Array.from({ length: total }, (_, i) => event(i + 1))
  const from = (seq: number, kind: string, payload: Record<string, unknown>) => { log[seq - 1] = { ...event(seq), kind, payload: { thread_id: 'T', discussion_event_id: 'e1', ...payload } as never } }
  log.forEach((_, i) => { if (i) {from(i + 1, 'turn.started', {})} })
  log[0] = { ...event(1), payload: { text: 'first words', thread_id: 'T' } as never }

  for (let i = 0; i < 40; i++) {from(total - 50 + i, 'message.member', { text: `reply ${i}`, member_id: 'ops' })}
  from(total - 2, 'turn.failed', { member_id: 'ops', error: 'boom' })
  from(total - 1, 'message.member', { text: 'newest words' })
  from(total, 'room.activity', { status: 'bounded', reason_code: 'max_rounds' })

  return log
}

/** Serves `log` with a held-back first page, so the view can be read while the rest is loading. */
function serveLongRoom(log: ReturnType<typeof message>[]) {
  let release!: () => void
  const held = new Promise<void>(resolve => { release = resolve })

  request.mockImplementation(async (_route, method, params: { since_seq: number; limit: number }) => {
    if (method === 'groups.state') {
      return { change_events: true, room: { authority_epoch: 1, latest_seq: log.at(-1)!.seq, members: [{ display_name: 'Ops', handle: 'ops', member_id: 'ops', profile: 'ops' }], name: 'Room' },
        driver_status: { counts: {}, max_continues: 3, member_activity: [], pending_actions: [], working: false } }
    }

    if (method !== 'groups.log') {return {}}

    if (params.since_seq < log.length - 210) {await held}
    const after = log.filter(event => event.seq > params.since_seq)

    return { events: after.slice(0, params.limit), has_more: after.length > params.limit }
  })

  return release
}

it('opens a long room on its newest events and claims nothing the unloaded part decides', async () => {
  const release = serveLongRoom(longRoom(1200))
  const view = render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('newest words')

  const status = () => view.container.querySelector('[data-member-status]')?.getAttribute('data-member-status')
  expect(logReads()).toEqual([998, 0])
  expect(view.container.querySelectorAll('[data-room-message]')).toHaveLength(28)
  expect(status()).toBe('unknown')
  expect(view.container.querySelector('[data-room-cycle]')).toBeNull()
  expect(screen.queryByTestId('room-paused')).toBeNull()

  await act(async () => { release() })
  await waitFor(() => expect(status()).toBe('failed'))
  expect(view.container.querySelector('[data-room-cycle="bounded"]')).toBeTruthy()
  expect(screen.getByTestId('room-paused').textContent).toContain('41')
  expect(logReads()).toEqual([998, 0, 499])
  expect(view.container.querySelectorAll('[data-room-message]')).toHaveLength(28)

  fireEvent.click(screen.getByRole('button', { name: 'Show earlier messages' }))
  expect(await screen.findByText('first words')).toBeTruthy()
})

it('shows a message that arrives while the older part of a long room is still loading', async () => {
  const log = longRoom(1200)
  const release = serveLongRoom(log)
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('newest words')

  log.push({ ...message(1201, 'just sent'), event_id: 'e1201' } as never)
  emit('groups.changed')
  await screen.findByText('just sent')

  await act(async () => { release() })
  await waitFor(() => expect(logReads()).toEqual([998, 0, 1199, 499]))
  expect(screen.getByText('just sent')).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Show earlier messages' }))
  expect(await screen.findByText('first words')).toBeTruthy()
})

/** Lays the transcript out like a browser without scroll anchoring: every row 80 px high, a pause with buttons 110. */
function layOut(container: HTMLElement, clientHeight = 400) {
  const scroller = container.querySelector<HTMLElement>('[data-room-transcript]')!
  const column = scroller.firstElementChild!
  const rows = () => [...column.children].flatMap(row => row.hasAttribute('data-room-earlier') ? [...row.children] : [row])
  const size = (row: Element) => row.querySelector('[data-testid="room-continue"]') ? 110 : 80
  const height = () => rows().reduce((sum, row) => sum + size(row), 0)
  let top = 0
  Object.defineProperties(scroller, {
    clientHeight: { configurable: true, get: () => clientHeight },
    scrollHeight: { configurable: true, get: () => Math.max(height(), clientHeight) },
    scrollTop: { configurable: true, get: () => top, set: (value: number) => { top = Math.max(0, Math.min(value, height() - clientHeight)) } }
  })
  vi.spyOn(Element.prototype, 'getBoundingClientRect').mockImplementation(function (this: Element) {
    const all = rows()
    const at = all.findIndex(row => row.contains(this))
    const y = at < 0 ? 0 : all.slice(0, at).reduce((sum, row) => sum + size(row), 0) - top

    return { top: y, bottom: y + (at < 0 ? clientHeight : size(all[at])) } as DOMRect
  })
  const scrollTo = (value: number) => { scroller.scrollTop = value; fireEvent.scroll(scroller) }

  return { scroller, scrollTo, places: () => new Map(rows().map(row => [row.textContent, row.getBoundingClientRect().top])) }
}

/** A busy room: a 1,200-event log whose newest events hold `shown` rows, a waiting pause before them and one in them. */
function busyRoom(shown: number) {
  const pause = (seq: number, discussion: number) => ({ ...message(seq, ''), kind: 'room.activity', event_id: `e${seq}`,
    payload: { status: 'bounded', reason_code: 'max_rounds', discussion_event_id: `e${discussion}`, thread_id: `T${discussion}` } })

  return Array.from({ length: 1200 }, (_, i) => {
    const seq = i + 1

    if (seq === 400) {return pause(seq, 100)}

    if (seq === 1150) {return pause(seq, 300)}
    const said = seq <= 900 ? seq % 20 === 0 : seq > 1200 - shown

    return { ...message(seq, said ? `m${seq}` : ''), event_id: `e${seq}`, kind: said ? 'message.user' : 'turn.started', payload: { text: said ? `m${seq}` : '', thread_id: `T${seq}` } }
  })
}

it.each([[8, 0], [25, 0], [28, 0], [25, 700], [40, 0]])('changes nothing on screen when the older part joins a tail of %i rows read at %i px', async (shown, at) => {
  const log = busyRoom(shown) as ReturnType<typeof message>[]
  const release = serveLongRoom(log)
  const view = render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('m1200')
  const { places, scrollTo, scroller } = layOut(view.container)
  scrollTo(at)

  // The agents go on writing while the reader is up the log and the older part is on its way.
  log.push(...Array.from({ length: 15 }, (_, i) => ({ ...message(1201 + i), event_id: `e${1201 + i}` }) as never))
  emit('groups.changed')
  await screen.findByText('m1215')
  const before = places()

  await act(async () => { release() })
  await waitFor(() => expect((screen.getByRole('button', { name: 'Show earlier messages' }) as HTMLButtonElement).disabled).toBe(false))
  expect([...places()]).toEqual([...before])
  expect(screen.queryByTestId('room-continue')).toBeNull()

  // At the bottom it counts: the pauses that still wait are in reach, and the reader stays at the bottom.
  scrollTo(scroller.scrollHeight)
  expect(screen.getAllByTestId('room-continue')).toHaveLength(2)
  expect(screen.getByText('m1201')).toBeTruthy()
})

it('keeps the messages in place when the reader asks for older ones, though a notice between them grows', async () => {
  const release = serveLongRoom(busyRoom(25) as ReturnType<typeof message>[])
  const view = render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('m1200')
  const { places, scrollTo } = layOut(view.container)
  scrollTo(0)
  await act(async () => { release() })
  const button = screen.getByRole('button', { name: 'Show earlier messages' }) as HTMLButtonElement
  await waitFor(() => expect(button.disabled).toBe(false))
  const messages = () => [...places()].filter(([text]) => /m1(1[89]|200)/.test(text ?? ''))
  const before = messages()
  expect(before.length).toBeGreaterThan(10)
  fireEvent.click(button)
  expect(screen.getAllByTestId('room-continue')).toHaveLength(2)
  expect(messages()).toEqual(before)
})

it('keeps the group details open to use while the older part loads, and marks what still needs it', async () => {
  const release = serveLongRoom(longRoom(1200))
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('newest words')
  const group = () => Object.values($groupOverviews.get())[0]
  expect(group()?.room.name).toBe('Room')
  const { container: panelView, rerender } = render(<CanonicalGroupOverview group={group()} />)
  const panel = within(panelView.querySelector<HTMLElement>('[data-overview-kind="group"]')!)
  expect(panel.getByText('Ops')).toBeTruthy()
  expect(panel.getByRole('status').textContent).toBe('Loading…')
  expect(panel.queryByText('Ready')).toBeNull()

  await act(async () => { release() })
  await waitFor(() => expect(group().events).toHaveLength(1200))
  rerender(<CanonicalGroupOverview group={group()} />)
  expect(panel.queryByRole('status')).toBeNull()
  expect(panel.getByText('Failed')).toBeTruthy()
})

it('applies a page only from cursor+1, skipping events the view already holds', () => {
  expect(roomLogPageAfter(2, [message(3), message(4)])?.map(event => event.seq)).toEqual([3, 4])
  expect(roomLogPageAfter(2, [message(2), message(3)])?.map(event => event.seq)).toEqual([3])
  expect(roomLogPageAfter(2, [])).toEqual([])
  expect(roomLogPageAfter(2, [message(4)])).toBeNull()
  expect(roomLogPageAfter(2, [message(3), message(5)])).toBeNull()
})

it('reads only what is new after the first refresh, across pages', async () => {
  const room = { log: [message(1), message(2), message(3)], changeEvents: true, pageSize: 2 }
  serveRoom(room)
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('m3')
  expect(logReads()).toEqual([0, 1])

  room.log.push(message(4))
  emit('groups.changed', { connectionId: 'local' })
  await screen.findByText('m4')
  expect(logReads()).toEqual([0, 1, 2])
  expect(screen.getAllByText(/^m\d$/).map(node => node.textContent)).toEqual(['m1', 'm2', 'm3', 'm4'])
})

it('refuses a page that would leave a hole and keeps the view it has', async () => {
  const room = { log: [message(1)], changeEvents: true }
  serveRoom(room)
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('m1')

  room.log.push(message(3))  // seq 2 is missing: applying it would show a log the room never had
  emit('groups.changed')
  expect((await screen.findByRole('alert')).textContent).toContain("Couldn't load more of this group chat's history.")
  expect(screen.queryByText('m3')).toBeNull()
  expect(screen.getByText('m1')).toBeTruthy()
})

it('refreshes on its own route’s and room’s groups.changed, not another connection’s or room’s', async () => {
  const room = { log: [message(1)], changeEvents: true }
  serveRoom(room)
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('m1')
  room.log.push(message(2))

  // A refresh issues groups.state synchronously, so an ignored signal is visible at once: no read starts.
  const reads = stateReads()
  emit('groups.changed', { connectionId: 'other-machine' })
  emit('groups.changed', { connectionId: 'local', payload: { room_ids: ['another-room'] } })
  expect(stateReads()).toBe(reads)

  emit('groups.changed', { connectionId: 'local', payload: { room_ids: ['another-room', 'feed'] } })
  await screen.findByText('m2')
  room.log.push(message(3))
  emit('groups.changed', { connectionId: 'local', payload: {} })  // process-wide: every view re-reads
  await screen.findByText('m3')
})

it('keeps the 2 s poll on a backend without change events, and a slow backstop on one with them', async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true })
  const legacy = { log: [message(1)] }
  serveRoom(legacy)
  const view = render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('m1')
  legacy.log.push(message(2))
  await act(() => vi.advanceTimersByTimeAsync(2100))
  await screen.findByText('m2')
  view.unmount()

  request.mockReset()
  const pushed = { log: [message(1)], changeEvents: true }
  serveRoom(pushed)
  render(<CanonicalGroupWorkspace binding={{ ...binding, roomId: 'pushed' }} />)
  await screen.findByText('m1')
  pushed.log.push(message(2))
  await act(() => vi.advanceTimersByTimeAsync(2100))
  expect(screen.queryByText('m2')).toBeNull()
  // A lost push still lands: the backstop poll reads the delta.
  await act(() => vi.advanceTimersByTimeAsync(15_000))
  await screen.findByText('m2')
})

it('a signal that lands during a read runs one more read after it', async () => {
  const room = { log: [message(1)], changeEvents: true }

  let release: () => void = () => {}
  serveRoom(room)
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('m1')

  const serve = request.getMockImplementation()!
  // Hold the read's state answer (already computed without m2, so it reads no log page) until the second
  // signal has landed.
  request.mockImplementation(async (route, method, params) => {
    const answer = await serve(route, method, params)

    if (method === 'groups.state') {await new Promise<void>(resolve => { release = resolve })}

    return answer
  })
  emit('groups.changed')
  await waitFor(() => expect(stateReads()).toBe(2))
  room.log.push(message(2))
  emit('groups.changed')  // mid-read: must not be dropped
  request.mockImplementation(serve)
  release()
  await screen.findByText('m2')
})

it('reads once for one broadcast that reaches it on every open socket, and again for any other broadcast', async () => {
  const room = { log: [message(1)], changeEvents: true }
  serveRoom(room)
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('m1')
  const serve = request.getMockImplementation()!

  let release: () => void = () => {}

  // Hold each state answer: a push that lands meanwhile queues one more read unless it is a copy.
  const hold = () => request.mockImplementation(async (...args: Parameters<typeof serve>) => {
    if (args[1] === 'groups.state') {await new Promise<void>(resolve => { release = resolve })}

    return serve(...args)
  })

  const settle = async (text: string) => {
    request.mockImplementation(serve)
    await act(async () => { release() })
    await screen.findByText(text)
    await act(async () => { await new Promise(resolve => setTimeout(resolve, 20)) })  // any queued read runs now
  }

  const push = (id?: string) => emit('groups.changed', { connectionId: 'local', payload: { room_ids: ['feed'], ...(id ? { broadcast_id: id } : {}) } })
  let before = stateReads()
  hold()
  room.log.push(message(2))
  push('p1:7'); push('p1:7'); push('p1:7'); push('p1:7')  // one frame on the primary, the lease and two more sockets
  await settle('m2')
  expect(stateReads() - before).toBe(1)

  // A later broadcast with the same rooms (or another backend's), landing before the held answer: not a copy.
  before = stateReads()
  hold()
  push('p1:8')
  room.log.push(message(3))
  push('p1:9')
  await settle('m3')
  expect(stateReads() - before).toBe(2)

  // A backend that sends no id: every push queues a read.
  before = stateReads()
  hold()
  room.log.push(message(4))
  push(); push()
  await settle('m4')
  expect(stateReads() - before).toBe(2)
})

it('rebuilds from the start when the room log is shorter than the view (re-hosted)', async () => {
  const room = { log: [message(1), message(2), message(3)], changeEvents: true }
  serveRoom(room)
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('m3')

  room.log = [message(1, 'fresh-1')]
  emit('groups.changed')
  await screen.findByText('fresh-1')
  expect(screen.queryByText('m3')).toBeNull()
  expect(logReads().at(-1)).toBe(0)
})


it('runs one room read at a time for every caller: Refresh joins a push read in flight', async () => {
  const room = { log: [message(1)], changeEvents: true }
  serveRoom(room)
  const serve = request.getMockImplementation()!
  let failLog = true
  request.mockImplementation(async (...args: Parameters<typeof serve>) =>
    args[1] === 'groups.log' && failLog ? Promise.reject(new Error('busy store')) : serve(...args))
  render(<CanonicalGroupWorkspace binding={binding} />)
  const retry = await screen.findByRole('button', { name: 'Refresh' })  // the read-error banner's button

  let release!: () => void
  const held = new Promise<void>(resolve => { release = resolve })
  let inFlight = 0
  let maxInFlight = 0
  failLog = false
  request.mockImplementation(async (...args: Parameters<typeof serve>) => {
    if (args[1] !== 'groups.state') {return serve(...args)}
    inFlight++
    maxInFlight = Math.max(maxInFlight, inFlight)

    try { await held

      return await serve(...args) } finally { inFlight-- }
  })
  room.log.push(message(2))
  emit('groups.changed', { connectionId: 'local' })   // a push read starts and is held
  fireEvent.click(retry)                              // the user's Refresh lands mid-read
  await act(async () => { release() })
  await screen.findByText('m2')
  expect(maxInFlight).toBe(1)
})

it('keeps the same log array when a read brings nothing new', async () => {
  const room = { log: [message(1), message(2)], changeEvents: true }
  serveRoom(room)
  const History = await import('./canonical-group-history')
  const render0 = vi.spyOn(History, 'CanonicalGroupHistory')
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('m2')
  const beforeProps = render0.mock.calls.at(-1)?.[0] as { events?: unknown } | undefined
  expect(beforeProps).toBeDefined()
  expect(Array.isArray(beforeProps?.events)).toBe(true)
  const before = beforeProps?.events
  emit('groups.changed', { connectionId: 'local', payload: { room_ids: ['feed'] } })
  await waitFor(() => expect(stateReads()).toBeGreaterThanOrEqual(2))
  expect(logReads()).toEqual([0])  // a status-only read asks for no log page
  await act(async () => { await Promise.resolve() })
  const afterProps = render0.mock.calls.at(-1)?.[0] as { events?: unknown } | undefined
  expect(afterProps).toBeDefined()
  expect(afterProps?.events).toBe(before)
  render0.mockRestore()
})

it('holds the room route\'s socket open while the view is shown, so its pushes arrive', async () => {
  serveRoom({ log: [message(1)], changeEvents: true })
  const sdk = await import('@hermes/plugin-sdk')
  const released = vi.fn()
  const retain = vi.fn(async (): Promise<() => void> => released)
  Object.assign(sdk.host, { retainProfile: retain })
  const view = render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('m1')
  expect(retain).toHaveBeenCalledWith({ connectionId: 'local', profile: 'team', targetProfile: 'team', mode: 'local' })
  expect(released).not.toHaveBeenCalled()
  view.unmount()
  expect(released).toHaveBeenCalledTimes(1)

  // A lease that resolves only after the view closed is released at once.
  let grant!: (release: () => void) => void
  const late = vi.fn()
  retain.mockImplementationOnce(() => new Promise(resolve => { grant = resolve }))
  const again = render(<CanonicalGroupWorkspace binding={binding} />)
  again.unmount()
  await act(async () => { grant(late) })
  expect(late).toHaveBeenCalledTimes(1)
})

it('refuses a page that says there is more but moves the cursor nowhere, instead of spinning or stopping short', async () => {
  request.mockImplementation(async (_route, method) => method === 'groups.state'
    ? { room: { name: 'Room', members: [], latest_seq: 5 }, driver_status: {}, change_events: true }
    : method === 'groups.log' ? { events: [], has_more: true } : {})
  render(<CanonicalGroupWorkspace binding={binding} />)
  expect(await screen.findByRole('alert')).toBeTruthy()
  expect(logReads()).toEqual([0])
})

it('re-enables the room controls after an action even while pushes keep the room busy', async () => {
  const room = { log: [message(1)], changeEvents: true }
  serveRoom(room)
  const serve = request.getMockImplementation()!
  let storm = false
  let reads = 0
  // While the storm runs, every state read is slow and every read is followed by another push: the room never
  // falls quiet, so a settle that waited for the whole queue would never return.
  request.mockImplementation(async (...args: Parameters<typeof serve>) => {
    if (args[1] === 'groups.state') {
      return { ...(await serve(...args)) as object, driver_status: { working: true, member_activity: [] } }
    }

    if (args[1] === 'groups.stop') {return { cancelled: 1 }}

    return serve(...args)
  })
  const base = request.getMockImplementation()!
  request.mockImplementation(async (...args: Parameters<typeof base>) => {
    if (storm && args[1] === 'groups.state') {
      reads++
      await new Promise(resolve => setTimeout(resolve, 15))
      setTimeout(() => { if (storm) {emit('groups.changed', { connectionId: 'local' })} }, 0)
    }

    return base(...args)
  })
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('m1')
  const stop = await screen.findByRole('button', { name: 'Stop the group' })
  storm = true
  emit('groups.changed', { connectionId: 'local' })
  fireEvent.click(stop)
  // Stop stays on screen, disabled, while it runs: the controls are back once it is enabled again.
  await waitFor(() => expect((screen.getByRole('button', { name: 'Stop the group' }) as HTMLButtonElement).disabled).toBe(false), { timeout: 3000 })
  const during = reads
  storm = false
  expect(during).toBeGreaterThan(0)
})

it('stops a running room on Escape from its composer, as a normal chat stops its turn, and leaves Escape to the @mention list, an IME composition and other fields (#166715)', async () => {
  const room = { log: [message(1)], changeEvents: true }
  serveRoom(room)
  const serve = request.getMockImplementation()!
  const stops: unknown[] = []
  request.mockImplementation(async (...args: Parameters<typeof serve>) => {
    if (args[1] === 'groups.state') {
      return { ...(await serve(...args)) as object, driver_status: { working: true, member_activity: [] } }
    }

    if (args[1] === 'groups.stop') {
      stops.push(args[2])

      return { cancelled: 1 }
    }

    return serve(...args)
  })
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('m1')
  await screen.findByRole('button', { name: 'Stop the group' })
  const composer = screen.getByRole('textbox')

  // A handler that already used the key (the @mention list closing) keeps it.
  composer.addEventListener('keydown', event => event.preventDefault(), { once: true })
  fireEvent.keyDown(composer, { key: 'Escape' })
  // An IME composition owns Escape (it cancels the candidate), by either browser signal.
  fireEvent.keyDown(composer, { key: 'Escape', isComposing: true })
  fireEvent.keyDown(composer, { key: 'Escape', keyCode: 229 })
  // Another text field in the room (an inline rename box) keeps it too.
  const field = window.document.createElement('input')
  window.document.querySelector('[data-room-surface]')!.append(field)
  fireEvent.keyDown(field, { key: 'Escape' })
  field.remove()
  await new Promise(resolve => setTimeout(resolve, 50))
  expect(stops).toHaveLength(0)

  fireEvent.keyDown(composer, { key: 'Escape' })
  await waitFor(() => expect(stops).toHaveLength(1))
})

it('takes the active-composer key when its transcript is clicked, so Escape stops the room and not a busy chat beside it', async () => {
  const { useComposerEscCancel } = await import('@/app/chat/composer/hooks/use-composer-esc-cancel')
  const { getActiveComposer, markActiveComposer, requestComposerFocus } = await import('@/app/chat/composer/focus')
  const { $floatingComposerOwner } = await import('@/app/chat/composer/floating-state')
  const room = { log: [message(1)], changeEvents: true }
  serveRoom(room)
  const serve = request.getMockImplementation()!
  const stops: unknown[] = []
  request.mockImplementation(async (...args: Parameters<typeof serve>) => {
    if (args[1] === 'groups.state') {
      return { ...(await serve(...args)) as object, driver_status: { working: true, member_activity: [] } }
    }

    if (args[1] === 'groups.stop') {
      stops.push(args[2])

      return { cancelled: 1 }
    }

    return serve(...args)
  })
  const chatCancel = vi.fn()

  // The busy normal chat beside the room in a split: the one the user last typed in, and the
  // floating composer's owner, which wins every lookup unless a live claim outranks it.
  function BusyChat() {
    useComposerEscCancel({ awaitingInput: false, busy: true, onCancel: chatCancel, target: 'main' })

    return <div data-testid="busy-chat" />
  }

  markActiveComposer('main')
  $floatingComposerOwner.set({ groupId: 'chat-group', id: 'chat-surface', target: 'main' })

  try {
    render(<><BusyChat /><CanonicalGroupWorkspace binding={binding} /></>)
    await screen.findByText('m1')
    await screen.findByRole('button', { name: 'Stop the group' })

    fireEvent.pointerDown(screen.getByRole('log'))
    fireEvent.keyDown(window.document.body, { key: 'Escape' })

    await waitFor(() => expect(stops).toHaveLength(1))
    expect(chatCancel).not.toHaveBeenCalled()

    // Type-to-focus follows the key into the room's composer, the character included.
    act(() => requestComposerFocus('active', { typeChar: 'h' }))
    const composer = screen.getByRole('textbox') as HTMLTextAreaElement
    await waitFor(() => expect(composer.value).toBe('h'))

    // Clicking the chat hands the key back, and its Escape is the chat's again.
    fireEvent.pointerDown(screen.getByTestId('busy-chat'))
    expect(getActiveComposer('focus')).toBe('main')
    act(() => composer.blur())
    fireEvent.keyDown(window.document.body, { key: 'Escape' })
    expect(chatCancel).toHaveBeenCalledTimes(1)
    expect(stops).toHaveLength(1)
  } finally {
    $floatingComposerOwner.set(null)
  }
})

// Escape beside a busy chat: the chat's real Escape-to-stop hook next to a running room.
async function runningRoomBesideBusyChat() {
  const { useComposerEscCancel } = await import('@/app/chat/composer/hooks/use-composer-esc-cancel')
  const focus = await import('@/app/chat/composer/focus')
  const { $floatingComposerOwner } = await import('@/app/chat/composer/floating-state')
  serveRoom({ log: [message(1)], changeEvents: true })
  const serve = request.getMockImplementation()!
  const stops: unknown[] = []
  request.mockImplementation(async (...args: Parameters<typeof serve>) => {
    if (args[1] === 'groups.state') {
      return { ...(await serve(...args)) as object, driver_status: { working: true, member_activity: [] } }
    }

    if (args[1] === 'groups.stop') {
      stops.push(args[2])

      return { cancelled: 1 }
    }

    return serve(...args)
  })
  const chatCancel = vi.fn()
  const focusedTargets: string[] = []
  const offFocus = focus.onComposerFocusRequest(detail => focusedTargets.push(detail.target))

  function BusyChat() {
    useComposerEscCancel({ awaitingInput: false, busy: true, onCancel: chatCancel, target: 'main' })

    return null
  }

  function Split({ room = true, hidden = false }: { hidden?: boolean; room?: boolean }) {
    return <><BusyChat />{room && <div data-pane-hidden={hidden ? '' : undefined}><CanonicalGroupWorkspace binding={binding} /></div>}</>
  }

  focus.markActiveComposer('main')
  $floatingComposerOwner.set({ groupId: 'chat-group', id: 'chat-surface', target: 'main' })
  const view = render(<Split />)
  await screen.findByText('m1')
  await screen.findByRole('button', { name: 'Stop the group' })

  return {
    Split,
    chatCancel,
    focus,
    focusedTargets,
    restore: () => {
      offFocus()
      $floatingComposerOwner.set(null)
    },
    stops,
    view
  }
}

it('keeps the active-composer key in the room while a dialog opens and closes over it', async () => {
  const { chatCancel, restore, stops } = await runningRoomBesideBusyChat()

  try {
    fireEvent.pointerDown(screen.getByRole('log'))

    // A portaled dialog (the palette, a menu, a confirm) opens over the room, takes focus, closes.
    const dialog = window.document.createElement('div')
    dialog.setAttribute('role', 'dialog')
    const button = window.document.createElement('button')
    dialog.append(button)
    window.document.body.append(dialog)
    fireEvent.pointerDown(button)
    act(() => button.focus())
    act(() => dialog.remove())

    fireEvent.keyDown(window.document.body, { key: 'Escape' })
    await waitFor(() => expect(stops).toHaveLength(1))
    expect(chatCancel).not.toHaveBeenCalled()
  } finally {
    restore()
  }
})

it('gives Escape and focus back to the chat once the room that claimed them is unmounted or hidden', async () => {
  const { Split, chatCancel, focus, focusedTargets, restore, stops, view } = await runningRoomBesideBusyChat()

  try {
    for (const gone of [{ room: false }, { hidden: true }]) {
      view.rerender(<Split />)
      await screen.findByRole('log')
      fireEvent.pointerDown(screen.getByRole('log'))
      view.rerender(<Split {...gone} />)
      focusedTargets.length = 0

      fireEvent.keyDown(window.document.body, { key: 'Escape' })
      act(() => focus.requestComposerFocus('active', { typeChar: 'x' }))

      expect(focusedTargets).toEqual(['main'])
    }

    expect(chatCancel).toHaveBeenCalledTimes(2)
    expect(stops).toHaveLength(0)
  } finally {
    restore()
  }
})

// A running room beside a busy normal chat that holds the key and owns the floating composer.
async function splitWithBusyChat() {
  const focus = await import('@/app/chat/composer/focus')
  const { $floatingComposerOwner } = await import('@/app/chat/composer/floating-state')
  serveRoom({ log: [message(1)], changeEvents: true })
  const chat = { dictation: vi.fn(), voice: vi.fn() }
  const offs = [
    focus.onComposerDictationRequest(target => target === 'main' && chat.dictation()),
    focus.onComposerVoiceToggleRequest(target => target === 'main' && chat.voice())
  ]
  focus.markActiveComposer('main')
  $floatingComposerOwner.set({ groupId: 'chat-group', id: 'chat-surface', target: 'main' })
  render(<><div data-testid="busy-chat"><input aria-label="Chat input" /></div><CanonicalGroupWorkspace binding={binding} /></>)
  await screen.findByText('m1')
  const composer = screen.getByRole('textbox', { name: 'Group message' }) as HTMLTextAreaElement
  fireEvent.pointerDown(screen.getByRole('log'))

  return {
    chat,
    composer,
    focus,
    restore: () => {
      offs.forEach(off => off())
      $floatingComposerOwner.set(null)
    }
  }
}

it('puts the dictation key\'s transcript in the room\'s composer while the room holds the active composer', async () => {
  const { chat, composer, focus, restore } = await splitWithBusyChat()

  try {
    act(() => focus.requestComposerDictation())
    await screen.findByRole('button', { name: 'Cancel dictation' })
    act(() => focus.requestComposerDictation())

    await waitFor(() => expect(composer.value).toBe('hello from the mic'))
    expect(chat.dictation).not.toHaveBeenCalled()
    // Transcribed on the room's own connection and profile, not the window's.
    expect(mic.owner).toEqual({ connectionId: 'local', profile: 'team' })
  } finally {
    restore()
  }
})

it('keeps a transcript that settles while a send is in flight and puts it in the draft once the send is done', async () => {
  const { composer, focus, restore } = await splitWithBusyChat()
  const serve = request.getMockImplementation()!
  let finishSend = () => {}
  request.mockImplementation(async (...args: Parameters<typeof serve>) => {
    if (args[1] === 'groups.send') {
      const { event_id } = args[2] as { event_id: string }

      return new Promise(resolve => { finishSend = () => resolve({ accepted: true, client_event_id: event_id }) })
    }

    return serve(...args)
  })

  try {
    await waitFor(() => expect(composer.disabled).toBe(false))
    fireEvent.change(composer, { target: { value: 'first message' } })
    act(() => focus.requestComposerDictation())
    await screen.findByRole('button', { name: 'Cancel dictation' })
    fireEvent.click(screen.getByRole('button', { name: 'Send' }))
    await waitFor(() => expect(request.mock.calls.some(call => call[1] === 'groups.send')).toBe(true))

    // The take ends while the Send waits on the gateway: its words must not ride into that draft,
    // and neither may a type-to-focus key (the keyboard handler already took it).
    act(() => focus.requestComposerDictation())
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Cancel dictation' })).toBeNull())
    act(() => focus.requestComposerFocus('active', { typeChar: 'P' }))
    expect(composer.value).toBe('first message')

    act(() => finishSend())
    await waitFor(() => expect(composer.value).toBe('P hello from the mic'))
  } finally {
    restore()
  }
})

it('lands a transcript that settles after the user moved into the chat without taking focus back', async () => {
  const { composer, focus, restore } = await splitWithBusyChat()
  let transcribed = () => {}
  mic.gate = new Promise<void>(resolve => { transcribed = resolve })

  try {
    act(() => focus.requestComposerDictation())
    await screen.findByRole('button', { name: 'Cancel dictation' })
    act(() => focus.requestComposerDictation())

    // While it transcribes, the user clicks into the chat beside the room and starts typing there.
    const chatInput = screen.getByRole('textbox', { name: 'Chat input' })
    fireEvent.pointerDown(chatInput)
    act(() => chatInput.focus())
    await act(async () => transcribed())

    await waitFor(() => expect(composer.value).toBe('hello from the mic'))
    await new Promise(resolve => setTimeout(resolve, 50))
    expect(window.document.activeElement).toBe(chatInput)
  } finally {
    mic.gate = Promise.resolve()
    restore()
  }
})

it('lands a transcript that settles while a menu is open over the room without taking focus from the menu', async () => {
  const { composer, focus, restore } = await splitWithBusyChat()
  let transcribed = () => {}
  mic.gate = new Promise<void>(resolve => { transcribed = resolve })
  const menu = window.document.createElement('div')
  menu.setAttribute('role', 'menu')
  const item = window.document.createElement('button')
  menu.append(item)

  try {
    act(() => focus.requestComposerDictation())
    await screen.findByRole('button', { name: 'Cancel dictation' })
    act(() => focus.requestComposerDictation())

    // While it transcribes, a menu opens over the room and takes focus; the room keeps the key.
    window.document.body.append(menu)
    fireEvent.pointerDown(item)
    act(() => item.focus())
    await act(async () => transcribed())

    await waitFor(() => expect(composer.value).toBe('hello from the mic'))
    await new Promise(resolve => setTimeout(resolve, 50))
    expect(window.document.activeElement).toBe(item)
  } finally {
    menu.remove()
    mic.gate = Promise.resolve()
    restore()
  }
})

it('lets a plugin insert into the room\'s composer while the room holds the active composer, and sends what it cannot take to the chat', async () => {
  const { composerHost } = await import('@/sdk/composer')
  const { chat, composer, focus, restore } = await splitWithBusyChat()

  try {
    fireEvent.change(composer, { target: { value: 'draft' } })
    await expect(composerHost.insertText(null, 'from a plugin', { mode: 'inline' })).resolves.toBe(true)
    await waitFor(() => expect(composer.value).toBe('draft from a plugin'))
    await expect(composerHost.getDraft(null)).resolves.toBe('draft from a plugin')

    // A voice conversation is not the room's: the key goes on to the chat, as with no room.
    act(() => focus.requestVoiceToggle())
    await waitFor(() => expect(chat.voice).toHaveBeenCalledTimes(1))
  } finally {
    restore()
  }
})

// A socket tags its events with its registry connection; a legacy primary (no resolved connectionId) tags none.
it.each([['a tagged socket', { connectionId: 'local' }], ['a legacy primary socket', {}]])(
  're-reads at once when its route reconnects on %s, since the pushes sent while the socket was down are lost', async (_socket, ready) => {
    const room = { log: [message(1)], changeEvents: true }
    serveRoom(room)
    render(<CanonicalGroupWorkspace binding={binding} />)
    await screen.findByText('m1')
    room.log.push(message(2))  // appended while the socket was down: its groups.changed never arrived

    const reads = stateReads()
    emit('gateway.ready', { connectionId: 'other-machine' })
    expect(stateReads()).toBe(reads)
    emit('gateway.ready', ready)
    expect(stateReads()).toBe(reads + 1)  // the read starts now, not at the 15 s backstop
    await screen.findByText('m2')
  })

it('retries a failed read on the fast poll, not the backstop, even on a backend that pushes', async () => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
  const room = { log: [message(1)], changeEvents: true }
  serveRoom(room)
  const sdk = await import('@hermes/plugin-sdk')
  Object.assign(sdk.host, { retainProfile: vi.fn(async () => () => undefined) })  // a held lease: the slow backstop is in play
  render(<CanonicalGroupWorkspace binding={binding} />)
  await vi.waitFor(() => expect(screen.getByText('m1')).toBeTruthy())
  const serve = request.getMockImplementation()!
  let down = true
  request.mockImplementation(async (...args: Parameters<typeof serve>) =>
    down && args[1] === 'groups.state' ? Promise.reject(new Error('socket closed')) : serve(...args))
  emit('groups.changed', { connectionId: 'local' })              // the read that finds the route down
  await act(async () => { await vi.advanceTimersByTimeAsync(10) })
  down = false
  room.log.push(message(2))
  await act(async () => { await vi.advanceTimersByTimeAsync(2100) })  // one fast poll, far short of 15 s
  expect(screen.getByText('m2')).toBeTruthy()
})

it('retries a failed Refresh on the fast poll too, not only a failed poll', async () => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
  const room = { log: [message(1)], changeEvents: true }
  serveRoom(room)
  const sdk = await import('@hermes/plugin-sdk')
  Object.assign(sdk.host, { retainProfile: vi.fn(async () => () => undefined) })  // a held lease: the slow backstop is in play
  const serve = request.getMockImplementation()!
  let down = false
  request.mockImplementation(async (...args: Parameters<typeof serve>) =>
    down && args[1] === 'groups.log' ? Promise.reject(new Error('socket closed')) : serve(...args))
  render(<CanonicalGroupWorkspace binding={binding} />)
  await vi.waitFor(() => expect(screen.getByText('m1')).toBeTruthy())
  down = true
  room.log.push(message(2))
  emit('groups.changed', { connectionId: 'local' })
  const refresh = await vi.waitFor(() => screen.getByRole('button', { name: 'Refresh' }))
  await act(async () => { await vi.advanceTimersByTimeAsync(2100) })    // the push's failed read: fast poll, fails again
  room.log.push(message(3))
  fireEvent.click(refresh)                                               // the user's Refresh, also failing
  await act(async () => { await vi.advanceTimersByTimeAsync(10) })
  down = false
  await act(async () => { await vi.advanceTimersByTimeAsync(2100) })    // its retry: 2 s, not the 15 s backstop
  expect(screen.getByText('m3')).toBeTruthy()
})

it('drops a read that started before an action settled, so its stale status cannot clear the stop notice', async () => {
  const room = { log: [message(1)], changeEvents: true }
  serveRoom(room)
  const serve = request.getMockImplementation()!

  let release: () => void = () => {}
  let hold = false
  let working = true
  request.mockImplementation(async (...args: Parameters<typeof serve>) => {
    if (args[1] === 'groups.stop') {
      working = false

      return { cancelled: 1 }
    }

    if (args[1] !== 'groups.state') {return serve(...args)}

    // The status this read reports was taken when it started.
    const snapshot = { ...(await serve(...args)) as object, driver_status: working
      ? { working: true, member_activity: [] }
      : { working: false, member_activity: [], pending_actions: [{ kind: 'retry', member_id: 'ops', task_id: 'kept', execution_generation: 1 }] } }

    if (hold && working) {
      hold = false
      // A pre-Stop answer that says nothing is waiting would clear the notice the Stop just set.
      await new Promise<void>(resolve => { release = resolve })

      return { ...snapshot, driver_status: { working: false, member_activity: [] } }
    }

    return snapshot
  })
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('m1')
  hold = true
  emit('groups.changed', { connectionId: 'local' })  // a read starts before the Stop and is held
  await waitFor(() => expect(hold).toBe(false))
  fireEvent.click(await screen.findByRole('button', { name: 'Stop the group' }))
  await waitFor(() => expect(working).toBe(false))
  await screen.findByText(/Stop requested/)
  await act(async () => { release() })                // the pre-Stop answer lands now
  await screen.findByText('Retry')                    // the read after the Stop has landed too
  expect(screen.getByText(/Stop requested/)).toBeTruthy()
})

it('asks again for a socket lease that failed when its route reconnects, and a read\'s own reconnect is not a re-read', async () => {
  const room = { log: [message(1)], changeEvents: true }
  serveRoom(room)
  const sdk = await import('@hermes/plugin-sdk')
  const released = vi.fn()
  const retain = vi.fn<() => Promise<() => void>>().mockRejectedValueOnce(new Error('route unreachable')).mockResolvedValue(released)
  Object.assign(sdk.host, { retainProfile: retain })
  const serve = request.getMockImplementation()!
  // An unleased secondary socket reconnects for each request: every read's own dial announces gateway.ready.
  let dials = 0
  request.mockImplementation(async (...args: Parameters<typeof serve>) => {
    // Bounded, so a view that re-reads on its own dial fails the count below instead of spinning forever.
    if (args[1] === 'groups.state' && dials++ < 20) {emit('gateway.ready', { connectionId: 'local' })}

    return serve(...args)
  })
  const view = render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('m1')
  await act(async () => { await new Promise(resolve => setTimeout(resolve, 50)) })
  expect(stateReads()).toBe(1)              // its own dial's gateway.ready started no second read
  expect(retain).toHaveBeenCalledTimes(1)   // and that first lease failed

  emit('gateway.ready', { connectionId: 'local' })  // the route really came back
  await act(async () => { await new Promise(resolve => setTimeout(resolve, 50)) })
  expect(stateReads()).toBe(2)              // one re-read, not a loop of them
  expect(retain).toHaveBeenCalledTimes(2)   // the failed lease is asked for again
  view.unmount()
  expect(released).toHaveBeenCalledTimes(1)
})

it('re-reads on a reconnect that lands after its read\'s state answer, which may have missed pushes', async () => {
  const room = { log: [message(1)], changeEvents: true }
  serveRoom(room)
  const sdk = await import('@hermes/plugin-sdk')
  Object.assign(sdk.host, { retainProfile: vi.fn(async () => () => undefined) })  // the lease holds the socket open
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('m1')
  const serve = request.getMockImplementation()!

  let release: () => void = () => {}
  let held = false
  room.log.push(message(2))
  request.mockImplementation(async (...args: Parameters<typeof serve>) => {
    const answer = await serve(...args)

    if (args[1] === 'groups.log' && !held) {
      held = true
      // The route drops and comes back after this read's state answer: a push sent meanwhile is lost.
      emit('gateway.ready', { connectionId: 'local' })
      await new Promise<void>(resolve => { release = resolve })
    }

    return answer
  })
  const before = stateReads()
  emit('groups.changed', { connectionId: 'local' })
  await waitFor(() => expect(held).toBe(true))
  await act(async () => { release() })
  await waitFor(() => expect(stateReads()).toBe(before + 2))  // the push's read, then one for the reconnect
})

it('without a socket lease, its log request\'s own redial is not a reconnect, so a failing log read does not loop', async () => {
  const room = { log: [message(1)], changeEvents: true }
  serveRoom(room)
  const sdk = await import('@hermes/plugin-sdk')
  Object.assign(sdk.host, { retainProfile: vi.fn(async () => { throw new Error('route unreachable') }) })
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('m1')
  const serve = request.getMockImplementation()!
  let logDials = 0
  // An unleased secondary socket closes between requests: the log request after an answered state redials.
  request.mockImplementation(async (...args: Parameters<typeof serve>) => {
    if (args[1] === 'groups.log' && logDials++ < 20) {
      emit('gateway.ready', { connectionId: 'local' })

      throw new Error('socket closed')
    }

    return serve(...args)
  })
  room.log.push(message(2))
  const before = stateReads()
  emit('groups.changed', { connectionId: 'local' })
  await act(async () => { await new Promise(resolve => setTimeout(resolve, 100)) })
  expect(stateReads() - before).toBe(1)  // the push's read, not one more per redial
})

// Messages as a gateway stores them: each has its own id and time.
const stored = (seq: number, text = `m${seq}`, created_at = seq) => ({ ...message(seq, text), event_id: `e${seq}`, created_at })
const logLimits = () => request.mock.calls.filter(call => call[1] === 'groups.log').map(call => [call[2].since_seq, call[2].limit])

it('reopens a room with what it had read and asks only for what is new', async () => {
  const room = { log: Array.from({ length: 1200 }, (_, i) => stored(i + 1)), changeEvents: true, pageSize: 500 }
  serveRoom(room)
  const reopened = { ...binding, roomId: 'reopened' }
  const view = render(<CanonicalGroupWorkspace binding={reopened} />)
  await screen.findByText('m1200')
  await waitFor(() => expect(logReads()).toEqual([998, 0, 499]))  // the newest events, then the rest
  await act(async () => undefined)
  request.mock.calls.length = 0

  room.log.push(stored(1201), stored(1202))
  // Choosing an open room in the sidebar mounts it anew in the same commit that drops its old view.
  view.rerender(<CanonicalGroupWorkspace binding={reopened} key="again" />)
  await screen.findByText('m1202')
  expect(logLimits()).toEqual([[1199, 500]])
  // Nothing missing or doubled where the kept log and the new events meet, and the old part is there to reveal.
  expect(screen.getAllByText(/^m\d+$/).map(row => row.textContent)).toEqual(Array.from({ length: 30 }, (_, i) => `m${i + 1173}`))
  fireEvent.click(screen.getByRole('button', { name: 'Show earlier messages' }))
  expect(screen.getAllByText(/^m\d+$/).map(row => row.textContent)).toEqual(Array.from({ length: 90 }, (_, i) => `m${i + 1113}`))
})

it('keeps the other rooms when one is too long to be kept, and drops the longest unused when they fill up together', () => {
  const log = (length: number) => ({ log: Array.from({ length }, (_, i) => stored(i + 1)) })
  keepRoomLog('small', log(200))
  keepRoomLog('ordinary', log(5_000))
  keepRoomLog('huge', log(19_999))
  expect([...keptLogs.keys()]).toEqual(['huge'])
  keepRoomLog('huge', log(20_000 - 5_200))
  keepRoomLog('small', log(200))
  keepRoomLog('ordinary', log(5_000))

  // The long room grows over the limit and is read again and again.
  for (const length of [20_001, 20_002]) {keepRoomLog('huge', log(length))}
  expect([...keptLogs.keys()]).toEqual(['small', 'ordinary'])
})

it('drops a kept log the room no longer continues, even one just as long, and never shows it', async () => {
  const room = { log: [stored(1), stored(2, 'lost'), stored(3, 'lost too')], changeEvents: true }
  serveRoom(room)
  const restored = { ...binding, roomId: 'restored' }
  const first = render(<CanonicalGroupWorkspace binding={restored} />)
  await screen.findByText('lost')
  first.unmount()

  // The gateway came back from a backup and the room went on differently, in the same epoch.
  room.log = [stored(1), stored(2, 'other', 20), stored(3, 'other too', 30), stored(4)]
  const shown: string[] = []
  const { baseElement } = render(<div />)
  const watch = new MutationObserver(() => { shown.push(baseElement.textContent ?? '') })
  watch.observe(baseElement, { childList: true, subtree: true })
  render(<CanonicalGroupWorkspace binding={restored} />)
  await screen.findByText('m4')
  watch.disconnect()
  expect(screen.getByText('other')).toBeTruthy()
  expect(shown.some(text => text.includes('lost'))).toBe(false)
})

it('stays on the fast poll while its route\'s socket lease is missing, since no push can reach it', async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true })

  serveRoom({ log: [message(1)], changeEvents: true })
  const sdk = await import('@hermes/plugin-sdk')
  Object.assign(sdk.host, { retainProfile: vi.fn(async () => { throw new Error('route unreachable') }) })
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('m1')
  const before = stateReads()
  await act(async () => { await vi.advanceTimersByTimeAsync(2_100) })
  expect(stateReads()).toBeGreaterThan(before)
})

it('moves to the slow backstop once the lease holds and the backend pushes', async () => {
  vi.useFakeTimers({ shouldAdvanceTime: true })

  serveRoom({ log: [message(1)], changeEvents: true })
  const sdk = await import('@hermes/plugin-sdk')
  Object.assign(sdk.host, { retainProfile: vi.fn(async () => () => undefined) })
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('m1')
  await act(async () => { await vi.advanceTimersByTimeAsync(2_100) })  // the first read may end before the lease
  const before = stateReads()
  await act(async () => { await vi.advanceTimersByTimeAsync(10_000) })
  expect(stateReads()).toBe(before)
})

it('shows delegated subagents under their member after the room turn settles and updates on groups.changed', async () => {
  const members = ['Ada', 'Lin'].map((name, i) => ({
    member_id: name, profile: 'interactive', handle: name.toLowerCase(), display_name: name,
    target: { kind: i ? 'peer' : 'local', profile: 'interactive' }
  }))
  const cohort = (member: string, statuses: string[]) => ({
    member_id: member, task_id: `task-${member}`, execution_generation: 1, thread_id: 'thread',
    children: statuses.map((status, i) => ({ id: `private-${member}-${i}`, status }))
  })
  let rows = [cohort('Ada', ['completed', 'running']), cohort('Lin', ['failed', 'unknown'])]
  const events = [{ seq: 1, event_id: 'asked', kind: 'message.user', actor: { kind: 'user', id: 'u' },
    payload: { text: 'Investigate', thread_id: 'thread' } }, { seq: 2, event_id: 'settled', kind: 'room.activity',
    payload: { discussion_event_id: 'asked', thread_id: 'thread', status: 'settled' } }]

  request.mockImplementation(async (_route, method, params) => method === 'groups.state'
    ? { room: { name: 'Room', room_id: 'feed', latest_seq: 2, members }, change_events: true,
        driver_status: { working: false, member_activity: [], delegation_activity: rows } }
    : method === 'groups.log' ? { events: events.filter(e => e.seq > params.since_seq) } : {})
  render(<CanonicalGroupWorkspace binding={binding} />)
  const ada = await screen.findByRole('group', { name: 'Ada · Delegated tasks' })
  const lin = screen.getByRole('group', { name: 'Lin · Delegated tasks' })
  expect(ada.querySelector('summary')?.textContent).toContain('1 working')
  expect(ada.querySelector('summary')?.textContent).toContain('1 completed')
  expect(lin.querySelector('summary')?.textContent).toContain('1 failed')
  expect(lin.querySelector('summary')?.textContent).toContain('1 unknown')
  expect(screen.queryByText('private-Ada-0')).toBeNull()
  fireEvent.click(within(ada).getByText('Ada'))
  expect(within(ada).getByText('Subagent 2').parentElement?.textContent).toContain('working')

  rows = [cohort('Ada', ['completed', 'completed']), cohort('Lin', ['failed', 'cancelled'])]
  emit('groups.changed', { connectionId: 'local', payload: { room_ids: ['feed'] } })
  await waitFor(() => expect(ada.querySelector('summary')?.textContent).toContain('2 completed'))
  expect(lin.querySelector('summary')?.textContent).toContain('1 cancelled')
  expect(within(ada).getByText('Subagent 2').parentElement?.textContent).toContain('completed')

  rows = []
  emit('groups.changed', { connectionId: 'local', payload: { room_ids: ['feed'] } })
  await waitFor(() => expect(screen.queryByRole('group', { name: 'Ada · Delegated tasks' })).toBeNull())
})
