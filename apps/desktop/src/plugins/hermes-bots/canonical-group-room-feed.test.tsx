import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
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

import {
  CanonicalGroupWorkspace,
  ROOM_BACKSTOP_MS,
  ROOM_VISIBLE_BACKSTOP_MS,
  ROOM_WORKING_BACKSTOP_MS,
  roomLogPageAfter
} from './canonical-group-workspace'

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
  cleanup(); request.mockReset(); listeners.clear(); localStorage.clear(); vi.useRealTimers()
  Reflect.deleteProperty(window.document, 'visibilityState')
  Object.assign(await sdkHost(), { retainProfile: await defaultRetain })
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
  expect(logReads()).toEqual([0, 2])

  room.log.push(message(4))
  emit('groups.changed', { connectionId: 'local' })
  await screen.findByText('m4')
  expect(logReads()).toEqual([0, 2, 3])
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
  const focusSpy = vi.spyOn(window.document, 'hasFocus').mockReturnValue(true)
  const pushed = { log: [message(1)], changeEvents: true }
  serveRoom(pushed)
  render(<CanonicalGroupWorkspace binding={{ ...binding, roomId: 'pushed' }} />)
  await screen.findByText('m1')
  pushed.log.push(message(2))
  await act(() => vi.advanceTimersByTimeAsync(2100))
  expect(screen.queryByText('m2')).toBeNull()
  // While the idle group is on screen (focused), a lost push lands at 30 s (not 15 s or 120 s).
  await act(() => vi.advanceTimersByTimeAsync(15_000))
  expect(screen.queryByText('m2')).toBeNull()
  await act(() => vi.advanceTimersByTimeAsync(ROOM_VISIBLE_BACKSTOP_MS - 17_100 + 100))
  await screen.findByText('m2')

  // While visible and unfocused (e.g. side by side), the idle backstop stays at 30 s.
  focusSpy.mockReturnValue(false)
  act(() => { window.dispatchEvent(new Event('blur')) })
  pushed.log.push(message(3))
  await act(() => vi.advanceTimersByTimeAsync(15_000))
  expect(screen.queryByText('m3')).toBeNull()
  await act(() => vi.advanceTimersByTimeAsync(ROOM_VISIBLE_BACKSTOP_MS - 15_000 + 100))
  await screen.findByText('m3')
  focusSpy.mockRestore()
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

it('shares one read loop across multiple views of the same room, and isolates distinct owners', async () => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
  const room = { log: [message(1)], changeEvents: true }
  serveRoom(room)
  const sdk = await import('@hermes/plugin-sdk')
  const retain = vi.fn(async () => () => undefined)
  Object.assign(sdk.host, { retainProfile: retain })

  const focusSpy = vi.spyOn(window.document, 'hasFocus').mockReturnValue(true)
  const first = render(<CanonicalGroupWorkspace binding={binding} />)
  const second = render(<CanonicalGroupWorkspace binding={binding} />)
  await vi.waitFor(() => expect(screen.getAllByText('m1')).toHaveLength(2))
  expect(stateReads()).toBe(1)
  expect(logReads()).toEqual([0])
  expect(retain).toHaveBeenCalledTimes(1)

  room.log.push(message(2))
  emit('groups.changed', { connectionId: 'local', payload: { room_ids: ['feed'], broadcast_id: 's:1' } })
  await vi.waitFor(() => expect(screen.getAllByText('m2')).toHaveLength(2))
  expect(stateReads()).toBe(2)

  // Unmounting one view keeps the shared feed alive for the second.
  first.unmount()
  const beforeBackstop = stateReads()
  await act(async () => { await vi.advanceTimersByTimeAsync(ROOM_VISIBLE_BACKSTOP_MS + 100) })
  expect(stateReads()).toBe(beforeBackstop + 1)
  focusSpy.mockRestore()

  // A room with the same roomId on a different connection or profile gets its own feed.
  const otherConn = render(<CanonicalGroupWorkspace binding={{ ...binding, connectionId: 'remote' }} />)
  const otherProfile = render(<CanonicalGroupWorkspace binding={{ ...binding, profile: 'other' }} />)
  await vi.waitFor(() => expect(stateReads()).toBe(beforeBackstop + 3))
  otherConn.unmount()
  otherProfile.unmount()
  second.unmount()
})

it('pauses all reads when the group or window is hidden and refreshes immediately on return', async () => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
  const room = { log: [message(1)], changeEvents: true }
  serveRoom(room)
  const view = render(<CanonicalGroupWorkspace binding={binding} />)
  await vi.waitFor(() => expect(screen.getByText('m1')).toBeTruthy())
  const afterOpen = stateReads()

  // Hide the window: timers and pushes do not read.
  Object.defineProperty(window.document, 'visibilityState', { configurable: true, value: 'hidden' })
  act(() => { window.document.dispatchEvent(new Event('visibilitychange')) })
  room.log.push(message(2))
  emit('groups.changed', { connectionId: 'local', payload: { room_ids: ['feed'], broadcast_id: 'h:1' } })
  await act(async () => { await vi.advanceTimersByTimeAsync(ROOM_BACKSTOP_MS * 3) })
  expect(stateReads()).toBe(afterOpen)

  // Return to the window: immediate delta catch-up.
  Object.defineProperty(window.document, 'visibilityState', { configurable: true, value: 'visible' })
  act(() => { window.document.dispatchEvent(new Event('visibilitychange')) })
  await vi.waitFor(() => expect(screen.getByText('m2')).toBeTruthy())
  expect(stateReads()).toBe(afterOpen + 1)
  expect(logReads()).toEqual([0, 1])

  // Hide the group pane: zero reads, then immediate delta read on return.
  view.rerender(<CanonicalGroupWorkspace binding={binding} visible={false} />)
  room.log.push(message(3))
  emit('groups.changed', { connectionId: 'local', payload: { room_ids: ['feed'], broadcast_id: 'h:2' } })
  await act(async () => { await vi.advanceTimersByTimeAsync(ROOM_BACKSTOP_MS * 3) })
  expect(stateReads()).toBe(afterOpen + 1)

  view.rerender(<CanonicalGroupWorkspace binding={binding} visible={true} />)
  await vi.waitFor(() => expect(screen.getByText('m3')).toBeTruthy())
  expect(stateReads()).toBe(afterOpen + 2)
  expect(logReads()).toEqual([0, 1, 2])
})

it('uses the faster working backstop while a round or approval is active and catches up on all change kinds', async () => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'Date'] })
  vi.setSystemTime(new Date(1_700_000_000_000))
  const focusSpy = vi.spyOn(window.document, 'hasFocus').mockReturnValue(true)
  const members = [{ member_id: 'ops', profile: 'ops', handle: 'ops', display_name: 'Ops' }]
  const log = [message(1)]
  let working = true
  let pendingActions: Array<Record<string, unknown>> = []
  let broadcastSeq = 0
  request.mockImplementation(async (_route, method, params: { since_seq?: number }) => {
    if (method === 'groups.state') {
      return {
        room: { name: 'Room', members: members.map(m => ({ ...m })), latest_seq: log.at(-1)?.seq ?? 0, authority_epoch: 1 },
        change_events: true,
        driver_status: { working, member_activity: working ? [{ member_id: 'ops', status: 'running', started_at: 1_700_000_000 }] : [], pending_actions: pendingActions }
      }
    }
    if (method === 'groups.log') {
      const since = params.since_seq ?? 0
      return { events: log.filter(e => e.seq > since), has_more: false }
    }
    return {}
  })
  const sdk = await import('@hermes/plugin-sdk')
  Object.assign(sdk.host, { retainProfile: vi.fn(async () => () => undefined) })

  render(<CanonicalGroupWorkspace binding={{ ...binding, roomId: 'fresh' }} />)
  await vi.waitFor(() => expect(screen.getByText('m1')).toBeTruthy())

  const push = () => emit('groups.changed', { connectionId: 'local', payload: { room_ids: ['fresh'], broadcast_id: `f:${++broadcastSeq}` } })

  // 1) New message on push
  log.push(message(2, 'hello-push'))
  push()
  await vi.waitFor(() => expect(screen.getByText('hello-push')).toBeTruthy())

  // 2) Approval waiting on push
  pendingActions = [{ kind: 'approval', member_id: 'ops', task_id: 't1', execution_generation: 1, request_id: 'req1', approval: { request_id: 'req1', command: 'ls -la', description: 'List files' }, choices: ['once', 'deny'] }]
  push()
  await vi.waitFor(() => expect(screen.getByText('ls -la')).toBeTruthy())

  // 3) Member added on push
  members.push({ member_id: 'dev', profile: 'dev', handle: 'dev', display_name: 'Dev' })
  log.push({ seq: 3, kind: 'room.members_changed', payload: { previous_members: [members[0]], members: [...members] } } as never)
  push()
  await vi.waitFor(() => expect(screen.getAllByText(/Dev/).length).toBeGreaterThan(0))

  // 4) Missed event while working recovers within ROOM_WORKING_BACKSTOP_MS (30 s)
  pendingActions = []
  log.push(message(4, 'missed-while-working'))
  await act(async () => { await vi.advanceTimersByTimeAsync(15_000) })
  expect(screen.queryByText('missed-while-working')).toBeNull()
  await act(async () => { await vi.advanceTimersByTimeAsync(ROOM_WORKING_BACKSTOP_MS - 15_000 + 100) })
  await vi.waitFor(() => expect(screen.getByText('missed-while-working')).toBeTruthy())

  // 5) Round ended on push
  working = false
  push()
  await vi.waitFor(() => expect(screen.queryByRole('button', { name: 'Stop the group' })).toBeNull())

  // 6) Changed on another device (same gateway store) on push
  log.push({ seq: 5, kind: 'message.user', actor: { kind: 'user', id: 'other-mac', display_name: 'Mac' }, payload: { text: 'from-other-device' } } as never)
  push()
  await vi.waitFor(() => expect(screen.getByText('from-other-device')).toBeTruthy())

  // 7) Missed event while idle recovers at ROOM_VISIBLE_BACKSTOP_MS (30 s) when focused on screen
  log.push(message(6, 'missed-while-idle-visible'))
  await act(async () => { await vi.advanceTimersByTimeAsync(ROOM_VISIBLE_BACKSTOP_MS - 1000) })
  expect(screen.queryByText('missed-while-idle-visible')).toBeNull()
  await act(async () => { await vi.advanceTimersByTimeAsync(1100) })
  await vi.waitFor(() => expect(screen.getByText('missed-while-idle-visible')).toBeTruthy())

  // 8) Missed event while idle and unfocused still recovers at 30 s when visible (side by side)
  focusSpy.mockReturnValue(false)
  act(() => { window.dispatchEvent(new Event('blur')) })
  log.push(message(7, 'missed-while-idle-unfocused'))
  await act(async () => { await vi.advanceTimersByTimeAsync(ROOM_VISIBLE_BACKSTOP_MS - 1000) })
  expect(screen.queryByText('missed-while-idle-unfocused')).toBeNull()
  await act(async () => { await vi.advanceTimersByTimeAsync(1100) })
  await vi.waitFor(() => expect(screen.getByText('missed-while-idle-unfocused')).toBeTruthy())

  // 9) Refocusing after a lost push while unfocused catches up immediately (past the 5 s gap)
  log.push(message(8, 'caught-on-focus'))
  await act(async () => { await vi.advanceTimersByTimeAsync(6_000) })
  expect(screen.queryByText('caught-on-focus')).toBeNull()
  focusSpy.mockReturnValue(true)
  act(() => { window.dispatchEvent(new Event('focus')) })
  await vi.waitFor(() => expect(screen.getByText('caught-on-focus')).toBeTruthy())
  focusSpy.mockRestore()
})

it('refreshes immediately on power resume when an idle group room is open', async () => {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
  let triggerWake: (() => void) | undefined
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: { onPowerResume: (cb: () => void) => { triggerWake = cb; return () => { triggerWake = undefined } } }
  })
  const room = { log: [message(1)], changeEvents: true }
  serveRoom(room)
  render(<CanonicalGroupWorkspace binding={{ ...binding, roomId: 'wake' }} />)
  await vi.waitFor(() => expect(screen.getByText('m1')).toBeTruthy())

  room.log.push(message(2, 'after-wake'))
  expect(triggerWake).toBeTypeOf('function')
  act(() => { triggerWake?.() })
  await vi.waitFor(() => expect(screen.getByText('after-wake')).toBeTruthy())
})

it('pipelines the first groups.log page beside groups.state on cold open and fetches any tail committed between them', async () => {
  let resolveState!: (value: unknown) => void
  let logCall = 0
  request.mockImplementation(async (_route, method, params: { since_seq?: number }) => {
    if (method === 'groups.state') {
      return new Promise(resolve => { resolveState = resolve })
    }
    if (method === 'groups.log') {
      logCall++
      // First (pipelined) log read saw only m1; groups.state will report latest_seq: 2.
      if (params.since_seq === 0 && logCall === 1) {
        return { events: [message(1)], has_more: false }
      }
      return { events: [message(2)], has_more: false }
    }
    return {}
  })

  render(<CanonicalGroupWorkspace binding={{ ...binding, roomId: 'pipeline' }} />)
  // groups.log(since_seq: 0) is already in flight before groups.state resolves (1 RTT instead of 2).
  await waitFor(() => expect(logReads()).toEqual([0]))
  expect(stateReads()).toBe(1)

  resolveState({ room: { name: 'Room', members: [], latest_seq: 2, authority_epoch: 1 }, driver_status: {}, change_events: true })
  await screen.findByText('m2')
  expect(logReads()).toEqual([0, 1])
})
