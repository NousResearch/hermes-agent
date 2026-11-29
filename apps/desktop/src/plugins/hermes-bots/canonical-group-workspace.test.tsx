import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { atom } from 'nanostores'
import type { ComponentProps } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

const request = vi.hoisted(() => vi.fn())
vi.mock('@hermes/plugin-sdk', async () => {
  const { pluginSdkMock, createGroupGateway } = await import('./group-test-utils')
  const gateway = createGroupGateway()
  const { en } = await import('@/i18n/en')
  const { CANONICAL_GROUP_LOCALES } = await import('./canonical-group-locales')
  const { ConfirmDialog } = await import('@/components/ui/confirm-dialog')
  const { captureGroupRequests } = await import('./canonical-group-contract-test-utils')

  return { ...await pluginSdkMock(gateway.host), atom, useValue: useStore, ConfirmDialog,
    useQuery: (await import('@tanstack/react-query')).useQuery,
    useI18n: () => ({ t: en }),
    usePluginI18n: () => (key: string) => CANONICAL_GROUP_LOCALES.en[key.replace('canonical.', '') as keyof typeof CANONICAL_GROUP_LOCALES.en] ?? key,
    Button: (p: ComponentProps<'button'>) => <button {...p} />,
    Input: (p: ComponentProps<'input'>) => <input {...p} />,
    RowButton: (p: ComponentProps<'button'>) => <button type="button" {...p} />,
    host: { ...gateway.host, requestProfile: captureGroupRequests(request).request } }
})
import { host } from '@hermes/plugin-sdk'

import { CANONICAL_GROUP_CAPABILITIES, LEGACY_STANDALONE_GROUP_CAPABILITIES, STANDALONE_GROUP_CAPABILITIES } from './canonical-group-contract-test-utils'
import { CANONICAL_GROUP_LOCALES } from './canonical-group-locales'
import { $canonicalGroupBindings, registerCanonicalGroup } from './canonical-group-registry'
import { attemptCanonicalGroupSend, prepareCanonicalGroupSend, readCanonicalGroupSend } from './canonical-group-send'
import { CanonicalGroupWorkspace } from './canonical-group-workspace'
import { renderGatewayRooms } from './gateway-group-rooms-test-harness'
import { $groupChatWorkspace } from './group-chat'
import { GroupChatWorkspace } from './group-chat-view'
const originalDesktop = window.hermesDesktop
beforeEach(() => { Object.defineProperty(window, 'hermesDesktop', { configurable: true, writable: true, value: undefined }) })
afterEach(() => { cleanup(); request.mockReset(); localStorage.clear(); window.hermesDesktop = originalDesktop; vi.unstubAllGlobals(); vi.useRealTimers() })
// What gateway/session_group_controls.py answers for groups.send.
const receipt = (params: { event_id?: string }) => ({ event: {}, client_event_id: params.event_id, accepted: true, driver_started: true })

it.each(['source-a', 'source-b'])('projects legacy group names only from its own authority (%s) across every row and preserves routing', async connectionId => {
  const binding = { connectionId, profile: 'team', roomId: 'legacy-names' }
  const members = [
    { member_id: 'seat-1', profile: 'u52a9-u624b', handle: 'helper-2', display_name: 'u52a9-u624b', target: { kind: 'local', profile: 'u52a9-u624b' } },
    { member_id: 'seat-2', profile: 'u52a9-u624b', handle: 'peer-helper', display_name: 'Peer snapshot', target: { kind: 'peer', peer_id: 'other-gateway', profile: 'u52a9-u624b' } },
    { member_id: 'seat-3', profile: 'plain', handle: 'old-plain' }
  ]
  const stored = structuredClone(members)
  const action = { kind: 'approval', member_id: 'seat-1', task_id: 'task:original', execution_generation: 7, request_id: 'request:original',
    approval: { command: 'pwd', choices: ['once', 'deny'] } }
  let title = connectionId === 'source-a' ? '中文助手 A' : '中文助手 B'
  request.mockImplementation(async (route, method, params) => {
    if (method === 'groups.capabilities') {return CANONICAL_GROUP_CAPABILITIES}
    if (method === 'groups.send') {return receipt(params)}
    if (method === 'profiles.list') {return { profiles: [
      { name: 'u52a9-u624b', ui_meta: { 'hermes-bots': { title: route.connectionId === connectionId ? title : 'WRONG SOURCE' } } },
      { name: 'plain', display_name: 'Plain current name' }
    ] }}
    if (method === 'groups.state') {return { room: { name: 'Room', members }, driver_status: {
      working: true, member_activity: [{ member_id: 'seat-1', status: 'running' }], pending_actions: [action]
    } }}
    if (method === 'groups.log') {return { events: [
      { seq: 1, kind: 'message.member', actor: { kind: 'member', id: 'seat-1', display_name: 'Old snapshot' }, payload: { text: 'Hello from member' } },
      { seq: 2, kind: 'turn.failed', payload: { member_id: 'seat-1', error: 'Previous error' } }
    ] }}
    return {}
  })
  const view = render(<CanonicalGroupWorkspace binding={binding} />)
  await waitFor(() => expect(screen.getByRole('status').textContent).toBe(`Working: ${title}`))
  // The current primary name unifies roster, message, failed-work notice and approval row.
  expect(screen.getAllByText(title).length).toBeGreaterThanOrEqual(2)
  expect(screen.getByText(`${title} is asking for approval. You decide.`)).toBeTruthy()
  expect(screen.getByText('Peer snapshot')).toBeTruthy()
  expect(screen.getByText('Plain current name')).toBeTruthy()
  expect(screen.queryByText('Old snapshot')).toBeNull()
  const box = screen.getByRole('textbox') as HTMLTextAreaElement
  await waitFor(() => expect(box.disabled).toBe(false))
  fireEvent.change(box, { target: { value: '@hel' } })
  fireEvent.mouseDown(screen.getByText('@helper-2'))
  expect(box.value).toBe('@helper-2 ')
  fireEvent.change(box, { target: { value: '@helper-2 Keep this draft' } })
  title = '重命名助手'
  view.rerender(<CanonicalGroupWorkspace binding={binding} visible={false} />)
  view.rerender(<CanonicalGroupWorkspace binding={binding} />)
  await waitFor(() => expect(screen.getByRole('status').textContent).toBe(`Working: ${title}`))
  expect(box.value).toBe('@helper-2 Keep this draft')
  fireEvent.click(screen.getByRole('button', { name: 'Allow once' }))
  await waitFor(() => expect(request.mock.calls.some(call => call[1] === 'groups.approve')).toBe(true))
  expect(request.mock.calls.find(call => call[1] === 'groups.approve')?.[2]).toEqual({
    profile: 'team', room_id: binding.roomId, member_id: 'seat-1', task_id: 'task:original', execution_generation: 7, request_id: 'request:original', choice: 'once'
  })
  await waitFor(() => expect((screen.getByRole('button', { name: 'Send' }) as HTMLButtonElement).disabled).toBe(false))
  fireEvent.click(screen.getByRole('button', { name: 'Send' }))
  await waitFor(() => expect(request.mock.calls.some(call => call[1] === 'groups.send')).toBe(true))
  expect(request.mock.calls.find(call => call[1] === 'groups.send')?.[2].payload.text).toBe('@helper-2 Keep this draft')
  expect(members).toEqual(stored)
  expect(request.mock.calls.filter(call => call[1] === 'profiles.list').length).toBeGreaterThanOrEqual(3)
  for (const [route, method, params] of request.mock.calls) {
    expect(route).toMatchObject({ connectionId, profile: 'team', targetProfile: 'team', mode: 'remote' })
    expect(params.profile).toBe('team')
    expect(method.startsWith('groups.') || method === 'profiles.list').toBe(true)
    expect(['groups.rename', 'profiles.configure', 'groups.create']).not.toContain(method)
  }
})

it.each(['reject', 'metadata-free'])('keeps group snapshots, history and sending usable when display metadata is unavailable (%s)', async mode => {
  const binding = { connectionId: 'owner-source', profile: 'team', roomId: 'metadata-fallback' }
  request.mockImplementation(async (_route, method, params) => {
    if (method === 'groups.capabilities') {return CANONICAL_GROUP_CAPABILITIES}
    if (method === 'groups.send') {return receipt(params)}
    if (method === 'profiles.list') {
      if (mode === 'reject') {throw new Error('profiles.list unavailable')}
      return { profiles: [{ name: 'worker' }, { name: 'legacy', display_name: 'legacy' }] }
    }
    if (method === 'groups.state') {return { room: { name: 'Room', members: [
      { member_id: 'seat', profile: 'worker', handle: 'frozen-worker', display_name: 'Stored primary name' },
      { member_id: 'old-seat', profile: 'legacy', handle: 'frozen-legacy' }
    ] }, driver_status: { pending_actions: [{ kind: 'retry', member_id: 'seat', task_id: 'task', execution_generation: 3 }] } }}
    if (method === 'groups.log') {return { events: [
      { seq: 1, kind: 'message.member', actor: { kind: 'member', id: 'seat', display_name: 'Historical author' }, payload: { text: 'Old reply' } }
    ] }}
    return {}
  })
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('Historical author')
  expect(screen.getByText('Stored primary name')).toBeTruthy()
  expect(screen.getByText('frozen-legacy')).toBeTruthy()
  expect(screen.queryByRole('alert')).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
  await waitFor(() => expect(request.mock.calls.some(call => call[1] === 'groups.retry')).toBe(true))
  expect(request.mock.calls.find(call => call[1] === 'groups.retry')?.[2]).toEqual({
    room_id: binding.roomId, member_id: 'seat', task_id: 'task', execution_generation: 3, profile: 'team'
  })
  const box = screen.getByRole('textbox') as HTMLTextAreaElement
  await waitFor(() => expect(box.disabled).toBe(false))
  fireEvent.change(box, { target: { value: '@frozen-worker hello' } })
  fireEvent.click(screen.getByRole('button', { name: 'Send' }))
  await waitFor(() => expect(request.mock.calls.some(call => call[1] === 'groups.send')).toBe(true))
  expect(request.mock.calls.find(call => call[1] === 'groups.send')?.[2].payload.text).toBe('@frozen-worker hello')
  for (const [route, method, params] of request.mock.calls) {
    expect(route).toMatchObject({ connectionId: binding.connectionId, profile: 'team', targetProfile: 'team' })
    expect(params.profile).toBe('team')
    expect(method.startsWith('groups.') || method === 'profiles.list').toBe(true)
  }
})

it('renders and refreshes the room while the optional profile names are still loading', async () => {
  let finishNames!: (value: unknown) => void
  const names = new Promise(resolve => { finishNames = resolve })
  const members = [{ member_id: 'seat', profile: 'worker', handle: 'worker', display_name: 'Stored name' }]
  let latest = 1
  request.mockImplementation(async (_route, method, params) => {
    if (method === 'groups.capabilities') {return CANONICAL_GROUP_CAPABILITIES}
    if (method === 'profiles.list') {return names}
    if (method === 'groups.state') {return { room: { name: 'Room', latest_seq: latest, members }, driver_status: {} }}
    if (method === 'groups.log') {return { events: Array.from({ length: latest - params.since_seq }, (_, index) => {
      const seq = params.since_seq + index + 1
      return { seq, kind: 'message.member', actor: { kind: 'member', id: 'seat' }, payload: { text: `Reply ${seq}` } }
    }) }}
    return {}
  })
  const binding = { connectionId: 'remote', profile: 'team', roomId: 'slow-names' }
  const view = render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('Reply 1')
  expect(screen.getAllByText('Stored name').length).toBeGreaterThan(0)
  expect(request.mock.calls.filter(call => call[1] === 'profiles.list')).toHaveLength(1)
  latest = 2
  view.rerender(<CanonicalGroupWorkspace binding={binding} visible={false} />)
  view.rerender(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText('Reply 2')
  expect(request.mock.calls.filter(call => call[1] === 'profiles.list')).toHaveLength(1)
  expect(request.mock.calls.filter(call => call[1] === 'groups.log').map(call => call[2].since_seq)).toEqual([0, 1])
  finishNames({ profiles: [{ name: 'worker', display_name: 'Current name' }] })
  await screen.findAllByText('Current name')
  expect(screen.getByText('Reply 2')).toBeTruthy()
})

it('preserves the draft and full hover name when only the room display name changes', async () => {
  const name = 'A very long group chat name '.repeat(40).trim()
  request.mockImplementation(async (_route, method) => method === 'groups.state'
    ? { room: { name }, driver_status: {} } : method === 'groups.log' ? { events: [] } : {})
  const binding = { connectionId: 'local', profile: 'team', roomId: 'rename', roomName: 'Room' }
  const view = render(<CanonicalGroupWorkspace binding={binding} />)
  await waitFor(() => expect((screen.getByRole('textbox') as HTMLTextAreaElement).disabled).toBe(false))
  expect(screen.getByTitle(name).textContent).toBe(name)
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Keep this draft' } })
  view.rerender(<CanonicalGroupWorkspace binding={{ ...binding, roomName: 'Renamed room' }} />)
  await waitFor(() => expect((screen.getByRole('textbox') as HTMLTextAreaElement).disabled).toBe(false))
  expect((screen.getByRole('textbox') as HTMLTextAreaElement).value).toBe('Keep this draft')

  view.rerender(<CanonicalGroupWorkspace binding={{ ...binding, roomId: 'another-room' }} />)
  await waitFor(() => expect((screen.getByRole('textbox') as HTMLTextAreaElement).disabled).toBe(false))
  expect((screen.getByRole('textbox') as HTMLTextAreaElement).value).toBe('')
})

it('restores a frozen send after remount and retires only its acknowledged exact retry', async () => {
  const binding = { connectionId: 'remote', profile: 'team', roomId: 'restore' }
  const entry = await prepareCanonicalGroupSend(binding, { text: 'Original', attachments: [{ path: '/owner/image.png', mime_type: 'image/png' }] })
  request.mockImplementation(async (_route, method) => {
    if (method === 'groups.state') {return { room: { name: 'Room' }, driver_status: {} }}

    if (method === 'groups.log') {return { events: [] }}

    if (method === 'groups.send') {throw new Error('lost ACK')}

    return {}
  })
  const first = render(<CanonicalGroupWorkspace binding={binding} />)
  await waitFor(() => expect((screen.getByRole('textbox') as HTMLTextAreaElement).value).toBe('Original'))
  expect((screen.getByRole('textbox') as HTMLTextAreaElement).disabled).toBe(true)
  expect(request.mock.calls.some(c => c[1] === 'groups.send')).toBe(false)
  fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
  await screen.findByText('lost ACK')
  // The request was counted before it left, so this intent stays uncertain until a receipt.
  expect(await readCanonicalGroupSend(binding)).toEqual({ ...entry, attempts: 1 })
  first.unmount()
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByRole('button', { name: 'Retry' })
  request.mockImplementation(async (_route, method, params) => method === 'groups.state'
    ? { room: { name: 'Room' }, driver_status: {} } : method === 'groups.log' ? { events: [] } : receipt(params))
  await waitFor(() => expect((screen.getByRole('button', { name: 'Retry' }) as HTMLButtonElement).disabled).toBe(false))
  fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
  await waitFor(async () => expect(await readCanonicalGroupSend(binding)).toBeUndefined())
  const sends = request.mock.calls.filter(c => c[1] === 'groups.send')
  expect(sends).toHaveLength(2)

  for (const call of sends) {
    expect(call[0]).toMatchObject({ connectionId: binding.connectionId, targetProfile: binding.profile })
    expect(call[2]).toEqual({ ...entry.params, profile: binding.profile })
  }
})

it('blocks Send until journal restore and durable preparation complete', async () => {
  let releaseRead!: (value: string) => void
  let releaseWrite!: () => void
  const journal: Record<string, unknown> = {}

  const native = {
    read: vi.fn().mockImplementationOnce(() => new Promise<string>(resolve => { releaseRead = resolve }))
      .mockImplementation(async () => JSON.stringify(journal)),
    compareAndSet: vi.fn(async (key: string, _expected: string | null, value: string | null) => {
      await new Promise<void>(resolve => { releaseWrite = resolve })

      if (value === null) {delete journal[key]} else {journal[key] = JSON.parse(value)}

      return { applied: true, current: value }
    })
  }

  window.hermesDesktop = { preparedSubmissions: native } as unknown as typeof window.hermesDesktop
  request.mockImplementation(async (_route, method, params) => method === 'groups.state'
    ? { room: { name: 'Room' }, driver_status: {} } : method === 'groups.log' ? { events: [] } : receipt(params))
  render(<CanonicalGroupWorkspace binding={{ connectionId: 'remote', profile: 'team', roomId: 'new' }} />)
  await screen.findByText('Room')
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'New text' } })
  expect((screen.getByRole('button', { name: 'Send' }) as HTMLButtonElement).disabled).toBe(true)
  releaseRead('{}')
  await waitFor(() => expect((screen.getByRole('textbox') as HTMLTextAreaElement).disabled).toBe(false))
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'New text' } })
  fireEvent.click(screen.getByRole('button', { name: 'Send' }))
  await waitFor(() => expect(native.compareAndSet).toHaveBeenCalled())
  expect(request.mock.calls.some(c => c[1] === 'groups.send')).toBe(false)
  releaseWrite()
  // The dispatch is recorded durably before the request leaves.
  await waitFor(() => expect(native.compareAndSet).toHaveBeenCalledTimes(2))
  expect(request.mock.calls.some(c => c[1] === 'groups.send')).toBe(false)
  releaseWrite()
  await waitFor(() => expect(request.mock.calls.some(c => c[1] === 'groups.send')).toBe(true))
  await waitFor(() => expect(native.compareAndSet).toHaveBeenCalledTimes(3))
  releaseWrite()
  await waitFor(() => expect((screen.getByRole('textbox') as HTMLTextAreaElement).value).toBe(''))
})

it('captures exact pending attempts through confirmation and never retargets or retries unknown work', async () => {
  const action = { kind: 'discard', member_id: 'worker', task_id: 'old-task', execution_generation: 7 }
  request.mockImplementation(async (_route, method) => {
    if (method === 'groups.state') {return { room: { name: 'Room' }, driver_status: { pending_actions: [action] } }}

    if (method === 'groups.log') {return { events: [], has_more: false }}

    if (method === 'groups.discard') {throw new Error('stale_attempt')}

    return {}
  })
  render(<CanonicalGroupWorkspace binding={{ connectionId: 'remote', profile: 'team', roomId: 'ack-room' }} />)
  fireEvent.click(await screen.findByRole('button', { name: 'Discard' }))
  expect(screen.getByText(/Side effects may already have occurred/)).toBeTruthy()
  expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull()
  action.execution_generation = 8
  fireEvent.click(screen.getByRole('button', { name: 'Confirm discard' }))
  await screen.findByText('stale_attempt')
  const call = request.mock.calls.find(c => c[1] === 'groups.discard')!
  expect(call[0]).toMatchObject({ connectionId: 'remote', targetProfile: 'team' })
  expect(call[2]).toEqual({ room_id: 'ack-room', member_id: 'worker', task_id: 'old-task', execution_generation: 7, profile: 'team' })
  expect(request.mock.calls.every(c => c[1].startsWith('groups.'))).toBe(true)
})

it('reads back retry on the same authority and sends only through the group driver', async () => {
  request.mockImplementation(async (_route, method) => {
    if (method === 'groups.state') {return { room: { name: 'Room' }, driver_status: { pending_actions: [{ kind: 'retry', member_id: 'w', task_id: 't', execution_generation: 2 }] } }}

    if (method === 'groups.log') {return { events: [{ seq: 1, kind: 'message', payload: { text: 'Owner reply' } }], has_more: false }}

    return {}
  })
  const group = registerCanonicalGroup({ connectionId: 'local', profile: 'default' }, { room_id: 'r', name: 'Room', members: [] })
  render(<GroupChatWorkspace group={group} members={[]} origin="key" />)
  fireEvent.click(await screen.findByRole('button', { name: 'Retry' }))
  await waitFor(() => expect(request.mock.calls.filter(c => c[1] === 'groups.state').length).toBeGreaterThan(1))
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Hello' } })
  fireEvent.click(screen.getByRole('button', { name: 'Send' }))
  await waitFor(() => expect(request.mock.calls.some(c => c[1] === 'groups.send')).toBe(true))
  expect(screen.getByText('Owner reply')).toBeTruthy()
  expect(request.mock.calls.every(c => c[1].startsWith('groups.'))).toBe(true)
})

it('shows which bots are working, and still says the group is working on a gateway without member activity', async () => {
  const members = [{ member_id: 'ops', profile: 'ops', handle: 'ops', display_name: 'Ops' },
    { member_id: 'qa', profile: 'qa', handle: 'qa', display_name: 'QA' }]

  let driver: Record<string, unknown> = { working: true, member_activity: [
    { member_id: 'qa', status: 'queued' }, { member_id: 'ops', status: 'running' }, { member_id: 'ops', status: 'queued' }] }

  request.mockImplementation(async (_route, method) => method === 'groups.state'
    ? { room: { name: 'Room', members }, driver_status: driver } : method === 'groups.log' ? { events: [] } : {})
  const view = render(<CanonicalGroupWorkspace binding={{ connectionId: 'local', profile: 'team', roomId: 'busy' }} />)
  await waitFor(() => expect(screen.getByRole('status').textContent).toBe('Working: Ops'))
  const phase = (name: string) => screen.getByText(name).closest('li')?.getAttribute('data-phase')
  expect([phase('Ops'), phase('QA')]).toEqual(['working', 'queued'])

  // The same mounted room clears both indicators on its next poll once the turn settles.
  driver = { working: false, member_activity: [] }
  await waitFor(() => expect(screen.queryByRole('status')).toBeNull(), { timeout: 5_000 })
  expect([phase('Ops'), phase('QA')]).toEqual(['idle', 'idle'])

  view.unmount()
  driver = { working: true }
  render(<CanonicalGroupWorkspace binding={{ connectionId: 'local', profile: 'team', roomId: 'older' }} />)
  await waitFor(() => expect(screen.getByRole('status').textContent).toBe('The group is working…'))
})


const roomReads = (members: unknown[] = [], events: unknown[] = []) => (method: string) => method === 'groups.state'
  ? { room: { name: 'Room', members }, driver_status: {} } : method === 'groups.log' ? { events } : undefined

it('describes only a send restored from the journal as restored, never an ordinary in-flight send', async () => {
  let ack!: () => void
  request.mockImplementation(async (_route, method, params) => roomReads()(method)
    ?? (method === 'groups.send' ? new Promise(resolve => { ack = () => resolve(receipt(params)) }) : {}))
  const view = render(<CanonicalGroupWorkspace binding={{ connectionId: 'remote', profile: 'team', roomId: 'ordinary' }} />)
  await waitFor(() => expect((screen.getByRole('textbox') as HTMLTextAreaElement).disabled).toBe(false))
  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Hello' } })
  fireEvent.click(screen.getByRole('button', { name: 'Send' }))
  await waitFor(() => expect(request.mock.calls.some(c => c[1] === 'groups.send')).toBe(true))
  expect(screen.queryByText(/unconfirmed send was restored/)).toBeNull()
  await act(async () => ack())
  view.unmount()

  const binding = { connectionId: 'remote', profile: 'team', roomId: 'restored' }
  await prepareCanonicalGroupSend(binding, { text: 'Left over', attachments: [] })
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText(/unconfirmed send was restored/)
})

it('drops the restored notice once the gateway proves the restored send posted nothing', async () => {
  const refusal = Object.assign(new Error('hosted room not found'), { code: 4111, data: { admitted: false } })
  request.mockImplementation(async (_route, method) => roomReads()(method) ?? (method === 'groups.send' ? Promise.reject(refusal) : {}))
  const binding = { connectionId: 'remote', profile: 'team', roomId: 'restored-refused' }
  await prepareCanonicalGroupSend(binding, { text: 'Left over', attachments: [] })
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText(/unconfirmed send was restored/)
  const retry = screen.getByRole('button', { name: 'Retry' }) as HTMLButtonElement
  await waitFor(() => expect(retry.disabled).toBe(false))
  fireEvent.click(retry)
  await waitFor(() => expect((screen.getByRole('textbox') as HTMLTextAreaElement).disabled).toBe(false))
  expect(screen.queryByText(/unconfirmed send was restored/)).toBeNull()
  expect((screen.getByRole('textbox') as HTMLTextAreaElement).value).toBe('Left over')
})

it('renames the room and disbands it only through ConfirmDialog, which stays open with a failed disband\'s error', async () => {
  const onBack = vi.fn()
  let disbands = 0
  request.mockImplementation(async (_route, method) => roomReads()(method)
    ?? (method === 'groups.disband' ? (++disbands === 1 ? Promise.reject(new Error('disband failed')) : { tombstone: { room_id: 'controls', disbanded_at: 1 } }) : {}))
  render(<CanonicalGroupWorkspace binding={{ connectionId: 'remote', profile: 'team', roomId: 'controls' }} onBack={onBack} />)
  fireEvent.click(await screen.findByRole('button', { name: 'Rename' }))
  fireEvent.change(screen.getByRole('textbox', { name: 'New name' }), { target: { value: ' Renamed ' } })
  fireEvent.click(screen.getByRole('button', { name: 'Save' }))
  await waitFor(() => expect(request.mock.calls.find(c => c[1] === 'groups.rename')?.[2]).toMatchObject({ room_id: 'controls', name: 'Renamed' }))
  const disband = screen.getByRole('button', { name: /disband/i }) as HTMLButtonElement
  await waitFor(() => expect(disband.disabled).toBe(false))
  fireEvent.click(disband)
  expect(request.mock.calls.some(c => c[1] === 'groups.disband')).toBe(false)
  const dialog = await screen.findByRole('dialog')
  fireEvent.click(within(dialog).getByRole('button', { name: /disband/i }))
  await within(dialog).findByText(/The group chat has been kept/)
  expect(onBack).not.toHaveBeenCalled()
  fireEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: /disband/i }))
  await waitFor(() => expect(onBack).toHaveBeenCalledOnce())
  expect(request.mock.calls.filter(c => c[1] === 'groups.disband').map(c => c[2])).toEqual([
    expect.objectContaining({ room_id: 'controls', cancel_id: expect.any(String) }), expect.objectContaining({ room_id: 'controls' })])
})

it('leaves the in-panel room after a disband even though no tab supplies onBack', async () => {
  request.mockImplementation(async (_route, method) => roomReads()(method) ?? (method === 'groups.disband' ? { tombstone: { room_id: 'panel', disbanded_at: 1 } } : {}))
  const group = registerCanonicalGroup({ connectionId: 'local', profile: 'default' }, { room_id: 'panel', name: 'Room', members: [] })
  $groupChatWorkspace.set(group)
  render(<GroupChatWorkspace group={group} members={[]} origin="key" />)
  const disband = await screen.findByRole('button', { name: /disband/i }) as HTMLButtonElement
  await waitFor(() => expect(disband.disabled).toBe(false))
  fireEvent.click(disband)
  fireEvent.click(within(await screen.findByRole('dialog')).getByRole('button', { name: /disband/i }))
  await waitFor(() => expect($groupChatWorkspace.get()).toBeNull())
})

it('drops a disbanded room from the sidebar list and its bindings, with the disbanded toast', async () => {
  vi.mocked(host.notify).mockClear()
  let disbanded = false
  const room = { room_id: 'gone', name: 'Doomed', members: [] }
  request.mockImplementation(async (_route, method) => method === 'groups.disband' ? (disbanded = true, { tombstone: { room_id: 'gone', disbanded_at: 1 } })
    : method === 'groups.capabilities' ? { driver: true } : method === 'groups.list' ? { rooms: disbanded ? [] : [room], next_offset: null }
      : roomReads()(method) ?? {})
  renderGatewayRooms()
  await screen.findByRole('button', { name: 'Doomed' })
  const binding = { connectionId: 'local', profile: 'default', roomId: 'gone', roomName: 'Doomed' }
  const key = registerCanonicalGroup(binding, room)
  render(<CanonicalGroupWorkspace binding={binding} onBack={vi.fn()} />)
  const disband = await screen.findByRole('button', { name: /disband/i }) as HTMLButtonElement
  await waitFor(() => expect(disband.disabled).toBe(false))
  fireEvent.click(disband)
  fireEvent.click(within(await screen.findByRole('dialog')).getByRole('button', { name: /disband/i }))
  await waitFor(() => expect(screen.queryByRole('button', { name: 'Doomed' })).toBeNull())
  expect($canonicalGroupBindings.get()[key]).toBeUndefined()
  // This fixture's plugin i18n mock answers with the key: the legacy view's `group.disbanded` toast.
  expect(host.notify).toHaveBeenCalledExactlyOnceWith({ kind: 'success', message: 'group.disbanded' })
})

it('@-completes room members with the exact handle the gateway resolves', async () => {
  request.mockImplementation(async (_route, method) => roomReads([{ member_id: 'm1', profile: 'ops', handle: 'ops-2', display_name: 'Ops Bot' }])(method) ?? {})
  render(<CanonicalGroupWorkspace binding={{ connectionId: 'local', profile: 'team', roomId: 'mentions' }} />)
  await screen.findByText('Ops Bot')
  await waitFor(() => expect((screen.getByRole('textbox') as HTMLTextAreaElement).disabled).toBe(false))
  fireEvent.change(screen.getByRole('textbox'), { target: { value: '@' } })
  expect(screen.getByText('@everyone')).toBeTruthy()
  fireEvent.change(screen.getByRole('textbox'), { target: { value: '@op' } })
  fireEvent.mouseDown(screen.getByText('@ops-2'))
  expect((screen.getByRole('textbox') as HTMLTextAreaElement).value).toBe('@ops-2 ')
})

it('uploads pasted and dropped files through the room upload and previews committed images inline', async () => {
  Object.defineProperty(URL, 'createObjectURL', { configurable: true, value: vi.fn(() => 'blob:preview') })
  Object.defineProperty(URL, 'revokeObjectURL', { configurable: true, value: vi.fn() })
  const image = { attachment_id: 'img', kind: 'image', name: 'shot.png', mime: 'image/png', size: 1 }
  const large = { ...image, attachment_id: 'large', name: 'large.png', size: 6 * 1024 * 1024 }
  const events = [{ seq: 1, room_id: 'paste', event_id: 'e1', kind: 'message.member', payload: { attachments: [image, large] } }]
  request.mockImplementation(async (_route, method, params) => roomReads([], events)(method)
    ?? (method === 'groups.attachment.upload' ? { attachment_id: `att-${params.name}`, kind: params.kind, name: params.name, mime: params.mime, size: 1 }
      : method === 'groups.attachment.download' ? { ...image, data_base64: 'QQ==' } : {}))
  const observers: IntersectionObserverCallback[] = []
  vi.stubGlobal('IntersectionObserver', class { constructor(callback: IntersectionObserverCallback) { observers.push(callback) } observe() {} disconnect() {} })
  render(<CanonicalGroupWorkspace binding={{ connectionId: 'local', profile: 'team', roomId: 'paste' }} />)
  await waitFor(() => expect(observers).toHaveLength(1))
  expect(request.mock.calls.some(c => c[1] === 'groups.attachment.download')).toBe(false)
  act(() => observers[0]([{ isIntersecting: true }] as IntersectionObserverEntry[], {} as IntersectionObserver))
  await waitFor(() => expect(screen.getByRole('img', { name: 'shot.png' }).getAttribute('src')).toBe('blob:preview'))
  expect(request.mock.calls.filter(c => c[1] === 'groups.attachment.download').map(c => c[2].attachment_id)).toEqual(['img'])
  const box = screen.getByRole('textbox')
  await waitFor(() => expect((box as HTMLTextAreaElement).disabled).toBe(false))
  fireEvent.paste(box, { clipboardData: { files: [], types: ['text/plain'] } })
  fireEvent.paste(box, { clipboardData: { files: [new File(['a'], 'a.png', { type: 'image/png' })], types: ['Files'] } })
  await screen.findByText('a.png')
  fireEvent.drop(box, { dataTransfer: { files: [new File(['b'], 'b.txt', { type: 'text/plain' })], types: ['Files'] } })
  await screen.findByText('b.txt')
  expect(request.mock.calls.filter(c => c[1] === 'groups.attachment.upload').map(c => [c[2].name, c[2].kind])).toEqual([['a.png', 'image'], ['b.txt', 'file']])
})

it('re-gates previews on the observer after the room is hidden and shown, instead of refetching them all at once', async () => {
  Object.defineProperty(URL, 'createObjectURL', { configurable: true, value: vi.fn(() => 'blob:preview') })
  Object.defineProperty(URL, 'revokeObjectURL', { configurable: true, value: vi.fn() })
  const image = { attachment_id: 'img', kind: 'image', name: 'shot.png', mime: 'image/png', size: 1 }
  const events = [{ seq: 1, room_id: 'toggle', event_id: 'e1', kind: 'message.member', payload: { attachments: [image] } }]
  request.mockImplementation(async (_route, method) => roomReads([], events)(method)
    ?? (method === 'groups.attachment.download' ? { ...image, data_base64: 'QQ==' } : {}))
  const observers: IntersectionObserverCallback[] = []
  vi.stubGlobal('IntersectionObserver', class { constructor(callback: IntersectionObserverCallback) { observers.push(callback) } observe() {} disconnect() {} })
  const downloads = () => request.mock.calls.filter(c => c[1] === 'groups.attachment.download').length
  const binding = { connectionId: 'local', profile: 'team', roomId: 'toggle' }
  const view = render(<CanonicalGroupWorkspace binding={binding} />)
  await waitFor(() => expect(observers).toHaveLength(1))
  act(() => observers[0]([{ isIntersecting: true }] as IntersectionObserverEntry[], {} as IntersectionObserver))
  await screen.findByRole('img', { name: 'shot.png' })
  view.rerender(<CanonicalGroupWorkspace binding={binding} visible={false} />)
  view.rerender(<CanonicalGroupWorkspace binding={binding} />)
  await waitFor(() => expect(observers).toHaveLength(2))
  expect(downloads()).toBe(1)
  act(() => observers[1]([{ isIntersecting: true }] as IntersectionObserverEntry[], {} as IntersectionObserver))
  await waitFor(() => expect(downloads()).toBe(2))
})

it('keeps automatic preview downloads bounded and never requests one file twice at once', async () => {
  Object.defineProperty(URL, 'createObjectURL', { configurable: true, value: vi.fn(() => 'blob:preview') })
  Object.defineProperty(URL, 'revokeObjectURL', { configurable: true, value: vi.fn() })
  const image = (n: number) => ({ attachment_id: `img-${n}`, kind: 'image', name: `shot-${n}.png`, mime: 'image/png', size: 4 * 1024 * 1024 })
  const events = Array.from({ length: 20 }, (_, n) => ({ seq: n + 1, room_id: 'bound', event_id: `e${n}`, kind: 'message.member', payload: { attachments: [image(n)] } }))
  const held: Array<() => void> = []
  request.mockImplementation(async (_route, method) => roomReads([], events)(method)
    ?? (method === 'groups.attachment.download' ? new Promise(resolve => { held.push(() => resolve({ ...image(0), data_base64: 'QQ==' })) }) : {}))
  const observers: IntersectionObserverCallback[] = []
  vi.stubGlobal('IntersectionObserver', class { constructor(callback: IntersectionObserverCallback) { observers.push(callback) } observe() {} disconnect() {} })

  const seen = (callback: IntersectionObserverCallback, isIntersecting: boolean) =>
    act(() => callback([{ isIntersecting }] as IntersectionObserverEntry[], {} as IntersectionObserver))

  const downloads = () => request.mock.calls.filter(c => c[1] === 'groups.attachment.download').map(c => c[2].attachment_id)
  const binding = { connectionId: 'remote', profile: 'team', roomId: 'bound' }
  const view = render(<CanonicalGroupWorkspace binding={binding} />)
  await waitFor(() => expect(observers).toHaveLength(20))

  // A fast scroll: every preview enters and leaves the viewport before any download finishes.
  for (const callback of [...observers]) { seen(callback, true); seen(callback, false) }
  expect(downloads()).toEqual(['img-0', 'img-1'])
  // Hidden and shown again while img-0 is pending, with a slot free: the same file is not requested twice.
  await act(async () => { held[1]() })
  view.rerender(<CanonicalGroupWorkspace binding={binding} visible={false} />)
  view.rerender(<CanonicalGroupWorkspace binding={binding} />)
  await waitFor(() => expect(observers).toHaveLength(40))
  seen(observers[20], true)
  await act(async () => { await Promise.resolve() })
  expect(downloads()).toEqual(['img-0', 'img-1'])
  // The shared request still paints the re-shown preview, and the previews that scrolled away are never requested.
  await act(async () => { held.splice(0).forEach(release => release()) })
  await screen.findByRole('img', { name: 'shot-0.png' })
  expect(downloads()).toEqual(['img-0', 'img-1'])
})

it('starts waiting previews in order as downloads succeed or fail, never more than two at once', async () => {
  Object.defineProperty(URL, 'createObjectURL', { configurable: true, value: vi.fn(() => 'blob:preview') })
  Object.defineProperty(URL, 'revokeObjectURL', { configurable: true, value: vi.fn() })
  const image = (n: number) => ({ attachment_id: `img-${n}`, kind: 'image', name: `shot-${n}.png`, mime: 'image/png', size: 1 })
  const events = Array.from({ length: 6 }, (_, n) => ({ seq: n + 1, room_id: 'drain', event_id: `e${n}`, kind: 'message.member', payload: { attachments: [image(n)] } }))
  const held = new Map<string, (ok: boolean) => void>()
  let running = 0
  let peak = 0
  request.mockImplementation(async (_route, method, params) => roomReads([], events)(method)
    ?? (method === 'groups.attachment.download' ? new Promise((resolve, reject) => {
      peak = Math.max(peak, ++running)
      held.set(params.attachment_id, ok => {
        running--

        if (ok) {resolve({ ...image(Number(params.attachment_id.slice(4))), data_base64: 'QQ==' })} else {reject(new Error('gone'))}
      })
    }) : {}))
  const observers: IntersectionObserverCallback[] = []
  vi.stubGlobal('IntersectionObserver', class { constructor(callback: IntersectionObserverCallback) { observers.push(callback) } observe() {} disconnect() {} })
  const downloads = () => request.mock.calls.filter(c => c[1] === 'groups.attachment.download').map(c => c[2].attachment_id)
  const settle = (outcomes: Record<string, boolean>) => act(async () => { Object.entries(outcomes).forEach(([id, ok]) => held.get(id)?.(ok)) })
  render(<CanonicalGroupWorkspace binding={{ connectionId: 'remote', profile: 'team', roomId: 'drain' }} />)
  await waitFor(() => expect(observers).toHaveLength(6))

  // Every preview stays in view, so four wait behind the first two.
  for (const callback of observers) {act(() => callback([{ isIntersecting: true }] as IntersectionObserverEntry[], {} as IntersectionObserver))}
  await waitFor(() => expect(downloads()).toEqual(['img-0', 'img-1']))
  // A finished and a failed download each hand their slot to the next waiting preview.
  await settle({ 'img-0': true, 'img-1': false })
  await waitFor(() => expect(downloads()).toEqual(['img-0', 'img-1', 'img-2', 'img-3']))
  await settle({ 'img-3': false, 'img-2': true })
  await waitFor(() => expect(downloads()).toEqual(['img-0', 'img-1', 'img-2', 'img-3', 'img-4', 'img-5']))
  await settle({ 'img-4': true, 'img-5': true })
  await screen.findByRole('img', { name: 'shot-5.png' })
  expect(peak).toBe(2)
})

it('lets a connection whose downloads never settle stall only its own previews', async () => {
  Object.defineProperty(URL, 'createObjectURL', { configurable: true, value: vi.fn(() => 'blob:preview') })
  Object.defineProperty(URL, 'revokeObjectURL', { configurable: true, value: vi.fn() })
  const image = (id: string) => ({ attachment_id: id, kind: 'image', name: `${id}.png`, mime: 'image/png', size: 1 })
  const message = (id: string, seq: number) => ({ seq, room_id: id[0], event_id: `e-${id}`, kind: 'message.member', payload: { attachments: [image(id)] } })
  request.mockImplementation(async (route, method, params) => route.connectionId === 'hung'
    ? roomReads([], [message('a0', 1), message('a1', 2)])(method) ?? (method === 'groups.attachment.download' ? new Promise(() => {}) : {})
    : roomReads([], [message('b0', 1)])(method) ?? (method === 'groups.attachment.download' ? { ...image(params.attachment_id), data_base64: 'QQ==' } : {}))
  const observers: IntersectionObserverCallback[] = []
  vi.stubGlobal('IntersectionObserver', class { constructor(callback: IntersectionObserverCallback) { observers.push(callback) } observe() {} disconnect() {} })
  const seen = (callback: IntersectionObserverCallback) => act(() => callback([{ isIntersecting: true }] as IntersectionObserverEntry[], {} as IntersectionObserver))
  const stuck = render(<CanonicalGroupWorkspace binding={{ connectionId: 'hung', profile: 'team', roomId: 'a' }} />)
  await waitFor(() => expect(observers).toHaveLength(2))
  observers.forEach(seen)
  stuck.unmount()
  render(<CanonicalGroupWorkspace binding={{ connectionId: 'local', profile: 'team', roomId: 'b' }} />)
  await waitFor(() => expect(observers).toHaveLength(3))
  seen(observers[2])
  await screen.findByRole('img', { name: 'b0.png' })
  expect(request.mock.calls.filter(c => c[1] === 'groups.attachment.download').map(c => c[2].attachment_id)).toEqual(['a0', 'a1', 'b0'])
})

it('uploads a file pasted while another upload runs once that one finishes, instead of dropping it', async () => {
  let release!: () => void
  const receipt = (params: Record<string, string>) => ({ attachment_id: `att-${params.name}`, kind: params.kind, name: params.name, mime: params.mime, size: 1 })
  request.mockImplementation(async (_route, method, params) => roomReads()(method) ?? (method !== 'groups.attachment.upload' ? {}
    : params.name === 'first.png' ? new Promise(resolve => { release = () => resolve(receipt(params)) }) : receipt(params)))
  const uploads = () => request.mock.calls.filter(c => c[1] === 'groups.attachment.upload').map(c => c[2].name)
  render(<CanonicalGroupWorkspace binding={{ connectionId: 'local', profile: 'team', roomId: 'queue' }} />)
  const box = screen.getByRole('textbox')
  await waitFor(() => expect((box as HTMLTextAreaElement).disabled).toBe(false))
  fireEvent.paste(box, { clipboardData: { files: [new File(['a'], 'first.png', { type: 'image/png' })], types: ['Files'] } })
  await waitFor(() => expect(uploads()).toEqual(['first.png']))
  fireEvent.paste(box, { clipboardData: { files: [new File(['b'], 'second.txt', { type: 'text/plain' })], types: ['Files'] } })
  await act(async () => release())
  await screen.findByText('second.txt')
  expect(screen.getByText('first.png')).toBeTruthy()
  expect(uploads()).toEqual(['first.png', 'second.txt'])
})

it.each([
  ['the gateway', CANONICAL_GROUP_CAPABILITIES, true, true],
  ['the standalone server', STANDALONE_GROUP_CAPABILITIES, false, true],
  ['an older standalone server', LEGACY_STANDALONE_GROUP_CAPABILITIES, false, false]
])('offers Discard and attachments only where %s lists them', async (_surface, capabilities, discard, attachments) => {
  const actions = [{ kind: 'discard', member_id: 'ops', task_id: 'unknown', execution_generation: 2 },
    { kind: 'retry', member_id: 'qa', task_id: 'late', execution_generation: 1 }]

  const events = [{ seq: 1, room_id: 'surfaces', event_id: 'file-event', kind: 'message.member', actor: { kind: 'member', id: 'ops' },
    payload: { attachments: [{ attachment_id: 'att_1', kind: 'file', name: 'notes.txt', mime: 'text/plain' }] } }]

  let answer!: (value: unknown) => void
  request.mockImplementation(async (_route, method) => method === 'groups.capabilities'
    ? new Promise(resolve => { answer = resolve })
    : method === 'groups.state' ? { room: { name: 'Room' }, driver_status: { pending_actions: actions } }
      : method === 'groups.log' ? { events } : {})
  render(<CanonicalGroupWorkspace binding={{ connectionId: 'remote', profile: 'team', roomId: 'surfaces' }} />)
  await screen.findByText('notes.txt')
  // Until the gateway says what it offers, no optional control is shown.
  expect(screen.queryByRole('button', { name: 'Discard' })).toBeNull()
  expect(screen.queryByRole('button', { name: 'Attach files' })).toBeNull()

  answer(capabilities)
  await screen.findByRole('button', { name: 'Retry' })
  expect(Boolean(screen.queryByRole('button', { name: 'Discard' }))).toBe(discard)
  expect(Boolean(screen.queryByRole('button', { name: 'Attach files' }))).toBe(attachments)
  expect((screen.getByRole('button', { name: 'Download' }) as HTMLButtonElement).disabled).toBe(!attachments)
  // Both surfaces list groups.rename and groups.disband.
  expect(screen.getByRole('button', { name: 'Rename' })).toBeTruthy()
  expect(screen.getByRole('button', { name: /disband/i })).toBeTruthy()
})

it('keeps Stop and Deny while the gateway\'s methods cannot be read, and holds back Allow and room edits', async () => {
  const approval = { kind: 'approval', member_id: 'ops', task_id: 'clean', execution_generation: 1, request_id: 'r-clean',
    approval: { request_id: 'r-clean', command: 'rm -rf build', description: 'Clear the build folder', choices: ['once', 'deny'] } }

  request.mockImplementation(async (_route, method) => method === 'groups.capabilities' ? Promise.reject(new Error('request timed out'))
    : method === 'groups.state' ? { room: { name: 'Room' }, driver_status: { working: true, pending_actions: [approval] } }
      : method === 'groups.log' ? { events: [] } : method === 'groups.stop' ? { cancelled: 1 } : { approved: true })
  render(<CanonicalGroupWorkspace binding={{ connectionId: 'remote', profile: 'team', roomId: 'unknown-methods' }} />)
  const card = (await screen.findByText('rm -rf build')).closest('[data-task-id]') as HTMLElement
  await waitFor(() => expect(request.mock.calls.some(c => c[1] === 'groups.capabilities')).toBe(true))
  expect(within(card).queryByRole('button', { name: 'Allow once' })).toBeNull()
  expect(screen.queryByRole('button', { name: 'Rename' })).toBeNull()
  expect(screen.queryByRole('button', { name: /disband/i })).toBeNull()
  const deny = within(card).getByRole('button', { name: 'Deny' }) as HTMLButtonElement
  await waitFor(() => expect(deny.disabled).toBe(false))
  fireEvent.click(deny)
  await waitFor(() => expect(request.mock.calls.filter(c => c[1] === 'groups.approve').map(c => c[2].choice)).toEqual(['deny']))
  fireEvent.click(screen.getByRole('button', { name: 'Stop the group' }))
  await screen.findByText(CANONICAL_GROUP_LOCALES.en.stopped)
})

it('hides unadvertised header actions while working and ignores pasted files', async () => {
  const methods = ['groups.capabilities', 'groups.state', 'groups.log', 'groups.send']
  request.mockImplementation(async (_route, method) => method === 'groups.capabilities' ? { driver: true, methods }
    : method === 'groups.state' ? { room: { name: 'Room' }, driver_status: { working: true } } : roomReads()(method) ?? {})
  render(<CanonicalGroupWorkspace binding={{ connectionId: 'remote', profile: 'team', roomId: 'bare' }} />)
  await waitFor(() => expect(request.mock.calls.some(c => c[1] === 'groups.capabilities')).toBe(true))
  const box = screen.getByRole('textbox')
  await waitFor(() => expect((box as HTMLTextAreaElement).disabled).toBe(false))
  expect(screen.queryByRole('button', { name: 'Stop the group' })).toBeNull()
  expect(screen.queryByRole('button', { name: 'Rename' })).toBeNull()
  expect(screen.queryByRole('button', { name: /disband/i })).toBeNull()
  fireEvent.paste(box, { clipboardData: { files: [new File(['a'], 'a.png', { type: 'image/png' })], types: ['Files'] } })
  expect(request.mock.calls.some(c => c[1] === 'groups.attachment.upload')).toBe(false)
})

it('reads only new log events, and the whole log again when the room authority changes', async () => {
  // The room polls every two seconds; the test moves the clock instead of waiting.
  vi.useFakeTimers({ shouldAdvanceTime: true, toFake: ['setTimeout', 'clearTimeout'] })
  const nextPoll = () => act(() => vi.advanceTimersByTimeAsync(2_000))
  const message = (seq: number, text: string) => ({ seq, kind: 'message.member', actor: { kind: 'member', id: 'ops' }, payload: { text } })
  let epoch = 1
  let log = [message(1, 'First reply')]
  request.mockImplementation(async (_route, method, params) => method === 'groups.state'
    ? { room: { name: 'Room', authority_epoch: epoch, latest_seq: log.at(-1)!.seq }, driver_status: {} }
    : method === 'groups.log' ? { events: log.filter(event => event.seq > params.since_seq), has_more: false } : {})
  render(<CanonicalGroupWorkspace binding={{ connectionId: 'local', profile: 'team', roomId: 'long' }} />)
  await screen.findByText('First reply')
  log = [...log, message(2, 'Second reply')]
  await nextPoll()
  await screen.findByText('Second reply')
  const since = () => request.mock.calls.filter(call => call[1] === 'groups.log').map(call => call[2].since_seq)
  expect(since()).toEqual([0, 1])
  expect(screen.getAllByText(/reply$/).map(node => node.textContent)).toEqual(['First reply', 'Second reply'])

  // The new authority's log is as long as the one read: only its epoch says to read it all again.
  epoch = 2
  log = [message(1, 'Reply after a takeover'), message(2, 'Second reply after a takeover')]
  await nextPoll()
  await screen.findByText('Reply after a takeover')
  expect(since().at(-1)).toBe(0)
  expect(screen.queryByText('First reply')).toBeNull()
})

it('says what the room waits on beside the live work, never instead of it', async () => {
  const members = [{ member_id: 'ops', profile: 'ops', handle: 'ops', display_name: 'Ops' },
    { member_id: 'qa', profile: 'qa', handle: 'qa', display_name: 'QA' }]

  let driver: Record<string, unknown> | undefined = {
    running: true, working: true, blocked: true, member_activity: [{ member_id: 'ops', status: 'running' }],
    pending_actions: [
      { kind: 'retry', member_id: 'qa', task_id: 'failed', execution_generation: 1 },
      { kind: 'approval', member_id: 'ops', task_id: 'live', execution_generation: 1, request_id: 'r1', approval: { choices: ['deny'] } }
    ]
  }

  request.mockImplementation(async (_route, method) => method === 'groups.state'
    ? { room: { name: 'Room', members }, driver_status: driver } : method === 'groups.log' ? { events: [] } : {})
  const view = render(<CanonicalGroupWorkspace binding={{ connectionId: 'local', profile: 'team', roomId: 'waiting' }} />)
  const approvalLink = await screen.findByRole('button', { name: '1 waiting for approval' })
  expect(approvalLink.parentElement?.textContent).toBe('Blocked · 1 waiting for approval · Needs attention: 1')
  expect(screen.getByRole('status').textContent).toBe('Working: Ops')

  view.unmount()
  // A gateway whose driver is down sends no driver status.
  driver = undefined
  render(<CanonicalGroupWorkspace binding={{ connectionId: 'local', profile: 'team', roomId: 'stopped' }} />)
  await screen.findByText('This group chat isn’t available. Update or reconnect the gateway that hosts it.')
})

it.each(['none', 'send', 'retry'] as const)('scopes a failed Stop intent across %s', async (next) => {
  const action = { kind: 'retry', member_id: 'ops', task_id: 'task', execution_generation: 1 }
  let stops = 0
  request.mockImplementation(async (_route, method, params) => {
    if (method === 'groups.state') {return { room: { name: 'Room' }, driver_status: {
      working: true, pending_actions: next === 'retry' ? [action] : []
    } }}

    if (method === 'groups.log') {return { events: [] }}

    if (method === 'groups.send') {return { client_event_id: params.event_id, accepted: true, driver_started: true }}

    if (method === 'groups.retry') {return { retried: true }}

    if (method === 'groups.stop') {
      if (++stops === 1) {throw new Error('Stop timed out')}

      return { cancelled: 1 }
    }

    return {}
  })
  render(<CanonicalGroupWorkspace binding={{ connectionId: 'local', profile: 'team', roomId: `stop-intent-${next}` }} />)
  const stop = await screen.findByRole('button', { name: 'Stop the group' })
  fireEvent.click(stop)
  await screen.findByText('Stop timed out')

  if (next === 'send') {
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'New work' } })
    fireEvent.click(screen.getByRole('button', { name: 'Send' }))
    await waitFor(() => expect((screen.getByRole('textbox') as HTMLTextAreaElement).value).toBe(''))
  } else if (next === 'retry') {
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    await waitFor(() => expect(request.mock.calls.some(call => call[1] === 'groups.retry')).toBe(true))
  }

  await waitFor(() => expect((stop as HTMLButtonElement).disabled).toBe(false))
  fireEvent.click(stop)
  await screen.findByText(CANONICAL_GROUP_LOCALES.en.stopped)
  const ids = request.mock.calls.filter(call => call[1] === 'groups.stop').map(call => call[2].cancel_id)
  expect(ids).toHaveLength(2)
  expect(ids[1] === ids[0]).toBe(next === 'none')
})

it('keeps one cancellation intent until Stop is confirmed, and fences again behind a message still sending on plain HTTP', async () => {
  vi.stubGlobal('crypto', { getRandomValues: crypto.getRandomValues.bind(crypto) })
  let deliver!: (value: unknown) => void
  let stops = 0
  request.mockImplementation(async (_route, method, params) => {
    if (method === 'groups.state') {return { room: { name: 'Room' }, driver_status: { working: true } }}

    if (method === 'groups.log') {return { events: [] }}

    if (method === 'groups.send') {return new Promise(resolve => { deliver = resolve })}

    if (method === 'groups.stop') {
      stops += 1

      if (stops === 1) {throw new Error('request timed out: groups.stop')}

      return { cancelled: stops === 2 ? 2 : 0 }
    }

    return params
  })
  render(<CanonicalGroupWorkspace binding={{ connectionId: 'local', profile: 'team', roomId: 'busy-send' }} />)
  await waitFor(() => expect((screen.getByRole('textbox') as HTMLTextAreaElement).disabled).toBe(false))
  const stop = screen.getByRole('button', { name: 'Stop the group' }) as HTMLButtonElement
  fireEvent.click(stop)
  await screen.findByText('request timed out: groups.stop')
  fireEvent.click(stop)
  await screen.findByText(CANONICAL_GROUP_LOCALES.en.stopped)

  fireEvent.change(screen.getByRole('textbox'), { target: { value: 'Long task' } })
  fireEvent.click(screen.getByRole('button', { name: 'Send' }))
  await waitFor(() => expect(request.mock.calls.some(call => call[1] === 'groups.send')).toBe(true))
  expect(screen.queryByText(CANONICAL_GROUP_LOCALES.en.stopped)).toBeNull()
  expect(stop.disabled).toBe(false)
  fireEvent.click(stop)
  // The first fence leaves at once; the message on the wire may post after it, so Stop stays open.
  await waitFor(() => expect(stops).toBe(3))
  expect(stop.disabled).toBe(true)
  deliver(receipt(request.mock.calls.find(call => call[1] === 'groups.send')![2]))
  await screen.findByText(CANONICAL_GROUP_LOCALES.en.stopped)

  const cancelIds = request.mock.calls.filter(call => call[1] === 'groups.stop').map(call => call[2].cancel_id)
  expect(cancelIds).toHaveLength(4)
  expect(cancelIds[1]).toBe(cancelIds[0])
  expect(new Set(cancelIds.slice(1)).size).toBe(3)
})

it('follows a retried Stop that replayed its lost fence with a fresh one when the room still works', async () => {
  let stops = 0
  request.mockImplementation(async (_route, method) => {
    if (method === 'groups.state') {return { room: { name: 'Room' }, driver_status: { working: true } }}

    if (method === 'groups.log') {return { events: [] }}

    if (method === 'groups.stop') {
      stops += 1

      // The first Stop committed but its reply was lost; work sent afterward is past its fence.
      if (stops === 1) {throw new Error('request timed out: groups.stop')}

      return { cancelled: stops === 2 ? 0 : 1 }
    }

    return {}
  })
  render(<CanonicalGroupWorkspace binding={{ connectionId: 'local', profile: 'team', roomId: 'stop-replay-late-work' }} />)
  const stop = await screen.findByRole('button', { name: 'Stop the group' }) as HTMLButtonElement
  fireEvent.click(stop)
  await screen.findByText('request timed out: groups.stop')
  await waitFor(() => expect(stop.disabled).toBe(false))
  fireEvent.click(stop)
  await screen.findByText(CANONICAL_GROUP_LOCALES.en.stopped)
  const ids = request.mock.calls.filter(call => call[1] === 'groups.stop').map(call => call[2].cancel_id)
  expect(ids).toHaveLength(3)
  expect(ids[1]).toBe(ids[0])
  expect(ids[2]).not.toBe(ids[0])
})

it('holds the next Send until a Stop still fencing behind the last one has finished', async () => {
  let deliver!: (value: unknown) => void
  let releaseFirstStop!: () => void
  let stops = 0
  request.mockImplementation(async (_route, method, params) => {
    if (method === 'groups.state') {return { room: { name: 'Room' }, driver_status: { working: true } }}

    if (method === 'groups.log') {return { events: [] }}

    if (method === 'groups.send') {return params.payload.text === 'A' ? new Promise(resolve => { deliver = resolve }) : receipt(params)}

    if (method === 'groups.stop') {
      stops += 1

      return stops === 1 ? new Promise(resolve => { releaseFirstStop = () => resolve({ cancelled: 1 }) }) : { cancelled: 0 }
    }

    return params
  })
  render(<CanonicalGroupWorkspace binding={{ connectionId: 'local', profile: 'team', roomId: 'stop-then-send' }} />)
  const box = screen.getByRole('textbox') as HTMLTextAreaElement
  await waitFor(() => expect(box.disabled).toBe(false))
  fireEvent.change(box, { target: { value: 'A' } })
  fireEvent.click(screen.getByRole('button', { name: 'Send' }))
  await waitFor(() => expect(request.mock.calls.some(call => call[1] === 'groups.send')).toBe(true))
  fireEvent.click(screen.getByRole('button', { name: 'Stop the group' }))
  await waitFor(() => expect(stops).toBe(1))
  await act(async () => deliver(receipt(request.mock.calls.find(call => call[1] === 'groups.send')![2])))
  await waitFor(() => expect(box.value).toBe(''))
  fireEvent.change(box, { target: { value: 'B' } })
  fireEvent.click(screen.getByRole('button', { name: 'Send' }))
  await act(async () => { await new Promise(resolve => setTimeout(resolve, 50)) })

  const order = () => request.mock.calls.filter(call => call[1] === 'groups.send' || call[1] === 'groups.stop')
    .map(call => call[1] === 'groups.send' ? `send:${call[2].payload.text}` : 'stop')

  // While Stop still has to fence behind A, B does not leave: that fence would cancel it.
  expect(order()).toEqual(['send:A', 'stop'])
  await act(async () => releaseFirstStop())
  await screen.findByText(CANONICAL_GROUP_LOCALES.en.stopped)
  expect(order()).toEqual(['send:A', 'stop', 'stop'])
  expect(box.value).toBe('B')
  fireEvent.click(screen.getByRole('button', { name: 'Send' }))
  await waitFor(() => expect(request.mock.calls.filter(call => call[1] === 'groups.send')).toHaveLength(2))
})

it('reopens a message the gateway proved unsent as an editable draft, not a restored unconfirmed Send, on plain HTTP', async () => {
  vi.stubGlobal('crypto', { getRandomValues: crypto.getRandomValues.bind(crypto) })
  const binding = { connectionId: 'remote', profile: 'team', roomId: 'refused-reopen' }
  const refusedBefore = Object.assign(new Error('refused'), { code: 4001, data: { reason: 'refused', admitted: false } })
  request.mockImplementation(async (_route, method) => method === 'groups.state' ? { room: { name: 'Room' }, driver_status: { working: true } }
    : method === 'groups.log' ? { events: [] } : method === 'groups.send' ? Promise.reject(refusedBefore) : {})
  const view = render(<CanonicalGroupWorkspace binding={binding} />)
  let box = screen.getByRole('textbox') as HTMLTextAreaElement
  await waitFor(() => expect(box.disabled).toBe(false))
  fireEvent.change(box, { target: { value: 'Draft' } })
  fireEvent.click(screen.getByRole('button', { name: 'Send' }))
  await waitFor(() => expect(box.disabled).toBe(false))
  await waitFor(async () => expect((await readCanonicalGroupSend(binding))?.attempts).toBe(0))
  view.unmount()

  render(<CanonicalGroupWorkspace binding={binding} />)
  box = screen.getByRole('textbox') as HTMLTextAreaElement
  await waitFor(() => expect(box.value).toBe('Draft'))
  await waitFor(() => expect(box.disabled).toBe(false))
  expect(screen.queryByText(/unconfirmed send was restored/)).toBeNull()
  expect(screen.getByRole('button', { name: 'Send' })).toBeTruthy()

  request.mockImplementation(async (_route, method, params) => method === 'groups.state'
    ? { room: { name: 'Room' }, driver_status: { working: true } } : method === 'groups.log' ? { events: [] } : receipt(params))
  fireEvent.change(box, { target: { value: 'Edited draft' } })
  fireEvent.click(screen.getByRole('button', { name: 'Send' }))
  await waitFor(() => expect(box.value).toBe(''))
  const sends = request.mock.calls.filter(call => call[1] === 'groups.send').map(call => call[2])
  expect(sends.map(params => params.payload.text)).toEqual(['Draft', 'Edited draft'])
  expect(sends[1].event_id).not.toBe(sends[0].event_id)
  expect(await readCanonicalGroupSend(binding)).toBeUndefined()
})

// Send outcomes. Seams: `host.requestProfile` is the gateway transport; `window.hermesDesktop.preparedSubmissions`
// is the native journal's IPC (an in-memory compare-and-set owner here), or absent for the browser-storage
// journal. A refusal carries `admitted: false` only when the gateway refused before the user event committed
// (HostedRoomService.send).
const refusal = (reason: string, admitted?: false) =>
  Object.assign(new Error(reason), { code: 4001, data: { reason, ...(admitted === false ? { admitted } : {}) } })

const frame = (message: string, code: number, data?: Record<string, unknown>) => Object.assign(new Error(message), { code, data })

const MAYBE = 'This message may already have been sent. Retry sends the same message; it will not be posted twice.'
const REFUSED = 'The gateway refused this message. Edit it and send again.'
const FINISHED_ELSEWHERE = 'Another Desktop window already finished with this message. Check the conversation before sending it again.'

function room(sendReply: (params: Record<string, unknown>, attempt: number) => unknown) {
  let attempt = 0
  request.mockImplementation(async (_route, method, params) => {
    if (method === 'groups.state') {return { room: { name: 'Room' }, driver_status: { working: true } }}

    if (method === 'groups.log') {return { events: [] }}

    if (method === 'groups.stop') {return { cancelled: 0 }}

    return method === 'groups.send' ? sendReply(params, ++attempt) : {}
  })
}

/** The native journal owner: one atomic compare-and-set per call, as electron/prepared-submissions.ts. */
function nativeJournal(beforeMutation?: (call: number, entry: string | null) => Promise<void> | void) {
  const journal: Record<string, unknown> = {}
  let calls = 0
  window.hermesDesktop = { preparedSubmissions: {
    read: async () => JSON.stringify(journal),
    compareAndSet: async (key: string, expected: string | null, entry: string | null) => {
      await beforeMutation?.(++calls, entry)
      const current = Object.hasOwn(journal, key) ? JSON.stringify(journal[key]) : null

      if (current !== (expected === null ? null : JSON.stringify(JSON.parse(expected)))) {return { applied: false, current }}

      if (entry === null) {delete journal[key]} else {journal[key] = JSON.parse(entry)}

      return { applied: true, current: entry }
    }
  } } as unknown as typeof window.hermesDesktop

  return journal
}

const sentIds = () => request.mock.calls.filter(call => call[1] === 'groups.send').map(call => call[2].event_id as string)
const editor = (scope: HTMLElement) => within(scope).getByRole('textbox') as HTMLTextAreaElement

async function openRoom(binding: { connectionId: string; profile: string; roomId: string }) {
  const view = render(<CanonicalGroupWorkspace binding={binding} />)
  await within(view.container).findByText('Room')

  return view.container
}

async function typeAndSend(scope: HTMLElement, text: string) {
  await waitFor(() => expect(editor(scope).disabled).toBe(false))
  fireEvent.change(editor(scope), { target: { value: text } })
  fireEvent.click(within(scope).getByRole('button', { name: 'Send' }))
}

// AM1: a valid receipt is delivered even when its journal cleanup fails, and that intent is never
// reused for a new message.
it('treats a receipt whose journal cleanup failed as delivered, and sends a new identical message under its own identity', async () => {
  const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
  let failedOnce = false

  const journal = nativeJournal((_call, entry) => {
    if (entry === null && !failedOnce) {
      failedOnce = true

      throw new Error('EIO: journal unavailable')
    }
  })

  room(params => receipt(params))
  const scope = await openRoom({ connectionId: 'local', profile: 'team', roomId: 'cleanup-retry' })
  await typeAndSend(scope, 'Continue')
  await waitFor(() => expect(editor(scope).value).toBe(''))
  expect(within(scope).queryByRole('alert')).toBeNull()
  expect(warn).toHaveBeenCalled()
  await typeAndSend(scope, 'Continue')
  await waitFor(() => expect(sentIds()).toHaveLength(2))
  expect(new Set(sentIds()).size).toBe(2)
  await waitFor(() => expect(Object.keys(journal)).toHaveLength(0))
  warn.mockRestore()
})

// AM2: a refused first request proves nothing once another window has dispatched the same intent,
// also for a window opened after the refused one closed.
it('keeps the identity while another window\'s request of the intent may have posted, also after the refused window closed', async () => {
  const binding = { connectionId: 'local', profile: 'team', roomId: 'closed-dispatcher' }
  let refuseA!: () => void

  room((_params, attempt) => attempt === 1
    ? new Promise((_resolve, reject) => { refuseA = () => reject(refusal('permission_denied', false)) })
    : attempt === 2 ? Promise.reject(new Error('request timed out: groups.send')) : Promise.reject(refusal('invalid_params', false)))
  const a = render(<CanonicalGroupWorkspace binding={binding} />)
  await within(a.container).findByText('Room')
  await typeAndSend(a.container, 'Please do this once')
  await waitFor(() => expect(sentIds()).toHaveLength(1))
  const b = await openRoom(binding)
  fireEvent.click(await within(b).findByRole('button', { name: 'Retry' }))
  await within(b).findByText('request timed out: groups.send')
  const before = JSON.stringify(await readCanonicalGroupSend(binding))
  a.unmount()
  refuseA()
  // The closed window still settles its refusal in the journal.
  await waitFor(async () => expect(JSON.stringify(await readCanonicalGroupSend(binding))).not.toBe(before))

  const c = await openRoom(binding)
  const retry = await within(c).findByRole('button', { name: 'Retry' }) as HTMLButtonElement
  await waitFor(() => expect(retry.disabled).toBe(false))
  fireEvent.click(retry)
  await waitFor(() => expect(sentIds()).toHaveLength(3))
  await within(c).findByText(MAYBE)
  expect(editor(c).disabled).toBe(true)
  expect(new Set(sentIds()).size).toBe(1)
  expect((await readCanonicalGroupSend(binding))?.params.event_id).toBe(sentIds()[0])
})

// AM3: a refused intent's words stay durable until the user replaces them with a new Send.
it('hands a refused converged intent back for editing without losing either window\'s words', async () => {
  const binding = { connectionId: 'local', profile: 'team', roomId: 'converged-refusal' }
  room((params, attempt) => attempt === 1 ? Promise.reject(refusal('invalid_params', false)) : receipt(params))
  const scope = await openRoom(binding)
  await waitFor(() => expect(editor(scope).disabled).toBe(false))
  const other = await prepareCanonicalGroupSend(binding, { text: 'Too long for the gateway', attachments: [] })
  await typeAndSend(scope, 'My own words')
  await within(scope).findByText(REFUSED)
  await waitFor(() => expect(editor(scope).disabled).toBe(false))
  expect(editor(scope).value).toBe('Too long for the gateway')
  expect((await readCanonicalGroupSend(binding))?.params.payload.text).toBe('Too long for the gateway')

  fireEvent.change(editor(scope), { target: { value: 'Shorter' } })
  fireEvent.click(within(scope).getByRole('button', { name: 'Send' }))
  await waitFor(() => expect(editor(scope).value).toBe('My own words'))
  const sends = request.mock.calls.filter(call => call[1] === 'groups.send').map(call => call[2])
  expect(sends.map(sent => sent.payload.text)).toEqual(['Too long for the gateway', 'Shorter'])
  expect(sends[0].event_id).toBe(other.params.event_id)
  expect(sends[1].event_id).not.toBe(other.params.event_id)
  expect(await readCanonicalGroupSend(binding)).toBeUndefined()
})

// AM3: another window retrying the refused intent before this window's edit is saved keeps both
// this window's held words and its edit.
it('keeps this window\'s held words when another window retries the refused intent it is editing', async () => {
  const binding = { connectionId: 'local', profile: 'team', roomId: 'converged-retry' }
  room((params, attempt) => attempt === 1 ? Promise.reject(refusal('invalid_params', false)) : receipt(params))
  const scope = await openRoom(binding)
  await waitFor(() => expect(editor(scope).disabled).toBe(false))
  const other = await prepareCanonicalGroupSend(binding, { text: 'Too long for the gateway', attachments: [] })
  await typeAndSend(scope, 'My own words')
  await within(scope).findByText(REFUSED)
  await waitFor(() => expect(editor(scope).disabled).toBe(false))
  // The other window sends its intent again before this window saves an edit.
  expect(await attemptCanonicalGroupSend(binding, other.params.event_id)).toBe(1)

  fireEvent.change(editor(scope), { target: { value: 'Shorter' } })
  fireEvent.click(within(scope).getByRole('button', { name: 'Send' }))
  await waitFor(() => expect(sentIds()).toHaveLength(2))
  await waitFor(() => expect(editor(scope).disabled).toBe(false))
  expect(new Set(sentIds())).toEqual(new Set([other.params.event_id]))
  expect(editor(scope).value).toBe('My own words\n\nShorter')
})

// AM3: also when its room closed before the refusal arrived.
it('keeps a first Send refused after its room closed for the next open, as an editable draft', async () => {
  const binding = { connectionId: 'local', profile: 'team', roomId: 'closed-mid-send' }
  let refuse!: () => void
  room((_params, attempt) => attempt === 1
    ? new Promise((_resolve, reject) => { refuse = () => reject(refusal('invalid_params', false)) })
    : Promise.reject(refusal('invalid_params', false)))
  const view = render(<CanonicalGroupWorkspace binding={binding} />)
  await within(view.container).findByText('Room')
  await typeAndSend(view.container, 'Typed before closing')
  await waitFor(() => expect(sentIds()).toHaveLength(1))
  view.unmount()
  refuse()
  await waitFor(async () => expect((await readCanonicalGroupSend(binding))?.attempts).toBe(0))

  const scope = await openRoom(binding)
  await waitFor(() => expect(editor(scope).disabled).toBe(false))
  expect(editor(scope).value).toBe('Typed before closing')
  expect(within(scope).queryByRole('button', { name: 'Retry' })).toBeNull()
  expect(within(scope).queryByText(/unconfirmed send was restored/)).toBeNull()
  // Sending the draft replaces the handed-back intent rather than resending it.
  fireEvent.click(within(scope).getByRole('button', { name: 'Send' }))
  await within(scope).findByText(REFUSED)
  expect(new Set(sentIds()).size).toBe(2)
  expect((await readCanonicalGroupSend(binding))?.attempts).toBe(0)
})

// Both surfaces Desktop dials: the session gateway (4001 + reason) and `hermes serve`
// (tui_gateway/methods_groups.py: 4111 room errors, 4123 no worker, 5112 anything else).
it.each([
  ['the gateway refuses the payload', refusal('invalid_params', false)],
  ['hermes serve finds the room ended', frame('hosted room not found', 4111, { admitted: false })],
  ['hermes serve has no Group Chat worker', frame('Group Chat worker is unavailable.', 4123, { admitted: false })],
  ['hermes serve refuses the payload', frame('user payload text must be a bounded string', 5112, { admitted: false })]
])('hands the words back for editing when %s before admitting the Send', async (_case, refused) => {
  const binding = { connectionId: 'local', profile: 'team', roomId: 'refused-before-admission' }
  room((params, attempt) => attempt === 1 ? Promise.reject(refused) : receipt(params))
  const scope = await openRoom(binding)
  await typeAndSend(scope, 'Ended elsewhere')
  await within(scope).findByText(REFUSED)
  await waitFor(() => expect(editor(scope).disabled).toBe(false))
  expect(editor(scope).value).toBe('Ended elsewhere')
  // The hint explains the refusal; the raw reason never shows as a second, unexplained error.
  expect(within(scope).queryByText(refused.message)).toBeNull()
  expect(within(scope).getByRole('button', { name: 'Send' })).toBeTruthy()
  // The words stay journaled until a new Send replaces them.
  expect(await readCanonicalGroupSend(binding)).toMatchObject({ attempts: 0, params: { payload: { text: 'Ended elsewhere' } } })
})

// AM4: the same reasons and codes also follow a committed user event, without `admitted: false`.
it.each([
  ['an invalid_params from the gateway', refusal('invalid_params')],
  ['a room error from hermes serve', frame('hosted room not found', 4111)],
  ['a failure from hermes serve', frame('storage is full', 5112)]
])('keeps the identity of a first Send after %s that does not prove nothing was admitted', async (_case, failed) => {
  const binding = { connectionId: 'local', profile: 'team', roomId: 'post-commit' }
  room((params, attempt) => attempt === 1 ? Promise.reject(failed) : receipt(params))
  const scope = await openRoom(binding)
  await typeAndSend(scope, 'Second')
  await within(scope).findByText(MAYBE)
  expect(editor(scope).disabled).toBe(true)
  expect(editor(scope).value).toBe('Second')
  const retry = within(scope).getByRole('button', { name: 'Retry' }) as HTMLButtonElement
  await waitFor(() => expect(retry.disabled).toBe(false))
  fireEvent.click(retry)
  await waitFor(() => expect(sentIds()).toHaveLength(2))
  expect(new Set(sentIds()).size).toBe(1)
})

it.each([
  ['names another intent', (params: Record<string, unknown>) => ({ accepted: true, client_event_id: `${params.event_id}-other` })],
  ['is not accepted', (params: Record<string, unknown>) => ({ accepted: false, client_event_id: params.event_id })],
  ['is empty', () => undefined]
])('does not treat a reply that %s as delivered', async (_case, reply) => {
  const binding = { connectionId: 'local', profile: 'team', roomId: 'malformed' }
  room(reply)
  const scope = await openRoom(binding)
  await typeAndSend(scope, 'Needs a real receipt')
  await within(scope).findByText(MAYBE)
  expect(editor(scope).value).toBe('Needs a real receipt')
  expect((await readCanonicalGroupSend(binding))?.params.payload.text).toBe('Needs a real receipt')
})

// AM6: Stop covers a Send already initiated when it was pressed.
it('does not dispatch a Send still preparing when Stop is pressed, and keeps its words', async () => {
  const binding = { connectionId: 'local', profile: 'team', roomId: 'stop-while-preparing' }
  let entered!: () => void
  let release!: () => void
  const preparing = new Promise<void>(resolve => { entered = resolve })
  const gate = new Promise<void>(resolve => { release = resolve })
  nativeJournal(async call => { if (call === 1) { entered(); await gate } })
  room(params => receipt(params))
  const scope = await openRoom(binding)
  await typeAndSend(scope, 'Long task')
  await preparing
  const stop = within(scope).getByRole('button', { name: 'Stop the group' }) as HTMLButtonElement
  expect(stop.disabled).toBe(false)
  fireEvent.click(stop)
  await waitFor(() => expect(request.mock.calls.some(call => call[1] === 'groups.stop')).toBe(true))
  release()
  await within(scope).findByText('Stopped before sending. Your message is still here.')
  await within(scope).findByText(CANONICAL_GROUP_LOCALES.en.stopped)
  // Nothing was sent, so the first fence covers it: no second Stop.
  expect(request.mock.calls.filter(call => call[1] === 'groups.stop')).toHaveLength(1)
  expect(sentIds()).toEqual([])
  await waitFor(() => expect(editor(scope).disabled).toBe(false))
  expect(editor(scope).value).toBe('Long task')
  expect((await readCanonicalGroupSend(binding))?.params.payload.text).toBe('Long task')

  fireEvent.click(within(scope).getByRole('button', { name: 'Send' }))
  await waitFor(() => expect(sentIds()).toHaveLength(1))
  await waitFor(() => expect(editor(scope).value).toBe(''))
})

it('fences no second time behind a Send the gateway refused before admitting it', async () => {
  let refuse!: () => void
  room(() => new Promise((_resolve, reject) => { refuse = () => reject(refusal('invalid_params', false)) }))
  const scope = await openRoom({ connectionId: 'local', profile: 'team', roomId: 'stop-refused' })
  await typeAndSend(scope, 'Never admitted')
  await waitFor(() => expect(sentIds()).toHaveLength(1))
  fireEvent.click(within(scope).getByRole('button', { name: 'Stop the group' }))
  await waitFor(() => expect(request.mock.calls.some(call => call[1] === 'groups.stop')).toBe(true))
  refuse()
  await within(scope).findByText(CANONICAL_GROUP_LOCALES.en.stopped)
  expect(request.mock.calls.filter(call => call[1] === 'groups.stop')).toHaveLength(1)
})

it('never resends an intent another window already finished with', async () => {
  const binding = { connectionId: 'local', profile: 'team', roomId: 'finished-elsewhere' }
  await prepareCanonicalGroupSend(binding, { text: 'From before a reload', attachments: [] })
  room(params => receipt(params))
  const scope = await openRoom(binding)
  const retry = await within(scope).findByRole('button', { name: 'Retry' }) as HTMLButtonElement
  await waitFor(() => expect(retry.disabled).toBe(false))
  localStorage.clear() // the other window received its receipt and retired the slot
  fireEvent.click(retry)
  await within(scope).findByText(FINISHED_ELSEWHERE)
  expect(sentIds()).toEqual([])
  // Its words are not offered again as a new message: that could post them twice.
  expect(editor(scope).value).toBe('')
})

it('does not resend words handed back for editing once another window finished with their intent', async () => {
  const binding = { connectionId: 'local', profile: 'team', roomId: 'edited-elsewhere' }
  room((params, attempt) => attempt === 1 ? Promise.reject(refusal('invalid_params', false)) : receipt(params))
  const scope = await openRoom(binding)
  await typeAndSend(scope, 'Handed back')
  await within(scope).findByText(REFUSED)
  localStorage.clear() // another window sent the intent again and retired it on its receipt
  await waitFor(() => expect(editor(scope).disabled).toBe(false))
  fireEvent.click(within(scope).getByRole('button', { name: 'Send' }))
  await within(scope).findByText(FINISHED_ELSEWHERE)
  expect(sentIds()).toHaveLength(1)
  expect(editor(scope).value).toBe('Handed back')
  await waitFor(() => expect(editor(scope).disabled).toBe(false))
  fireEvent.click(within(scope).getByRole('button', { name: 'Send' }))
  await waitFor(() => expect(sentIds()).toHaveLength(2))
  expect(new Set(sentIds()).size).toBe(2)
})

it('offers a read-only retry when the Send journal cannot be read, then restores its pending intent', async () => {
  const binding = { connectionId: 'local', profile: 'team', roomId: 'unreadable' }
  const entry = await prepareCanonicalGroupSend(binding, { text: 'Saved before the failure', attachments: [] })
  const saved = localStorage.getItem('hermes.desktop.canonicalGroupSends.v1')!
  const compareAndSet = vi.fn()
  const read = vi.fn().mockRejectedValueOnce(new Error('EACCES: journal unreadable')).mockResolvedValue(saved)
  window.hermesDesktop = { preparedSubmissions: { read, compareAndSet } } as unknown as typeof window.hermesDesktop
  room(params => receipt(params))
  render(<CanonicalGroupWorkspace binding={binding} />)
  await screen.findByText(/Saved messages couldn’t be loaded/)
  expect((screen.getByRole('textbox') as HTMLTextAreaElement).disabled).toBe(true)
  fireEvent.click(screen.getByRole('button', { name: 'Try loading again' }))
  await waitFor(() => expect((screen.getByRole('textbox') as HTMLTextAreaElement).value).toBe(entry.params.payload.text))
  expect(screen.queryByText(/Saved messages couldn’t be loaded/)).toBeNull()
  expect(screen.getByRole('button', { name: 'Retry' })).toBeTruthy()
  expect(compareAndSet).not.toHaveBeenCalled()
})

it('names the Bot behind each pending action and shows what an approval would allow before offering it', async () => {
  const members = [{ member_id: 'ops', profile: 'ops', handle: 'ops', display_name: 'Ops Bot' },
    { member_id: 'qa', profile: 'qa', handle: 'qa', display_name: 'QA Bot' },
    { member_id: 'guard', profile: 'guard', handle: 'guard', display_name: 'Guard Bot' }]

  const actions = [
    { kind: 'approval', member_id: 'ops', task_id: 'clean', execution_generation: 3, request_id: 'r-clean',
      approval: { request_id: 'r-clean', command: 'rm -rf build', description: 'Clear the build folder', choices: ['once', 'deny'] } },
    { kind: 'approval', member_id: 'qa', task_id: 'vague', execution_generation: 1, request_id: 'r-vague',
      approval: { description: 'Use a tool', choices: ['once', 'deny'] } },
    // A plugin `approve` rule (tools/approval.py request_tool_approval): a tool label and the plugin's words.
    { kind: 'approval', member_id: 'guard', task_id: 'pwd', execution_generation: 4, request_id: 'r-pwd',
      approval: { request_id: 'r-pwd', command: '<terminal> (plugin approval rule)', description: 'Approve running pwd', choices: ['once'] } },
    { kind: 'retry', member_id: 'qa', task_id: 'late', execution_generation: 2 }
  ]

  request.mockImplementation(async (_route, method) => method === 'groups.state'
    ? { room: { name: 'Room', members }, driver_status: { pending_actions: actions } }
    : method === 'groups.log' ? { events: [] } : { approved: true })
  render(<CanonicalGroupWorkspace binding={{ connectionId: 'local', profile: 'team', roomId: 'approvals' }} />)

  const clean = (await screen.findByText('rm -rf build')).closest('[data-task-id]') as HTMLElement
  expect(within(clean).getByText('Ops Bot is asking for approval. You decide.')).toBeTruthy()
  expect(within(clean).getByText('Clear the build folder')).toBeTruthy()
  const vague = screen.getByText('QA Bot is asking for approval. You decide.').closest('[data-task-id]') as HTMLElement
  expect(within(vague).getByText('Action details are unavailable. Check again before allowing this.')).toBeTruthy()
  expect(within(vague).queryByRole('button', { name: 'Allow once' })).toBeNull()
  expect(within(vague).getByRole('button', { name: 'Deny' })).toBeTruthy()
  expect(screen.getByText('QA Bot’s turn has not finished. Retry it?')).toBeTruthy()
  expect(screen.queryByText('ops')).toBeNull()

  // As in the chat approval card, the plugin's words stand in for its tool label.
  const guarded = screen.getByText('Guard Bot is asking for approval. You decide.').closest('[data-task-id]') as HTMLElement
  expect(within(guarded).getByText('Approve running pwd')).toBeTruthy()
  expect(within(guarded).queryByText(/plugin approval rule/)).toBeNull()
  expect(within(guarded).queryByText('Action details are unavailable. Check again before allowing this.')).toBeNull()
  // Only the choices the gateway offered.
  expect(within(guarded).queryByRole('button', { name: 'Deny' })).toBeNull()

  for (const [index, card, member, task, generation, requestId] of [
    [1, clean, 'ops', 'clean', 3, 'r-clean'],
    [2, guarded, 'guard', 'pwd', 4, 'r-pwd']
  ] as const) {
    const allow = within(card).getByRole('button', { name: 'Allow once' }) as HTMLButtonElement
    await waitFor(() => expect(allow.disabled).toBe(false))
    fireEvent.click(allow)
    await waitFor(() => expect(request.mock.calls.filter(call => call[1] === 'groups.approve')).toHaveLength(index))
    expect(request.mock.calls.filter(call => call[1] === 'groups.approve')[index - 1][2]).toEqual({
      room_id: 'approvals', member_id: member, task_id: task, execution_generation: generation, request_id: requestId, choice: 'once', profile: 'team'
    })
  }
})

it('jumps from the approval count to the waiting card without answering it', async () => {
  const approval = { kind: 'approval', member_id: 'ops', task_id: 'approval-jump', execution_generation: 1,
    approval: { command: 'make release', choices: ['once', 'deny'] } }

  request.mockImplementation(async (_route, method) => method === 'groups.state'
    ? { room: { name: 'Team' }, driver_status: { pending_actions: [approval] } }
    : method === 'groups.log' ? { events: [] } : {})
  render(<CanonicalGroupWorkspace binding={{ connectionId: 'local', profile: 'team', roomId: 'approval-jump' }} />)
  const jump = await screen.findByRole('button', { name: '1 waiting for approval' })
  const card = screen.getByText('make release').closest<HTMLElement>('[data-pending-action]')!
  card.scrollIntoView = vi.fn()
  fireEvent.click(jump)
  expect(card.scrollIntoView).toHaveBeenCalledWith({ block: 'center' })
  expect(window.document.activeElement).toBe(card)
  expect(request.mock.calls.some(call => call[1] === 'groups.approve')).toBe(false)
})

it('clears the stop notice only once the gateway reports no work still stopping', async () => {
  let working = true
  let stopping = 1
  request.mockImplementation(async (_route, method) => {
    if (method === 'groups.state') {return { room: { name: 'Team' }, driver_status: { working, counts: { stopping } } }}

    if (method === 'groups.log') {return { events: [] }}

    if (method === 'groups.stop') {working = false;

 return { cancelled: 1 }}

    return {}
  })
  const binding = { connectionId: 'local', profile: 'team', roomId: 'settled-stop' }
  const view = render(<CanonicalGroupWorkspace binding={binding} />)
  fireEvent.click(await screen.findByRole('button', { name: 'Stop the group' }))
  await screen.findByText(CANONICAL_GROUP_LOCALES.en.stopped)
  stopping = 0
  // Resuming the retained pane triggers the next authoritative read immediately.
  view.rerender(<CanonicalGroupWorkspace binding={binding} visible={false} />)
  view.rerender(<CanonicalGroupWorkspace binding={binding} visible />)
  await waitFor(() => expect(screen.queryByText(CANONICAL_GROUP_LOCALES.en.stopped)).toBeNull())
})
