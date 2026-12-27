import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import type { ComponentProps, ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

const { request, toggleOverviewPane, portalMode } = vi.hoisted(() => ({
  portalMode: { value: false },
  request: vi.fn(),
  toggleOverviewPane: vi.fn()
}))
vi.mock('@hermes/plugin-sdk', async () => {
  const { pluginSdkMock, createGroupGateway } = await import('./group-test-utils')
  const gateway = createGroupGateway()
  const { en } = await import('@/i18n/en')
  const { CANONICAL_GROUP_LOCALES } = await import('./canonical-group-locales')
  const { ConfirmDialog } = await import('@/components/ui/confirm-dialog')

  return { ...await pluginSdkMock(gateway.host), atom, useValue: useStore, ConfirmDialog,
    Dialog: ({ children, open }: { children: ReactNode; open: boolean }) => (open ? <div role="dialog">{children}</div> : null),
    DialogContent: ({ children }: { children: ReactNode }) => <div>{children}</div>,
    DialogFooter: ({ children }: { children: ReactNode }) => <div>{children}</div>,
    DialogHeader: ({ children }: { children: ReactNode }) => <div>{children}</div>,
    DialogTitle: ({ children }: { children: ReactNode }) => <h2>{children}</h2>,
    usePortalShell: () => portalMode.value,
    useI18n: () => ({ t: en }),
    usePluginI18n: () => (key: string) => CANONICAL_GROUP_LOCALES.en[key.replace('canonical.', '') as keyof typeof CANONICAL_GROUP_LOCALES.en] ?? key,
    Button: (p: ComponentProps<'button'>) => <button {...p} />,
    Input: (p: ComponentProps<'input'>) => <input {...p} />,
    RowButton: (p: ComponentProps<'button'>) => <button type="button" {...p} />,
    host: { ...gateway.host, requestProfile: request, toggleOverviewPane } }
})

import { $groupOverviews } from './canonical-group-overview'
import { canonicalGroupKey, requestRoomMenuAction } from './canonical-group-registry'
import { CanonicalGroupWorkspace } from './canonical-group-workspace'

const originalDesktop = window.hermesDesktop

it.each(['rename', 'settings'] as const)('waits for fresh data after a slow return to %s', async action => {
  const binding = { connectionId: 'local', profile: 'team', roomId: 'return' }
  const snapshot = (name: string) => ({ room: { name, members: [] }, context: { purpose: name, notes: '' }, driver_status: {} })
  const next = Promise.withResolvers<ReturnType<typeof snapshot>>()
  let slow = false
  request.mockImplementation(async (_route, method) => method === 'groups.state'
    ? (slow ? next.promise : snapshot('Before')) : method === 'groups.log' ? { events: [] } : {})
  const view = render(<CanonicalGroupWorkspace binding={binding} />)
  await waitFor(() => expect(Object.values($groupOverviews.get())[0]?.context?.purpose).toBe('Before'))
  view.rerender(<CanonicalGroupWorkspace binding={binding} visible={false} />)
  slow = true
  vi.useFakeTimers()
  try {
    act(() => requestRoomMenuAction(canonicalGroupKey(binding, binding.roomId), action))
    view.rerender(<CanonicalGroupWorkspace binding={binding} />)
    await act(async () => { await vi.advanceTimersByTimeAsync(12000) })
    expect(screen.queryByDisplayValue('Before')).toBeNull()
    await act(async () => { next.resolve(snapshot('After')) })
  } finally {
    vi.useRealTimers()
  }
  expect(await screen.findByDisplayValue('After')).toBeTruthy()
})

it.each(['rename', 'settings'] as const)('opens the requested %s editor only once the target room is visible', async action => {
  const binding = { connectionId: 'local', profile: 'team', roomId: 'target' }
  request.mockImplementation(async (_route, method) => method === 'groups.state'
    ? { room: { name: 'Release room', members: [] }, context: { purpose: 'Ship', notes: '' }, driver_status: {} }
    : method === 'groups.log' ? { events: [] } : {})
  requestRoomMenuAction(canonicalGroupKey(binding, binding.roomId), action)
  const view = render(<CanonicalGroupWorkspace binding={binding} visible={false} />)
  const value = action === 'rename' ? 'Release room' : 'Ship'
  expect(screen.queryByDisplayValue(value)).toBeNull()
  view.rerender(<CanonicalGroupWorkspace binding={binding} />)
  expect(await screen.findByDisplayValue(value)).toBeTruthy()
})
beforeEach(() => {
  portalMode.value = false
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, writable: true, value: undefined })
})
afterEach(() => {
  cleanup()
  request.mockReset()
  toggleOverviewPane.mockReset()
  $groupOverviews.set({})
  localStorage.clear()
  window.hermesDesktop = originalDesktop
})

it('opens Group chat settings directly from the room title in Classic (!portal)', async () => {
  const binding = { connectionId: 'local', profile: 'team', roomId: 'with-purpose' }
  const members = [{ member_id: 'ops', profile: 'ops', handle: 'ops', display_name: 'Ops' }]

  request.mockImplementation(async (_route, method) => method === 'groups.state'
    ? { room: { name: 'Release room', members }, context: { purpose: 'Ship the release', notes: '' }, driver_status: {} }
    : method === 'groups.log' ? { events: [] } : {})
  render(<CanonicalGroupWorkspace binding={binding} />)

  await waitFor(() => expect(Object.values($groupOverviews.get())[0]?.context?.purpose).toBe('Ship the release'))

  fireEvent.click(await screen.findByRole('button', { name: 'Group details' }))
  expect(toggleOverviewPane).not.toHaveBeenCalled()
  expect(await screen.findByRole('dialog')).toBeTruthy()
  expect((screen.getByDisplayValue('Ship the release') as HTMLInputElement).value).toBe('Ship the release')
})

it('toggles Overview with its paneId in Portal and does not mount a bespoke details aside', async () => {
  portalMode.value = true
  const binding = { connectionId: 'local', profile: 'team', roomId: 'portal-room' }
  const members = [{ member_id: 'ops', profile: 'ops', handle: 'ops', display_name: 'Ops' }]
  const paneId = 'plugin-workspace:hermes-bots:group:portal-room'

  request.mockImplementation(async (_route, method) => method === 'groups.state'
    ? { room: { name: 'Release room', members }, context: { purpose: 'Ship the release', notes: '' }, driver_status: {} }
    : method === 'groups.log' ? { events: [] } : {})
  render(<CanonicalGroupWorkspace binding={binding} paneId={paneId} />)

  const entry = await waitFor(() => {
    const published = Object.values($groupOverviews.get())[0]
    expect(published?.context?.purpose).toBe('Ship the release')

    return published!
  })

  fireEvent.click(await screen.findByRole('button', { name: /Group details/ }))
  expect(toggleOverviewPane).toHaveBeenCalledExactlyOnceWith(paneId)
  expect(screen.queryByRole('complementary', { name: 'Group details' })).toBeNull()

  act(() => entry.onOpenSettings?.())
  expect(await screen.findByRole('dialog')).toBeTruthy()
  expect((screen.getByDisplayValue('Ship the release') as HTMLInputElement).value).toBe('Ship the release')
})

it('omits onOpenSettings when a runtime reports context: null', async () => {
  const binding = { connectionId: 'local', profile: 'team', roomId: 'no-context' }
  const members = [{ member_id: 'ops', profile: 'ops', handle: 'ops', display_name: 'Ops' }]

  request.mockImplementation(async (_route, method) => method === 'groups.state'
    ? { room: { name: 'Legacy room', members }, context: null, driver_status: {} }
    : method === 'groups.log' ? { events: [] } : {})
  render(<CanonicalGroupWorkspace binding={binding} />)

  const entry = await waitFor(() => {
    const published = Object.values($groupOverviews.get())[0]
    expect(published?.room.name).toBe('Legacy room')

    return published!
  })

  expect(entry.onOpenSettings).toBeUndefined()
  fireEvent.click(await screen.findByRole('button', { name: 'Group details' }))
  expect(screen.queryByRole('dialog')).toBeNull()
})

it('waits for current membership on return before publishing meters and actions', async () => {
  const binding = { connectionId: 'local', profile: 'team', roomId: 'fresh-room' }
  const paneId = 'plugin-workspace:hermes-bots:group:fresh'
  const context = () => Object.values($groupOverviews.get())[0]?.memberContext
  const snapshot = (id: string) => ({
    room: { room_id: binding.roomId, name: 'Room', members: [{ member_id: id, profile: id, handle: id }] },
    driver_status: {}
  })
  const next = Promise.withResolvers<ReturnType<typeof snapshot>>()
  let returning = false
  request.mockImplementation(async (_route, method) => {
    if (method === 'groups.state') {return returning ? next.promise : snapshot('before')}
    if (method === 'groups.log') {return { events: [] }}
    return { methods: ['groups.member.context', 'groups.member.compress'] }
  })
  const view = render(<CanonicalGroupWorkspace binding={binding} paneId={paneId} />)
  await waitFor(() => expect(context()?.members[0].id).toBe('before'))
  view.rerender(<CanonicalGroupWorkspace binding={binding} paneId={paneId} visible={false} />)
  returning = true
  view.rerender(<CanonicalGroupWorkspace binding={binding} paneId={paneId} />)
  expect(context()).toBeUndefined()
  await act(async () => next.resolve(snapshot('after')))
  await waitFor(() => expect(context()?.members[0].id).toBe('after'))
})

it('pins member usage and compression to the room owner without giving the caller a session id', async () => {
  const binding = { connectionId: 'local', profile: 'team', roomId: 'bound-room' }
  const paneId = 'plugin-workspace:hermes-bots:group:bound'
  const context = () => Object.values($groupOverviews.get())[0]?.memberContext
  const members = [
    { member_id: 'a', profile: 'writer', handle: 'writer', display_name: 'Aria' },
    { member_id: 'b', profile: 'guest', handle: 'guest', target: { kind: 'peer' } }
  ]
  request.mockImplementation(async (_route, method) => {
    if (method === 'groups.capabilities') {return { methods: ['groups.member.context', 'groups.member.compress'] }}
    if (method === 'groups.state') {return { room: { room_id: binding.roomId, name: 'Release', members }, driver_status: {} }}
    if (method === 'groups.log') {return { events: [] }}
    if (method === 'groups.member.context') {return { usage: { context_used: 4321, version: 'v1' } }}
    if (method === 'groups.member.compress') {return { changed: true }}
  })
  render(<CanonicalGroupWorkspace binding={binding} paneId={paneId} />)
  await waitFor(() => expect(context()?.members[0].compress).toBeDefined())
  const [local, peer] = context()!.members
  expect(peer.read).toBeUndefined()
  expect(peer.compress).toBeUndefined()
  expect(local.name).toBe('Aria')
  expect(await local.read!()).toMatchObject({ context_used: 4321 })
  expect(await local.compress!('v1')).toBe(true)
  const route = expect.objectContaining({ connectionId: 'local', profile: 'team', targetProfile: 'team' })
  const params = { profile: 'team', room_id: 'bound-room', member_id: 'a', member_profile: 'writer' }
  expect(request).toHaveBeenCalledWith(route, 'groups.member.context', params)
  expect(request).toHaveBeenCalledWith(route, 'groups.member.compress', { ...params, version: 'v1' }, 660_000)
  expect(request.mock.calls.some(([, method]) => method.startsWith('session.'))).toBe(false)
})
