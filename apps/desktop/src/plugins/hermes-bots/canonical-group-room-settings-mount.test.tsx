import type { OverviewContribution } from '@hermes/plugin-sdk'
import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import type { ComponentProps, ReactNode } from 'react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

const { request, toggleOverviewPane, portalMode, publish } = vi.hoisted(() => ({
  portalMode: { value: false },
  publish: vi.fn<(entry: OverviewContribution) => void>(),
  request: vi.fn(),
  toggleOverviewPane: vi.fn()
}))
vi.mock('@hermes/plugin-sdk', async () => {
  const { pluginSdkMock, createGroupGateway } = await import('./group-test-utils')
  const gateway = createGroupGateway()
  const { en } = await import('@/i18n/en')
  const { CANONICAL_GROUP_LOCALES } = await import('./canonical-group-locales')
  const { ConfirmDialog } = await import('@/components/ui/confirm-dialog')
  const { captureGroupRequests } = await import('./canonical-group-contract-test-utils')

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
    publishOverviewContribution: publish,
    host: { ...gateway.host, requestProfile: captureGroupRequests(request).request, toggleOverviewPane } }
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
  publish.mockClear()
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
  render(<CanonicalGroupWorkspace binding={binding} paneId="plugin-workspace:hermes-bots:group:legacy" />)

  const entry = await waitFor(() => {
    const published = Object.values($groupOverviews.get())[0]
    expect(published?.room.name).toBe('Legacy room')

    return published!
  })

  expect(entry.onOpenSettings).toBeUndefined()
  expect(publish.mock.calls.at(-1)?.[0].workspace).toBeUndefined()
  fireEvent.click(await screen.findByRole('button', { name: 'Group details' }))
  expect(screen.queryByRole('dialog')).toBeNull()
})

it('changes and clears the room folder on its owner, keeping the last saved folder on refusal', async () => {
  const binding = { connectionId: 'local', profile: 'team', roomId: 'stable-room' }
  const paneId = 'plugin-workspace:hermes-bots:group:release'
  const workspace = () => publish.mock.calls.at(-1)?.[0].workspace
  let cwd = ''
  const room = { room_id: binding.roomId, name: 'Release', members: [{ member_id: 'ops', profile: 'ops', handle: 'ops' }] }
  request.mockImplementation(async (_route, method, params) => {
    if (method === 'groups.capabilities') {return { methods: ['groups.workspace.set'] }}
    if (method === 'groups.state') {return { room, workspace: cwd, driver_status: {} }}
    if (method === 'groups.log') {return { events: [] }}
    if (method === 'groups.workspace.set') {
      if (params.cwd === '/missing') {throw new Error('Folder unavailable')}
      cwd = params.cwd

      return { workspace: cwd }
    }
  })
  const view = render(<CanonicalGroupWorkspace binding={binding} paneId={paneId} />)
  await waitFor(() => expect(workspace()).toMatchObject({ connectionId: 'local', profile: 'team', cwd: '', busy: false }))
  expect(publish.mock.calls.at(-1)?.[0].paneId).toBe(paneId)
  await act(() => workspace()!.change('/work/release'))
  expect(workspace()?.cwd).toBe('/work/release')
  await act(() => workspace()!.change('/missing'))
  expect(screen.getByRole('alert').textContent).toContain('Folder unavailable')
  expect(workspace()).toMatchObject({ cwd: '/work/release', busy: false })
  await act(() => workspace()!.change(''))
  expect(workspace()?.cwd).toBe('')
  expect(screen.queryByRole('alert')).toBeNull()
  const oldPicker = workspace()!
  view.unmount()
  await act(() => oldPicker.change('/late'))
  const writes = request.mock.calls.filter(([, method]) => method === 'groups.workspace.set')
  expect(writes.map(([, , params]) => params.cwd)).toEqual(['/work/release', '/missing', ''])
  for (const [route, , params] of writes) {
    expect(route).toMatchObject({ connectionId: 'local', profile: 'team', targetProfile: 'team' })
    expect(params).toMatchObject({ room_id: binding.roomId, event_id: expect.any(String), profile: 'team' })
  }
  expect(request.mock.calls.some(([, method]) => method.startsWith('session.'))).toBe(false)
})

it('locks the workspace until the send journal is successfully read', async () => {
  const binding = { connectionId: 'local', profile: 'team', roomId: 'journal-room' }
  const workspace = () => publish.mock.calls.at(-1)?.[0].workspace
  const firstRead = Promise.withResolvers<string>()
  const read = vi.fn().mockReturnValueOnce(firstRead.promise).mockResolvedValue('{}')
  window.hermesDesktop = { preparedSubmissions: { read } } as unknown as typeof window.hermesDesktop
  request.mockImplementation(async (_route, method) => method === 'groups.state'
    ? { room: { name: 'Room', members: [] }, workspace: '/saved', driver_status: {} }
    : method === 'groups.log' ? { events: [] } : { methods: ['groups.workspace.set'] })
  render(<CanonicalGroupWorkspace binding={binding} paneId="plugin-workspace:hermes-bots:group:journal" />)
  await waitFor(() => expect(workspace()?.busy).toBe(true))
  await act(() => workspace()!.change('/too-early'))
  await act(async () => { firstRead.reject(new Error('Journal unreadable')) })
  const retry = await screen.findByRole('button', { name: 'Try loading again' })
  expect(workspace()?.busy).toBe(true)
  await act(() => workspace()!.change('/unreadable'))
  expect(request.mock.calls.some(([, method]) => method === 'groups.workspace.set')).toBe(false)
  fireEvent.click(retry)
  await waitFor(() => expect(workspace()).toMatchObject({ cwd: '/saved', busy: false }))
})

it('locks the workspace during room activity and withdraws it for peers on another machine', async () => {
  const binding = { connectionId: 'local', profile: 'team', roomId: 'busy-room' }
  const workspace = () => publish.mock.calls.at(-1)?.[0].workspace
  const refresh = () => act(() => Object.values($groupOverviews.get())[0]!.onSaved())
  let driver: Record<string, unknown> = { working: true }
  const member = { member_id: 'ops', profile: 'ops', handle: 'ops', target: { kind: 'local' } }
  request.mockImplementation(async (_route, method) => method === 'groups.state'
    ? { room: { name: 'Room', members: [member] }, workspace: '/saved', driver_status: driver }
    : method === 'groups.log' ? { events: [] } : { methods: ['groups.workspace.set'] })
  render(<CanonicalGroupWorkspace binding={binding} paneId="plugin-workspace:hermes-bots:group:busy" />)
  await waitFor(() => expect(workspace()).toMatchObject({ cwd: '/saved', busy: true }))
  await act(() => workspace()!.change('/ignored'))
  expect(request.mock.calls.some(([, method]) => method === 'groups.workspace.set')).toBe(false)
  driver = { blocked: true }
  await refresh()
  expect(workspace()?.busy).toBe(true)
  driver = {}
  await refresh()
  expect(workspace()?.busy).toBe(false)
  const oldPicker = workspace()!
  member.target = { kind: 'peer' }
  await refresh()
  expect(workspace()).toBeUndefined()
  await act(() => oldPicker.change('/ignored'))
  expect(request.mock.calls.some(([, method]) => method === 'groups.workspace.set')).toBe(false)
})
