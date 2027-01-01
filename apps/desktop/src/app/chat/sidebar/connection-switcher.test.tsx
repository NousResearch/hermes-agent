import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry, DesktopProfileRoute, DesktopRegistryConnection } from '@/global'
import type { HostCapability } from '@/lib/host-capabilities'
import { $findInPage } from '@/store/find-in-page'

import { ConnectionSwitcher } from './connection-switcher'

// Radix menus use pointer capture; jsdom does not implement it.
Element.prototype.hasPointerCapture ??= () => false
Element.prototype.setPointerCapture ??= () => undefined
Element.prototype.releasePointerCapture ??= () => undefined
Element.prototype.scrollIntoView ??= () => undefined
globalThis.ResizeObserver ??= class ResizeObserver {
  disconnect() {}
  observe() {}
  unobserve() {}
}

vi.mock('@/store/connections', () => ({
  $activeConnectionId: atom<null | string>('local'),
  $connectionsRegistry: atom<DesktopConnectionsRegistry | null>(null),
  $pendingConnectionId: atom<null | string>(null),
  selectConnection: vi.fn(async () => undefined)
}))

vi.mock('@/store/default-profile', () => ({
  $defaultProfileRoute: atom<DesktopProfileRoute | null>(null)
}))

vi.mock('@/store/windows', () => ({
  canOpenNewWindow: vi.fn(() => true),
  openNewWindow: vi.fn(async () => undefined)
}))

// The local-install gate is a hook the switcher owns; stub it so the peer
// tests assert the switcher's own wiring (confirm-then-launch, cancel
// launches nothing) without the real probe/dialog stack.
const mocks = vi.hoisted(() => ({
  hostConnectionWindowLaunch: true,
  requestLocalDevice: vi.fn(async () => true)
}))

// The switcher is mounted on the Electron host; the Webapp case is flipped
// through this flag instead of the live host marker.
vi.mock('@/lib/host-capabilities', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()

  return {
    ...actual,
    hostHas: (capability: HostCapability) =>
      capability === 'connectionWindowLaunch'
        ? mocks.hostConnectionWindowLaunch
        : (actual.hostHas as (c: HostCapability) => boolean)(capability)
  }
})

vi.mock('./local-device-switch', () => ({
  useLocalDeviceSwitch: () => ({ dialog: null, request: mocks.requestLocalDevice })
}))

vi.mock('@/i18n', () => ({
  useI18n: () => ({
    t: {
      profiles: {
        openInNewWindow: 'Open in new window',
        openInNewWindowHint: 'Shift-click a gateway to open it in a new window',
        switchConnectionFailed: (name: string) => `Could not connect to ${name}`,
        switchToConnection: (name: string) => `Switch to ${name}`,
        connectGateway: 'Manage gateways…'
      },
      settings: {
        connections: {
          noSearchResults: 'No gateways match your search.',
          searchPlaceholder: 'Search gateways…',
          kindCloud: 'Hermes Cloud',
          kindLocal: 'Local',
          kindRemote: 'Remote gateway',
          kindSsh: 'SSH',
          title: 'Registered gateways'
        }
      }
    }
  })
}))

const connectionStore = await import('@/store/connections')
const $activeConnectionId = connectionStore.$activeConnectionId as ReturnType<typeof atom<null | string>>
const $connectionsRegistry = connectionStore.$connectionsRegistry
const $pendingConnectionId = connectionStore.$pendingConnectionId
const selectConnection = vi.mocked(connectionStore.selectConnection)
const windowStore = await import('@/store/windows')
const canOpenNewWindow = vi.mocked(windowStore.canOpenNewWindow)
const openNewWindow = vi.mocked(windowStore.openNewWindow)

const defaultProfileStore = await import('@/store/default-profile')

const $defaultProfileRoute = defaultProfileStore.$defaultProfileRoute as ReturnType<
  typeof atom<DesktopProfileRoute | null>
>

const onConnect = vi.fn()

const connection = (
  id: string,
  label: string,
  kind: 'local' | 'remote' = 'remote',
  extra: Partial<DesktopRegistryConnection> = {}
) => ({
  id,
  kind,
  label,
  tokenPreview: null,
  tokenSet: false,
  ...extra
})

const registry = (connections: ReturnType<typeof connection>[]): DesktopConnectionsRegistry => ({
  connections,
  primary: connections[0]?.id ?? 'local',
  secureTokenStorage: true,
  version: 2
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  canOpenNewWindow.mockReturnValue(true)
  mocks.hostConnectionWindowLaunch = true
  mocks.requestLocalDevice.mockReset()
  mocks.requestLocalDevice.mockResolvedValue(true)
  $connectionsRegistry.set(null)
  $defaultProfileRoute.set(null)
  $activeConnectionId.set('local')
  $pendingConnectionId.set(null)
  $findInPage.set({ active: false, query: '', matchOrdinal: 0, matchCount: 0, focusRequest: 0 })
})

/** Opens the menu and performs a full modified press (down + click) on a row. */
function shiftClickRow(name: string) {
  const trigger = screen.getByRole('button', { name: /Registered gateways/ })

  fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })

  const row = screen.getByRole('menuitemradio', { name })

  fireEvent.pointerDown(row, { button: 0, pointerType: 'mouse', shiftKey: true })
  fireEvent.click(row, { shiftKey: true })

  return row
}

/** Opens the menu and presses Shift+Enter on a focused row (full gesture). */
function shiftEnterRow(name: string) {
  const trigger = screen.getByRole('button', { name: /Registered gateways/ })

  fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })

  const row = screen.getByRole('menuitemradio', { name })

  row.focus()
  fireEvent.keyDown(row, { key: 'Enter', shiftKey: true })
  fireEvent.click(row, { shiftKey: true })

  return row
}

describe('ConnectionSwitcher', () => {
  it('adds no source chrome for a local-only setup', () => {
    $connectionsRegistry.set(registry([connection('local', 'This device', 'local')]))
    render(<ConnectionSwitcher onConnect={onConnect} />)

    expect(screen.queryByRole('group', { name: 'Registered gateways' })).toBeNull()
  })

  it('shows a named source selector instead of profile-like gateway glyphs', () => {
    $connectionsRegistry.set(
      registry([
        connection('local', 'This device', 'local'),
        connection('homelab', 'Homelab'),
        connection('work-vps', 'Work VPS')
      ])
    )
    render(<ConnectionSwitcher onConnect={onConnect} />)

    const trigger = screen.getByRole('button', { name: 'Registered gateways: This device' })

    expect(trigger.textContent).toContain('This device')

    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(screen.getByRole('menuitemradio', { name: 'Homelab' }))
    expect(selectConnection).toHaveBeenCalledWith('homelab')

    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    fireEvent.click(screen.getByRole('menuitem', { name: 'Manage gateways…' }))
    expect(onConnect).toHaveBeenCalledTimes(1)
    expect(selectConnection).toHaveBeenCalledTimes(1)
  })

  it('keeps source controls stable while a remote is opening', () => {
    $connectionsRegistry.set(registry([connection('local', 'This device', 'local'), connection('homelab', 'Homelab')]))
    $pendingConnectionId.set('homelab')
    render(<ConnectionSwitcher onConnect={onConnect} />)

    expect(screen.getByRole('group', { name: 'Registered gateways' }).getAttribute('aria-busy')).toBe('true')
  })

  it('keeps small gateway lists simple and naturally sorted', () => {
    $connectionsRegistry.set(
      registry([
        connection('zulu', 'Zulu'),
        connection('local', 'This device', 'local'),
        connection('studio-10', 'Studio 10'),
        connection('alpha', 'alpha'),
        connection('studio-2', 'Studio 2')
      ])
    )
    render(<ConnectionSwitcher onConnect={onConnect} />)

    const trigger = screen.getByRole('button', { name: 'Registered gateways: This device' })
    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })

    expect(screen.queryByPlaceholderText('Search gateways…')).toBeNull()
    expect(screen.getAllByRole('menuitemradio').map(item => item.textContent)).toEqual([
      'This device',
      'alpha',
      'Studio 2',
      'Studio 10',
      'Zulu'
    ])
  })

  it('adds search at eight gateways and filters stable results without moving the connect action', async () => {
    $connectionsRegistry.set(
      registry([
        connection('zulu', 'Zulu'),
        connection('local', 'This device', 'local'),
        connection('studio-10', 'Studio 10'),
        connection('alpha', 'Alpha'),
        connection('studio-2', 'Studio 2'),
        connection('work', 'Work VPS'),
        connection('homelab', 'Homelab'),
        connection('cloud', 'Cloud lab')
      ])
    )
    render(<ConnectionSwitcher onConnect={onConnect} />)

    const trigger = screen.getByRole('button', { name: 'Registered gateways: This device' })
    fireEvent.pointerDown(trigger, {
      button: 0,
      pointerType: 'mouse'
    })

    const search = screen.getByPlaceholderText('Search gateways…')
    expect(screen.getByRole('menuitem', { name: 'Manage gateways…' })).toBeTruthy()
    expect(screen.getAllByRole('menuitemradio').map(item => item.textContent)).toEqual([
      'This device',
      'Alpha',
      'Cloud lab',
      'Homelab',
      'Studio 2',
      'Studio 10',
      'Work VPS',
      'Zulu'
    ])

    fireEvent.change(search, { target: { value: 'studio 10' } })
    expect(screen.getAllByRole('menuitemradio').map(item => item.textContent)).toEqual(['Studio 10'])

    const result = screen.getByRole('menuitemradio', { name: 'Studio 10' })
    fireEvent.keyDown(search, { key: 'ArrowDown' })
    expect(globalThis.document.activeElement).toBe(result)

    $findInPage.set({ active: true, query: '', matchOrdinal: 0, matchCount: 0, focusRequest: 0 })
    result.focus()
    fireEvent.keyDown(result, { key: 'f', metaKey: true })
    expect(globalThis.document.activeElement).toBe(search)
    expect($findInPage.get().active).toBe(false)

    fireEvent.keyDown(search, { key: 'Escape' })
    expect(screen.queryByPlaceholderText('Search gateways…')).toBeNull()
    await waitFor(() => expect(globalThis.document.activeElement).toBe(trigger))

    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    expect((screen.getByPlaceholderText('Search gateways…') as HTMLInputElement).value).toBe('')

    fireEvent.click(screen.getByRole('menuitemradio', { name: 'Studio 10' }))
    expect(selectConnection).toHaveBeenCalledWith('studio-10')

    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    expect((screen.getByPlaceholderText('Search gateways…') as HTMLInputElement).value).toBe('')
  })

  it('explains an empty large-list search', () => {
    $connectionsRegistry.set(
      registry([
        connection('local', 'This device', 'local'),
        ...Array.from({ length: 7 }, (_, index) => connection(`remote-${index}`, `Remote ${index}`))
      ])
    )
    render(<ConnectionSwitcher onConnect={onConnect} />)

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Registered gateways: This device' }), {
      button: 0,
      pointerType: 'mouse'
    })
    fireEvent.change(screen.getByPlaceholderText('Search gateways…'), { target: { value: 'missing' } })

    expect(screen.getByText('No gateways match your search.')).toBeTruthy()
    expect(screen.getByRole('menuitem', { name: 'Manage gateways…' })).toBeTruthy()
  })

  // The window lifecycle owns IPC; this consumer paints its published cache.
  it('repaints the menu after the registry changes without reload', () => {
    const before = registry([connection('local', 'This device', 'local'), connection('homelab', 'Homelab')])

    const after = registry([
      connection('local', 'This device', 'local'),
      connection('homelab', 'Homelab'),
      connection('w2-probe', 'W2Probe')
    ])

    $connectionsRegistry.set(before)
    render(<ConnectionSwitcher onConnect={onConnect} />)

    const trigger = screen.getByRole('button', { name: 'Registered gateways: This device' })

    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    expect(screen.queryByRole('menuitemradio', { name: 'W2Probe' })).toBeNull()
    fireEvent.keyDown(document, { key: 'Escape' })

    act(() => $connectionsRegistry.set(after))

    fireEvent.pointerDown(trigger, { button: 0, pointerType: 'mouse' })
    expect(screen.getByRole('menuitemradio', { name: 'W2Probe' })).toBeTruthy()
  })

  // Shift is the desktop convention for "open this somewhere else". The radio
  // group cannot carry it — re-picking the active row fires no value change —
  // so each row consumes the modified activation at Radix's click boundary
  // and launches the peer there. These tests drive the COMPLETE gesture
  // (press + click / keydown + click), not pointer-down alone: a pointer-down
  // launch would leave the trailing click free to re-home this window.
  it('shift-clicks a gateway into a peer window and leaves this window alone', async () => {
    $connectionsRegistry.set(registry([connection('local', 'This device', 'local'), connection('homelab', 'Homelab')]))
    render(<ConnectionSwitcher onConnect={onConnect} />)

    shiftClickRow('Homelab')

    await waitFor(() => expect(openNewWindow).toHaveBeenCalledTimes(1))
    expect(openNewWindow).toHaveBeenCalledWith({ connectionId: 'homelab', profile: 'default' })
    expect(selectConnection).not.toHaveBeenCalled()
  })

  it('opens a peer window from the gateway that is already active', async () => {
    $connectionsRegistry.set(registry([connection('local', 'This device', 'local'), connection('homelab', 'Homelab')]))
    $activeConnectionId.set('homelab')
    render(<ConnectionSwitcher onConnect={onConnect} />)

    shiftClickRow('Homelab')

    await waitFor(() => expect(openNewWindow).toHaveBeenCalledTimes(1))
    expect(openNewWindow).toHaveBeenCalledWith({ connectionId: 'homelab', profile: 'default' })
    expect(selectConnection).not.toHaveBeenCalled()
  })

  it('launches the profile this app defaults to on that gateway', async () => {
    $connectionsRegistry.set(registry([connection('local', 'This device', 'local'), connection('homelab', 'Homelab')]))
    $defaultProfileRoute.set({ connectionId: 'homelab', profile: 'research' })
    render(<ConnectionSwitcher onConnect={onConnect} />)

    shiftClickRow('Homelab')

    await waitFor(() => expect(openNewWindow).toHaveBeenCalledWith({ connectionId: 'homelab', profile: 'research' }))
  })

  it('falls back to the SSH pinned profile when no default names that gateway', async () => {
    $connectionsRegistry.set(
      registry([
        connection('local', 'This device', 'local'),
        connection('vps', 'Work VPS', 'remote', { remoteProfile: 'ops' })
      ])
    )
    render(<ConnectionSwitcher onConnect={onConnect} />)

    shiftClickRow('Work VPS')

    await waitFor(() => expect(openNewWindow).toHaveBeenCalledWith({ connectionId: 'vps', profile: 'ops' }))
  })

  it('opens a peer window from the keyboard with shift+enter', async () => {
    $connectionsRegistry.set(registry([connection('local', 'This device', 'local'), connection('homelab', 'Homelab')]))
    render(<ConnectionSwitcher onConnect={onConnect} />)

    shiftEnterRow('Homelab')

    await waitFor(() => expect(openNewWindow).toHaveBeenCalledTimes(1))
    expect(openNewWindow).toHaveBeenCalledWith({ connectionId: 'homelab', profile: 'default' })
    expect(selectConnection).not.toHaveBeenCalled()
  })

  it('gates a This-device peer launch on the local install check', async () => {
    $connectionsRegistry.set(registry([connection('local', 'This device', 'local'), connection('homelab', 'Homelab')]))
    // This window is homed on Homelab, so opening This device on a peer must
    // confirm (the gate choose() applies when switching there).
    $activeConnectionId.set('homelab')
    render(<ConnectionSwitcher onConnect={onConnect} />)

    shiftClickRow('This device')

    await waitFor(() =>
      expect(mocks.requestLocalDevice).toHaveBeenCalledWith({ connectionId: 'local', label: 'This device' })
    )
    await waitFor(() => expect(openNewWindow).toHaveBeenCalledWith({ connectionId: 'local', profile: 'default' }))
    expect(selectConnection).not.toHaveBeenCalled()
  })

  it('launches nothing when the local install confirmation is cancelled', async () => {
    mocks.requestLocalDevice.mockResolvedValue(false)
    $connectionsRegistry.set(registry([connection('local', 'This device', 'local'), connection('homelab', 'Homelab')]))
    $activeConnectionId.set('homelab')
    render(<ConnectionSwitcher onConnect={onConnect} />)

    shiftClickRow('This device')

    await waitFor(() => expect(mocks.requestLocalDevice).toHaveBeenCalledTimes(1))
    expect(openNewWindow).not.toHaveBeenCalled()
    expect(selectConnection).not.toHaveBeenCalled()
  })

  it('does not advertise the peer-window gesture where no window can open', async () => {
    canOpenNewWindow.mockReturnValue(false)
    $connectionsRegistry.set(registry([connection('local', 'This device', 'local'), connection('homelab', 'Homelab')]))
    render(<ConnectionSwitcher onConnect={onConnect} />)

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Registered gateways: This device' }), {
      button: 0,
      pointerType: 'mouse'
    })

    expect(screen.queryByText('Shift-click a gateway to open it in a new window')).toBeNull()

    const row = screen.getByRole('menuitemradio', { name: 'Homelab' })

    fireEvent.pointerDown(row, { button: 0, pointerType: 'mouse', shiftKey: true })
    fireEvent.click(row, { shiftKey: true })
    expect(openNewWindow).not.toHaveBeenCalled()
    // With no peer launch available, the modified press falls back to a
    // plain switch — the gesture never becomes a dead click.
    await waitFor(() => expect(selectConnection).toHaveBeenCalledWith('homelab'))
  })

  it('does not advertise named-connection launches on the Webapp bridge', async () => {
    mocks.hostConnectionWindowLaunch = false
    canOpenNewWindow.mockReturnValue(true)
    $connectionsRegistry.set(registry([connection('local', 'This device', 'local'), connection('homelab', 'Homelab')]))
    render(<ConnectionSwitcher onConnect={onConnect} />)

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Registered gateways: This device' }), {
      button: 0,
      pointerType: 'mouse'
    })

    expect(screen.queryByText('Shift-click a gateway to open it in a new window')).toBeNull()

    const row = screen.getByRole('menuitemradio', { name: 'Homelab' })

    fireEvent.click(row, { shiftKey: true })
    expect(openNewWindow).not.toHaveBeenCalled()
    await waitFor(() => expect(selectConnection).toHaveBeenCalledWith('homelab'))
  })
})
