// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopUpdateStatus } from '@/global'

// updates.ts reads the connections registry; mock it shallowly like updates.test.ts does.
vi.mock('@/store/connections', () => ({
  $connectionsRegistry: { get: () => null, listen: () => () => {}, subscribe: () => () => {} },
  refreshConnectionsRegistry: () => Promise.resolve(null)
}))

vi.mock('@/hermes', () => ({
  checkHermesUpdate: vi.fn(),
  getActionStatus: vi.fn(),
  getUpdateActiveWork: () => Promise.resolve({ active_work: [], count: 0 }),
  updateHermes: vi.fn()
}))

vi.mock('@/store/gateway-reconnect', () => ({ reconnectGateway: vi.fn() }))

const { $backendUpdateStatus, $updateStatus } = await import('./updates')
const { setConnection } = await import('./session')
const { updateWaiting } = await import('./update-waiting')

const status = (over: Partial<DesktopUpdateStatus> = {}): DesktopUpdateStatus => ({
  behind: 3,
  fetchedAt: 0,
  supported: true,
  targetSha: 'sha-a',
  ...over
})

const setRemote = (on: boolean) =>
  setConnection({
    baseUrl: 'http://box:9119',
    isFullscreen: false,
    logs: [],
    mode: on ? 'remote' : 'local',
    nativeOverlayWidth: 0,
    token: 't',
    windowButtonPosition: null,
    wsUrl: 'ws://box:9119'
  })

describe('updateWaiting', () => {
  beforeEach(() => {
    $updateStatus.set(null)
    $backendUpdateStatus.set(null)
    setRemote(false)
  })

  afterEach(() => {
    $updateStatus.set(null)
    $backendUpdateStatus.set(null)
    setRemote(false)
  })

  it('is false until a status says the client is behind', () => {
    expect(updateWaiting()).toBe(false)

    $updateStatus.set(status({ behind: 0 }))
    expect(updateWaiting()).toBe(false)

    $updateStatus.set(status({ behind: 2 }))
    expect(updateWaiting()).toBe(true)

    $updateStatus.set(status({ behind: 0, updateAvailable: true }))
    expect(updateWaiting()).toBe(true)
  })

  it('counts a waiting backend update on a remote install', () => {
    setRemote(true)
    $updateStatus.set(status({ behind: 0 }))
    $backendUpdateStatus.set(status({ behind: 4 }))

    expect(updateWaiting()).toBe(true)
  })
})
