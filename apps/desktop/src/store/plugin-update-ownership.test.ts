import { afterEach, expect, it, vi } from 'vitest'

import { $pluginRecords } from '@/contrib/plugins-store'
import { discoverRuntimePlugins } from '@/contrib/runtime-loader'
import { $connection } from '@/store/session'

import { refreshUpdatedDesktopHalf } from './plugin-update-desktop'

vi.mock('@/contrib/runtime-loader', () => ({ discoverRuntimePlugins: vi.fn() }))

afterEach(() => { $connection.set(null); $pluginRecords.set({}); vi.resetAllMocks() })

it('stamps the active remote connection on a successful desktop refresh', async () => {
  const sha = 'a'.repeat(40)
  $connection.set({ mode: 'remote', connectionId: 'homelab', baseUrl: 'https://example.test' } as never)
  const install = vi.fn().mockResolvedValue({ ok: true, pluginName: 'tern' })
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { installDesktopPlugin: install } })
  vi.mocked(discoverRuntimePlugins).mockImplementationOnce(async () => {
    $pluginRecords.set({ tern: { id: 'tern', name: 'tern', kind: 'disk', status: 'disabled', packageName: 'tern', packageOrigin: { sha } } })
  })
  expect(await refreshUpdatedDesktopHalf({ installed_repo: 'repo', installed_sha: sha, has_desktop_half: true }, true)).toBe(true)
  expect(install).toHaveBeenCalledWith(expect.objectContaining({ backend: 'homelab' }))
})

it('refuses a remote refresh without a stable backend key', async () => {
  $connection.set(null)
  const install = vi.fn().mockResolvedValue({ ok: true, pluginName: 'tern' })
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { installDesktopPlugin: install } })
  expect(await refreshUpdatedDesktopHalf({ installed_repo: 'repo', installed_sha: 'a'.repeat(40), has_desktop_half: true }, true)).toBe(false)
  expect(install).not.toHaveBeenCalled()
})

it('claims the local package after an explicit local update', async () => {
  vi.mocked(discoverRuntimePlugins).mockImplementationOnce(async () => {
    $pluginRecords.set({ tern: { id: 'tern', name: 'tern', kind: 'disk', status: 'disabled', packageName: 'tern', packageOwner: { kind: 'local', home: '/local' } } })
  })
  const claim = vi.fn().mockResolvedValue({ published: ['tern'], refused: [], conflicts: [] })
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { claimDesktopHalf: claim } })
  expect(await refreshUpdatedDesktopHalf({ has_desktop_half: true }, false, true, undefined, 'tern')).toBe(true)
  expect(claim).toHaveBeenCalledWith({ name: 'tern', owner: 'local' })
})

it('does not treat an empty local claim as successful while a remote tree remains', async () => {
  const claim = vi.fn().mockResolvedValue({ published: [], refused: [], conflicts: [] })
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { claimDesktopHalf: claim } })
  $pluginRecords.set({ tern: { id: 'tern', name: 'tern', kind: 'disk', status: 'disabled', packageName: 'tern', packageOwner: { kind: 'remote', backend: 'other' } } })
  expect(await refreshUpdatedDesktopHalf({ has_desktop_half: true }, false, true, undefined, 'tern')).toBe(false)
})

it('reports a partial local update when the ownership claim is refused', async () => {
  const claim = vi.fn().mockResolvedValue({ published: [], refused: [{ name: 'tern', reason: 'refused' }], conflicts: [] })
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { claimDesktopHalf: claim } })
  expect(await refreshUpdatedDesktopHalf({ has_desktop_half: true }, false, true, undefined, 'tern')).toBe(false)
})

it('does not report success if discovery still shows another owner at the same SHA', async () => {
  const sha = 'b'.repeat(40)
  $connection.set({ mode: 'remote', connectionId: 'homelab' } as never)
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { installDesktopPlugin: vi.fn().mockResolvedValue({ ok: true, pluginName: 'tern' }) } })
  vi.mocked(discoverRuntimePlugins).mockImplementationOnce(async () => {
    $pluginRecords.set({ tern: { id: 'tern', name: 'tern', kind: 'disk', status: 'loaded', packageName: 'tern', packageOrigin: { sha }, packageOwner: { kind: 'remote', backend: 'other', sha } } })
  })
  expect(await refreshUpdatedDesktopHalf({ installed_repo: 'repo', installed_sha: sha, has_desktop_half: true }, true)).toBe(false)
})
