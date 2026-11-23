import { expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { $connection } from '@/store/session'

import { runPluginInstall } from './plugin-install-run'

vi.mock('@/store/agent-plugins', () => ({
  installAgentPlugin: vi.fn().mockResolvedValue({ ok: true, pluginName: 'tern', enabled: false, live: { mcpServers: [], skills: [] } }),
  installDesktopPluginHalf: vi.fn(), loadAgentPlugins: vi.fn()
}))
vi.mock('@/contrib/runtime-loader', () => ({ discoverRuntimePlugins: vi.fn() }))

it('claims a local package on explicit installation instead of background reconciliation', async () => {
  const claim = vi.fn().mockResolvedValue({ published: ['/desktop/tern'], refused: [], conflicts: [], unknownOwners: [] })
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { installDesktopPlugin: vi.fn(), claimDesktopHalf: claim, reconcileDesktopPlugins: vi.fn().mockResolvedValue(['/desktop/tern']) } })
  const result = await runPluginInstall({ request: { repo: 'repo' }, probe: { agent: true, desktop: true, agentName: 'tern' }, profile: 'default', enable: false, force: false, remote: false } as never, { copy: en.settings.plugins.installModal, navigate: vi.fn(), requestGateway: vi.fn() } as never)
  expect(result.status).toBe('done')
  expect(claim).toHaveBeenCalledWith({ name: 'tern', owner: 'local' })
})

it('does not claim a remote install succeeded when discovery does not contain the reviewed SHA', async () => {
  $connection.set({ mode: 'remote', connectionId: 'homelab' } as never)
  const install = vi.fn().mockResolvedValue({ ok: true, pluginName: 'tern' })
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { installDesktopPlugin: install } })
  const result = await runPluginInstall({ request: { repo: 'repo' }, probe: { agent: true, desktop: true, agentName: 'tern', sha: 'b'.repeat(40) }, profile: 'default', enable: false, force: false, remote: true } as never, { copy: en.settings.plugins.installModal, navigate: vi.fn(), requestGateway: vi.fn() } as never)
  expect(result.status).toBe('failed')
  $connection.set(null)
})

it('still installs a standalone desktop-only plugin on a remote connection', async () => {
  $connection.set({ mode: 'remote', connectionId: 'homelab' } as never)
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { installDesktopPlugin: vi.fn().mockResolvedValue({ ok: true, pluginName: 'accent' }) } })
  const result = await runPluginInstall({ request: { repo: 'repo' }, probe: { agent: false, desktop: true, sha: 'b'.repeat(40) }, profile: 'default', enable: false, force: false, remote: true } as never, { copy: en.settings.plugins.installModal, navigate: vi.fn(), requestGateway: vi.fn() } as never)
  expect(result.status).toBe('done')
  $connection.set(null)
})

it('stamps the selected backend when installing the remote desktop half', async () => {
  $connection.set({ mode: 'remote', connectionId: 'homelab' } as never)
  const install = vi.fn().mockResolvedValue({ ok: true, pluginName: 'tern' })
  Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { installDesktopPlugin: install } })
  await runPluginInstall({ request: { repo: 'repo' }, probe: { agent: true, desktop: true, agentName: 'tern' }, profile: 'default', enable: false, force: false, remote: true } as never, { copy: en.settings.plugins.installModal, navigate: vi.fn(), requestGateway: vi.fn() } as never)
  expect(install).toHaveBeenCalledWith(expect.objectContaining({ backend: 'homelab' }))
  $connection.set(null)
})
