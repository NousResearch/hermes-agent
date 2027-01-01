// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const { getMessagingPlatforms } = vi.hoisted(() => ({ getMessagingPlatforms: vi.fn() }))

vi.mock('@/api/messaging', () => ({ getMessagingPlatforms }))

import { en } from '@/i18n/en'
import type { GatewayRequest } from '@/store/agent-plugins'
import { $notifications, clearNotifications } from '@/store/notifications'

import { type InstallPlan, runPluginInstall } from './plugin-install-run'

const requestGateway = vi.fn(async (_method: string, _params?: Record<string, unknown>): Promise<unknown> => ({
  plugins: []
}))
const navigate = vi.fn()

const catalog = (...entries: Array<[id: string, key: string]>) => ({
  platforms: entries.map(([id, key]) => ({ env_vars: [{ key }], id }))
})

const plan = (repo: string, profile = 'default'): InstallPlan => ({
  enable: true,
  force: false,
  probe: { agent: true, desktop: false, ok: true, warnings: [] },
  profile,
  remote: false,
  request: { catalogName: 'homeassistant', repo }
})

/** Install `repo` with `missingEnv` still unset, then click the "Set it up" notice it leaves behind. */
async function setItUp(repo: string, missingEnv: string[], profile = 'default'): Promise<void> {
  requestGateway.mockImplementation(async (_method: string, params?: Record<string, unknown>) =>
    params?.action === 'install'
      ? { missing_env: missingEnv, ok: true, plugin_name: 'homeassistant' }
      : { plugins: [] }
  )

  expect(
    await runPluginInstall(plan(repo, profile), {
      copy: en.settings.plugins.installModal,
      navigate,
      onMachine: () => true,
      requestGateway: requestGateway as unknown as GatewayRequest
    })
  ).toEqual({ status: 'done' })

  const notice = $notifications.get().find(note => note.action?.label === 'Set it up')
  expect(notice?.message).toContain(missingEnv[0])

  notice!.action!.onClick()
  await vi.waitFor(() => expect(navigate).toHaveBeenCalled())
}

describe('a notice for a plugin that still needs a key', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    clearNotifications()
  })

  afterEach(() => {
    clearNotifications()
  })

  it('opens the messaging platform panel when a platform in this profile owns the key', async () => {
    getMessagingPlatforms.mockResolvedValue(catalog(['homeassistant', 'HASS_TOKEN']))

    await setItUp('https://github.com/NousResearch/hermes-official-plugins#homeassistant', ['HASS_TOKEN'])

    expect(getMessagingPlatforms).toHaveBeenCalledWith('default')
    expect(navigate).toHaveBeenCalledWith('/connections?tab=messaging&platform=homeassistant&agentProfile=default')
  })

  it('carries the installed agent profile in the messaging link when installing into a non-active profile', async () => {
    getMessagingPlatforms.mockResolvedValue(catalog(['homeassistant', 'HASS_TOKEN']))

    await setItUp('https://github.com/NousResearch/hermes-official-plugins#homeassistant', ['HASS_TOKEN'], 'ops')

    expect(getMessagingPlatforms).toHaveBeenCalledWith('ops')
    expect(navigate).toHaveBeenCalledWith('/connections?tab=messaging&platform=homeassistant&agentProfile=ops')
  })

  it('keeps the tool key card for a key no messaging platform owns', async () => {
    getMessagingPlatforms.mockResolvedValue(catalog(['homeassistant', 'HASS_TOKEN']))

    await setItUp('https://github.com/x/tavily', ['TAVILY_API_KEY'])

    expect(navigate).toHaveBeenCalledWith('/settings?tab=keys&key=TAVILY_API_KEY')
  })

  it('falls back to the keys page when the messaging catalog cannot be read', async () => {
    getMessagingPlatforms.mockRejectedValue(new Error('offline'))

    await setItUp('https://github.com/NousResearch/hermes-official-plugins#homeassistant', ['HASS_TOKEN'])

    expect(navigate).toHaveBeenCalledWith('/settings?tab=keys&key=HASS_TOKEN')
  })

  it('does not navigate when the user switched machines before clicking or while the lookup was in flight', async () => {
    let onMachineNow = true
    const deferred = Promise.withResolvers<ReturnType<typeof catalog>>()
    getMessagingPlatforms.mockImplementation(() => deferred.promise)
    requestGateway.mockImplementation(async (_method: string, params?: Record<string, unknown>) =>
      params?.action === 'install'
        ? { missing_env: ['HASS_TOKEN'], ok: true, plugin_name: 'homeassistant' }
        : { plugins: [] }
    )

    expect(
      await runPluginInstall(plan('https://github.com/NousResearch/hermes-official-plugins#homeassistant'), {
        copy: en.settings.plugins.installModal,
        navigate,
        onMachine: () => onMachineNow,
        requestGateway: requestGateway as unknown as GatewayRequest
      })
    ).toEqual({ status: 'done' })

    const notice = $notifications.get().find(note => note.action?.label === 'Set it up')
    expect(notice).toBeTruthy()

    // Case 1: switched away before clicking -> skips lookup and navigation entirely.
    onMachineNow = false
    notice!.action!.onClick()
    await Promise.resolve()
    expect(getMessagingPlatforms).not.toHaveBeenCalled()
    expect(navigate).not.toHaveBeenCalled()

    // Case 2: switched away while the catalog lookup is in flight -> cancels navigation.
    onMachineNow = true
    notice!.action!.onClick()
    await vi.waitFor(() => expect(getMessagingPlatforms).toHaveBeenCalledTimes(1))
    onMachineNow = false
    deferred.resolve(catalog(['homeassistant', 'HASS_TOKEN']))
    await Promise.resolve()
    await Promise.resolve()
    expect(navigate).not.toHaveBeenCalled()
  })

  it('leaves the click to a host that took the reminder over, even once that host is gone', async () => {
    let open = true
    const onMissingEnv = vi.fn()
    requestGateway.mockImplementation(async (_method: string, params?: Record<string, unknown>) =>
      params?.action === 'install'
        ? { missing_env: ['HASS_TOKEN'], ok: true, plugin_name: 'homeassistant' }
        : { plugins: [] }
    )

    await runPluginInstall(plan('https://github.com/x/example'), {
      copy: en.settings.plugins.installModal,
      navigate,
      onMachine: () => open,
      onMissingEnv,
      requestGateway: requestGateway as unknown as GatewayRequest
    })

    open = false
    await onMissingEnv.mock.calls[0][0].action.onClick()

    expect(navigate).toHaveBeenCalledTimes(1)
    expect(getMessagingPlatforms).not.toHaveBeenCalled()
  })

  it('ignores a late catalog reply after a route change on the same machine', async () => {
    const deferred = Promise.withResolvers<ReturnType<typeof catalog>>()
    const originalHash = window.location.hash
    getMessagingPlatforms.mockReturnValue(deferred.promise)
    requestGateway.mockImplementation(async (_method: string, params?: Record<string, unknown>) =>
      params?.action === 'install'
        ? { missing_env: ['HASS_TOKEN'], ok: true, plugin_name: 'homeassistant' }
        : { plugins: [] }
    )

    try {
      expect(
        await runPluginInstall(plan('https://github.com/x/example'), {
          copy: en.settings.plugins.installModal,
          navigate,
          onMachine: () => true,
          requestGateway: requestGateway as unknown as GatewayRequest
        })
      ).toEqual({ status: 'done' })

      const notice = $notifications.get().find(note => note.action?.label === 'Set it up')
      const click = notice!.action!.onClick()
      await vi.waitFor(() => expect(getMessagingPlatforms).toHaveBeenCalledTimes(1))

      window.location.hash = '#/settings?tab=about'
      deferred.resolve(catalog(['homeassistant', 'HASS_TOKEN']))
      await click

      expect(navigate).not.toHaveBeenCalled()
    } finally {
      window.location.hash = originalHash
    }
  })
})
