// @vitest-environment jsdom
import type * as ReactQuery from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { $portalAgentAvatars, $portalAgentPhotos, setPortalAgentAvatar } from '@/store/portal-agent-avatar'
import type * as AvatarSync from '@/store/portal-agent-avatar-sync'
import type * as ShellVariant from '@/store/shell-variant'
import type { ProfileInfo } from '@/types/hermes'

import { AgentGeneralSettings } from './settings-general'

const COMPANION_ICON =
  'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=='

const PROFILE: ProfileInfo = {
  has_env: false,
  is_default: false,
  model: null,
  name: 'scout',
  path: '/tmp/scout',
  provider: null,
  skill_count: 0
}

const { persist, request } = vi.hoisted(() => ({
  persist: vi.fn(),
  request: vi.fn()
}))

vi.mock('@tanstack/react-query', async importOriginal => {
  const actual = await importOriginal<typeof ReactQuery>()
  const React = await import('react')

  // Agent profiles come back at once; the companion gallery is fetched for real through the mocked
  // gateway, so the test drives the same request the backend answers.
  return {
    ...actual,
    useQuery: (options: { queryFn: () => Promise<unknown>; queryKey: readonly unknown[] }) => {
      const companions = options.queryKey[0] === 'agent-avatar-companions'
      const [data, setData] = React.useState<unknown>(companions ? undefined : { profiles: [PROFILE] })
      const started = React.useRef(false)

      React.useEffect(() => {
        if (companions && !started.current) {
          started.current = true
          void options.queryFn().then(setData)
        }
      }, [options, companions])

      return { data, isError: false, isPending: data === undefined }
    }
  }
})

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<object>()),
  requestGatewayForAgent: request
}))

vi.mock('@/store/shell-variant', async importOriginal => ({
  ...(await importOriginal<typeof ShellVariant>()),
  usePortalShell: () => true
}))

vi.mock('@/store/portal-agent-avatar-sync', async importOriginal => ({
  ...(await importOriginal<typeof AvatarSync>()),
  persistPortalAgentAppearance: persist,
  syncProfileAvatarFromGateway: vi.fn(async () => undefined)
}))

beforeEach(() => {
  // jsdom has no IntersectionObserver: every companion tile is "on screen" at once.
  vi.stubGlobal(
    'IntersectionObserver',
    class {
      constructor(private readonly callback: IntersectionObserverCallback) {}
      disconnect() {}
      observe() {
        this.callback([{ isIntersecting: true } as IntersectionObserverEntry], this as never)
      }
    }
  )
  persist.mockImplementation(async (_owner, patch: AvatarSync.PortalAgentAppearancePatch) => {
    setPortalAgentAvatar('scout', patch, 'local')
  })
  request.mockImplementation(async (_connection: string, _profile: string, method: string) =>
    method === 'companion.gallery'
      ? { active: '', enabled: false, companions: [{ displayName: 'Axolotl', installed: true, slug: 'axolotl' }] }
      : { dataUri: COMPANION_ICON, ok: true }
  )
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  $portalAgentAvatars.set({})
  $portalAgentPhotos.set({})
  vi.clearAllMocks()
})

// The redesign's agent settings lost classic Bot Mode's Companion tab: a companion could not be chosen as an
// agent's picture at all (HADESK-273). It is a photo source again, saved like an uploaded photo.
it('saves a chosen companion as the agent picture through the agent own backend', async () => {
  const { container } = render(
    <MemoryRouter initialEntries={['/settings?agentProfile=scout&panel=settings&tab=agent:general']}>
      <AgentGeneralSettings
        onProfileRenamed={vi.fn(async () => undefined)}
        owner={{ connectionId: 'local', profile: 'scout' }}
      />
    </MemoryRouter>
  )

  fireEvent.click(screen.getByRole('button', { name: en.settings.appearance.companion.chooseTitle }))
  fireEvent.click(await screen.findByRole('button', { name: 'Axolotl' }))

  await waitFor(() =>
    expect(persist).toHaveBeenCalledWith({ connectionId: 'local', profile: 'scout' }, { image: COMPANION_ICON })
  )
  expect(request).toHaveBeenCalledWith('local', 'scout', 'companion.gallery', { profile: 'scout' }, undefined, undefined, {
    spawnPriority: 'foreground'
  })
  // The preview orb now draws the companion, and the gallery closes behind the pick.
  const preview = container.querySelector('.agent-avatar-setting-actions [data-slot="agent-orb"] img')
  expect(preview?.getAttribute('src')).toBe(COMPANION_ICON)
  expect(container.querySelector('[data-slot="agent-companion-avatar-picker"]')).toBeNull()
})

// A companion thumbnail still loading when the user moves on to artwork must not land afterwards and
// overwrite the newer choice (or close the artwork gallery under them).
it('drops a companion pick whose thumbnail arrives after the gallery closed', async () => {
  let deliver: (value: { dataUri: string; ok: boolean }) => void = () => undefined

  request.mockImplementation(async (_connection: string, _profile: string, method: string) =>
    method === 'companion.gallery'
      ? { active: '', enabled: false, companions: [{ displayName: 'Axolotl', installed: true, slug: 'axolotl' }] }
      : new Promise(resolve => {
          deliver = resolve
        })
  )

  const { container } = render(
    <MemoryRouter initialEntries={['/settings?agentProfile=scout&panel=settings&tab=agent:general']}>
      <AgentGeneralSettings
        onProfileRenamed={vi.fn(async () => undefined)}
        owner={{ connectionId: 'local', profile: 'scout' }}
      />
    </MemoryRouter>
  )

  fireEvent.click(screen.getByRole('button', { name: en.settings.appearance.companion.chooseTitle }))
  fireEvent.click(await screen.findByRole('button', { name: 'Axolotl' }))
  fireEvent.click(screen.getByRole('button', { name: 'Choose artwork' }))
  expect(container.querySelector('[data-slot="agent-companion-avatar-picker"]')).toBeNull()

  await act(async () => deliver({ dataUri: COMPANION_ICON, ok: true }))

  expect(persist).not.toHaveBeenCalled()
  // The artwork gallery the user opened is still open.
  expect(screen.getByRole('button', { name: 'Done' })).toBeTruthy()
})

