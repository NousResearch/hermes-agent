// @vitest-environment jsdom
import type * as ReactQuery from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import { $portalAgentAvatars, $portalAgentPhotos, setPortalAgentAvatar } from '@/store/portal-agent-avatar'
import type * as AvatarSync from '@/store/portal-agent-avatar-sync'
import type * as ShellVariant from '@/store/shell-variant'
import type { ProfileInfo } from '@/types/hermes'

import { AgentGeneralSettings } from './settings-general'

// jsdom has no layout: the one-row / start-aligned-wrap geometry is asserted in real Chromium by
// e2e/core/webapp-agent-artwork-row.spec.ts. This file covers the artwork controls themselves.

const TEST_PHOTO =
  'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=='

const PROFILE: ProfileInfo = {
  has_env: false,
  is_default: true,
  model: null,
  name: 'default',
  path: '/tmp/default',
  provider: null,
  skill_count: 0
}

vi.mock('@tanstack/react-query', async importOriginal => ({
  ...(await importOriginal<typeof ReactQuery>()),
  useQuery: () => ({ data: { profiles: [PROFILE] }, isError: false, isPending: false })
}))

vi.mock('@/store/shell-variant', async importOriginal => ({
  ...(await importOriginal<typeof ShellVariant>()),
  usePortalShell: () => true
}))

vi.mock('@/store/portal-agent-avatar-sync', async importOriginal => ({
  ...(await importOriginal<typeof AvatarSync>()),
  persistPortalAgentAppearance: vi.fn(async (_owner, patch: AvatarSync.PortalAgentAppearancePatch) => {
    setPortalAgentAvatar('default', patch, 'local')
  }),
  syncProfileAvatarFromGateway: vi.fn(async () => undefined)
}))

afterEach(() => {
  cleanup()
  $portalAgentAvatars.set({})
  $portalAgentPhotos.set({})
  vi.clearAllMocks()
})

function renderGeneralSettings() {
  return render(
    <MemoryRouter initialEntries={['/settings?agentProfile=default&panel=settings&tab=agent:general']}>
      <AgentGeneralSettings
        onProfileRenamed={vi.fn(async () => undefined)}
        owner={{ connectionId: 'local', profile: 'default' }}
      />
    </MemoryRouter>
  )
}

it('renders the preview orb with Choose artwork, Upload photo, and conditional Remove photo', () => {
  const { container } = renderGeneralSettings()
  const actions = container.querySelector<HTMLElement>('.agent-avatar-setting .agent-avatar-setting-actions')!

  expect(actions.querySelector('[data-slot="agent-orb"]')).not.toBeNull()
  expect(screen.getByRole('button', { name: 'Choose artwork' })).toBeTruthy()
  expect(screen.getByRole('button', { name: 'Upload photo' })).toBeTruthy()
  expect(screen.queryByRole('button', { name: 'Remove photo' })).toBeNull()

  fireEvent.click(screen.getByRole('button', { name: 'Choose artwork' }))
  expect(screen.getByRole('button', { name: 'Done' })).toBeTruthy()
  expect(container.querySelector('[data-slot="agent-orb-picker"]')).not.toBeNull()

  act(() => {
    setPortalAgentAvatar('default', { image: TEST_PHOTO }, 'local')
  })
  expect(screen.getByRole('button', { name: 'Remove photo' })).toBeTruthy()
})
