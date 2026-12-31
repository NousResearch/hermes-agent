// @vitest-environment jsdom
import { QueryClientProvider, useQuery } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import { queryClient } from '@/lib/query-client'
import type * as HubActions from '@/store/hub-actions'
import type { SkillInfo } from '@/types/hermes'

import type { HubInstall } from '../catalog/skill-catalog-data'

import { SkillDetail } from './skill-detail'
import { skillsQueryKey } from './skills-data'

const setSkillLocked = vi.fn()
const notifyError = vi.fn()
const updateHubSkill = vi.fn()
const uninstallHubSkill = vi.fn()
const confirm = vi.fn()

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getSkillContent: async (name: string, _profile?: unknown, folder = '') => ({
    content: `---\nname: ${name}\n---\n\n# body ${folder}\n`,
    name,
    path: folder
  }),
  setSkillLocked: (name: string, locked: boolean, profile?: unknown) => setSkillLocked(name, locked, profile)
}))

vi.mock('@/store/confirm', () => ({ confirm: (...args: unknown[]) => confirm(...args) }))

vi.mock('@/store/hub-actions', async importOriginal => ({
  ...(await importOriginal<typeof HubActions>()),
  uninstallHubSkill: (...args: unknown[]) => uninstallHubSkill(...args),
  updateHubSkill: (...args: unknown[]) => updateHubSkill(...args)
}))

vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: (...args: unknown[]) => notifyError(...args) }))

const PROFILE = 'researcher'

function seed(skill: SkillInfo) {
  queryClient.setQueryData<SkillInfo[]>(skillsQueryKey(PROFILE), [skill])
}

// Reads the row from the list cache like the real catalog does (a disabled observer:
// optimistic writes and rollbacks re-render it, nothing refetches).
function Harness({ hub, name }: { hub?: HubInstall; name: string }) {
  const { data } = useQuery<SkillInfo[]>({ enabled: false, queryFn: () => [], queryKey: skillsQueryKey(PROFILE) })
  const skill = data?.find(row => row.name === name)

  return skill ? (
    <SkillDetail
      hub={hub}
      onArchive={() => {}}
      onEdit={() => {}}
      profile={PROFILE}
      skill={skill}
    />
  ) : null
}

function renderDetail(name: string, hub?: HubInstall) {
  render(
    <QueryClientProvider client={queryClient}>
      <Harness hub={hub} name={name} />
    </QueryClientProvider>
  )
}

const lockedOf = (name: string) =>
  queryClient.getQueryData<SkillInfo[]>(skillsQueryKey(PROFILE))?.find(row => row.name === name)?.locked

describe('SkillDetail lock control', () => {
  beforeEach(() => {
    setSkillLocked.mockReset()
    notifyError.mockReset()
    queryClient.clear()
  })

  afterEach(() => cleanup())

  it('locks any provenance (bundled here) with the scoped profile', async () => {
    seed({ category: 'x', description: '', enabled: true, locked: false, name: 'arxiv', provenance: 'bundled' })
    setSkillLocked.mockResolvedValue({ locked: true, name: 'arxiv', ok: true })
    renderDetail('arxiv')

    const toggle = screen.getByRole('button', { name: /lock/i })
    expect(toggle.getAttribute('aria-pressed')).toBe('false')
    fireEvent.click(toggle)

    await waitFor(() => expect(setSkillLocked).toHaveBeenCalledWith('arxiv', true, PROFILE))
    await waitFor(() =>
      expect(screen.getByRole('button', { name: /locked/i }).getAttribute('aria-pressed')).toBe('true')
    )
    expect(lockedOf('arxiv')).toBe(true)
  })

  it('rolls the optimistic flip back and reports when the write fails', async () => {
    seed({ category: 'x', description: '', enabled: true, locked: true, name: 'mine', provenance: 'agent' })
    setSkillLocked.mockRejectedValue(new Error('not writable'))
    renderDetail('mine')

    fireEvent.click(screen.getByRole('button', { name: /locked/i }))

    await waitFor(() => expect(setSkillLocked).toHaveBeenCalledWith('mine', false, PROFILE))
    await waitFor(() => expect(notifyError).toHaveBeenCalled())
    expect(lockedOf('mine')).toBe(true)
    expect(screen.getByRole('button', { name: /locked/i }).getAttribute('aria-pressed')).toBe('true')
  })
})

describe('SkillDetail hub actions', () => {
  beforeEach(() => {
    for (const fn of [updateHubSkill, uninstallHubSkill, confirm]) {
      fn.mockReset().mockResolvedValue(undefined)
    }

    queryClient.clear()
  })

  afterEach(() => cleanup())

  const row = (provenance: SkillInfo['provenance']): SkillInfo => ({
    category: 'x',
    description: '',
    enabled: true,
    name: 'anatomy',
    provenance
  })

  it('acts on the recorded name, shows the declared one, and removes only after the confirmation', async () => {
    seed(row('hub'))
    renderDetail('anatomy', { name: 'anatomy-notes', updateIdentifier: 'o/anatomy-notes' })

    fireEvent.click(screen.getByRole('button', { name: 'Update: anatomy' }))
    expect(updateHubSkill).toHaveBeenCalledWith('o/anatomy-notes', 'anatomy-notes', PROFILE)

    confirm.mockResolvedValueOnce(false)
    fireEvent.click(screen.getByRole('button', { name: 'Remove: anatomy' }))
    await waitFor(() => expect(confirm).toHaveBeenCalledWith(expect.objectContaining({ destructive: true })))
    expect(uninstallHubSkill).not.toHaveBeenCalled()

    confirm.mockResolvedValueOnce(true)
    fireEvent.click(screen.getByRole('button', { name: 'Remove: anatomy' }))
    await waitFor(() => expect(uninstallHubSkill).toHaveBeenCalledWith('anatomy-notes', 'anatomy-notes', PROFILE))
  })

  it.each(['bundled', 'agent', 'external', 'hub'] as const)('offers no Update or Remove for a %s skill without a hub record', provenance => {
    seed(row(provenance))
    renderDetail('anatomy')

    expect(screen.queryByRole('button', { name: /^(Update|Remove): / })).toBeNull()
  })

  it("reads the text from the row's own folder, not from whatever has its name", async () => {
    seed({ ...row('hub'), path: '/project/anatomy' })
    renderDetail('anatomy')

    expect(await screen.findByText(/body \/project\/anatomy/)).toBeTruthy()
  })
})
