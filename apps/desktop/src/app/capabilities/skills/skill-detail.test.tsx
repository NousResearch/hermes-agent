// @vitest-environment jsdom
import { QueryClientProvider, useQuery } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import { queryClient } from '@/lib/query-client'
import type * as HubActions from '@/store/hub-actions'
import type { SkillInfo } from '@/types/hermes'

import { SkillDetail } from './skill-detail'
import { skillsQueryKey } from './skills-data'

const setSkillLocked = vi.fn()
const notifyError = vi.fn()
const getSkillHubUpdates = vi.fn()
const updateHubSkill = vi.fn()
const uninstallHubSkill = vi.fn()
const confirm = vi.fn()

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getSkillContent: async (name: string) => ({ content: `---\nname: ${name}\n---\n\n# body\n`, name, path: '' }),
  getSkillHubUpdates: (profile?: unknown) => getSkillHubUpdates(profile),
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
function Harness({ name, updateAvailable }: { name: string; updateAvailable?: boolean }) {
  const { data } = useQuery<SkillInfo[]>({ enabled: false, queryFn: () => [], queryKey: skillsQueryKey(PROFILE) })
  const skill = data?.find(row => row.name === name)

  return skill ? (
    <SkillDetail
      onArchive={() => {}}
      onEdit={() => {}}
      profile={PROFILE}
      skill={skill}
      updateAvailable={updateAvailable}
    />
  ) : null
}

function renderDetail(name: string, updateAvailable?: boolean) {
  render(
    <QueryClientProvider client={queryClient}>
      <Harness name={name} updateAvailable={updateAvailable} />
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
    for (const fn of [setSkillLocked, notifyError, getSkillHubUpdates, updateHubSkill, uninstallHubSkill, confirm]) {
      fn.mockReset()
    }

    getSkillHubUpdates.mockResolvedValue({ updates: [] })
    updateHubSkill.mockResolvedValue(undefined)
    uninstallHubSkill.mockResolvedValue(undefined)
    queryClient.clear()
  })

  afterEach(() => cleanup())

  const hubSkill = (name = 'anatomy'): SkillInfo => ({
    category: 'x',
    description: '',
    enabled: true,
    name,
    provenance: 'hub'
  })

  it('offers a real Update button for a hub skill with an update, scoped to that skill', async () => {
    getSkillHubUpdates.mockResolvedValue({ updates: [{ identifier: 'o/anatomy', name: 'anatomy', source: 'github' }] })
    seed(hubSkill())
    renderDetail('anatomy')

    const update = await screen.findByRole('button', { name: /update: anatomy/i })
    fireEvent.click(update)

    expect(updateHubSkill).toHaveBeenCalledWith('anatomy', PROFILE)
  })

  it('hides Update when upstream has no newer version or the update is for another skill', async () => {
    getSkillHubUpdates.mockResolvedValue({ updates: [{ identifier: 'o/other', name: 'other', source: 'github' }] })
    seed(hubSkill())
    renderDetail('anatomy')

    await waitFor(() => expect(getSkillHubUpdates).toHaveBeenCalled())
    expect(screen.queryByRole('button', { name: /update/i })).toBeNull()
  })

  it('reports a failed update', async () => {
    getSkillHubUpdates.mockResolvedValue({ updates: [{ identifier: 'o/anatomy', name: 'anatomy', source: 'github' }] })
    updateHubSkill.mockRejectedValue(new Error('scan blocked'))
    seed(hubSkill())
    renderDetail('anatomy')

    fireEvent.click(await screen.findByRole('button', { name: /update: anatomy/i }))
    await waitFor(() => expect(notifyError).toHaveBeenCalled())
  })

  it('confirms before uninstalling a hub skill, then uninstalls it by name', async () => {
    confirm.mockResolvedValue(true)
    seed(hubSkill())
    renderDetail('anatomy')

    fireEvent.click(screen.getByRole('button', { name: /remove: anatomy/i }))

    await waitFor(() => expect(uninstallHubSkill).toHaveBeenCalled())
    expect(confirm).toHaveBeenCalledWith(expect.objectContaining({ destructive: true }))
    expect(uninstallHubSkill.mock.calls[0]?.[1]).toBe('anatomy')
    expect(uninstallHubSkill.mock.calls[0]?.[2]).toBe(PROFILE)
    // The removed skill leaves the list cache immediately.
    await waitFor(() =>
      expect(queryClient.getQueryData<SkillInfo[]>(skillsQueryKey(PROFILE))?.some(r => r.name === 'anatomy')).toBe(
        false
      )
    )
  })

  it('does nothing when the uninstall confirmation is declined', async () => {
    confirm.mockResolvedValue(false)
    seed(hubSkill())
    renderDetail('anatomy')

    fireEvent.click(screen.getByRole('button', { name: /remove: anatomy/i }))

    await waitFor(() => expect(confirm).toHaveBeenCalled())
    expect(uninstallHubSkill).not.toHaveBeenCalled()
  })

  it.each(['bundled', 'agent', 'external'] as const)('offers no hub Update/Remove for %s skills', async provenance => {
    seed({ ...hubSkill('mine'), provenance })
    renderDetail('mine')

    await screen.findByRole('button', { name: /lock/i })
    expect(getSkillHubUpdates).not.toHaveBeenCalled()
    expect(screen.queryByRole('button', { name: /remove: mine/i })).toBeNull()
    expect(screen.queryByRole('button', { name: /update: mine/i })).toBeNull()
  })

  it('reuses the catalog update verdict without re-fetching /api/skills/hub/updates', async () => {
    seed(hubSkill())
    renderDetail('anatomy', true)

    const update = await screen.findByRole('button', { name: /update: anatomy/i })
    expect(getSkillHubUpdates).not.toHaveBeenCalled()
    fireEvent.click(update)
    expect(updateHubSkill).toHaveBeenCalledWith('anatomy', PROFILE)
  })

  it('never offers Update on a revoked hub skill while keeping Remove available', async () => {
    getSkillHubUpdates.mockResolvedValue({ updates: [{ identifier: 'o/anatomy', name: 'anatomy', source: 'github' }] })
    seed({ ...hubSkill(), revoked: 'Revoked security notice' })
    renderDetail('anatomy', true)

    await screen.findByRole('button', { name: /remove: anatomy/i })
    expect(getSkillHubUpdates).not.toHaveBeenCalled()
    expect(screen.queryByRole('button', { name: /update: anatomy/i })).toBeNull()
  })

  it('surfaces the security scan toast when an update is blocked by the scan gate', async () => {
    const { HubInstallBlockedError } = await import('@/store/hub-actions')
    const { notify } = await import('@/store/notifications')
    vi.mocked(notify).mockClear()
    updateHubSkill.mockRejectedValue(
      new HubInstallBlockedError('acme/anatomy', 2, true, 'Not installed: 2 high-risk pattern(s)', 'Scan: anatomy')
    )
    seed(hubSkill())
    renderDetail('anatomy', true)

    fireEvent.click(await screen.findByRole('button', { name: /update: anatomy/i }))

    await waitFor(() =>
      expect(notify).toHaveBeenCalledWith(
        expect.objectContaining({
          action: expect.objectContaining({ label: expect.any(String) }),
          detail: 'Scan: anatomy',
          kind: 'error'
        })
      )
    )
    expect(notifyError).not.toHaveBeenCalled()
  })
})
