// @vitest-environment jsdom
import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type * as HermesApi from '@/hermes'
import { queryClient } from '@/lib/query-client'
import type { SkillInfo } from '@/types/hermes'

import { SkillDetail } from '../skills/skill-detail'

import type { CatalogEntry } from './catalog-data'
import { CatalogDetail } from './catalog-detail'

const updateSkillsFromHub = vi.fn()
const getSkillHubUpdates = vi.fn()

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<typeof HermesApi>()),
  getSkillContent: async (name: string) => ({ content: `---\nname: ${name}\n---\n\n# body\n`, name, path: '' }),
  getSkillHubUpdates: (profile?: unknown) => getSkillHubUpdates(profile),
  updateSkillsFromHub: (...args: unknown[]) => updateSkillsFromHub(...args)
}))

vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))

const entry = {
  id: 'skills:anatomy',
  name: 'anatomy',
  description: 'd',
  overview: '',
  category: '',
  categoryLabel: '',
  source: 'community',
  author: '',
  identifier: 'anatomy',
  repo: '',
  sha: '',
  subdir: '',
  version: '1.0.0',
  requiresHermes: '',
  tags: [],
  platforms: [],
  requirements: [],
  tools: [],
  hooks: [],
  sourceUrl: null,
  docsUrl: null,
  imageUrl: null,
  updateAvailable: true
} as unknown as CatalogEntry

const skill: SkillInfo = { category: 'x', description: '', enabled: true, name: 'anatomy', provenance: 'hub' }

beforeEach(() => {
  updateSkillsFromHub.mockReset()
  updateSkillsFromHub.mockReturnValue(new Promise(() => {}))
  getSkillHubUpdates.mockResolvedValue({ updates: [{ identifier: 'o/anatomy', name: 'anatomy', source: 'github' }] })
  queryClient.clear()
})

afterEach(cleanup)

it('skill detail page has one real Update button and no inert Update text', async () => {
  const { container } = render(
    <QueryClientProvider client={queryClient}>
      <CatalogDetail
        dialog={false}
        entry={entry}
        kind="skills"
        management={<SkillDetail onArchive={() => {}} onEdit={() => {}} profile="researcher" skill={skill} />}
        related={[]}
      />
    </QueryClientProvider>
  )

  const button = await screen.findByRole('button', { name: /update: anatomy/i })

  // Every element whose own text is "Update" must be (inside) a button — no orange span badge.
  const inert = Array.from(container.querySelectorAll('*')).filter(
    el => el.children.length === 0 && el.textContent?.trim() === 'Update' && !el.closest('button')
  )

  expect(inert).toEqual([])
  expect(screen.getAllByText('Update')).toHaveLength(1)
  expect(container.textContent).toContain('v1.0.0')

  fireEvent.click(button)
  await waitFor(() => expect(updateSkillsFromHub).toHaveBeenCalledWith('researcher', 'anatomy'))
})
