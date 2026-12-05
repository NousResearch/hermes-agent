import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $sidebarShowArchived } from '@/store/layout'
import { $projects, restoreProjectGroup } from '@/store/projects'
import type { ProjectInfo } from '@/types/hermes'

import { ArchivedGroups } from './archived-groups'

vi.mock('@/i18n', () => ({
  useI18n: () => ({
    t: { sidebar: { projects: { archivedGroups: 'Archived groups', menuRestoreGroup: 'Restore group from archive' } } }
  })
}))

vi.mock('@/store/layout', () => ({ $sidebarShowArchived: atom(false) }))

vi.mock('@/store/projects', () => ({ $projects: atom<ProjectInfo[]>([]), restoreProjectGroup: vi.fn().mockResolvedValue(undefined) }))

const info = (id: string, archived: boolean) => ({ archived, id, name: id.toUpperCase() }) as ProjectInfo

afterEach(() => {
  cleanup()
  $sidebarShowArchived.set(false)
  $projects.set([])
})

describe('ArchivedGroups', () => {
  it('lists only archived groups, and only while the Archived filter is on', () => {
    $projects.set([info('a', true), info('b', false)])

    const { container } = render(<ArchivedGroups enabled />)

    expect(container.textContent).toBe('')

    $sidebarShowArchived.set(true)
    cleanup()
    render(<ArchivedGroups enabled />)

    expect(screen.getByText('A')).toBeTruthy()
    expect(screen.queryByText('B')).toBeNull()
  })

  it('restores the whole group in one action', () => {
    $sidebarShowArchived.set(true)
    $projects.set([info('a', true)])
    render(<ArchivedGroups enabled />)

    fireEvent.click(screen.getByRole('button', { name: 'Restore group from archive: A' }))

    expect(restoreProjectGroup).toHaveBeenCalledWith('a')
  })
})
