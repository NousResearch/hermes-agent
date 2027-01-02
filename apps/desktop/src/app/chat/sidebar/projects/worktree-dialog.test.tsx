import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $projectTree, $worktreeDialog } from '@/store/projects'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { WorktreeDialog } from './worktree-dialog'

stubResizeObserver()
stubMenuDomApis()

beforeEach(() => {
  ;(window as { hermesDesktop?: unknown }).hermesDesktop = { git: { baseBranchList: vi.fn(async () => []) } }
  const auto = { isAuto: true, repos: [], sessionCount: 1 }
  $projectTree.set([
    { ...auto, id: '/work/docs', label: 'docs', path: '/work/docs' },
    { ...auto, id: '/work/site', label: 'site', path: '/work/site' },
    { ...auto, id: '/work/retired', inArchivedProject: true, label: 'retired', path: '/work/retired' }
  ])
})

afterEach(() => {
  cleanup()
  $worktreeDialog.set(null)
  $projectTree.set([])
  delete (window as { hermesDesktop?: unknown }).hermesDesktop
})

const openPicker = async (repoPath: string, label: string) => {
  $worktreeDialog.set({ repoPath })
  render(<WorktreeDialog />)
  fireEvent.click(await screen.findByText(label))

  return (await screen.findAllByRole('option')).map(option => option.textContent)
}

it('leaves the folder of an archived project out of the project picker', async () => {
  const options = await openPicker('/work/docs', 'docs')

  expect(options).toEqual(['docs', 'site'])
})

it('keeps the archived folder, and its name, while the dialog targets it', async () => {
  const options = await openPicker('/work/retired/.worktrees/my-branch', 'retired')

  expect(options).toEqual(['docs', 'site', 'retired'])
})
