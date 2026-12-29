// @vitest-environment jsdom
import { renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $projectTree } from '@/store/project-tree'
import { $gatewayState } from '@/store/session'

const refreshProjectTree = vi.hoisted(() => vi.fn(async () => undefined))
const scanAndRecordRepos = vi.hoisted(() => vi.fn(async () => undefined))

vi.mock('@/store/projects', async importOriginal => {
  const actual = await importOriginal<Record<string, unknown>>()

  return {
    ...actual,
    refreshProjectTree,
    scanAndRecordRepos
  }
})

import { useEnsurePaletteProjects } from './index'

describe('useEnsurePaletteProjects', () => {
  beforeEach(() => {
    refreshProjectTree.mockClear()
    scanAndRecordRepos.mockClear()
    $projectTree.set([])
    $gatewayState.set('open')
  })

  afterEach(() => {
    $projectTree.set([])
    $gatewayState.set('closed')
  })

  it('refreshes the project tree and triggers repo discovery when palette opens with an empty tree', async () => {
    renderHook(() => useEnsurePaletteProjects())

    expect(refreshProjectTree).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(scanAndRecordRepos).toHaveBeenCalledTimes(1))
  })

  it('skips tree refresh but still allows one-time repo discovery when projects already exist', () => {
    $projectTree.set([
      { id: 'proj-1', label: 'Manual Workspace', path: '/srv/manual', repos: [], sessionCount: 0 }
    ])

    renderHook(() => useEnsurePaletteProjects())

    expect(refreshProjectTree).not.toHaveBeenCalled()
    expect(scanAndRecordRepos).toHaveBeenCalledTimes(1)
  })

  it('does nothing while the gateway is not open', () => {
    $gatewayState.set('closed')

    renderHook(() => useEnsurePaletteProjects())

    expect(refreshProjectTree).not.toHaveBeenCalled()
    expect(scanAndRecordRepos).not.toHaveBeenCalled()
  })
})
