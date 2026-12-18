import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { HermesHandoffPreview } from '@/global'
import { $sessionStates } from '@/store/session-states'
import { $handoffRequest } from '@/store/worktree-handoff'

const FROM = '/repo/.worktrees/x'
const TO = '/repo'

const changes = Array.from({ length: 12 }, (_, i) => ({ path: `src/file-${i}.ts`, staged: false, status: 'modified' }))

const preview = {
  ahead: 0,
  blockers: [],
  changes,
  from: { branch: 'feat' }
} as unknown as HermesHandoffPreview

let previewOverride: HermesHandoffPreview | null = null

const handoff = vi.fn(async () => ({ branch: 'feat', moved: 12, ok: true, recoveryRef: 'r', to: TO }))
const worktreeList = vi.fn(async () => [{ branch: 'feat', isMain: false, path: FROM }])

vi.mock('@/lib/desktop-git', () => ({
  desktopGit: () => ({ handoff, handoffPreview: async () => previewOverride ?? preview, worktreeList })
}))
vi.mock('@/store/notifications', () => ({ notify: () => undefined }))
vi.mock('@/store/projects', () => ({ refreshWorktrees: () => undefined }))

const { WorktreeHandoffDialog } = await import('./worktree-handoff-dialog')

const moveButton = () => screen.getByRole('button', { name: 'Move work' })

async function openDialog() {
  $handoffRequest.set({ cwd: FROM, from: FROM, to: TO })
  render(<WorktreeHandoffDialog />)
  await screen.findByTestId('handoff-preview')
}

afterEach(() => {
  cleanup()
  act(() => {
    $handoffRequest.set(null)
    $sessionStates.set({})
  })
  previewOverride = null
  handoff.mockClear()
  worktreeList.mockClear()
})

describe('WorktreeHandoffDialog', () => {
  it('lists every file that moves', async () => {
    await openDialog()

    for (const change of changes) {
      expect(screen.getByText(change.path)).toBeTruthy()
    }
  })

  it('blocks Move once a chat starts working in a checkout while the preview is open', async () => {
    await openDialog()
    expect(moveButton()).toHaveProperty('disabled', false)

    act(() => $sessionStates.set({ rt: { busy: true, cwd: TO } as never }))

    await waitFor(() => expect(moveButton()).toHaveProperty('disabled', true))
    expect(screen.getByTestId('handoff-blockers').textContent).toContain('still working')
  })

  it('a hand-off still running in another window is named as such, not as a Git lock', async () => {
    previewOverride = { ...preview, blockers: [{ code: 'handoff-running' }] } as HermesHandoffPreview
    await openDialog()

    const text = (await screen.findByTestId('handoff-blockers')).textContent ?? ''
    expect(text).toContain('Another Hermes window is still moving work in this repository')
    expect(text).not.toContain('index.lock')
    expect(moveButton()).toHaveProperty('disabled', true)
  })

  it('re-checks for a working chat when Move is confirmed', async () => {
    await openDialog()

    // A turn starts in another window between render and the move.
    worktreeList.mockImplementationOnce(async () => {
      $sessionStates.set({ rt: { busy: true, cwd: FROM } as never })

      return [{ branch: 'feat', isMain: false, path: FROM }]
    })
    fireEvent.click(moveButton())

    await screen.findByTestId('handoff-blockers')
    expect(handoff).not.toHaveBeenCalled()
  })
})
