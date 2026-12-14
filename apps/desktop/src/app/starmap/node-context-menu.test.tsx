import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { muteLearningNode } from '@/hermes'
import { notify } from '@/store/notifications'

import { NodeContextMenu, type NodeMenuTarget } from './node-context-menu'

vi.mock('@/app/learning/archive-skill-confirm-dialog', () => ({
  ArchiveSkillConfirmDialog: () => null,
  fireOptimistic: vi.fn()
}))
vi.mock('@/components/chat/code-editor', () => ({ CodeEditor: () => null }))
vi.mock('@/hermes', () => ({
  deleteLearningNode: vi.fn(),
  editLearningNode: vi.fn(),
  getLearningNode: vi.fn(),
  muteLearningNode: vi.fn(async (_id: string, muted: boolean) => ({ message: '', muted, ok: true }))
}))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))
vi.mock('@/store/starmap', () => ({
  $starmapGraph: { get: () => ({ memoryProvider: 'honcho' }) },
  evictStarmapNode: vi.fn(),
  loadStarmapGraph: vi.fn()
}))
vi.mock('../hooks/use-on-profile-switch', () => ({ useOnProfileSwitch: vi.fn() }))

const target: NodeMenuTarget = { id: 'memory-1', kind: 'memory', label: 'Test memory', x: 1000, y: 750 }

afterEach(cleanup)

describe('NodeContextMenu', () => {
  it('keeps the destructive row functional through the shared menu', async () => {
    const onClose = vi.fn()

    render(<NodeContextMenu onClose={onClose} onNodeRemoved={vi.fn()} target={target} />)

    const row = await screen.findByRole('menuitem', { name: 'Delete memory' })

    // Radix selects on pointer-up (or Enter); the confirm dialog must replace the menu.
    fireEvent.keyDown(row, { key: 'Enter' })

    expect(await screen.findByText('Delete Test memory?')).toBeTruthy()
    expect(screen.queryByRole('menu')).toBeNull()
  })

  it('mutes a memory without deleting it and names what a mute cannot reach', async () => {
    render(<NodeContextMenu onClose={vi.fn()} onNodeRemoved={vi.fn()} target={target} />)

    fireEvent.keyDown(await screen.findByRole('menuitem', { name: 'Mute memory' }), { key: 'Enter' })

    await vi.waitFor(() => expect(notify).toHaveBeenCalled())
    expect(muteLearningNode).toHaveBeenCalledWith('memory-1', true)
    const toast = vi.mocked(notify).mock.calls[0][0]
    expect(toast.title).toBe('Memory muted')
    expect(toast.message).toContain('chats already open keep what they loaded')
    expect(toast.message).toContain('honcho')
  })

  it('offers unmute for a muted memory', async () => {
    render(<NodeContextMenu onClose={vi.fn()} onNodeRemoved={vi.fn()} target={{ ...target, muted: true }} />)

    fireEvent.keyDown(await screen.findByRole('menuitem', { name: 'Unmute memory' }), { key: 'Enter' })

    await vi.waitFor(() => expect(muteLearningNode).toHaveBeenCalledWith('memory-1', false))
  })
})
