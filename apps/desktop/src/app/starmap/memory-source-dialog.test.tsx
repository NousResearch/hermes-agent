// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { getLearningNode } from '@/hermes'

import { NodeContextMenu, type NodeMenuTarget } from './node-context-menu'

vi.mock('@/app/learning/archive-skill-confirm-dialog', () => ({
  ArchiveSkillConfirmDialog: () => null,
  fireOptimistic: vi.fn()
}))
vi.mock('@/components/chat/code-editor', () => ({ CodeEditor: () => null }))
vi.mock('@/hermes', () => ({
  deleteLearningNode: vi.fn(),
  editLearningNode: vi.fn(),
  getLearningNode: vi.fn()
}))
vi.mock('@/lib/desktop-fs', () => ({ revealDesktopPath: vi.fn(() => Promise.resolve()) }))
vi.mock('@/store/notifications', () => ({ notifyError: vi.fn() }))
vi.mock('@/store/starmap', () => ({ evictStarmapNode: vi.fn(), loadStarmapGraph: vi.fn() }))
vi.mock('../hooks/use-on-profile-switch', () => ({ useOnProfileSwitch: vi.fn() }))
vi.mock('../open-session', () => ({ openSession: vi.fn() }))

const target: NodeMenuTarget = { id: 'memory:memory:0:abc', kind: 'memory', label: 'Office is in Porto', x: 10, y: 10 }

async function openSources() {
  render(
    <MemoryRouter>
      <NodeContextMenu onClose={vi.fn()} onNodeRemoved={vi.fn()} target={target} />
    </MemoryRouter>
  )
  fireEvent.keyDown(await screen.findByRole('menuitem', { name: 'Where this came from…' }), { key: 'Enter' })
}

afterEach(() => {
  cleanup()
  vi.mocked(getLearningNode).mockReset()
})

describe('Where this came from', () => {
  it('lists each recorded source with what is still open-able now', async () => {
    vi.mocked(getLearningNode).mockResolvedValue({
      content: 'Office is in Porto',
      kind: 'memory',
      label: 'Office is in Porto',
      ok: true,
      source: {
        attributed: true,
        history: [
          {
            origin: 'assistant_tool',
            sources: [{ available: false, kind: 'chat', reason: 'deleted', session_id: 'chat-b' }]
          }
        ],
        origin: 'assistant_tool',
        sources: [
          { available: true, kind: 'chat', session_id: 'chat-a', title: 'Office move' },
          { available: false, kind: 'file', path: '/work/lease.txt', reason: 'missing' }
        ]
      }
    })

    await openSources()

    expect(await screen.findByText('Where this memory came from')).toBeTruthy()
    expect((screen.getAllByRole('button', { name: 'Open chat' })[0] as HTMLButtonElement).disabled).toBe(false)
    expect((screen.getByRole('button', { name: 'Show in folder' }) as HTMLButtonElement).disabled).toBe(true)
    expect(screen.getByText('Unavailable: the file is gone')).toBeTruthy()
    expect(screen.getByText('Earlier versions')).toBeTruthy()
    expect(screen.getByText('Unavailable: the chat was deleted')).toBeTruthy()
  })

  it('says a memory with no record has no source instead of guessing one', async () => {
    vi.mocked(getLearningNode).mockResolvedValue({
      content: 'Imported',
      kind: 'memory',
      label: 'Imported',
      ok: true,
      source: { attributed: false }
    })

    await openSources()

    expect(await screen.findByText(/No source was recorded for this memory/)).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Open chat' })).toBeNull()
  })
})
