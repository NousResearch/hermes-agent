import type { MemorySnapshotSide, SessionMemorySnapshotResult } from '@hermes/shared'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { MemorySnapshotSection } from './memory-snapshot-section'

const loaded = (entries: number, fingerprint: string): MemorySnapshotSide => ({
  chars: entries * 40,
  entries,
  fingerprint,
  loaded: 'loaded'
})

const none: MemorySnapshotSide = { chars: 0, entries: 0, fingerprint: null, loaded: 'none' }
const unknown: MemorySnapshotSide = { chars: null, entries: null, fingerprint: null, loaded: 'unknown' }

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('MemorySnapshotSection', () => {
  it('offers a new chat when memory changed after this chat loaded it, and only opens one', () => {
    const snapshot: SessionMemorySnapshotResult = {
      fresh_chat_recommended: true,
      scopes: [
        { chat: loaded(2, 'sha256:a'), current: loaded(3, 'sha256:b'), scope: 'memory', status: 'changed' },
        { chat: none, current: none, scope: 'user', status: 'same' }
      ],
      stale: true,
      state: 'known'
    }

    const onStartFresh = vi.fn()

    render(<MemorySnapshotSection onStartFresh={onStartFresh} state={{ sessionId: 's1', snapshot, status: 'ready' }} />)

    const notes = screen.getByTestId('memory-snapshot-memory')

    expect(notes.textContent).toContain('2 entries')
    expect(notes.textContent).toContain('now 3 entries')
    expect(notes.getAttribute('data-status')).toBe('changed')
    expect(screen.getByTestId('memory-snapshot-user').textContent).toContain('None')

    fireEvent.click(screen.getByRole('button', { name: 'Start a new chat' }))
    expect(onStartFresh).toHaveBeenCalledTimes(1)
    expect(onStartFresh).toHaveBeenCalledWith('s1')
  })

  it('says “not recorded” for a chat with no stored prompt, never “none”, and offers no action', () => {
    const snapshot: SessionMemorySnapshotResult = {
      fresh_chat_recommended: false,
      scopes: [
        { chat: unknown, current: loaded(3, 'sha256:b'), scope: 'memory', status: 'unknown' },
        { chat: unknown, current: none, scope: 'user', status: 'unknown' }
      ],
      stale: false,
      state: 'unknown'
    }

    render(<MemorySnapshotSection onStartFresh={vi.fn()} state={{ sessionId: 's1', snapshot, status: 'ready' }} />)

    expect(screen.getByTestId('memory-snapshot-memory').textContent).toContain('Not recorded')
    expect(screen.getByTestId('memory-snapshot-memory').textContent).not.toContain('None')
    expect(screen.getByText('This chat has not recorded which memory it loaded yet.')).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Start a new chat' })).toBeNull()
  })

  it('renders nothing against an older gateway that lacks the receipt', () => {
    const { container } = render(
      <MemorySnapshotSection onStartFresh={vi.fn()} state={{ sessionId: 's1', snapshot: null, status: 'unsupported' }} />
    )

    expect(container.innerHTML).toBe('')
  })
})
