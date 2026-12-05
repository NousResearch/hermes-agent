import { cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { escapeHaltsTurn } from '../escape-halts-turn'

import { useComposerEscCancel } from './use-composer-esc-cancel'

function Harness({ busy, dictating = false, onCancel }: { busy: boolean; dictating?: boolean; onCancel: () => void }) {
  useComposerEscCancel({ awaitingInput: false, busy, dictating, onCancel, target: 'main' })

  return null
}

afterEach(() => {
  cleanup()
  document.body.innerHTML = ''
})

describe('useComposerEscCancel', () => {
  it('cancels the turn on Esc while busy with chat focus', () => {
    const onCancel = vi.fn()
    render(<Harness busy onCancel={onCancel} />)

    fireEvent.keyDown(window, { key: 'Escape' })

    expect(onCancel).toHaveBeenCalledTimes(1)
  })

  it('does not cancel on Esc when the turn is not busy', () => {
    const onCancel = vi.fn()
    render(<Harness busy={false} onCancel={onCancel} />)

    fireEvent.keyDown(window, { key: 'Escape' })

    expect(onCancel).not.toHaveBeenCalled()
  })

  it('does not cancel the turn while a dictation owns Escape', () => {
    const onCancel = vi.fn()
    render(<Harness busy dictating onCancel={onCancel} />)

    fireEvent.keyDown(window, { key: 'Escape' })

    expect(onCancel).not.toHaveBeenCalled()
  })

  it('does not cancel on Esc while an overlay surface covers the chat', () => {
    const onCancel = vi.fn()
    render(<Harness busy onCancel={onCancel} />)

    // OverlayView stamps `data-overlay-surface` on its root — the same signal
    // the type-to-focus path uses to stand down while an overlay is open.
    const overlay = document.createElement('div')
    overlay.setAttribute('data-overlay-surface', '')
    document.body.appendChild(overlay)

    fireEvent.keyDown(window, { key: 'Escape' })

    expect(onCancel).not.toHaveBeenCalled()
  })
})

describe('escapeHaltsTurn', () => {
  it('halts only a busy, unparked turn with no dictation owning Escape', () => {
    expect(escapeHaltsTurn(false, true, 'idle')).toBe(true)
    expect(escapeHaltsTurn(false, true, 'recording')).toBe(false)
    expect(escapeHaltsTurn(false, true, 'transcribing')).toBe(false)
    expect(escapeHaltsTurn(true, true, 'idle')).toBe(false)
    expect(escapeHaltsTurn(false, false, 'idle')).toBe(false)
  })
})
