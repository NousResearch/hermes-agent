import { cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ESCAPE_PRIORITY, pushEscapeLayer } from '@/lib/escape-layers'

import { escapeHaltsTurn } from '../escape-halts-turn'
import { markActiveComposer } from '../focus'

import { useComposerEscCancel } from './use-composer-esc-cancel'

function Harness({
  busy,
  dictating = false,
  onCancel,
  onCancelReply,
  pendingReply = false,
  target = 'main'
}: {
  busy: boolean
  dictating?: boolean
  onCancel: () => void
  onCancelReply?: () => void
  pendingReply?: boolean
  target?: string
}) {
  useComposerEscCancel({
    awaitingInput: false,
    busy,
    dictating,
    onCancel,
    onCancelReply,
    pendingReply,
    target
  })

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
    const overlay = window.document.createElement('div')
    overlay.setAttribute('data-overlay-surface', '')
    window.document.body.appendChild(overlay)

    fireEvent.keyDown(window, { key: 'Escape' })

    expect(onCancel).not.toHaveBeenCalled()
  })

  it('cancels a pending quote from the transcript before halting the running turn', () => {
    const onCancel = vi.fn()
    const onCancelReply = vi.fn()
    render(<Harness busy onCancel={onCancel} onCancelReply={onCancelReply} pendingReply />)

    // Clicking into the transcript leaves focus on the document, not the editor.
    fireEvent.keyDown(window, { key: 'Escape' })

    expect(onCancelReply).toHaveBeenCalledTimes(1)
    expect(onCancel).not.toHaveBeenCalled()
  })

  it('leaves Esc to a sheet opened above the chat', () => {
    const onCancel = vi.fn()
    const onCancelReply = vi.fn()
    const closeSheet = vi.fn()
    render(<Harness busy onCancel={onCancel} onCancelReply={onCancelReply} pendingReply />)

    const release = pushEscapeLayer(ESCAPE_PRIORITY.sheet)
    const sheet = (event: globalThis.KeyboardEvent) => {
      if (event.key === 'Escape' && !event.defaultPrevented) {
        event.preventDefault()
        closeSheet()
      }
    }
    window.addEventListener('keydown', sheet)
    fireEvent.keyDown(window, { key: 'Escape' })
    window.removeEventListener('keydown', sheet)
    release()

    expect(closeSheet).toHaveBeenCalledTimes(1)
    expect(onCancelReply).not.toHaveBeenCalled()
    expect(onCancel).not.toHaveBeenCalled()
  })

  it('leaves Esc to a narrow overlay opened above the chat', () => {
    const onCancel = vi.fn()
    const onCancelReply = vi.fn()
    render(<Harness busy onCancel={onCancel} onCancelReply={onCancelReply} pendingReply />)

    const release = pushEscapeLayer(ESCAPE_PRIORITY.narrowOverlay)

    try {
      fireEvent.keyDown(window, { key: 'Escape' })

      expect(onCancelReply).not.toHaveBeenCalled()
      expect(onCancel).not.toHaveBeenCalled()
    } finally {
      release()
    }
  })

  it('only the active composer cancels its own pending quote', () => {
    markActiveComposer('tile:a')
    const mainReply = vi.fn()
    const tileReply = vi.fn()
    render(
      <>
        <Harness busy={false} onCancel={vi.fn()} onCancelReply={mainReply} pendingReply target="main" />
        <Harness busy={false} onCancel={vi.fn()} onCancelReply={tileReply} pendingReply target="tile:a" />
      </>
    )

    fireEvent.keyDown(window, { key: 'Escape' })

    expect(tileReply).toHaveBeenCalledTimes(1)
    expect(mainReply).not.toHaveBeenCalled()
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
