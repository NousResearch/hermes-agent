import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { onResponseAnnotationsOpen } from '@/lib/response-annotations'

import { DirectiveChip } from './directive-text'

afterEach(cleanup)

// The payload DirectiveChip receives after directive segmentation unwraps
// the `@annotation:` token produced by formatResponseAnnotations.
const SAMPLE_PAYLOAD = JSON.stringify({
  type: 'response-annotations',
  version: 1,
  label: '2 annotations',
  annotations: [
    { id: 'feedback-1', text: 'Launch checklist', comment: 'Verify rollback steps.' },
    { id: 'feedback-2', text: 'Second passage', comment: '' }
  ]
})

describe('saved annotation chip interaction', () => {
  it('opens a sent annotation preview via a registered plugin without activating the containing message editor or fallback', () => {
    const edit = vi.fn()
    const prepareEdit = vi.fn()
    const preview = vi.fn()
    const unsubscribe = onResponseAnnotationsOpen(preview)

    try {
      render(
        <div onClick={edit} onPointerDown={prepareEdit}>
          <DirectiveChip id={SAMPLE_PAYLOAD} label="2 annotations" type="annotation" />
        </div>
      )
      const chip = screen.getByRole('button', { name: '2 annotations' })
      fireEvent.pointerDown(chip)
      fireEvent.click(chip)
      expect(preview).toHaveBeenCalledWith(expect.objectContaining({ editable: false, value: SAMPLE_PAYLOAD }))
      expect(screen.queryByRole('dialog')).toBeNull()
      expect(prepareEdit).not.toHaveBeenCalled()
      expect(edit).not.toHaveBeenCalled()
    } finally {
      unsubscribe()
    }
  })

  it.each([false, true])(
    'renders a readable built-in fallback preview for saved chips (nested=%s) when no plugin listener is registered',
    nested => {
      const edit = vi.fn()
      const prepareEdit = vi.fn()
      const parentKeyDown = vi.fn()
      const parentMouseDown = vi.fn()
      const parentDoubleClick = vi.fn()

      render(
        <div
          onClick={edit}
          onDoubleClick={parentDoubleClick}
          onKeyDown={parentKeyDown}
          onMouseDown={parentMouseDown}
          onPointerDown={prepareEdit}
        >
          <DirectiveChip id={SAMPLE_PAYLOAD} label="2 annotations" nested={nested} type="annotation" />
        </div>
      )

      const chip = screen.getByRole('button', { name: '2 annotations' })
      fireEvent.pointerDown(chip)
      fireEvent.click(chip)

      const dialog = screen.getByRole('dialog', { name: '2 annotations' })
      expect(dialog.textContent).toContain('Launch checklist')
      expect(dialog.textContent).toContain('Verify rollback steps.')
      expect(dialog.textContent).toContain('Second passage')

      // Moving the pointer off the chip into the fallback popover must keep it open.
      fireEvent.pointerLeave(chip)
      expect(screen.getByRole('dialog', { name: '2 annotations' })).toBeTruthy()

      // Pointer, mouse, double-click, and keyboard events inside the portaled fallback
      // must not bubble through the React tree into the message bubble's edit handlers.
      const closeButton = screen.getByRole('button', { name: 'Close' })
      fireEvent.pointerDown(dialog)
      fireEvent.mouseDown(dialog)
      fireEvent.click(dialog)
      fireEvent.doubleClick(dialog)
      fireEvent.keyDown(closeButton, { key: 'Enter' })
      fireEvent.keyDown(closeButton, { key: ' ' })
      expect(prepareEdit).not.toHaveBeenCalled()
      expect(parentMouseDown).not.toHaveBeenCalled()
      expect(edit).not.toHaveBeenCalled()
      expect(parentDoubleClick).not.toHaveBeenCalled()
      expect(parentKeyDown).not.toHaveBeenCalled()

      // Escape closes the fallback and restores focus to the opener chip.
      fireEvent.keyDown(dialog, { key: 'Escape' })
      expect(screen.queryByRole('dialog')).toBeNull()
      expect(chip.ownerDocument.activeElement).toBe(chip)

      // Reopening works via keyboard (`nested` span role="button") or button click, and a second click toggles closed.
      if (nested) {
        fireEvent.keyDown(chip, { key: 'Enter' })
      } else {
        fireEvent.click(chip)
      }

      expect(screen.getByRole('dialog', { name: '2 annotations' })).toBeTruthy()
      fireEvent.click(chip)
      expect(screen.queryByRole('dialog')).toBeNull()
    }
  )

  it('renders a malformed or unsupported-version annotation chip as an inert span instead of a dead button', () => {
    render(<DirectiveChip id='{"type":"response-annotations","version":2}' label="Bad annotation" type="annotation" />)
    expect(screen.queryByRole('button')).toBeNull()
    const label = screen.getByText('Bad annotation')
    expect(label.hasAttribute('data-annotation-label')).toBe(true)
    expect(label.parentElement?.tagName).toBe('SPAN')
  })
})
