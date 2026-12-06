import { render, screen } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, describe, expect, it } from 'vitest'

import { DialogPortalContainerContext } from '@/components/ui/dialog-portal-context'

import { ModelPickerPortal } from '../portal-layer'

function Host({ container }: { container: HTMLElement }) {
  const anchorRef = useRef<HTMLButtonElement>(null)

  return (
    <DialogPortalContainerContext.Provider value={container}>
      <button ref={anchorRef} type="button">
        anchor
      </button>
      <ModelPickerPortal anchorRef={anchorRef} layer="filter" open role="dialog" variant="menu">
        <span>portalled filter</span>
      </ModelPickerPortal>
    </DialogPortalContainerContext.Provider>
  )
}

afterEach(() => {
  window.document.body.innerHTML = ''
})

describe('ModelPickerPortal containers', () => {
  it('renders inside a Dialog portal container instead of document.body', () => {
    const container = window.document.createElement('div')

    container.dataset.dialogContent = 'true'
    window.document.body.appendChild(container)

    render(<Host container={container} />)

    const panel = screen.getByRole('dialog')

    expect(panel.parentElement).toBe(container)
    expect(panel.parentElement).not.toBe(window.document.body)
    expect(panel.getAttribute('data-model-picker-portal')).toBe('true')
    expect(panel.getAttribute('style')).toContain('pointer-events: auto')
  })
})
