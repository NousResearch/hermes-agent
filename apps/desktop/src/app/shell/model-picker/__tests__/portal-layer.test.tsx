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

  it('converts anchor, panel, viewport, and dialog probe offsets to layout pixels under Webapp CSS zoom', () => {
    window.document.documentElement.style.setProperty('--browser-ui-scale', '1.25')
    const prevClientWidth = Object.getOwnPropertyDescriptor(window.document.documentElement, 'clientWidth')
    const prevClientHeight = Object.getOwnPropertyDescriptor(window.document.documentElement, 'clientHeight')
    const origGetRect = window.HTMLElement.prototype.getBoundingClientRect

    try {
      Object.defineProperty(window.document.documentElement, 'clientWidth', { configurable: true, value: 1200 })
      Object.defineProperty(window.document.documentElement, 'clientHeight', { configurable: true, value: 800 })

      const container = window.document.createElement('div')
      container.dataset.dialogContent = 'true'
      window.document.body.appendChild(container)

      // Anchor at zoomed (500..600, 200..240) -> layout (400..480, 160..192);
      // panel zoomed 250x150 -> layout 200x120; container fixed-origin probe at zoomed (250, 125) -> layout (200, 100).
      window.HTMLElement.prototype.getBoundingClientRect = function getBoundingClientRect() {
        if (this.tagName === 'BUTTON') {
          return new DOMRect(500, 200, 100, 40)
        }

        if (this.getAttribute('data-model-picker-portal') === 'true') {
          return new DOMRect(0, 0, 250, 150)
        }

        if (this.tagName === 'SPAN' && this.style.position === 'fixed') {
          return new DOMRect(250, 125, 0, 0)
        }

        return origGetRect.call(this)
      }

      render(<Host container={container} />)

      const panel = screen.getByRole('dialog')
      // Desired layout position: left=400, top=192+6=198; minus container origin (200, 100) -> (200px, 98px).
      expect(panel.style.left).toBe('200px')
      expect(panel.style.top).toBe('98px')
    } finally {
      window.HTMLElement.prototype.getBoundingClientRect = origGetRect
      window.document.documentElement.style.removeProperty('--browser-ui-scale')

      if (prevClientWidth) {
        Object.defineProperty(window.document.documentElement, 'clientWidth', prevClientWidth)
      } else {
        Reflect.deleteProperty(window.document.documentElement, 'clientWidth')
      }

      if (prevClientHeight) {
        Object.defineProperty(window.document.documentElement, 'clientHeight', prevClientHeight)
      } else {
        Reflect.deleteProperty(window.document.documentElement, 'clientHeight')
      }
    }
  })
})
