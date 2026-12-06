// @vitest-environment jsdom
import type { KeyboardEvent } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { moveRowFocus } from './portal-sidebar'

function keyEvent(target: HTMLElement, root: HTMLElement, key = 'ArrowDown') {
  return {
    currentTarget: root,
    key,
    preventDefault: vi.fn(),
    target
  } as unknown as KeyboardEvent<HTMLElement>
}

afterEach(() => {
  window.document.body.replaceChildren()
})

describe('HADESK-436 row keyboard walk', () => {
  it('skips rows inside hidden and inert collapsing disclosures', () => {
    const root = window.document.createElement('div')
    const target = window.document.createElement('button')
    const inertRow = window.document.createElement('button')
    const hiddenRow = window.document.createElement('button')
    const next = window.document.createElement('button')

    for (const row of [target, inertRow, hiddenRow, next]) {
      row.dataset.slot = 'row-button'
      row.type = 'button'
    }

    const motionRoot = window.document.createElement('div')
    motionRoot.setAttribute('data-portal-motion', '')
    const inert = window.document.createElement('div')
    inert.setAttribute('data-portal-disclosure', '')
    inert.setAttribute('inert', '')
    inert.append(inertRow)
    const hidden = window.document.createElement('div')
    hidden.hidden = true
    hidden.append(hiddenRow)
    motionRoot.append(inert)
    root.append(target, motionRoot, hidden, next)
    window.document.body.append(root)
    target.focus()

    const event = keyEvent(target, root)

    moveRowFocus(event)

    expect(event.preventDefault).toHaveBeenCalled()
    expect(window.document.activeElement).toBe(next)
  })
})
