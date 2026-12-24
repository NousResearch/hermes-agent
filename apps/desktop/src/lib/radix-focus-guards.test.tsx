import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { FocusGuards } from './radix-focus-guards'

afterEach(() => {
  cleanup()

  for (const node of globalThis.document.querySelectorAll('span[data-radix-focus-guard]')) {
    node.remove()
  }
})

describe('radix-focus-guards', () => {
  it('adopts a pre-mounted leading guard and toggles tabIndex without adding/removing body.firstElementChild', () => {
    const pre = globalThis.document.createElement('span')
    pre.setAttribute('data-radix-focus-guard', '')
    pre.tabIndex = -1
    pre.setAttribute('aria-hidden', 'true')
    globalThis.document.body.insertAdjacentElement('afterbegin', pre)

    const { unmount } = render(
      <FocusGuards>
        <div>content</div>
      </FocusGuards>
    )

    expect(globalThis.document.body.firstElementChild).toBe(pre)
    expect(pre.tabIndex).toBe(0)
    expect(pre.getAttribute('aria-hidden')).toBeNull()

    const end = globalThis.document.body.lastElementChild as HTMLSpanElement
    expect(end).not.toBe(pre)
    expect(end.hasAttribute('data-radix-focus-guard')).toBe(true)
    expect(end.tabIndex).toBe(0)

    unmount()

    expect(globalThis.document.body.firstElementChild).toBe(pre)
    expect(pre.tabIndex).toBe(-1)
    expect(pre.getAttribute('aria-hidden')).toBe('true')
    // Trailing guard is detached when last child so the next portal lands before it without mid-body removal.
    expect(end.isConnected).toBe(false)
    expect(end.tabIndex).toBe(-1)
  })

  it('keeps guards active until the last overlapping consumer unmounts', () => {
    const first = render(<FocusGuards />)
    const second = render(<FocusGuards />)
    const start = globalThis.document.body.firstElementChild as HTMLSpanElement

    expect(start.tabIndex).toBe(0)
    first.unmount()
    expect(start.tabIndex).toBe(0)
    second.unmount()
    expect(start.tabIndex).toBe(-1)
  })

  it('moves a stranded trailing focus guard back to body.lastElementChild on the next mount', () => {
    const first = render(<FocusGuards />)
    const end = globalThis.document.body.lastElementChild as HTMLSpanElement
    expect(end.hasAttribute('data-radix-focus-guard')).toBe(true)

    const toast = globalThis.document.createElement('div')
    toast.id = 'persistent-toast'
    globalThis.document.body.append(toast)

    // Unmount leaves the guard connected before the persistent toast.
    first.unmount()
    expect(globalThis.document.body.lastElementChild).toBe(toast)
    expect(end.isConnected).toBe(true)

    // Next mount appends a popover and re-activates guards: trailing guard must move to end of body.
    const popover = globalThis.document.createElement('div')
    popover.id = 'next-popover'
    globalThis.document.body.append(popover)
    const second = render(<FocusGuards />)
    expect(globalThis.document.body.lastElementChild).toBe(end)

    second.unmount()
    expect(end.isConnected).toBe(false)
    toast.remove()
    popover.remove()
  })
})
