// @vitest-environment jsdom
import { renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

const closeHud = vi.fn()

vi.mock('@/store/hud', () => ({ closeHud: () => closeHud() }))

import { useHudEscapeDismiss } from './escape-dismiss'

function pressEscape(target: EventTarget = window) {
  target.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'Escape' }))
}

describe('useHudEscapeDismiss', () => {
  beforeEach(() => {
    document.body.innerHTML = ''
    closeHud.mockClear()
  })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('dismisses on an unclaimed Escape', () => {
    renderHook(() => useHudEscapeDismiss())

    pressEscape()

    expect(closeHud).toHaveBeenCalledTimes(1)
  })

  it('stands down when another surface already claimed Escape', () => {
    // The composer's window-level cancel handler registers before the shell
    // (child effects run first) and preventDefaults when it consumes the key.
    const claim = (event: KeyboardEvent) => event.preventDefault()
    window.addEventListener('keydown', claim)
    renderHook(() => useHudEscapeDismiss())

    try {
      pressEscape()
    } finally {
      window.removeEventListener('keydown', claim)
    }

    expect(closeHud).not.toHaveBeenCalled()
  })

  it('lets the focused surface see Escape before deciding', () => {
    renderHook(() => useHudEscapeDismiss())

    const input = document.createElement('div')
    document.body.append(input)
    const seen: string[] = []
    input.addEventListener('keydown', event => {
      seen.push('surface')
      event.preventDefault()
    })
    closeHud.mockImplementation(() => seen.push('dismiss'))

    pressEscape(input)

    expect(seen).toEqual(['surface'])
    expect(closeHud).not.toHaveBeenCalled()
  })

  it('stands down while a popover, menu or dialog is open', () => {
    renderHook(() => useHudEscapeDismiss())
    const dialog = document.createElement('div')
    dialog.setAttribute('role', 'dialog')
    document.body.append(dialog)

    pressEscape()

    expect(closeHud).not.toHaveBeenCalled()
  })

  it('ignores other keys', () => {
    renderHook(() => useHudEscapeDismiss())

    window.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'Enter' }))

    expect(closeHud).not.toHaveBeenCalled()
  })
})
