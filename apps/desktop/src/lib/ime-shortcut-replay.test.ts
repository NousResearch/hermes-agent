// @vitest-environment jsdom
import { describe, expect, it, vi } from 'vitest'

import { installImeShortcutReplay } from './ime'
import { comboFromEvent } from './keybinds/combo'

describe('installImeShortcutReplay', () => {
  // The order real macOS + Electron delivers for ⌘K after typing 안녕 on a Korean keyboard.
  const press = (editor: HTMLElement, init: KeyboardEventInit) => {
    editor.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, isComposing: true, ...init }))
    editor.dispatchEvent(new CompositionEvent('compositionend', { bubbles: true, data: '녕' }))
  }

  it('runs a ⌘ shortcut once, after the syllable is committed, and leaves other keys to the IME', () => {
    vi.useFakeTimers()
    const editor = document.body.appendChild(document.createElement('textarea'))
    editor.focus()
    const log: string[] = []

    const record = (event: Event) =>
      log.push(event instanceof KeyboardEvent ? (comboFromEvent(event) ?? 'ignored') : event.type)

    const uninstall = installImeShortcutReplay()
    window.addEventListener('keydown', record)
    window.addEventListener('compositionend', record)

    try {
      press(editor, { code: 'KeyK', key: 'k', metaKey: true })
      vi.runAllTimers()
      expect(log).toEqual(['ignored', 'compositionend', expect.stringMatching(/k$/)])

      log.length = 0
      press(editor, { code: 'Enter', key: 'Enter', metaKey: true })
      press(editor, { code: 'KeyS', key: 'ㄴ' })
      vi.runAllTimers()
      expect(log).toEqual(['ignored', 'compositionend', 'ignored', 'compositionend'])
    } finally {
      uninstall()
      window.removeEventListener('keydown', record)
      window.removeEventListener('compositionend', record)
      editor.remove()
      vi.useRealTimers()
    }
  })
})
