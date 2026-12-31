// @vitest-environment jsdom
import { describe, expect, it, vi } from 'vitest'

import { installImeShortcutReplay } from './ime'
import { comboFromEvent } from './keybinds/combo'

describe('installImeShortcutReplay', () => {
  // The order real macOS + Electron delivers for ⌘K after typing 안녕 on a Korean keyboard.
  const press = (editor: HTMLElement, init: KeyboardEventInit) => {
    editor.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, isComposing: true, ...init }))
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
      const contextMenuEdit = vi.fn()
      vi.stubGlobal('hermesDesktop', { contextMenuEdit })
      press(editor, { code: 'KeyV', key: 'v', metaKey: true })
      vi.runAllTimers()
      expect(contextMenuEdit.mock.calls).toEqual([['paste']])

      // The terminal pastes on the first keydown and cancels it: never paste twice.
      editor.addEventListener('keydown', event => event.preventDefault(), { once: true })
      press(editor, { code: 'KeyV', key: 'v', metaKey: true })
      press(editor, { code: 'KeyZ', key: 'z', metaKey: true })
      press(editor, { code: 'KeyY', key: 'z', metaKey: true }) // QWERTZ
      vi.runAllTimers()
      expect(contextMenuEdit.mock.calls).toEqual([['paste']])
      expect(log.filter(entry => /z$/.test(entry))).toEqual([])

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
      vi.unstubAllGlobals()
      vi.useRealTimers()
    }
  })
})
