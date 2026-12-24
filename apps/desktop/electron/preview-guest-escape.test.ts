import { describe, expect, it } from 'vitest'

import { hasClosePreviewFlag, previewGuestInputAction } from './preview-guest-escape'

const MAC = true
const NOT_MAC = false

describe('previewGuestInputAction', () => {
  it('exits fullscreen on Escape only while the host window is fullscreen', () => {
    expect(previewGuestInputAction({ key: 'Escape', type: 'keyDown' }, true, NOT_MAC)).toBe('exit-fullscreen')
    // A pane in normal mode keeps passing Esc through to the page.
    expect(previewGuestInputAction({ key: 'Escape', type: 'keyDown' }, false, NOT_MAC)).toBeNull()
  })

  it('closes the preview on Ctrl+Shift+W regardless of fullscreen state', () => {
    expect(previewGuestInputAction({ control: true, shift: true, key: 'w', type: 'keyDown' }, true, NOT_MAC)).toBe(
      'close-preview'
    )
    expect(previewGuestInputAction({ control: true, shift: true, key: 'w', type: 'keyDown' }, false, NOT_MAC)).toBe(
      'close-preview'
    )
  })

  it('also accepts the Cmd+Shift+W (macOS) form', () => {
    expect(previewGuestInputAction({ meta: true, shift: true, key: 'W', type: 'keyDown' }, true, MAC)).toBe(
      'close-preview'
    )
  })

  // #163609: the guest must accept the host's own `mod+w` close-tab chord.
  it('closes the preview on plain Cmd+W on macOS', () => {
    expect(previewGuestInputAction({ meta: true, key: 'w', type: 'keyDown' }, false, MAC)).toBe('close-preview')
    expect(previewGuestInputAction({ meta: true, key: 'w', type: 'keyDown' }, true, MAC)).toBe('close-preview')
  })

  it('closes the preview on plain Ctrl+W off macOS', () => {
    expect(previewGuestInputAction({ control: true, key: 'w', type: 'keyDown' }, false, NOT_MAC)).toBe('close-preview')
    expect(previewGuestInputAction({ control: true, key: 'W', type: 'keyDown' }, false, NOT_MAC)).toBe('close-preview')
  })

  it('leaves macOS Ctrl+W (word-erase) and off-mac Meta+W for the page', () => {
    expect(previewGuestInputAction({ control: true, key: 'w', type: 'keyDown' }, false, MAC)).toBeNull()
    expect(previewGuestInputAction({ meta: true, key: 'w', type: 'keyDown' }, false, NOT_MAC)).toBeNull()
  })

  it('leaves Alt and Cmd+Ctrl variants of W for the page', () => {
    expect(previewGuestInputAction({ alt: true, key: 'w', type: 'keyDown' }, false, MAC)).toBeNull()
    expect(previewGuestInputAction({ alt: true, meta: true, key: 'w', type: 'keyDown' }, false, MAC)).toBeNull()
    expect(previewGuestInputAction({ alt: true, control: true, key: 'w', type: 'keyDown' }, false, NOT_MAC)).toBeNull()
    expect(previewGuestInputAction({ control: true, meta: true, key: 'w', type: 'keyDown' }, false, MAC)).toBeNull()
    expect(previewGuestInputAction({ control: true, meta: true, key: 'w', type: 'keyDown' }, false, NOT_MAC)).toBeNull()
  })

  it('does not close on an auto-repeating or released Cmd/Ctrl+W', () => {
    expect(
      previewGuestInputAction({ isAutoRepeat: true, meta: true, key: 'w', type: 'keyDown' }, false, MAC)
    ).toBeNull()
    expect(
      previewGuestInputAction({ control: true, isAutoRepeat: true, key: 'w', type: 'keyDown' }, false, NOT_MAC)
    ).toBeNull()
    expect(previewGuestInputAction({ meta: true, key: 'w', type: 'keyUp' }, false, MAC)).toBeNull()
  })

  it('keeps the Shift+W escape-hatch alias on both platforms', () => {
    expect(previewGuestInputAction({ meta: true, shift: true, key: 'W', type: 'keyDown' }, false, MAC)).toBe(
      'close-preview'
    )
    expect(previewGuestInputAction({ control: true, shift: true, key: 'W', type: 'keyDown' }, false, MAC)).toBe(
      'close-preview'
    )
    expect(previewGuestInputAction({ control: true, shift: true, key: 'W', type: 'keyDown' }, false, NOT_MAC)).toBe(
      'close-preview'
    )
  })

  it('leaves every other key for the page', () => {
    expect(previewGuestInputAction({ key: 'a', type: 'keyDown' }, true, NOT_MAC)).toBeNull()
    // Bare W is typing, not closing.
    expect(previewGuestInputAction({ key: 'w', type: 'keyDown' }, true, NOT_MAC)).toBeNull()
    // Other mod chords stay with the page.
    expect(previewGuestInputAction({ control: true, key: 'a', type: 'keyDown' }, true, NOT_MAC)).toBeNull()
    // Shift+W without the modifier is typing, not closing.
    expect(previewGuestInputAction({ shift: true, key: 'W', type: 'keyDown' }, true, NOT_MAC)).toBeNull()
  })

  it('ignores key releases and auto-repeats', () => {
    expect(previewGuestInputAction({ key: 'Escape', type: 'keyUp' }, true, NOT_MAC)).toBeNull()
    expect(previewGuestInputAction({ isAutoRepeat: true, key: 'Escape', type: 'keyDown' }, true, NOT_MAC)).toBeNull()
  })
})

describe('hasClosePreviewFlag', () => {
  it('detects the flag in both forms', () => {
    expect(hasClosePreviewFlag(['Hermes', '--close-preview'])).toBe(true)
    expect(hasClosePreviewFlag(['Hermes', '--close-preview=1'])).toBe(true)
  })

  it('ignores other argv and empty argv', () => {
    expect(hasClosePreviewFlag(['Hermes'])).toBe(false)
    expect(hasClosePreviewFlag(['--close'])).toBe(false)
    expect(hasClosePreviewFlag([])).toBe(false)
  })
})
