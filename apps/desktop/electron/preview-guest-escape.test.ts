import { EventEmitter } from 'node:events'

import { describe, expect, it, vi } from 'vitest'

import {
  guestHoldsScreen,
  handBackScreen,
  hasClosePreviewFlag,
  previewGuestInputAction,
  trackGuestFullscreen
} from './preview-guest-escape'
import { FOCUS_GRACE_MS } from './window-accelerator'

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

  // #105498: a plain chord landing as the owning window gains focus belongs to
  // the app that just closed — the same grace the host's own ⌘W applies.
  it('swallows plain Cmd/Ctrl+W within FOCUS_GRACE_MS of the owner gaining focus', () => {
    expect(previewGuestInputAction({ meta: true, key: 'w', type: 'keyDown' }, false, MAC, 0)).toBe('swallow')
    expect(previewGuestInputAction({ control: true, key: 'w', type: 'keyDown' }, false, NOT_MAC, 199)).toBe('swallow')
    expect(previewGuestInputAction({ control: true, key: 'w', type: 'keyDown' }, false, NOT_MAC, FOCUS_GRACE_MS)).toBe(
      'close-preview'
    )
    // No focus timestamp (default) is outside any grace period.
    expect(previewGuestInputAction({ meta: true, key: 'w', type: 'keyDown' }, false, MAC)).toBe('close-preview')
  })

  it('never grace-swallows the Shift+W escape hatch or Escape', () => {
    expect(previewGuestInputAction({ meta: true, shift: true, key: 'W', type: 'keyDown' }, true, MAC, 0)).toBe(
      'close-preview'
    )
    expect(previewGuestInputAction({ control: true, shift: true, key: 'W', type: 'keyDown' }, false, NOT_MAC, 0)).toBe(
      'close-preview'
    )
    expect(previewGuestInputAction({ key: 'Escape', type: 'keyDown' }, true, NOT_MAC, 0)).toBe('exit-fullscreen')
  })

  it('does not claim a non-W chord inside the grace period', () => {
    expect(previewGuestInputAction({ control: true, key: 'a', type: 'keyDown' }, false, NOT_MAC, 0)).toBeNull()
  })

  // Russian layout: Ctrl+W arrives as key 'ц', code 'KeyW'. Mirrors the
  // renderer's comboFromEvent fallback, which a guest's keys never reach.
  it('closes on a non-Latin layout via the physical KeyW code', () => {
    expect(previewGuestInputAction({ control: true, code: 'KeyW', key: 'ц', type: 'keyDown' }, false, NOT_MAC)).toBe(
      'close-preview'
    )
    expect(previewGuestInputAction({ meta: true, code: 'KeyW', key: 'ц', type: 'keyDown' }, false, MAC)).toBe(
      'close-preview'
    )
    expect(
      previewGuestInputAction({ control: true, code: 'KeyW', key: 'Ц', shift: true, type: 'keyDown' }, false, NOT_MAC)
    ).toBe('close-preview')
  })

  it('keeps Latin layouts on the typed character, not the physical key', () => {
    // AZERTY's KeyW types 'z'; Dvorak's KeyW types ',' and its W sits on KeyComma.
    expect(
      previewGuestInputAction({ control: true, code: 'KeyW', key: 'z', type: 'keyDown' }, false, NOT_MAC)
    ).toBeNull()
    expect(
      previewGuestInputAction({ control: true, code: 'KeyW', key: ',', type: 'keyDown' }, false, NOT_MAC)
    ).toBeNull()
    expect(previewGuestInputAction({ control: true, code: 'KeyZ', key: 'w', type: 'keyDown' }, false, NOT_MAC)).toBe(
      'close-preview'
    )
  })

  it('ignores the physical KeyW during IME composition', () => {
    expect(
      previewGuestInputAction(
        { control: true, code: 'KeyW', isComposing: true, key: 'ц', type: 'keyDown' },
        false,
        NOT_MAC
      )
    ).toBeNull()
    expect(
      previewGuestInputAction({ control: true, code: 'KeyW', key: 'Process', type: 'keyDown' }, false, NOT_MAC)
    ).toBeNull()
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

  // Plain F11 is the Windows/Linux fullscreen convention; a guest that holds
  // the screen must still be able to hand it back to the host window.
  it('toggles fullscreen on plain F11 off macOS', () => {
    expect(previewGuestInputAction({ key: 'F11', type: 'keyDown' }, false, NOT_MAC)).toBe('toggle-fullscreen')
    expect(previewGuestInputAction({ key: 'F11', type: 'keyDown' }, true, NOT_MAC)).toBe('toggle-fullscreen')
  })

  it('swallows an auto-repeating F11 and leaves its release alone', () => {
    expect(previewGuestInputAction({ isAutoRepeat: true, key: 'F11', type: 'keyDown' }, false, NOT_MAC)).toBe('swallow')
    expect(previewGuestInputAction({ key: 'F11', type: 'keyUp' }, false, NOT_MAC)).toBeNull()
  })

  it('leaves modified F11 and every F11 on macOS for the page', () => {
    expect(previewGuestInputAction({ control: true, key: 'F11', type: 'keyDown' }, false, NOT_MAC)).toBeNull()
    expect(previewGuestInputAction({ alt: true, key: 'F11', type: 'keyDown' }, false, NOT_MAC)).toBeNull()
    expect(previewGuestInputAction({ shift: true, key: 'F11', type: 'keyDown' }, false, NOT_MAC)).toBeNull()
    expect(previewGuestInputAction({ meta: true, key: 'F11', type: 'keyDown' }, false, NOT_MAC)).toBeNull()
    expect(previewGuestInputAction({ key: 'F11', type: 'keyDown' }, false, MAC)).toBeNull()
  })

  // The host renderer can own F11 too (a saved keybind, keybind recording, or
  // the focused integrated terminal). The guest holds focus, so the keydown
  // must be forwarded to that owner; its auto-repeats are swallowed so a held
  // key cannot run the action twice — but a fullscreen window still exits on
  // plain F11, because the escape hatch outranks every binding.
  it('forwards a host-claimed F11 to the owner and swallows its repeats', () => {
    expect(previewGuestInputAction({ key: 'F11', type: 'keyDown' }, false, NOT_MAC, 0, true)).toBe('forward-f11')
    expect(previewGuestInputAction({ isAutoRepeat: true, key: 'F11', type: 'keyDown' }, false, NOT_MAC, 0, true)).toBe(
      'swallow'
    )
    expect(previewGuestInputAction({ key: 'F11', type: 'keyUp' }, false, NOT_MAC, 0, true)).toBeNull()
  })

  it('keeps plain F11 as the fullscreen exit while the window is fullscreen', () => {
    expect(previewGuestInputAction({ key: 'F11', type: 'keyDown' }, true, NOT_MAC, 0, true)).toBe('toggle-fullscreen')
  })
})

describe('a guest and its window in fullscreen', () => {
  const turn = () => new Promise(resolve => setImmediate(resolve))

  /** A window and one page in it, with Electron's own order of events. */
  const rig = (fullscreen: boolean) => {
    let on = fullscreen

    const win = Object.assign(new EventEmitter(), {
      isDestroyed: () => false,
      isFullScreen: () => on,
      setFullScreen(next: boolean) {
        if (on !== next) {
          on = next
          win.emit(next ? 'enter-full-screen' : 'leave-full-screen')
        }
      }
    })

    const scripts: string[] = []

    const guest = Object.assign(new EventEmitter(), {
      executeJavaScript: async (code: string) => void scripts.push(code),
      isDestroyed: () => false
    })

    trackGuestFullscreen(guest, win)

    return {
      enterVideo: () => (win.setFullScreen(true), guest.emit('enter-html-full-screen'), turn()),
      guest,
      /** With another page open, Electron takes the window along. */
      leaveVideo: () => (win.setFullScreen(false), guest.emit('leave-html-full-screen'), turn().then(turn)),
      scripts,
      win
    }
  }

  it('leaves the window in the fullscreen the user had set before the video (#170453)', async () => {
    const { enterVideo, leaveVideo, win } = rig(true)

    await enterVideo()
    await leaveVideo()

    expect(win.isFullScreen()).toBe(true)
  })

  it('takes back only the video on Escape in such a window, and passes Escape on without one', async () => {
    const { enterVideo, leaveVideo, scripts, win } = rig(true)

    expect(guestHoldsScreen(win)).toBe(false)
    await enterVideo()
    expect(guestHoldsScreen(win)).toBe(true)

    handBackScreen(win)
    expect(scripts).toHaveLength(1)
    expect(win.isFullScreen()).toBe(true)

    await leaveVideo()
    expect(guestHoldsScreen(win)).toBe(false)
    expect(win.isFullScreen()).toBe(true)
  })

  it('takes the window back too when the guest had put it there (#97213)', async () => {
    const { enterVideo, leaveVideo, win } = rig(false)

    await enterVideo()
    handBackScreen(win)
    expect(win.isFullScreen()).toBe(false)

    await leaveVideo()
    expect(win.isFullScreen()).toBe(false)
  })

  it('takes the window back from a page that will not let go', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout'] })

    try {
      const { enterVideo, win } = rig(true)

      await enterVideo()
      handBackScreen(win)
      vi.runAllTimers()

      expect(win.isFullScreen()).toBe(false)
    } finally {
      vi.useRealTimers()
    }
  })

  it('does not end a second video for the one that Escape ended before', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout'] })

    try {
      const { enterVideo, leaveVideo, win } = rig(true)

      await enterVideo()
      handBackScreen(win)
      await leaveVideo()
      await enterVideo()
      vi.runAllTimers()

      expect(win.isFullScreen()).toBe(true)
    } finally {
      vi.useRealTimers()
    }
  })

  it('does not undo the user leaving fullscreen during a video', async () => {
    const { enterVideo, leaveVideo, win } = rig(true)

    await enterVideo()
    win.emit('will-leave-full-screen')
    win.setFullScreen(false)
    await turn()
    await leaveVideo()

    expect(win.isFullScreen()).toBe(false)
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
