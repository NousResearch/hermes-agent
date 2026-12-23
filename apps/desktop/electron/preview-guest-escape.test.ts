import { EventEmitter } from 'node:events'

import { describe, expect, it, vi } from 'vitest'

import {
  attachPreviewGuestEscapeHatch,
  hasClosePreviewFlag,
  type PreviewGuestContentsLike,
  type PreviewGuestInput,
  previewGuestInputAction,
  type PreviewGuestWindowLike,
  trackPreviewHostWindow
} from './preview-guest-escape'

function createFakeWindow(initialFullscreen = false) {
  const emitter = new EventEmitter()
  let fullscreen = initialFullscreen
  const setFullScreenCalls: boolean[] = []

  const win: PreviewGuestWindowLike & {
    emit(event: string, ...args: unknown[]): boolean
    setFullScreenCalls: boolean[]
    setNativeFullscreen(next: boolean): void
  } = {
    emit: (event, ...args) => emitter.emit(event, ...args),
    isDestroyed: () => false,
    isFullScreen: () => fullscreen,
    on: (event, listener) => emitter.on(event, listener),
    setFullScreen(flag) {
      setFullScreenCalls.push(flag)
      fullscreen = flag
    },
    setFullScreenCalls,
    setNativeFullscreen(next) {
      fullscreen = next
    }
  }

  return win
}

function createFakeGuest() {
  const emitter = new EventEmitter()
  const executedScripts: Array<{ code: string; userGesture?: boolean }> = []

  const guest: PreviewGuestContentsLike & {
    emit(event: string, ...args: unknown[]): boolean
    executedScripts: Array<{ code: string; userGesture?: boolean }>
  } = {
    emit: (event, ...args) => emitter.emit(event, ...args),
    executeJavaScript(code, userGesture) {
      executedScripts.push({ code, userGesture })

      return Promise.resolve(undefined)
    },
    executedScripts,
    isDestroyed: () => false,
    on: emitter.on.bind(emitter)
  }

  return guest
}

async function flushMicrotasks(): Promise<void> {
  await Promise.resolve()
  await Promise.resolve()
}

describe('previewGuestInputAction', () => {
  it('exits host fullscreen on Escape when a guest entered HTML fullscreen from a normal window', () => {
    expect(
      previewGuestInputAction(
        { key: 'Escape', type: 'keyDown' },
        { guestHtmlFullscreen: true, preserveHostFullscreen: false }
      )
    ).toBe('exit-host-fullscreen')
  })

  it('exits only HTML fullscreen on Escape when the host window was already in native fullscreen', () => {
    expect(
      previewGuestInputAction(
        { key: 'Escape', type: 'keyDown' },
        { guestHtmlFullscreen: true, preserveHostFullscreen: true }
      )
    ).toBe('exit-html-fullscreen')
  })

  it('passes Escape through to the page when no guest holds HTML fullscreen', () => {
    expect(
      previewGuestInputAction(
        { key: 'Escape', type: 'keyDown' },
        { guestHtmlFullscreen: false, preserveHostFullscreen: false }
      )
    ).toBeNull()
    expect(
      previewGuestInputAction(
        { key: 'Escape', type: 'keyDown' },
        { guestHtmlFullscreen: false, preserveHostFullscreen: true }
      )
    ).toBeNull()
  })

  it('closes the preview on Ctrl+Shift+W regardless of fullscreen state', () => {
    expect(
      previewGuestInputAction(
        { control: true, shift: true, key: 'w', type: 'keyDown' },
        { guestHtmlFullscreen: true, preserveHostFullscreen: true }
      )
    ).toBe('close-preview')
    expect(
      previewGuestInputAction(
        { control: true, shift: true, key: 'w', type: 'keyDown' },
        { guestHtmlFullscreen: false, preserveHostFullscreen: false }
      )
    ).toBe('close-preview')
  })

  it('also accepts the Cmd+Shift+W (macOS) form', () => {
    expect(
      previewGuestInputAction(
        { meta: true, shift: true, key: 'W', type: 'keyDown' },
        { guestHtmlFullscreen: true, preserveHostFullscreen: false }
      )
    ).toBe('close-preview')
  })

  it('leaves every other key for the page', () => {
    const active = { guestHtmlFullscreen: true, preserveHostFullscreen: false }

    expect(previewGuestInputAction({ key: 'a', type: 'keyDown' }, active)).toBeNull()
    // Bare W / Ctrl+W without Shift is not the close chord.
    expect(previewGuestInputAction({ control: true, key: 'w', type: 'keyDown' }, active)).toBeNull()
    // Shift+W without the modifier is typing, not closing.
    expect(previewGuestInputAction({ shift: true, key: 'W', type: 'keyDown' }, active)).toBeNull()
  })

  it('ignores key releases and auto-repeats', () => {
    const active = { guestHtmlFullscreen: true, preserveHostFullscreen: false }

    expect(previewGuestInputAction({ key: 'Escape', type: 'keyUp' }, active)).toBeNull()
    expect(previewGuestInputAction({ isAutoRepeat: true, key: 'Escape', type: 'keyDown' }, active)).toBeNull()
  })
})

describe('attachPreviewGuestEscapeHatch', () => {
  it('passes Escape through and keeps native fullscreen when no guest video is fullscreen', () => {
    const win = createFakeWindow(true)
    const guest = createFakeGuest()
    const onClosePreview = vi.fn()

    trackPreviewHostWindow(win)
    attachPreviewGuestEscapeHatch(guest, () => win, onClosePreview)

    const preventDefault = vi.fn()
    guest.emit('before-input-event', { preventDefault }, { key: 'Escape', type: 'keyDown' } satisfies PreviewGuestInput)

    expect(preventDefault).not.toHaveBeenCalled()
    expect(win.setFullScreenCalls).toEqual([])
    expect(guest.executedScripts).toEqual([])
    expect(win.isFullScreen()).toBe(true)
  })

  it('keeps native fullscreen when Escape exits a fullscreen guest video (#170453)', async () => {
    const win = createFakeWindow(true)
    const guest = createFakeGuest()

    trackPreviewHostWindow(win)
    attachPreviewGuestEscapeHatch(guest, () => win, vi.fn())

    win.emit('enter-html-full-screen')

    const preventDefault = vi.fn()
    guest.emit('before-input-event', { preventDefault }, { key: 'Escape', type: 'keyDown' } satisfies PreviewGuestInput)

    expect(preventDefault).toHaveBeenCalledTimes(1)
    expect(win.setFullScreenCalls).toEqual([])
    expect(guest.executedScripts).toHaveLength(1)
    expect(guest.executedScripts[0]?.userGesture).toBe(true)
    expect(guest.executedScripts[0]?.code).toContain('exitFullscreen')

    // Simulate Electron's embedder `leave-html-full-screen` followed
    // synchronously by `guest->SetHtmlApiFullscreen(false)` dropping native fullscreen.
    win.emit('leave-html-full-screen')
    win.setNativeFullscreen(false)
    await flushMicrotasks()

    expect(win.setFullScreenCalls).toEqual([true])
    expect(win.isFullScreen()).toBe(true)
  })

  it('restores native fullscreen when the video player exit button drops it (#170453)', async () => {
    const win = createFakeWindow(true)
    const guest = createFakeGuest()

    trackPreviewHostWindow(win)
    attachPreviewGuestEscapeHatch(guest, () => win, vi.fn())

    win.emit('enter-html-full-screen')
    win.emit('leave-html-full-screen')
    win.setNativeFullscreen(false)
    await flushMicrotasks()

    expect(win.setFullScreenCalls).toEqual([true])
    expect(win.isFullScreen()).toBe(true)
  })

  it('exits host fullscreen on Escape when a guest fullscreened a normal window (#97213)', async () => {
    const win = createFakeWindow(false)
    const guest = createFakeGuest()

    trackPreviewHostWindow(win)
    attachPreviewGuestEscapeHatch(guest, () => win, vi.fn())

    // Simulate synchronous `SetFullScreen(true)` -> `enter-full-screen` -> `enter-html-full-screen`.
    win.setNativeFullscreen(true)
    win.emit('enter-full-screen')
    win.emit('enter-html-full-screen')
    await flushMicrotasks()

    const preventDefault = vi.fn()
    guest.emit('before-input-event', { preventDefault }, { key: 'Escape', type: 'keyDown' } satisfies PreviewGuestInput)

    expect(preventDefault).toHaveBeenCalledTimes(1)
    expect(win.setFullScreenCalls).toEqual([false])
    expect(win.isFullScreen()).toBe(false)

    // Leaving HTML fullscreen afterwards must NOT re-enter host fullscreen.
    win.emit('leave-html-full-screen')
    await flushMicrotasks()
    expect(win.setFullScreenCalls).toEqual([false])
  })

  it('does not re-enter fullscreen if the user explicitly leaves native fullscreen via OS chrome', async () => {
    const win = createFakeWindow(true)
    const guest = createFakeGuest()

    trackPreviewHostWindow(win)
    attachPreviewGuestEscapeHatch(guest, () => win, vi.fn())

    win.emit('enter-html-full-screen')
    // User presses Ctrl+Cmd+F or clicks macOS green button while video is fullscreen.
    win.emit('will-leave-full-screen')
    await flushMicrotasks()

    win.setNativeFullscreen(false)
    win.emit('leave-html-full-screen')
    win.emit('leave-full-screen')
    await flushMicrotasks()

    expect(win.setFullScreenCalls).toEqual([])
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
