// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $browserShortViewport, $virtualKeyboardOpen, installBrowserViewport } from './browser-viewport'

let dispose: (() => void) | undefined
let root: HTMLDivElement
let viewport: EventTarget & { height: number; offsetTop: number; scale: number }
let frames: Map<number, FrameRequestCallback>
let nextFrame: number

const flush = () => {
  const pending = [...frames.values()]
  frames.clear()
  pending.forEach(callback => callback(0))
}

const resize = (height: number, offsetTop = 0, scale = 1) => {
  Object.assign(viewport, { height, offsetTop, scale })
  viewport.dispatchEvent(new Event('resize'))
  viewport.dispatchEvent(new Event('scroll'))
  flush()
}

beforeEach(() => {
  root = document.createElement('div')
  root.id = 'root'
  document.body.append(root)
  document.documentElement.dataset.hermesDesktopHost = 'browser'
  viewport = Object.assign(new EventTarget(), { height: 800, offsetTop: 0, scale: 1 })
  frames = new Map()
  nextFrame = 0
  vi.stubGlobal('innerWidth', 412)
  vi.stubGlobal('innerHeight', 800)
  vi.stubGlobal('visualViewport', viewport)
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
    const id = ++nextFrame
    frames.set(id, callback)

    return id
  })
  vi.stubGlobal('cancelAnimationFrame', (id: number) => frames.delete(id))
})

afterEach(() => {
  dispose?.()
  dispose = undefined
  root.remove()
  document.documentElement.removeAttribute('data-hermes-desktop-host')
  document.documentElement.removeAttribute('data-virtual-keyboard')
  document.documentElement.removeAttribute('data-viewport-short')
  document.documentElement.style.removeProperty('zoom')
  vi.unstubAllGlobals()
})

describe('browser visible viewport', () => {
  it('fits a keyboard and its pan at UI scale, without changing focus, pinch layout, or closed-keyboard layout', () => {
    const editor = document.createElement('textarea')
    editor.value = 'first line\nsecond line'
    root.append(editor)
    editor.focus()
    dispose = installBrowserViewport()
    expect(root.hasAttribute('data-browser-viewport')).toBe(false)

    resize(460, 25)
    expect(root.style.getPropertyValue('--browser-viewport-height')).toBe('460px')
    expect(root.style.getPropertyValue('--browser-viewport-top')).toBe('25px')
    expect(document.activeElement).toBe(editor)
    expect(editor.value).toBe('first line\nsecond line')

    resize(230, 90, 2)
    expect(root.style.getPropertyValue('--browser-viewport-height')).toBe('460px')
    expect(root.style.getPropertyValue('--browser-viewport-top')).toBe('25px')
    // Closing/reopening the keyboard while still pinched changes available
    // space, not the user's zoom. It must not leave the old keyboard inset.
    resize(400, 90, 2)
    expect(root.hasAttribute('data-browser-viewport')).toBe(false)
    resize(230, 90, 2)
    expect(root.style.getPropertyValue('--browser-viewport-height')).toBe('460px')
    expect(root.style.getPropertyValue('--browser-viewport-top')).toBe('0px')

    document.documentElement.style.zoom = '1.25'
    resize(460, 25)
    expect(root.style.getPropertyValue('--browser-viewport-height')).toBe('368px')
    expect(root.style.getPropertyValue('--browser-viewport-top')).toBe('20px')
    editor.blur()
    resize(500, 0)
    expect(document.activeElement).not.toBe(editor)
    expect(root.hasAttribute('data-browser-viewport')).toBe(true)

    // Rotation/layout-resizing browsers already made room for the keyboard.
    vi.stubGlobal('innerHeight', 500)
    window.dispatchEvent(new Event('resize'))
    flush()
    expect(root.hasAttribute('data-browser-viewport')).toBe(false)
    expect(root.style.getPropertyValue('--browser-viewport-height')).toBe('')
    vi.stubGlobal('innerHeight', 800)
    resize(800)
    expect(root.hasAttribute('data-browser-viewport')).toBe(false)
    expect(editor.value).toBe('first line\nsecond line')
  })

  it('leaves a focus-zoomed iOS keyboard to Safari, whose innerHeight is the visible area', () => {
    vi.stubGlobal('innerHeight', 714)
    viewport.height = 714
    dispose = installBrowserViewport()

    // Measured in iOS 26.5 Safari: focusing a 14.3px field zooms 402/359 and
    // Safari scrolls 353px to it; innerHeight follows the visible height.
    vi.stubGlobal('innerHeight', 361)
    resize(361, 353, 402 / 359)
    expect(root.hasAttribute('data-browser-viewport')).toBe(false)

    // Keyboard dismissed while the zoom remains.
    vi.stubGlobal('innerHeight', 638)
    resize(638, 76, 402 / 359)
    expect(root.hasAttribute('data-browser-viewport')).toBe(false)
  })

  it('leaves native/missing-API hosts alone and releases coalesced listeners and layout on teardown', () => {
    document.documentElement.removeAttribute('data-hermes-desktop-host')
    installBrowserViewport()()
    resize(400)
    expect(root.hasAttribute('data-browser-viewport')).toBe(false)
    expect(frames.size).toBe(0)

    document.documentElement.dataset.hermesDesktopHost = 'browser'
    vi.stubGlobal('visualViewport', null)
    installBrowserViewport()()
    expect(root.hasAttribute('data-browser-viewport')).toBe(false)
    vi.stubGlobal('visualViewport', viewport)
    dispose = installBrowserViewport()
    expect(root.hasAttribute('data-browser-viewport')).toBe(true)
    viewport.dispatchEvent(new Event('resize'))
    viewport.dispatchEvent(new Event('scroll'))
    window.dispatchEvent(new Event('resize'))
    expect(frames.size).toBe(1)
    dispose()
    expect(frames.size).toBe(0)
    resize(300)
    window.dispatchEvent(new Event('resize'))
    flush()
    expect(root.hasAttribute('data-browser-viewport')).toBe(false)
    expect(root.style.getPropertyValue('--browser-viewport-top')).toBe('')
    expect(frames.size).toBe(0)
  })

  it('signals virtual keyboard on tall resizes-content phones even above 480px and clears on dismiss while focused (HADESK-368)', () => {
    vi.stubGlobal('navigator', { ...navigator, maxTouchPoints: 5 })
    vi.stubGlobal('innerWidth', 412)
    vi.stubGlobal('innerHeight', 860)
    viewport.height = 860
    const editor = document.createElement('div')
    editor.setAttribute('contenteditable', 'true')
    editor.textContent = 'in-progress draft'
    root.append(editor)

    dispose = installBrowserViewport()
    expect(document.documentElement.getAttribute('data-virtual-keyboard')).toBeNull()
    expect(document.documentElement.hasAttribute('data-viewport-short')).toBe(false)

    editor.focus()
    editor.dispatchEvent(new FocusEvent('focusin', { bubbles: true }))
    flush()
    expect(document.documentElement.getAttribute('data-virtual-keyboard')).toBeNull()

    // Android Chrome/Firefox with interactive-widget=resizes-content shrink innerHeight
    // and visualViewport.height together to 540px (> 30rem / 480px).
    vi.stubGlobal('innerHeight', 540)
    resize(540, 0, 1)
    expect(root.hasAttribute('data-browser-viewport')).toBe(false)
    expect(document.documentElement.getAttribute('data-virtual-keyboard')).toBe('open')
    expect($virtualKeyboardOpen.get()).toBe(true)
    expect(document.documentElement.hasAttribute('data-viewport-short')).toBe(false)
    expect($browserShortViewport.get()).toBe(false)
    expect(editor.textContent).toBe('in-progress draft')

    // Dismissing keyboard via OS hide button restores height even while editor stays focused.
    vi.stubGlobal('innerHeight', 860)
    resize(860, 0, 1)
    expect(document.documentElement.getAttribute('data-virtual-keyboard')).toBeNull()
    expect($virtualKeyboardOpen.get()).toBe(false)
    expect(editor.textContent).toBe('in-progress draft')
  })

  it('recovers the resting height after a rotation with the keyboard up, so raising it again still signals (HADESK-368)', () => {
    vi.stubGlobal('navigator', { ...navigator, maxTouchPoints: 5 })
    vi.stubGlobal('innerWidth', 412)
    vi.stubGlobal('innerHeight', 860)
    viewport.height = 860
    const editor = document.createElement('textarea')
    root.append(editor)
    dispose = installBrowserViewport()
    editor.focus()

    const show = (width: number, height: number) => {
      vi.stubGlobal('innerWidth', width)
      vi.stubGlobal('innerHeight', height)
      resize(height)
    }

    show(412, 540)
    expect(document.documentElement.getAttribute('data-virtual-keyboard')).toBe('open')

    // Landscape and back with the keyboard still up and the editor focused throughout.
    show(860, 200)
    show(412, 540)

    // The OS hide button closes the keyboard without blurring the editor; then it comes back up.
    show(412, 860)
    expect(document.documentElement.getAttribute('data-virtual-keyboard')).toBeNull()
    show(412, 540)
    expect(document.documentElement.getAttribute('data-virtual-keyboard')).toBe('open')
    expect(document.activeElement).toBe(editor)
  })

  it('measures the keyboard drop before the UI scale, so a 175% Webapp still signals a 220px keyboard (HADESK-368)', () => {
    vi.stubGlobal('navigator', { ...navigator, maxTouchPoints: 5 })
    vi.stubGlobal('innerWidth', 412)
    vi.stubGlobal('innerHeight', 860)
    viewport.height = 860
    document.documentElement.style.zoom = '1.75'
    const editor = document.createElement('textarea')
    root.append(editor)
    dispose = installBrowserViewport()
    editor.focus()

    vi.stubGlobal('innerHeight', 640)
    resize(640)
    expect(document.documentElement.getAttribute('data-virtual-keyboard')).toBe('open')

    // A URL-bar-sized drop at the same scale is still not a keyboard.
    vi.stubGlobal('innerHeight', 860)
    resize(860)
    vi.stubGlobal('innerHeight', 770)
    resize(770)
    expect(document.documentElement.getAttribute('data-virtual-keyboard')).toBeNull()
  })

  it('keeps a pinch-zoomed non-touch window shrink from reading as a keyboard (HADESK-368)', () => {
    vi.stubGlobal('navigator', { ...navigator, maxTouchPoints: 0 })
    vi.stubGlobal('innerWidth', 1200)
    vi.stubGlobal('innerHeight', 900)
    viewport.height = 900
    const editor = document.createElement('textarea')
    root.append(editor)
    dispose = installBrowserViewport()

    // A trackpad pinch to 2x halves the visual viewport and leaves the layout viewport alone.
    resize(450, 0, 2)
    editor.focus()
    // Then the window itself gets shorter, still pinched.
    vi.stubGlobal('innerHeight', 650)
    resize(325, 0, 2)
    expect(document.documentElement.getAttribute('data-virtual-keyboard')).toBeNull()
  })

  it('signals short viewport and virtual keyboard on resizes-visual and iOS focus-zoom without triggering on pinch-zoom (HADESK-368)', () => {
    // No touch display yet: a keyboard laid over the layout viewport is enough on its own.
    vi.stubGlobal('navigator', { ...navigator, maxTouchPoints: 0 })
    vi.stubGlobal('innerWidth', 390)
    vi.stubGlobal('innerHeight', 844)
    viewport.height = 844
    const editor = document.createElement('textarea')
    root.append(editor)
    dispose = installBrowserViewport()

    // Pinch-zoom to 2x with keyboard closed: unzoomed height stays 844px.
    resize(422, 100, 2)
    expect(document.documentElement.getAttribute('data-virtual-keyboard')).toBeNull()
    expect(document.documentElement.hasAttribute('data-viewport-short')).toBe(false)

    // Keyboard raises under resizes-visual (innerHeight stays 844, visualViewport drops to 460).
    editor.focus()
    editor.dispatchEvent(new FocusEvent('focusin', { bubbles: true }))
    resize(460, 0, 1)
    expect(root.hasAttribute('data-browser-viewport')).toBe(true)
    expect(document.documentElement.getAttribute('data-virtual-keyboard')).toBe('open')
    expect(document.documentElement.hasAttribute('data-viewport-short')).toBe(true)

    // Focus-zoomed iOS Safari: innerHeight follows viewport.height (361 @ 402/359 zoom -> ~404px unzoomed),
    // so only the touch display lets it count.
    vi.stubGlobal('navigator', { ...navigator, maxTouchPoints: 5 })
    vi.stubGlobal('innerHeight', 361)
    resize(361, 353, 402 / 359)
    expect(root.hasAttribute('data-browser-viewport')).toBe(false)
    expect(document.documentElement.getAttribute('data-virtual-keyboard')).toBe('open')
    expect(document.documentElement.hasAttribute('data-viewport-short')).toBe(true)
  })

  it('ignores URL-bar jitter, non-text focus, desktop window shrink, and orientation rotation (HADESK-368)', () => {
    vi.stubGlobal('innerWidth', 412)
    vi.stubGlobal('innerHeight', 800)
    viewport.height = 800
    const editor = document.createElement('textarea')
    const checkbox = document.createElement('input')
    checkbox.type = 'checkbox'
    root.append(editor, checkbox)
    dispose = installBrowserViewport()

    // URL bar collapses (+56px) then re-appears (-56px): baseline tracks max and never triggers keyboard.
    vi.stubGlobal('innerHeight', 856)
    resize(856)
    vi.stubGlobal('innerHeight', 800)
    resize(800)
    expect(document.documentElement.getAttribute('data-virtual-keyboard')).toBeNull()

    // Non-text input focus never triggers virtual keyboard even if height drops.
    checkbox.focus()
    checkbox.dispatchEvent(new FocusEvent('focusin', { bubbles: true }))
    vi.stubGlobal('innerHeight', 540)
    resize(540)
    expect(document.documentElement.getAttribute('data-virtual-keyboard')).toBeNull()

    // Unfocused desktop vertical window shrink updates baseline so focusing editor later does not false-trigger.
    checkbox.blur()
    vi.stubGlobal('innerWidth', 1200)
    vi.stubGlobal('innerHeight', 1000)
    resize(1000)
    vi.stubGlobal('innerHeight', 650)
    resize(650)
    editor.focus()
    editor.dispatchEvent(new FocusEvent('focusin', { bubbles: true }))
    flush()
    expect(document.documentElement.getAttribute('data-virtual-keyboard')).toBeNull()

    // Non-touch desktop browser resizing vertically even with an auto-focused composer never false-triggers.
    vi.stubGlobal('navigator', { ...navigator, maxTouchPoints: 0 })
    vi.stubGlobal('innerWidth', 1200)
    vi.stubGlobal('innerHeight', 900)
    resize(900)
    editor.focus()
    editor.dispatchEvent(new FocusEvent('focusin', { bubbles: true }))
    flush()
    vi.stubGlobal('innerHeight', 650)
    resize(650)
    expect(document.documentElement.getAttribute('data-virtual-keyboard')).toBeNull()

    // Rotating phone to landscape (844x390) resets baseline and marks short viewport, not virtual keyboard.
    editor.blur()
    vi.stubGlobal('innerWidth', 844)
    vi.stubGlobal('innerHeight', 390)
    resize(390)
    expect(document.documentElement.hasAttribute('data-viewport-short')).toBe(true)
    expect(document.documentElement.getAttribute('data-virtual-keyboard')).toBeNull()

    // Teardown clears attributes and atoms.
    dispose()
    dispose = undefined
    expect(document.documentElement.hasAttribute('data-viewport-short')).toBe(false)
    expect(document.documentElement.getAttribute('data-virtual-keyboard')).toBeNull()
    expect($browserShortViewport.get()).toBe(false)
    expect($virtualKeyboardOpen.get()).toBe(false)
  })
})
