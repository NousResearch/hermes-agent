import { act, cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { ESCAPE_PRIORITY, isTopEscapeLayer } from '@/lib/escape-layers'
import { $composerInputMax } from '@/store/composer-height'
import { $hudMode } from '@/store/hud'
import { $shellChoice } from '@/store/shell-variant'

import { ComposerHeightHandle } from './composer-height-handle'

const BOXES: Record<string, number> = {
  'composer-dock': 180,
  'composer-rich-input': 44,
  'composer-surface': 140
}

let stageHeight = 800
let frames: FrameRequestCallback[] = []

/** Run the frames queued so far (the grip's coalesced writes and re-measures). */
function flushFrames() {
  act(() => {
    const queued = frames
    frames = []
    queued.forEach(callback => callback(0))
  })
}

function mount({ codingBar = false, poppedOut = false }: { codingBar?: boolean; poppedOut?: boolean } = {}) {
  const onRootPointerDown = vi.fn()

  // Boxes as the app lays them out, stubbed before render so the mount-time measure sees them.
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
    const height = this.hasAttribute('data-chat-surface')
      ? stageHeight
      : this.classList.contains('coding-status-bar') || this.classList.contains('status-drawer-clip')
        ? 30
        : (BOXES[this.getAttribute('data-slot') ?? ''] ?? 0)

    // Every box starts at the card's top in this fixture, which is all the grip's seam reads.
    return { bottom: height, height, top: 0 } as DOMRect
  })

  const view = render(
    <I18nProvider>
      <div data-chat-surface="" onPointerDown={onRootPointerDown}>
        <div data-slot="composer-bounds" />
        <div data-slot="composer-dock">
          <div data-slot="composer-surface">
            <ComposerHeightHandle poppedOut={poppedOut} />
            {codingBar && (
              <div className="status-drawer">
                <div className="status-drawer-clip">
                  <button className="coding-status-bar" type="button" />
                </div>
              </div>
            )}
            <div data-slot="composer-rich-input" />
          </div>
        </div>
      </div>
    </I18nProvider>
  )

  const root = view.container
  const handle = root.querySelector<HTMLElement>("[data-slot='composer-height-handle']")!
  const editor = root.querySelector<HTMLElement>("[data-slot='composer-rich-input']")!
  const surface = root.querySelector<HTMLElement>("[data-slot='composer-surface']")!

  if (handle) {
    handle.setPointerCapture = vi.fn()
    handle.hasPointerCapture = vi.fn(() => true)
    handle.releasePointerCapture = vi.fn()
  }

  return { editor, handle, onRootPointerDown, surface, view }
}

/** Press at y=500, move to `to` and let the frame land. */
function dragTo(handle: HTMLElement, to: number, pointerId = 1) {
  fireEvent.pointerDown(handle, { button: 0, clientY: 500, pointerId })
  fireEvent.pointerMove(handle, { clientY: to, pointerId })
  flushFrames()
}

describe('ComposerHeightHandle', () => {
  beforeEach(() => {
    stageHeight = 800
    frames = []
    $shellChoice.set(true)
    $composerInputMax.set(null)
    vi.spyOn(window, 'requestAnimationFrame').mockImplementation(callback => frames.push(callback))
    vi.spyOn(window, 'cancelAnimationFrame').mockImplementation(() => undefined)
    vi.spyOn(window, 'getComputedStyle').mockImplementation(
      () => ({ fontSize: '16px', lineHeight: '22.4px', maxHeight: '288px', minHeight: '44px' }) as CSSStyleDeclaration
    )
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
    $composerInputMax.set(null)
    $hudMode.set(false)
    $shellChoice.set(null)
    window.localStorage.clear()
  })

  it('mounts only on the redesigned docked card: not in classic, popped out or in the HUD', () => {
    expect(mount().handle).not.toBeNull()
    cleanup()
    expect(mount({ poppedOut: true }).handle).toBeNull()
    cleanup()
    act(() => $hudMode.set(true))
    expect(mount().handle).toBeNull()
    cleanup()
    act(() => $hudMode.set(false))
    $shellChoice.set(false)
    expect(mount().handle).toBeNull()
  })

  it('follows the pointer while dragging, then saves the limit and releases the editor', () => {
    const { editor, handle, onRootPointerDown } = mount()

    dragTo(handle, 400)
    expect(onRootPointerDown).not.toHaveBeenCalled()
    expect(editor.style.maxHeight).toBe('144px')
    expect(editor.style.minHeight).toBe('144px')
    fireEvent.pointerUp(handle, { clientY: 400, pointerId: 1 })

    expect($composerInputMax.get()).toBe(144)
    expect(editor.style.maxHeight).toBe('')
    expect(editor.style.minHeight).toBe('')
  })

  it('writes a burst of moves once, on the next frame, at the last position', () => {
    const { editor, handle } = mount()

    fireEvent.pointerDown(handle, { button: 0, clientY: 500, pointerId: 1 })
    fireEvent.pointerMove(handle, { clientY: 450, pointerId: 1 })
    fireEvent.pointerMove(handle, { clientY: 420, pointerId: 1 })
    fireEvent.pointerMove(handle, { clientY: 400, pointerId: 1 })
    expect(editor.style.maxHeight).toBe('')
    expect(frames).toHaveLength(1)
    flushFrames()
    expect(editor.style.maxHeight).toBe('144px')
  })

  it('belongs to the pointer that pressed it: another pointer neither moves, ends nor saves it', () => {
    const { editor, handle } = mount()

    dragTo(handle, 400)
    fireEvent.pointerDown(handle, { button: 0, clientY: 300, pointerId: 2 })
    fireEvent.pointerMove(handle, { clientY: 100, pointerId: 2 })
    flushFrames()
    expect(editor.style.maxHeight).toBe('144px')

    fireEvent.pointerUp(handle, { clientY: 100, pointerId: 2 })
    fireEvent.pointerCancel(handle, { pointerId: 2 })
    expect($composerInputMax.get()).toBeNull()
    expect(editor.style.maxHeight).toBe('144px')

    fireEvent.pointerUp(handle, { clientY: 400, pointerId: 1 })
    expect($composerInputMax.get()).toBe(144)
  })

  it.each([
    ['a pointercancel', (handle: HTMLElement) => fireEvent.pointerCancel(handle, { pointerId: 1 })],
    ['a lost pointer capture', (handle: HTMLElement) => fireEvent.lostPointerCapture(handle, { pointerId: 1 })],
    ['Escape', () => fireEvent.keyDown(window.document.body, { key: 'Escape' })]
  ])('%s cancels the drag: the editor gets its own inline sizes back and nothing is saved', (_, cancel) => {
    const { editor, handle } = mount()
    editor.style.maxHeight = '70px'

    dragTo(handle, 400)
    expect(editor.style.maxHeight).toBe('144px')
    cancel(handle)

    expect(editor.style.maxHeight).toBe('70px')
    expect(editor.style.minHeight).toBe('')
    expect(handle.hasAttribute('data-dragging')).toBe(false)
    fireEvent.pointerUp(handle, { clientY: 400, pointerId: 1 })
    expect($composerInputMax.get()).toBeNull()
  })

  it('spends Escape on the drag alone', () => {
    const { handle } = mount()
    const underneath = vi.fn()
    window.document.addEventListener('keydown', underneath)

    dragTo(handle, 400)
    // The app's keybinds (Stop, an approval's Deny) yield Escape while a layer above the popover is open.
    expect(isTopEscapeLayer(ESCAPE_PRIORITY.subagentPopover - 1)).toBe(false)
    fireEvent.keyDown(window.document.body, { key: 'Escape' })
    expect(underneath).not.toHaveBeenCalled()
    expect(isTopEscapeLayer(ESCAPE_PRIORITY.subagentPopover - 1)).toBe(true)

    fireEvent.keyDown(window.document.body, { key: 'Escape' })
    expect(underneath).toHaveBeenCalledTimes(1)
    window.document.removeEventListener('keydown', underneath)
  })

  it('saves nothing for a press with jitter, nor for a stray drift down with no limit set', () => {
    const { handle } = mount()

    dragTo(handle, 497)
    fireEvent.pointerUp(handle, { clientY: 497, pointerId: 1 })
    dragTo(handle, 520)
    fireEvent.pointerUp(handle, { clientY: 520, pointerId: 1 })

    expect($composerInputMax.get()).toBeNull()
  })

  it('adjusts a saved limit from the limit itself, shown as soon as the grip is held', () => {
    const { editor, handle } = mount()

    act(() => $composerInputMax.set(288))
    fireEvent.pointerDown(handle, { button: 0, clientY: 500, pointerId: 1 })
    expect(editor.style.maxHeight).toBe('288px')
    fireEvent.pointerMove(handle, { clientY: 520, pointerId: 1 })
    flushFrames()
    fireEvent.pointerUp(handle, { clientY: 520, pointerId: 1 })

    expect($composerInputMax.get()).toBe(268)
  })

  it('never goes below the editor min-height nor above the stage room', () => {
    const { handle } = mount()

    act(() => $composerInputMax.set(200))
    dragTo(handle, 900)
    fireEvent.pointerUp(handle, { clientY: 900, pointerId: 1 })
    expect($composerInputMax.get()).toBe(44)

    // stage 800 - (card 140 - editor 44) - (dock 180 - card 140) = 664
    dragTo(handle, -2000)
    fireEvent.pointerUp(handle, { clientY: -2000, pointerId: 1 })
    expect($composerInputMax.get()).toBe(664)
  })

  it('never offers more than the 2000px the stored preference accepts', () => {
    stageHeight = 5000
    const { handle } = mount()

    expect(handle.getAttribute('aria-valuemax')).toBe('2000')
    dragTo(handle, -5000)
    fireEvent.pointerUp(handle, { clientY: -5000, pointerId: 1 })
    expect($composerInputMax.get()).toBe(2000)
  })

  it('holds a drag to the room the stage has now, not the room it had at the press', () => {
    const { editor, handle } = mount()

    dragTo(handle, -2000)
    expect(editor.style.maxHeight).toBe('664px')
    stageHeight = 600
    fireEvent.pointerMove(handle, { clientY: -2100, pointerId: 1 })
    flushFrames()
    expect(editor.style.maxHeight).toBe('464px')
    fireEvent.pointerUp(handle, { clientY: -2100, pointerId: 1 })
    expect($composerInputMax.get()).toBe(464)
  })

  it('announces the height the editor may take within the range End can reach', () => {
    const { handle } = mount()

    expect(handle.getAttribute('role')).toBe('separator')
    expect(handle.getAttribute('aria-valuenow')).toBe('288')
    expect(handle.getAttribute('aria-valuemin')).toBe('44')
    expect(handle.getAttribute('aria-valuemax')).toBe('664')

    // A split shortens the stage under a saved limit: both values follow what End would set.
    act(() => $composerInputMax.set(600))
    stageHeight = 500
    window.dispatchEvent(new Event('resize'))
    flushFrames()
    expect(handle.getAttribute('aria-valuenow')).toBe('364')
    expect(handle.getAttribute('aria-valuemax')).toBe('364')
  })

  it('steps one editor line with the arrows, goes to the ends with Home/End, resets with Enter or double-click', () => {
    const { handle } = mount()

    fireEvent.keyDown(handle, { key: 'ArrowUp' })
    expect($composerInputMax.get()).toBe(310) // 288 + one 22.4px line
    fireEvent.keyDown(handle, { key: 'ArrowDown' })
    expect($composerInputMax.get()).toBe(288)
    fireEvent.keyDown(handle, { key: 'End' })
    expect($composerInputMax.get()).toBe(664)
    fireEvent.keyDown(handle, { key: 'Home' })
    expect($composerInputMax.get()).toBe(44)
    fireEvent.keyDown(handle, { key: 'Enter' })
    expect($composerInputMax.get()).toBeNull()
    expect(handle.getAttribute('aria-valuenow')).toBe('288')

    act(() => $composerInputMax.set(200))
    fireEvent.doubleClick(handle)
    expect($composerInputMax.get()).toBeNull()
  })

  it('carries the saved limit and its stage room on its own card, and clears both', () => {
    const { surface, view } = mount()

    expect(surface.style.getPropertyValue('--composer-input-stage-max')).toBe('664px')
    expect(surface.hasAttribute('data-composer-input-max')).toBe(false)
    act(() => $composerInputMax.set(160))
    expect(surface.hasAttribute('data-composer-input-max')).toBe(true)
    expect(surface.style.getPropertyValue('--composer-input-user-max-height')).toBe('160px')
    act(() => $composerInputMax.set(null))
    expect(surface.hasAttribute('data-composer-input-max')).toBe(false)

    view.unmount()
    expect(surface.style.getPropertyValue('--composer-input-stage-max')).toBe('')
  })

  it('releases the editor when unmounted mid-drag', () => {
    const { editor, handle, view } = mount()

    dragTo(handle, 400)
    expect(editor.style.maxHeight).toBe('144px')
    view.unmount()

    expect(editor.style.maxHeight).toBe('')
    expect(editor.style.minHeight).toBe('')
    expect($composerInputMax.get()).toBeNull()
  })

  it('waits out a drag instead of polling, then measures the resize it held off', () => {
    const { handle, surface } = mount()

    fireEvent.pointerDown(handle, { button: 0, clientY: 500, pointerId: 1 })
    stageHeight = 600
    window.dispatchEvent(new Event('resize'))
    flushFrames()
    expect(surface.style.getPropertyValue('--composer-input-stage-max')).toBe('664px')
    expect(frames).toHaveLength(0)

    fireEvent.pointerUp(handle, { clientY: 500, pointerId: 1 })
    flushFrames()
    expect(surface.style.getPropertyValue('--composer-input-stage-max')).toBe('464px')
  })

  it('sits under the coding status bar instead of over its top band', () => {
    const { handle } = mount({ codingBar: true })

    expect(handle.style.top).toBe('30px')
  })
})
