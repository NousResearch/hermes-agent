import { useStore } from '@nanostores/react'
import { type KeyboardEvent, type PointerEvent, useEffect, useLayoutEffect, useRef, useState } from 'react'

import { Tip } from '@/components/ui/tooltip'
import { observeResize } from '@/hooks/use-resize-observer'
import { useI18n } from '@/i18n'
import { browserUiScale } from '@/lib/browser-zoom'
import { ESCAPE_PRIORITY, pushEscapeLayer } from '@/lib/escape-layers'
import { $composerInputMax, clampComposerInputMax, COMPOSER_INPUT_MAX_CEILING } from '@/store/composer-height'
import { $hudMode } from '@/store/hud'
import { usePortalShell } from '@/store/shell-variant'

const SURFACE = "[data-slot='composer-surface']"
const RICH_INPUT = "[data-slot='composer-rich-input']"
const CODING_BAR = '.coding-status-bar'
const DRAWER_CLIP = '.status-drawer-clip'
// The stylesheet holds a saved limit to the room this stage leaves the editor, so a limit saved in a
// taller stage (another tile, a larger window) never pushes this card past its own.
const STAGE_MAX_PROPERTY = '--composer-input-stage-max'
const USER_MAX_PROPERTY = '--composer-input-user-max-height'
const USER_MAX_ATTRIBUTE = 'data-composer-input-max'
// Under this, a press is a click with jitter, not a resize, and must not save a limit.
const DRAG_THRESHOLD = 4

interface Bounds {
  max: number
  min: number
}

interface Gesture {
  editor: HTMLElement
  frame: number
  handle: HTMLElement
  /** The editor's inline sizes before the gesture, put back however it ends. */
  inline: { maxHeight: string; minHeight: string }
  lastY: number
  /** The editor's own min-height, read before the gesture writes one inline. */
  min: number
  moved: boolean
  pointerId: number
  /** Drops the drag's Escape layer, which makes the app's own Escape bindings stand aside. */
  releaseEscape: () => void
  startHeight: number
  startY: number
  value: number
}

function editorOf(handle: HTMLElement): HTMLElement | null {
  return handle.closest<HTMLElement>(SURFACE)?.querySelector<HTMLElement>(RICH_INPUT) ?? null
}

/** Below the editor's own min-height a max-height does nothing (min wins), so that is the floor. */
function editorMin(editor: HTMLElement): number {
  return clampComposerInputMax(parseFloat(getComputedStyle(editor).minHeight) || 0)
}

/** The range the limit can usefully take. The ceiling keeps the whole card inside the chat surface
 *  (the docked composer's positioning box; composer-bounds is a sibling of the dock, not an
 *  ancestor): its height minus what the card spends around the editor (padding, model and action
 *  rows) and what the dock adds around the card, never past the ceiling the stored preference
 *  accepts. Every length is in CSS pixels (boxes divided by the UI scale). Reads layout only. */
function boundsOf(handle: HTMLElement, editor: HTMLElement, min = editorMin(editor)): Bounds {
  const surface = handle.closest<HTMLElement>(SURFACE)
  const dock = handle.closest<HTMLElement>("[data-slot='composer-dock']")
  const stage = handle.closest<HTMLElement>('[data-chat-surface]')
  // Under the web app's UI scale a measured box is in screen pixels; the limit is a CSS length.
  const scale = browserUiScale(editor)
  const height = (element: HTMLElement | null) => (element?.getBoundingClientRect().height ?? 0) / scale
  const surfaceHeight = height(surface)
  const around = Math.max(0, surfaceHeight - height(editor))
  const dockExtra = Math.max(0, height(dock) - surfaceHeight)
  const stageHeight = height(stage)
  const room = stageHeight > 0 ? stageHeight - around - dockExtra : Infinity

  return { max: Math.round(Math.max(min, Math.min(COMPOSER_INPUT_MAX_CEILING, room))), min }
}

function clampTo(value: number, { max, min }: Bounds): number {
  return Math.round(Math.min(max, Math.max(min, value)))
}

/** The editor's cap as styled. The editor eases its max-height, so just after the cap changes the
 *  computed value is still the old one; a running transition's last keyframe is the new cap. */
function styledCap(editor: HTMLElement): number {
  const easing = editor
    .getAnimations?.()
    .find(animation => (animation as CSSTransition).transitionProperty === 'max-height')
  const target = (easing?.effect as KeyframeEffect | null | undefined)?.getKeyframes().at(-1)?.maxHeight

  return parseFloat(typeof target === 'string' ? target : getComputedStyle(editor).maxHeight)
}

/** How tall the editor may grow right now, within what the grip can set: the saved limit held to
 *  this stage, else the shell's cap. Read after the card's limit marker is current, since the cap the
 *  editor resolves depends on it. */
function effectiveOf(editor: HTMLElement, bounds: Bounds, limit: null | number): number {
  if (limit !== null) {
    return clampTo(limit, bounds)
  }

  const cap = styledCap(editor)

  return Number.isFinite(cap) ? clampTo(cap, bounds) : bounds.max
}

/** One keyboard step: one line of the editor at its current type scale. */
function lineStep(editor: HTMLElement): number {
  const style = getComputedStyle(editor)
  const lineHeight = parseFloat(style.lineHeight)

  return lineHeight > 0 ? lineHeight : (parseFloat(style.fontSize) || 14) * 1.6
}

function setAttr(element: HTMLElement, name: string, value: string): void {
  if (element.getAttribute(name) !== value) {
    element.setAttribute(name, value)
  }
}

function setProperty(element: HTMLElement, name: string, value: string): void {
  if (element.style.getPropertyValue(name) !== value) {
    element.style.setProperty(name, value)
  }
}

/** The saved limit on the card for the stylesheet. Written before `syncGrip` reads the editor, so a
 *  reset announces the shell's cap and not the limit it just dropped. */
function writeLimit(surface: HTMLElement, limit: null | number): void {
  setProperty(surface, USER_MAX_PROPERTY, limit === null ? '' : `${limit}px`)
  surface.toggleAttribute(USER_MAX_ATTRIBUTE, limit !== null)
}

/** Reads first, then the writes: the grip's seam under the coding bar, the stage's room for the
 *  stylesheet, and the value a screen reader announces (what End would set at most). */
function syncGrip(handle: HTMLElement, surface: HTMLElement, editor: HTMLElement): void {
  // Under the coding status bar (the card's first row, a button) instead of over its top band. Only
  // the part of the bar that shows counts: a collapsed status drawer keeps it mounted at full height
  // inside a clip that folds to nothing, and the card's top is then its edge again.
  const bar = surface.querySelector<HTMLElement>(CODING_BAR)
  const clip = bar?.closest(DRAWER_CLIP) ?? bar
  const shown = bar && clip ? Math.min(bar.getBoundingClientRect().bottom, clip.getBoundingClientRect().bottom) : 0
  const seam = bar ? Math.max(0, shown - surface.getBoundingClientRect().top) / browserUiScale(bar) : 0
  const bounds = boundsOf(handle, editor)
  const now = effectiveOf(editor, bounds, $composerInputMax.get())

  if (handle.style.top !== (seam >= 1 ? `${Math.round(seam)}px` : '')) {
    handle.style.top = seam >= 1 ? `${Math.round(seam)}px` : ''
  }

  setProperty(surface, STAGE_MAX_PROPERTY, `${bounds.max}px`)
  setAttr(handle, 'aria-valuemin', String(bounds.min))
  setAttr(handle, 'aria-valuemax', String(bounds.max))
  setAttr(handle, 'aria-valuenow', String(now))
}

/** The drag: one pointer owns it, moves coalesce into one write per frame, only a valid pointer-up
 *  saves, and a cancel (pointercancel, lost capture, Escape, unmount) puts the editor back as it was
 *  and saves nothing. `onSettled` runs once the editor is released. */
function gripGesture(onSettled: () => void) {
  let state: Gesture | null = null

  // Fresh bounds every frame (a split or window resize mid-drag moves the ceiling), read before the
  // write.
  const apply = (gesture: Gesture, clientY: number) => {
    const delta = (gesture.startY - clientY) / browserUiScale(gesture.editor)

    if (!gesture.moved && Math.abs(delta) < DRAG_THRESHOLD) {
      return
    }

    gesture.moved = true
    gesture.value = clampTo(gesture.startHeight + delta, boundsOf(gesture.handle, gesture.editor, gesture.min))
    gesture.editor.style.minHeight = `${gesture.value}px`
    gesture.editor.style.maxHeight = `${gesture.value}px`
  }

  const end = (save: boolean) => {
    const gesture = state

    if (!gesture) {
      return
    }

    state = null
    cancelAnimationFrame(gesture.frame)
    window.removeEventListener('keydown', onEscape, true)
    gesture.releaseEscape()
    gesture.handle.toggleAttribute('data-dragging', false)

    if (gesture.handle.hasPointerCapture?.(gesture.pointerId)) {
      gesture.handle.releasePointerCapture(gesture.pointerId)
    }

    gesture.editor.style.minHeight = gesture.inline.minHeight
    gesture.editor.style.maxHeight = gesture.inline.maxHeight

    // A drift down from a resting editor lands on the floor; with no limit set yet that is a stray
    // press on the card's edge, not a choice to cap the editor at its resting height.
    if (save && gesture.moved && !(gesture.value <= gesture.min && $composerInputMax.get() === null)) {
      $composerInputMax.set(gesture.value)
    }

    onSettled()
  }

  // One cancel gesture does one thing: Escape ends the drag and nothing underneath hears it. The app's
  // keybind dispatcher listens on window in capture too and was registered first, so stopPropagation
  // cannot reach it; the drag's Escape layer is what makes it (and a pending approval's Deny) yield.
  function onEscape(event: globalThis.KeyboardEvent) {
    if (event.key === 'Escape') {
      event.preventDefault()
      event.stopPropagation()
      end(false)
    }
  }

  const owns = (event: PointerEvent<HTMLElement>) => state !== null && event.pointerId === state.pointerId

  return {
    active: () => state !== null,
    cancel(event: PointerEvent<HTMLElement>) {
      if (owns(event)) {
        end(false)
      }
    },
    dispose: () => end(false),
    down(event: PointerEvent<HTMLElement>) {
      if (event.button !== 0) {
        return
      }

      // The composer root starts its pop-out drag on pointerdown; no press on the grip is that.
      event.stopPropagation()
      event.preventDefault()
      const handle = event.currentTarget
      const editor = editorOf(handle)

      if (state || !editor) {
        return
      }

      const min = editorMin(editor)
      const bounds = boundsOf(handle, editor, min)
      const draftHeight = editor.getBoundingClientRect().height / browserUiScale(editor)
      const limit = $composerInputMax.get()
      // With a limit saved, the drag adjusts that limit: it starts from it, not from a short draft,
      // so a small slip moves the limit a little instead of dropping it to the floor.
      const startHeight = limit === null ? draftHeight : Math.max(draftHeight, effectiveOf(editor, bounds, limit))
      const inline = { maxHeight: editor.style.maxHeight, minHeight: editor.style.minHeight }

      handle.setPointerCapture?.(event.pointerId)
      handle.toggleAttribute('data-dragging', true)

      // Show where the limit stands as soon as the grip is held, so the first move does not lurch the
      // card from the draft's height up to the limit.
      if (startHeight > draftHeight) {
        const shown = clampTo(startHeight, bounds)
        editor.style.minHeight = `${shown}px`
        editor.style.maxHeight = `${shown}px`
      }

      state = {
        editor,
        frame: 0,
        handle,
        inline,
        lastY: event.clientY,
        min,
        moved: false,
        pointerId: event.pointerId,
        releaseEscape: pushEscapeLayer(ESCAPE_PRIORITY.drag),
        startHeight,
        startY: event.clientY,
        value: startHeight
      }
      window.addEventListener('keydown', onEscape, true)
    },
    move(event: PointerEvent<HTMLElement>) {
      const gesture = state

      if (!gesture || !owns(event)) {
        return
      }

      gesture.lastY = event.clientY
      gesture.frame ||= requestAnimationFrame(() => {
        gesture.frame = 0

        if (state === gesture) {
          apply(gesture, gesture.lastY)
        }
      })
    },
    up(event: PointerEvent<HTMLElement>) {
      const gesture = state

      if (!gesture || !owns(event)) {
        return
      }

      apply(gesture, event.clientY)
      end(true)
    }
  }
}

/** The grip on the redesigned docked card's top edge, where it acts: not in the classic shell, the
 *  popped-out card or the HUD (the stylesheet also hides it on the landing, in short or phone-width
 *  windows and on touch). Dragging it sets how tall the editor may grow; the editor follows the
 *  pointer while dragging, then settles back to its draft's height under the new limit. Keyboard (a
 *  WAI-ARIA window splitter, like the layout's sashes): the arrows step one line, Home/End go to the
 *  smallest/largest, Enter resets as a double-click does. */
export function ComposerHeightHandle({ poppedOut = false }: { poppedOut?: boolean }) {
  const portal = usePortalShell()
  const hudMode = useStore($hudMode)

  return portal && !poppedOut && !hudMode ? <Grip /> : null
}

function Grip() {
  const { t } = useI18n()
  const handleRef = useRef<HTMLDivElement>(null)
  const scheduleRef = useRef<() => void>(() => undefined)
  const [grip] = useState(() => gripGesture(() => scheduleRef.current()))

  // Keep the room this stage leaves the editor on the card, so a limit saved in a taller stage
  // (another tile, a larger window before a resize) is held to this one. Measured before paint, so
  // the grip never shows a frame over the coding bar. The boxes ride the app's shared
  // ResizeObserver; the writes wait for the next frame, because a write from inside the observer's
  // delivery resizes the card it is watching, which Chromium reports as a ResizeObserver loop.
  useLayoutEffect(() => {
    const handle = handleRef.current
    const surface = handle?.closest<HTMLElement>(SURFACE)
    const editor = handle && editorOf(handle)

    if (!handle || !surface || !editor) {
      return
    }

    const observed = new Map<Element, () => void>()
    let frame = 0

    // The card can mount detached (its host parked on <body> while another composer is popped out)
    // and dock later, so the stage and dock are looked up again on every pass. The card itself
    // resizes when the coding bar or its drawer comes and goes.
    const observe = () => {
      const targets = [handle.closest('[data-chat-surface]'), handle.closest("[data-slot='composer-dock']"), surface]

      for (const [element, dispose] of observed) {
        if (!targets.includes(element)) {
          dispose()
          observed.delete(element)
        }
      }

      for (const element of targets) {
        const dispose = element && !observed.has(element) ? observeResize(element, schedule) : null

        if (element && dispose) {
          observed.set(element, dispose)
        }
      }
    }

    // Mid-drag the editor carries the gesture's inline size; the gesture's end measures again.
    const update = () => {
      cancelAnimationFrame(frame)
      frame = 0

      if (!grip.active()) {
        observe()
        writeLimit(surface, $composerInputMax.get())
        syncGrip(handle, surface, editor)
      }
    }

    function schedule() {
      frame ||= requestAnimationFrame(update)
    }

    scheduleRef.current = schedule
    update()
    window.addEventListener('resize', schedule)
    const stopLimit = $composerInputMax.listen(update)
    const stopZoom = window.hermesDesktop?.zoom?.onChanged?.(schedule)

    return () => {
      cancelAnimationFrame(frame)
      window.removeEventListener('resize', schedule)
      stopLimit()
      stopZoom?.()
      scheduleRef.current = () => undefined

      for (const dispose of observed.values()) {
        dispose()
      }

      surface.style.removeProperty(STAGE_MAX_PROPERTY)
      surface.style.removeProperty(USER_MAX_PROPERTY)
      surface.removeAttribute(USER_MAX_ATTRIBUTE)
    }
  }, [grip])

  // Unmounted mid-drag (pop-out or HUD toggled from the keyboard): the pointer-up never reaches this
  // element, so put the editor back here.
  useEffect(() => () => grip.dispose(), [grip])

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const editor = editorOf(event.currentTarget)

    if (!editor || grip.active()) {
      return
    }

    // Enter resets, as the splitter's activation key; the app's soft Enter (focus the composer) yields
    // to a focused splitter (lib/keybinds/composer-focus-keys.ts), so focus stays here.
    if (event.key === 'Enter') {
      event.preventDefault()
      $composerInputMax.set(null)

      return
    }

    const bounds = boundsOf(event.currentTarget, editor)
    const current = effectiveOf(editor, bounds, $composerInputMax.get())
    const step = lineStep(editor)

    const next: number | undefined = {
      ArrowDown: current - step,
      ArrowUp: current + step,
      End: bounds.max,
      Home: bounds.min
    }[event.key]

    if (next === undefined) {
      return
    }

    event.preventDefault()
    $composerInputMax.set(clampTo(next, bounds))
  }

  return (
    <Tip label={t.titlebar.resizePromptHelp}>
      <div
        aria-label={t.titlebar.resizePrompt}
        aria-orientation="horizontal"
        data-slot="composer-height-handle"
        onDoubleClick={() => $composerInputMax.set(null)}
        onKeyDown={onKeyDown}
        onLostPointerCapture={grip.cancel}
        onPointerCancel={grip.cancel}
        onPointerDown={grip.down}
        onPointerMove={grip.move}
        onPointerUp={grip.up}
        ref={handleRef}
        role="separator"
        tabIndex={0}
      />
    </Tip>
  )
}
