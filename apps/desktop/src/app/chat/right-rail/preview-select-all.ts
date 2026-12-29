import type { ClipboardEvent, KeyboardEvent } from 'react'
import { useCallback, useEffect, useRef } from 'react'

import { comboFromEvent } from '@/lib/keybinds/combo'

// Fields that already have their own select-all, which ⌘A must keep.
const NATIVE_SELECT_ALL = 'input, textarea, select, [contenteditable]:not([contenteditable="false"])'
const PREVIEW_BODY = '[data-preview-body]'
// A view around one body whose other controls (a report's outline and
// evidence) select that body's text, never the whole window.
const SELECT_ALL_SCOPE = '[data-preview-select-all-scope]'

// Windowed bodies register the whole buffer their DOM renders only a slice of.
// The holder is read at copy time, so it always names the current text.
const fullTexts = new WeakMap<Element, { current: string | undefined }>()

/** The preview body that owns Select All for focus on `element` (its own, or
 *  the one its select-all scope wraps), or null when focus is outside any body
 *  or in a field with its own select-all. */
function selectAllOwner(element: Element | null): HTMLElement | null {
  if (!element || element.closest(NATIVE_SELECT_ALL)) {
    return null
  }

  return (
    element.closest<HTMLElement>(PREVIEW_BODY) ??
    element.closest(SELECT_ALL_SCOPE)?.querySelector<HTMLElement>(PREVIEW_BODY) ??
    null
  )
}

function elementOf(node: Node | null): Element | null {
  return node instanceof Element ? node : (node?.parentElement ?? null)
}

/**
 * The whole buffer when `selection` still spans every node of a windowed
 * preview body (an intact select-all), else null so the copy stays native.
 *
 * Checked at copy time from the live range rather than tracked by a flag:
 * right-clicks, scrollbar presses and chords that do not move the selection
 * keep it, while a press-drag or Shift+arrow that changes it ends the match.
 * Shared by the body's own copy and the context menu's Copy.
 */
export function previewSelectAllText(selection: Selection | null = window.getSelection()): string | null {
  if (!selection || selection.isCollapsed || selection.rangeCount === 0) {
    return null
  }

  const body = elementOf(selection.anchorNode)?.closest(PREVIEW_BODY)
  const text = body ? fullTexts.get(body)?.current : undefined

  if (!body || text === undefined || !body.contains(selection.focusNode)) {
    return null
  }

  const range = selection.getRangeAt(0)
  const whole = body.ownerDocument.createRange()
  whole.selectNodeContents(body)

  return range.compareBoundaryPoints(Range.START_TO_START, whole) <= 0 &&
    range.compareBoundaryPoints(Range.END_TO_END, whole) >= 0
    ? text
    : null
}

// macOS: Edit → Select All is a menu key equivalent that fires before the page
// sees ⌘A. Main asks whether this window's focus is in a preview body (and
// routes the command here) or runs the native select-all. Installed once while
// any preview body is mounted.
let mountedBodies = 0
let stopMenuBridge: (() => void) | undefined

function installMenuBridge(): () => void {
  const bridge = window.hermesDesktop

  if (!bridge?.setPreviewSelectAllActive) {
    return () => undefined
  }

  const publish = () => bridge.setPreviewSelectAllActive?.(selectAllOwner(document.activeElement) !== null)

  const stopCommand = bridge.onPreviewSelectAll?.(() => {
    const body = selectAllOwner(document.activeElement)

    if (body) {
      window.getSelection()?.selectAllChildren(body)
    } else {
      // Focus moved between the claim and the command: keep it native.
      document.execCommand('selectAll')
    }
  })

  document.addEventListener('focusin', publish)
  document.addEventListener('focusout', publish)
  window.addEventListener('focus', publish)
  publish()

  return () => {
    stopCommand?.()
    document.removeEventListener('focusin', publish)
    document.removeEventListener('focusout', publish)
    window.removeEventListener('focus', publish)
    bridge.setPreviewSelectAllActive?.(false)
  }
}

/** Props for a view around one preview body whose other controls (a report's
 *  outline and evidence) sit outside it: ⌘A / Ctrl+A, and macOS's Edit →
 *  Select All, from those controls select that body's text, not the window. */
export const previewSelectAllScopeProps = {
  'data-preview-select-all-scope': '',
  onKeyDown: (event: KeyboardEvent<HTMLElement>) => {
    // The body's own handler has already claimed a press inside it.
    if (event.defaultPrevented || !event.currentTarget.contains(event.target as Node)) {
      return
    }

    const body = comboFromEvent(event.nativeEvent) === 'mod+a' ? selectAllOwner(event.target as Element) : null

    if (body) {
      event.preventDefault()
      window.getSelection()?.selectAllChildren(body)
    }
  }
}

/**
 * Makes a read-only file preview body a focus target that owns ⌘A / Ctrl+A.
 *
 * Read views are not editable, so with no focusable ancestor a click left focus
 * on `<body>` and select-all covered the whole window (sidebar, transcript,
 * chrome). A `tabIndex` lets the browser focus the body on click (and Tab reach
 * it), and ⌘A — the keydown, or macOS's Edit → Select All via main — scopes the
 * selection to the body's own nodes. Fields inside the body keep their native
 * select-all. Spread the props on the element that owns the visible empty
 * space (the scroll container), so a click in the margin still scopes ⌘A.
 *
 * `fullText` is for windowed views: their DOM holds only the rendered rows, so
 * copying an intact select-all writes the whole buffer instead of the slice.
 */
export function usePreviewSelectAll(fullText?: string) {
  const holder = useRef<{ current: string | undefined }>({ current: fullText })
  holder.current.current = fullText

  useEffect(() => {
    if (mountedBodies++ === 0) {
      stopMenuBridge = installMenuBridge()
    }

    return () => {
      if (--mountedBodies === 0) {
        stopMenuBridge?.()
        stopMenuBridge = undefined
      }
    }
  }, [])

  const ref = useCallback((node: HTMLElement | null) => {
    if (node) {
      fullTexts.set(node, holder.current)

      return () => {
        fullTexts.delete(node)
      }
    }
  }, [])

  return {
    'data-preview-body': '',
    ref,
    tabIndex: 0,
    onKeyDown: (event: KeyboardEvent<HTMLElement>) => {
      // React bubbles keys from portaled children (Mermaid / image viewers)
      // through this body; they must not select the text behind the dialog.
      if (event.defaultPrevented || !event.currentTarget.contains(event.target as Node)) {
        return
      }

      if (comboFromEvent(event.nativeEvent) !== 'mod+a' || selectAllOwner(event.target as Element) === null) {
        return
      }

      event.preventDefault()
      window.getSelection()?.selectAllChildren(event.currentTarget)
    },
    onCopy: (event: ClipboardEvent<HTMLElement>) => {
      const text = previewSelectAllText()

      if (text === null) {
        return
      }

      // The capture-phase copy guard may already have written `text/html` from
      // the rendered rows; replace the whole payload so no format is partial.
      event.preventDefault()
      event.clipboardData.clearData()
      event.clipboardData.setData('text/plain', text)
    }
  }
}
