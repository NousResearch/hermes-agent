import type { ClipboardEvent, KeyboardEvent } from 'react'
import { useRef } from 'react'

import { comboFromEvent } from '@/lib/keybinds/combo'

// Fields that already have their own select-all, which ⌘A must keep.
const NATIVE_SELECT_ALL = 'input, textarea, select, [contenteditable]:not([contenteditable="false"])'

/**
 * Makes a read-only file preview body a focus target that owns ⌘A / Ctrl+A.
 *
 * Read views are not editable, so with no focusable ancestor a click left focus
 * on `<body>` and the Edit menu's select-all covered the whole window (sidebar,
 * transcript, chrome). A `tabIndex` lets the browser focus the body on click
 * (and Tab reach it), and the keydown scopes select-all to the body's own nodes.
 * Fields inside the body keep their native select-all.
 *
 * `fullText` is for windowed views: their DOM holds only the rendered rows, so a
 * copy of the intact select-all writes the whole buffer instead of the DOM slice.
 */
export function usePreviewSelectAll(fullText?: string) {
  // The buffer that was select-alled, or null once the selection may have moved.
  const selectedAll = useRef<string | null>(null)

  const clear = () => {
    selectedAll.current = null
  }

  return {
    'data-preview-body': '',
    tabIndex: 0,
    onMouseDown: clear,
    onKeyDown: (event: KeyboardEvent<HTMLElement>) => {
      if (event.defaultPrevented) {
        return
      }

      if (comboFromEvent(event.nativeEvent) !== 'mod+a') {
        // Shift+arrows extend a non-editable selection, so the copy may no
        // longer be the whole buffer. Plain arrows only scroll.
        if (event.shiftKey && event.key !== 'Shift') {
          clear()
        }

        return
      }

      if ((event.target as Element).closest(NATIVE_SELECT_ALL)) {
        return
      }

      event.preventDefault()
      window.getSelection()?.selectAllChildren(event.currentTarget)
      selectedAll.current = fullText ?? null
    },
    onCopy: (event: ClipboardEvent<HTMLElement>) => {
      const text = selectedAll.current
      const selection = window.getSelection()

      if (
        text === null ||
        text !== fullText ||
        !selection ||
        selection.isCollapsed ||
        !event.currentTarget.contains(selection.anchorNode) ||
        !event.currentTarget.contains(selection.focusNode)
      ) {
        return
      }

      event.preventDefault()
      event.clipboardData.setData('text/plain', text)
    }
  }
}
