import { type RefObject, useEffect } from 'react'

/** Pause Chromium's 500 ms caret blink timer after 10 s of inactivity (matching
 *  GTK's `gtk-cursor-blink-timeout`). Focus and the visible solid caret stay
 *  intact via CSS `caret-animation: manual`; any input, pointer, or focus event
 *  immediately resumes blinking. */
export const COMPOSER_CARET_IDLE_MS = 10_000
const IDLE_ATTR = 'data-caret-idle'

export function useIdleCaret(editorRef: RefObject<HTMLDivElement | null>): void {
  useEffect(() => {
    let timer: null | number = null
    let marked: HTMLDivElement | null = null
    let focused = Boolean(editorRef.current && document.activeElement === editorRef.current)

    const clearTimer = () => {
      if (timer !== null) {
        window.clearTimeout(timer)
        timer = null
      }
    }

    const wake = () => {
      clearTimer()

      if (marked) {
        marked.removeAttribute(IDLE_ATTR)
        marked = null
      }

      const editor = editorRef.current

      if (editor?.hasAttribute(IDLE_ATTR)) {
        editor.removeAttribute(IDLE_ATTR)
      }
    }

    const arm = () => {
      wake()
      const editor = editorRef.current

      if (!focused || !editor || document.activeElement !== editor) {
        return
      }

      timer = window.setTimeout(() => {
        timer = null

        if (focused && editorRef.current === editor && document.activeElement === editor) {
          editor.setAttribute(IDLE_ATTR, '')
          marked = editor
        }
      }, COMPOSER_CARET_IDLE_MS)
    }

    const isEditorEvent = (event: Event): boolean => {
      const editor = editorRef.current

      if (!editor) {
        return false
      }

      const target = event.target

      return target === editor || (target instanceof Node && editor.contains(target))
    }

    const onFocusIn = (event: Event) => {
      if (isEditorEvent(event)) {
        focused = true
        arm()
      }
    }

    const onActivity = (event: Event) => {
      if (isEditorEvent(event)) {
        arm()
      }
    }

    const onFocusOut = (event: Event) => {
      if (isEditorEvent(event)) {
        focused = false
        wake()
      }
    }

    const onSelectionChange = () => {
      if (focused) {
        arm()
      }
    }

    const onWindowFocus = () => {
      const editor = editorRef.current
      focused = Boolean(editor && document.activeElement === editor)

      if (focused) {
        arm()
      }
    }

    const onWindowBlur = () => {
      wake()
    }

    arm()

    document.addEventListener('focusin', onFocusIn, true)
    document.addEventListener('focusout', onFocusOut, true)
    document.addEventListener('keydown', onActivity, true)
    document.addEventListener('pointerdown', onActivity, true)
    document.addEventListener('input', onActivity, true)
    document.addEventListener('compositionstart', onActivity, true)
    document.addEventListener('selectionchange', onSelectionChange)
    window.addEventListener('focus', onWindowFocus)
    window.addEventListener('blur', onWindowBlur)

    return () => {
      focused = false
      wake()
      document.removeEventListener('focusin', onFocusIn, true)
      document.removeEventListener('focusout', onFocusOut, true)
      document.removeEventListener('keydown', onActivity, true)
      document.removeEventListener('pointerdown', onActivity, true)
      document.removeEventListener('input', onActivity, true)
      document.removeEventListener('compositionstart', onActivity, true)
      document.removeEventListener('selectionchange', onSelectionChange)
      window.removeEventListener('focus', onWindowFocus)
      window.removeEventListener('blur', onWindowBlur)
    }
  }, [editorRef])
}
