import { type RefObject, useEffect, useRef } from 'react'

// True when focus is in a field that should swallow plain keystrokes (so the
// bare-`e` edit shortcut never fires while the user is typing in the composer,
// a search box, or the editor itself).
function isTypableElement(el: Element | null): boolean {
  if (!el) {
    return false
  }

  const tag = el.tagName

  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || (el as HTMLElement).isContentEditable
}

/** Bare `e` enters edit mode when the file pane is hovered or focused and no
 *  typable field has focus — a fast, button-free path (double-click felt laggy
 *  because of the browser's click-disambiguation delay). Returns the hover
 *  handlers for the pane (`root`). */
export function usePreviewEditKey(
  { canEdit, editing }: { canEdit: boolean; editing: boolean },
  root: RefObject<HTMLElement | null>,
  beginEdit: () => void
) {
  // No state: only the keydown handler reads it.
  const hoverRef = useRef(false)
  // Latest `beginEdit` for the keydown listener, so the listener can stay
  // subscribed across renders without recreating itself or going stale.
  const beginEditRef = useRef(beginEdit)
  beginEditRef.current = beginEdit

  useEffect(() => {
    if (!canEdit || editing) {
      return
    }

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'e' || event.metaKey || event.ctrlKey || event.altKey) {
        return
      }

      if (isTypableElement(document.activeElement)) {
        return
      }

      const focusWithin = Boolean(document.activeElement && root.current?.contains(document.activeElement))

      if (!hoverRef.current && !focusWithin) {
        return
      }

      event.preventDefault()
      beginEditRef.current()
    }

    window.addEventListener('keydown', onKeyDown)

    return () => window.removeEventListener('keydown', onKeyDown)
  }, [canEdit, editing, root])

  return {
    onMouseEnter: () => {
      hoverRef.current = true
    },
    onMouseLeave: () => {
      hoverRef.current = false
    }
  }
}
