import { type FocusEvent, type KeyboardEvent, type RefObject, useLayoutEffect, useRef, useState } from 'react'

/** Ctrl+Shift+Arrow target slot, or -1 when the chord is not a reorder (or
 *  would leave the strip). Alt+arrows are Back/Forward, Ctrl alone is
 *  word-jump in an editor — so the modifier set is Ctrl+Shift. */
function reorderTargetIndex(
  event: KeyboardEvent<HTMLDivElement>,
  ids: readonly string[],
  id: string,
  vertical: boolean
): number {
  if (!event.ctrlKey || !event.shiftKey || event.altKey || event.metaKey) {
    return -1
  }

  const index = ids.indexOf(id)
  const delta =
    event.key === (vertical ? 'ArrowUp' : 'ArrowLeft')
      ? -1
      : event.key === (vertical ? 'ArrowDown' : 'ArrowRight')
        ? 1
        : 0
  const toIndex = index + delta

  return delta !== 0 && index >= 0 && toIndex >= 0 && toIndex < ids.length ? toIndex : -1
}

/** Map a destination slot in the VISIBLE strip (`shown`, the ids the keyboard
 *  hook indexes) onto the real tab array, anchoring on the visible neighbor.
 *  Hidden tabs keep their slots, so moving past one still moves the tab. */
export function mapShownReorderIndex(
  panes: readonly string[],
  shown: readonly string[],
  id: string,
  toIndex: number
): number {
  const anchor = shown.filter(paneId => paneId !== id)[toIndex]
  const realRest = panes.filter(paneId => paneId !== id)
  const at = anchor ? realRest.indexOf(anchor) : realRest.length

  return at >= 0 ? at : realRest.length
}

/** Focus belongs to the strip, not its active pane. Keep it through tab closes
 * and the vertical-rail → horizontal-strip remount when a zone is restored.
 *
 * `onReorder` (optional) enables Ctrl+Shift+←/→ — or ↑/↓ on a vertical rail —
 * to move the focused tab one slot. Plain arrows stay roving focus; the chord
 * deliberately avoids Alt+←/→, which is Back/Forward in the app window. */
export function usePaneTabKeyboard(
  ids: readonly string[],
  activeId: string,
  root: RefObject<HTMLElement | null>,
  onReorder?: (id: string, toIndex: number) => void
) {
  const [focusedId, setFocusedId] = useState<string | null>(null)
  const focusedElement = useRef<HTMLElement | null>(null)
  const previousIds = useRef(ids)
  const entryId = focusedId && ids.includes(focusedId) ? focusedId : ids.includes(activeId) ? activeId : ids[0]

  useLayoutEffect(() => {
    const oldElement = focusedElement.current

    // A detached focused tab leaves focus on body. Never reclaim focus that
    // the user moved to a menu, another control, or another pane.
    if (oldElement && !oldElement.isConnected && document.activeElement === document.body) {
      const oldId = oldElement.dataset.paneTabId ?? ''

      const nextId = ids.includes(oldId)
        ? oldId
        : ids[Math.min(Math.max(previousIds.current.indexOf(oldId), 0), ids.length - 1)]

      const next = [...(root.current?.querySelectorAll<HTMLElement>('[data-pane-tab-id]') ?? [])].find(
        element => element.dataset.paneTabId === nextId
      )

      focusedElement.current = null
      next?.focus({ preventScroll: true })
    }

    previousIds.current = ids
  })

  return (id: string) => ({
    'data-pane-tab-id': id,
    tabIndex: id === entryId ? 0 : -1,
    onFocus: (event: FocusEvent<HTMLDivElement>) => {
      if (event.target !== event.currentTarget) {
        return
      }

      focusedElement.current = event.currentTarget
      setFocusedId(id)
    },
    onBlur: (event: FocusEvent<HTMLDivElement>) => {
      const list = event.currentTarget.closest('[role="tablist"]')
      const nextList = event.relatedTarget?.closest('[role="tab"]')?.closest('[role="tablist"]')

      if (event.relatedTarget && nextList !== list) {
        focusedElement.current = null
        setFocusedId(null)
      }
    },
    onKeyDown: (event: KeyboardEvent<HTMLDivElement>) => {
      if (event.defaultPrevented || event.target !== event.currentTarget) {
        return
      }

      const list = event.currentTarget.closest('[role="tablist"]')
      const vertical = list?.getAttribute('aria-orientation') === 'vertical'
      const index = ids.indexOf(id)

      // Ctrl+Shift+Arrow reorders the strip. Plain arrows stay roving focus.
      const toIndex = onReorder ? reorderTargetIndex(event, ids, id, vertical) : -1

      if (toIndex >= 0) {
        event.preventDefault()
        event.stopPropagation()
        onReorder?.(id, toIndex)

        return
      }

      if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) {
        return
      }

      let nextIndex: number

      switch (event.key) {
        case 'Home':
          nextIndex = 0

          break

        case 'End':
          nextIndex = ids.length - 1

          break

        case vertical ? 'ArrowUp' : 'ArrowLeft':
          nextIndex = (index - 1 + ids.length) % ids.length

          break

        case vertical ? 'ArrowDown' : 'ArrowRight':
          nextIndex = (index + 1) % ids.length

          break

        default:
          return
      }

      const next = [...(list?.querySelectorAll<HTMLElement>('[data-pane-tab-id]') ?? [])].find(
        element => element.dataset.paneTabId === ids[nextIndex] && element.closest('[role="tablist"]') === list
      )

      if (!next) {
        return
      }

      event.preventDefault()
      event.stopPropagation()
      next.focus({ preventScroll: true })
      next.scrollIntoView?.({ block: 'nearest', inline: 'nearest' })
    }
  })
}
