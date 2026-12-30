import { type RefObject, useId, useLayoutEffect } from 'react'

/**
 * The picker highlights rows while DOM focus stays in the search field, so a
 * screen reader hears nothing unless the field names the highlighted row (#149793).
 *
 * This reads the rendered `[data-kb-active]` row instead of passing ids down:
 * Radix already gives submenu triggers an id that labels their submenu, so
 * that id is reused and only rows without one get a new id. It runs after every
 * render because the highlighted row can change with search, filters or data.
 */
export function useSearchActiveDescendant(
  searchRef: RefObject<HTMLInputElement | null>,
  listRef: RefObject<HTMLDivElement | null>
) {
  const id = useId()

  useLayoutEffect(() => {
    const input = searchRef.current
    const menu = input?.closest('[role="menu"]')

    if (!input || !menu) {
      return
    }

    const list = listRef.current
    const active = menu.querySelector<HTMLElement>('[data-kb-active]')

    if (list && !list.id) {
      list.id = `${id}list`
    }

    if (active && !active.id) {
      active.id = `${id}active`
    }

    // A row outside the scrolling list (a custom model id) is controlled directly.
    const controls = [list?.id, active && !list?.contains(active) ? active.id : null].filter(Boolean).join(' ')

    // The field stays a plain textbox: the popup is a menu, which a combobox may
    // not own, and a textbox supports aria-activedescendant.
    if (controls) {
      input.setAttribute('aria-controls', controls)
    } else {
      input.removeAttribute('aria-controls')
    }

    if (active) {
      input.setAttribute('aria-activedescendant', active.id)
    } else {
      input.removeAttribute('aria-activedescendant')
    }
  })
}
