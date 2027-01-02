import { useStore } from '@nanostores/react'
import { useEffect, useRef } from 'react'
import { useLocation } from 'react-router'

import { useCloseOnBack } from '@/app/hooks/use-close-on-back'
import { ESCAPE_PRIORITY, isTopEscapeLayer, pushEscapeLayer } from '@/lib/escape-layers'

import { $openSheet, $shellSheet, closeOpenSheet, type OpenSheet } from './shell-sheet'

/** Where each sheet's content lives, for moving focus into it. */
const SHEET_SURFACE: Record<OpenSheet, string> = {
  nav: '[data-slot="global-nav"]',
  page: '[data-page-surface] :is(.page-sidebar-panel, [data-tour="overlay-nav"])',
  pane: '[data-narrow-overlay]',
  sessions: '[data-narrow-overlay]'
}

/** Where focus lands in a sheet: its selected row, else the sheet itself (not its first button,
 *  whose tooltip would open on focus and take the first Esc). */
function sheetFocusTarget(sheet: OpenSheet): HTMLElement | null {
  const surface = document.querySelector<HTMLElement>(SHEET_SURFACE[sheet])
  const current = surface?.querySelector<HTMLElement>('[aria-current="page"]')

  if (current || !surface) {
    return current ?? null
  }

  surface.tabIndex = -1

  return surface
}

const FOCUSABLE_SELECTOR =
  'a[href],button:not([disabled]),input:not([disabled]),select:not([disabled]),textarea:not([disabled]),[tabindex]:not([tabindex="-1"])'

function visibleFocusables(container: HTMLElement): HTMLElement[] {
  return [...container.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)].filter(
    el => !el.closest('[hidden],[inert]') && el.offsetParent !== null
  )
}

function trapSheetTabKey(event: KeyboardEvent, surface: HTMLElement) {
  const focusables = visibleFocusables(surface)

  if (focusables.length === 0) {
    event.preventDefault()
    surface.focus({ preventScroll: true })

    return
  }

  const first = focusables[0]
  const last = focusables[focusables.length - 1]
  const active = document.activeElement instanceof HTMLElement ? document.activeElement : null

  if (event.shiftKey) {
    if (!active || active === first || !surface.contains(active)) {
      event.preventDefault()
      last.focus()
    }
  } else if (!active || active === last || !surface.contains(active)) {
    event.preventDefault()
    first.focus()
  }
}

function restoreAttr(el: HTMLElement, name: string, prev: string | null) {
  if (prev === null) {
    el.removeAttribute(name)
  } else {
    el.setAttribute(name, prev)
  }
}
/** Behaviour every redesign sheet shares (DESIGN.md › Responsive), mounted once by the redesigned
 *  shell: choosing a destination (any navigation) closes the sheet; focus moves into a sheet when it
 *  opens and returns to what opened it when it closes; Esc closes the band's own sheets (the pane
 *  tree's overlay owns its Esc). The page never scrolls behind a sheet: the shell is a fixed,
 *  viewport-sized layout, and sheets contain their own overscroll. */
export function ShellSheetController() {
  const { pathname, search } = useLocation()
  const sheet = useStore($openSheet)
  const shellSheet = useStore($shellSheet)
  const route = `${pathname}${search}`
  // Esc closes a sheet; a pick or a scrim tap does not return focus to the opener.
  const escapeDismissed = useRef(false)

  useCloseOnBack(sheet === 'nav' || sheet === 'page', closeOpenSheet)

  // Any navigation is a pick (mounting with nothing open is a no-op).
  useEffect(() => closeOpenSheet(), [route])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- this sheet's Esc marker and opener, not atom mirrors
  useEffect(() => {
    if (!sheet) {
      return
    }

    escapeDismissed.current = false
    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null
    // The sheet paints in this commit; focus once it has laid out.
    const frame = requestAnimationFrame(() => sheetFocusTarget(sheet)?.focus({ preventScroll: true }))

    let clearEscapeTimer: ReturnType<typeof setTimeout> | undefined

    const clearEscape = () => {
      escapeDismissed.current = false
      clearTimeout(clearEscapeTimer)
      clearEscapeTimer = undefined
    }

    // The chat sidebar's pane overlay owns its own Esc (narrow-overlays.tsx, bubble phase with
    // preventDefault). Mark Escape in capture phase and clear on a macrotask or the next key/pointer
    // input — never a microtask, which browsers flush between capture and bubble listeners.
    const noteEscape = (event: KeyboardEvent) => {
      if (shellSheet) {
        return
      }

      if (event.key !== 'Escape') {
        clearEscape()

        return
      }

      if (event.defaultPrevented) {
        return
      }

      escapeDismissed.current = true
      clearTimeout(clearEscapeTimer)
      clearEscapeTimer = setTimeout(() => {
        clearEscapeTimer = undefined
        escapeDismissed.current = false
      }, 0)
    }

    window.addEventListener('keydown', noteEscape, true)
    window.addEventListener('pointerdown', clearEscape, true)

    return () => {
      cancelAnimationFrame(frame)
      clearTimeout(clearEscapeTimer)
      window.removeEventListener('keydown', noteEscape, true)
      window.removeEventListener('pointerdown', clearEscape, true)

      // An Esc dismissal always returns keyboard focus to what opened the sheet, even when the
      // browser left activeElement on a node that is now hidden (a folded rail or sessions sheet
      // persisted with display:none). A navigation pick leaves focus to the new page.
      if (escapeDismissed.current && opener?.isConnected && !opener.closest('[hidden], [inert]')) {
        opener.focus({ preventScroll: true })
      }
    }
  }, [sheet, shellSheet])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- this sheet's Esc marker, not an atom mirror
  useEffect(() => {
    if (!shellSheet) {
      return
    }

    const release = pushEscapeLayer(ESCAPE_PRIORITY.sheet)
    const surface = document.querySelector<HTMLElement>(SHEET_SURFACE[shellSheet])
    const prevRole = surface?.getAttribute('role') ?? null
    const prevModal = surface?.getAttribute('aria-modal') ?? null

    if (surface) {
      surface.setAttribute('role', 'dialog')
      surface.setAttribute('aria-modal', 'true')
    }

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && !event.defaultPrevented && isTopEscapeLayer(ESCAPE_PRIORITY.sheet)) {
        event.preventDefault()
        escapeDismissed.current = true
        closeOpenSheet()
      } else if (event.key === 'Tab' && surface) {
        trapSheetTabKey(event, surface)
      }
    }

    window.addEventListener('keydown', onKeyDown)

    return () => {
      window.removeEventListener('keydown', onKeyDown)
      release()

      if (surface) {
        restoreAttr(surface, 'role', prevRole)
        restoreAttr(surface, 'aria-modal', prevModal)
      }
    }
  }, [shellSheet])
  return null
}

/** The scrim under the band's own sheets (a page panel, the compact rail). It renders where the
 *  sheet's stacking context is — inside a route page, which floats over the shell, or in the shell's
 *  band — and a tap on it closes the sheet. The pane tree's overlay draws its own. */
export function ShellSheetScrim() {
  const sheet = useStore($openSheet)

  if (sheet !== 'nav' && sheet !== 'page') {
    return null
  }

  return (
    <div
      aria-hidden="true"
      className="portal-sheet-scrim"
      data-slot="sheet-scrim"
      onPointerDown={event => {
        // A dismissal must not focus or click what lies under the scrim.
        event.preventDefault()
        closeOpenSheet()
      }}
    />
  )
}
