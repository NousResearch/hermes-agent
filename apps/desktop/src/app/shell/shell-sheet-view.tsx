import { useStore } from '@nanostores/react'
import { useEffect, useId } from 'react'
import { useLocation } from 'react-router'

import { $narrowOverlayPaneIds } from '@/components/pane-shell/narrow-overlay-state'
import { useContributions } from '@/contrib/react/use-contributions'
import { ESCAPE_PRIORITY, isTopEscapeLayer, pushEscapeLayer } from '@/lib/escape-layers'

import { $openSheet, $shellSheet, closeOpenSheet, type OpenSheet } from './shell-sheet'

/** Where each sheet's content lives, for moving focus into it. */
const SHEET_SURFACE: Record<OpenSheet, string> = {
  nav: '[data-slot="global-nav"]',
  page: '[data-page-surface] :is(.page-sidebar-panel, [data-tour="overlay-nav"])',
  pane: '[data-narrow-overlay]',
  sessions: '[data-narrow-overlay]'
}

/** Stable pane bodies are siblings of the overlay chrome, not descendants: native guests must
 *  never be reparented. Include only the body currently placed in this sheet. */
function sheetContentRoots(surface: HTMLElement): HTMLElement[] {
  const paneId = surface.dataset.narrowOverlay

  const bodies = paneId
    ? [...document.querySelectorAll<HTMLElement>('[data-pane-host][data-pane-overlay]')].filter(
        body => body.dataset.paneHost === paneId && !body.closest('[hidden],[inert]')
      )
    : []

  return [surface, ...bodies]
}

/** Where focus lands in a sheet: its selected row, else the sheet itself (not its first button,
 *  whose tooltip would open on focus and take the first Esc). */
function sheetFocusTarget(sheet: OpenSheet): HTMLElement | null {
  const surface = document.querySelector<HTMLElement>(SHEET_SURFACE[sheet])

  const current =
    surface &&
    sheetContentRoots(surface)
      .map(root => root.querySelector<HTMLElement>('[aria-current="page"]'))
      .find(Boolean)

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

/** Yield to an active modal that has hidden this sheet, or portals named by its expanded
 *  triggers (recursively). Merely focusing something across the scrim is not ownership. */
function inNestedFocusScope(active: HTMLElement | null, roots: HTMLElement[]): boolean {
  if (!active) {
    return false
  }

  if (
    active.closest('[role="dialog"][data-state="open"]') &&
    !active.closest('[aria-hidden="true"]') &&
    roots.every(root => root.closest('[data-aria-hidden="true"]'))
  ) {
    return true
  }

  const visited = new Set(roots)
  const pending = [...roots]

  for (const root of pending) {
    for (const trigger of root.querySelectorAll<HTMLElement>('[aria-expanded="true"][aria-controls]')) {
      for (const id of trigger.getAttribute('aria-controls')!.split(/\s+/)) {
        const content = document.getElementById(id)

        if (!content || visited.has(content) || content.closest('[hidden],[inert]')) {
          continue
        }

        if (content.contains(active)) {
          return true
        }

        visited.add(content)
        pending.push(content)
      }
    }
  }

  return false
}

function trapSheetTabKey(event: KeyboardEvent, surface: HTMLElement) {
  const roots = sheetContentRoots(surface)
  const active = document.activeElement instanceof HTMLElement ? document.activeElement : null

  if (inNestedFocusScope(active, roots)) {
    return
  }

  const focusables = roots.flatMap(visibleFocusables)

  if (focusables.length === 0) {
    event.preventDefault()
    surface.focus({ preventScroll: true })

    return
  }

  const activeRoot = roots.find(root => active && root.contains(active))
  const index = active ? focusables.indexOf(active) : -1

  if (index < 0) {
    if (!activeRoot || active === surface) {
      event.preventDefault()
      focusables[event.shiftKey ? focusables.length - 1 : 0].focus()
    }

    return
  }

  const nextIndex = index + (event.shiftKey ? -1 : 1)
  const next = focusables[(nextIndex + focusables.length) % focusables.length]

  // Chrome and a stable guest body need not be adjacent in DOM order. Bridge their
  // logical boundary explicitly, without ever moving a connected native guest.
  if (nextIndex < 0 || nextIndex >= focusables.length || !activeRoot?.contains(next)) {
    event.preventDefault()
    next.focus()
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
  const overlayPaneIds = useStore($narrowOverlayPaneIds)
  const panes = useContributions('panes')
  const ownershipId = useId()
  const route = `${pathname}${search}`

  // Any navigation is a pick (mounting with nothing open is a no-op).
  useEffect(() => closeOpenSheet(), [route])

  useEffect(() => {
    if (!sheet) {
      return
    }

    const opener = document.activeElement instanceof HTMLElement ? document.activeElement : null
    // The sheet paints in this commit; focus once it has laid out.
    const frame = requestAnimationFrame(() => sheetFocusTarget(sheet)?.focus({ preventScroll: true }))

    return () => {
      cancelAnimationFrame(frame)

      // Only when focus would otherwise be lost (it was in the sheet, now gone): a pick that
      // navigated has already put focus where the new page wants it.
      if (opener?.isConnected && (document.activeElement === document.body || !document.activeElement)) {
        opener.focus({ preventScroll: true })
      }
    }
  }, [sheet])

  useEffect(() => {
    if (!sheet) {
      return
    }

    // Pane overlays own their Escape layer, but every redesign sheet is modal.
    const release = shellSheet ? pushEscapeLayer(ESCAPE_PRIORITY.sheet) : undefined
    const surface = document.querySelector<HTMLElement>(SHEET_SURFACE[sheet])
    const prevRole = surface?.getAttribute('role') ?? null
    const prevModal = surface?.getAttribute('aria-modal') ?? null
    const prevLabel = surface?.getAttribute('aria-label') ?? null
    const prevOwns = surface?.getAttribute('aria-owns') ?? null
    const bodies = surface ? sheetContentRoots(surface).slice(1) : []
    const bodyIds = bodies.map(body => body.getAttribute('id'))

    if (surface) {
      surface.setAttribute('role', 'dialog')
      surface.setAttribute('aria-modal', 'true')

      // aria-owns joins the stable body to its modal in the accessibility tree only.
      // Its connected DOM host (and any native guest) must remain where it was mounted.
      if (bodies.length > 0) {
        bodies.forEach((body, index) => {
          if (!body.id) {
            body.id = `${ownershipId}-body-${index}`
          }
        })
        surface.setAttribute('aria-owns', [prevOwns, ...bodies.map(body => body.id)].filter(Boolean).join(' '))
      }

      if (surface.dataset.narrowOverlay && !prevLabel && !surface.hasAttribute('aria-labelledby')) {
        const pane = panes.find(pane => pane.id === surface.dataset.narrowOverlay)
        surface.setAttribute('aria-label', typeof pane?.title === 'string' ? pane.title : surface.dataset.narrowOverlay)
      }
    }

    const onKeyDown = (event: KeyboardEvent) => {
      if (shellSheet && event.key === 'Escape' && !event.defaultPrevented && isTopEscapeLayer(ESCAPE_PRIORITY.sheet)) {
        event.preventDefault()
        closeOpenSheet()
      } else if (event.key === 'Tab' && !event.defaultPrevented && surface) {
        trapSheetTabKey(event, surface)
      }
    }

    window.addEventListener('keydown', onKeyDown)

    return () => {
      window.removeEventListener('keydown', onKeyDown)
      release?.()

      if (surface) {
        restoreAttr(surface, 'role', prevRole)
        restoreAttr(surface, 'aria-modal', prevModal)
        restoreAttr(surface, 'aria-label', prevLabel)
        restoreAttr(surface, 'aria-owns', prevOwns)
      }

      bodies.forEach((body, index) => restoreAttr(body, 'id', bodyIds[index]))
    }
  }, [sheet, shellSheet, overlayPaneIds, panes, ownershipId])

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
