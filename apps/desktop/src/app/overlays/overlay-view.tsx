import { useStore } from '@nanostores/react'
import {
  createContext,
  type CSSProperties,
  type ReactNode,
  useContext,
  useEffect,
  useLayoutEffect,
  useRef
} from 'react'

import { useNativeWindowControlsReserve } from '@/app/shell/hooks/use-window-controls-overlay-width'
import { $openSheet, toggleShellSheet } from '@/app/shell/shell-sheet'
import { ShellSheetScrim } from '@/app/shell/shell-sheet-view'
import { TITLEBAR_HEIGHT } from '@/app/shell/titlebar'
import { TitlebarIcon } from '@/app/shell/titlebar-icon'
import { useTitlebarHeight } from '@/app/shell/use-touch-titlebar'
import { Button } from '@/components/ui/button'
import { Tip } from '@/components/ui/tooltip'
import { translateNow, useI18n } from '@/i18n'
import { ESCAPE_PRIORITY, isTopEscapeLayer, pushEscapeLayer } from '@/lib/escape-layers'
import { triggerHaptic } from '@/lib/haptics'
import { cn } from '@/lib/utils'
import { usePortalShell } from '@/store/shell-variant'

import { $pageHasSidebar } from './page-sidebar'
/** True when an OverlayView-backed page (Routines, Agents, Settings) is mounted inside a split
 *  route tile rather than covering the full viewport. */
export const RouteTileContext = createContext(false)

// Shared top clearance for overlay content that sits *beside* the floating
// close button (which is absolute at `0.1875rem + titlebar/2`, -translate-y-1/2,
// so it costs no layout space): a Panel's header and the split layout's left
// sidebar links. They ride up next to the X on the same line across every
// overlay (settings, system, agents, cron, …) — change it here, not per-surface.
// Main content sits *under* the X (top-right) and keeps its own taller pad.
export const OVERLAY_TOP_CLEARANCE = 'pt-[calc(var(--titlebar-height)/2-0.4375rem)]'

/** A redesign page overlay takes keyboard focus on mount so Tab enters the page's own controls. The
 *  live global-nav rail sits earlier in the DOM (the layout tree beside it is inert), so without
 *  this the first Tab after a background element is blurred would land on the rail behind the page.
 *  Focus goes back to whatever held it outside the overlay when the page closes, unless that element
 *  is gone or now inert. Classic's floating card dims the shell it leaves interactive, so it must not
 *  move focus — gate the whole thing on `page`. */
function usePageOverlayFocus(page: boolean) {
  const ref = useRef<HTMLDivElement>(null)
  const restoreTo = useRef<HTMLElement | null>(null)

  useLayoutEffect(() => {
    const root = ref.current

    if (!page || !root) {
      return
    }

    const active = document.activeElement

    if (active instanceof HTMLElement && active !== document.body && !root.contains(active)) {
      restoreTo.current = active
    }

    // A descendant that already autofocused itself owns focus; don't yank it back to the container.
    if (!root.contains(document.activeElement)) {
      root.focus({ preventScroll: true })
    }

    return () => {
      const target = restoreTo.current
      restoreTo.current = null

      // Hand focus back unless the user has since moved it somewhere real. The overlay's own
      // container counts as ours to give up: browsers drop focus to `<body>` when the focused node is
      // removed, and jsdom may leave the (now detached) node named.
      const active = document.activeElement
      const ours = !active || !active.isConnected || active === document.body || root.contains(active)

      if (target?.isConnected && !target.closest('[inert]') && ours) {
        target.focus({ preventScroll: true })
      }
    }
  }, [page])

  return ref
}

interface OverlayViewProps {
  children: ReactNode
  onClose: () => void
  /** Redesign page: a Back arrow at the card's top-start corner that leaves the page (`onClose`
   *  returns to the route it was opened from). Escape does the same. */
  back?: boolean
  /** What the Back arrow does instead of `onClose` (Escape still closes): a detail page steps
   *  back to its own home. */
  onBack?: () => void
  closeLabel?: string
  contentClassName?: string
  /** Chrome pinned to the card's top edge, horizontally centered and riding
   *  the border half-in half-out (e.g. the Settings search pill). Rendered
   *  beside the card, not inside it — the card clips its own overflow. */
  edgeBadge?: ReactNode
  headerContent?: ReactNode
  /** Top-level rail pages (e.g. Routines) omit the floating top-right close button in Portal shell. */
  hideClose?: boolean
  rootClassName?: string
  /** Controls rendered on the close button's row, to its left. They ride the
   *  titlebar strip, so keep them titlebar-sized and quiet. */
  titlebarActions?: ReactNode
}

function ClassicOverlayTitlebar({
  closeLabel,
  headerContent,
  onClose,
  titlebarActions
}: {
  closeLabel: string
  headerContent?: ReactNode
  onClose: () => void
  titlebarActions?: ReactNode
}) {
  return (
    <div
      className="pointer-events-none absolute inset-x-0 top-0 z-10 h-[calc(var(--titlebar-height)+0.1875rem)] [-webkit-app-region:drag]"
      data-window-drag=""
    >
      {headerContent && (
        <div className="pointer-events-auto absolute left-1/2 top-[calc(0.5rem+var(--titlebar-height)/2)] -translate-x-1/2 -translate-y-1/2 [-webkit-app-region:no-drag]">
          {headerContent}
        </div>
      )}
      <div className="pointer-events-auto absolute right-[var(--titlebar-tools-right,0.75rem)] top-[calc(0.1875rem+var(--titlebar-height)/2)] flex -translate-y-1/2 items-center gap-1.5 [-webkit-app-region:no-drag]">
        {titlebarActions}
        <Button
          aria-label={closeLabel}
          className="text-(--ui-text-tertiary) hover:bg-(--chrome-action-hover) hover:text-foreground"
          onClick={onClose}
          size="icon-titlebar"
          variant="ghost"
        >
          <TitlebarIcon name="close" />
        </Button>
      </div>
    </div>
  )
}

function PortalOverlayChrome({
  back = false,
  closeLabel,
  edgeBadge,
  hideClose = false,
  onBack,
  onClose,
  titlebarActions
}: {
  back?: boolean
  closeLabel: string
  edgeBadge?: ReactNode
  hideClose?: boolean
  onBack?: () => void
  onClose: () => void
  titlebarActions?: ReactNode
}) {
  const { t } = useI18n()
  const hasSidebar = useStore($pageHasSidebar)
  const openSheet = useStore($openSheet)
  const targetSheet = hasSidebar ? 'page' : 'nav'
  const sheetOpen = openSheet === targetSheet

  return (
    <>
      <ShellSheetScrim />
      <div
        className={cn(
          'pointer-events-auto absolute start-[var(--portal-space-tight)] top-[var(--portal-space-tight)] z-20 flex items-center gap-1.5 [-webkit-app-region:no-drag] rtl:start-[max(var(--portal-space-tight),var(--window-controls-right,0px))]',
          !back && 'sm:hidden'
        )}
        data-slot="overlay-chrome-start"
      >
        <Button
          aria-expanded={sheetOpen}
          aria-label={sheetOpen ? t.titlebar.hideSidebar : t.titlebar.showSidebar}
          className="portal-chrome-button sm:hidden"
          data-slot="overlay-nav-toggle"
          onClick={() => toggleShellSheet(targetSheet)}
          size="icon-titlebar"
          type="button"
          variant="ghost"
        >
          <TitlebarIcon name={sheetOpen ? 'layout-sidebar-left' : 'layout-sidebar-left-off'} />
        </Button>
        {back && (
          <Tip label={t.common.back} placement="toolbar">
            <Button
              aria-label={t.common.back}
              className="portal-chrome-button"
              data-slot="overlay-back"
              onClick={onBack ?? onClose}
              size="icon-titlebar"
              type="button"
              variant="ghost"
            >
              <TitlebarIcon className="rtl:-scale-x-100" name="arrow-left" />
            </Button>
          </Tip>
        )}
      </div>
      {(titlebarActions || !hideClose) && (
        // The close rides the window's end edge, where Windows/Linux paint their native caption
        // buttons: clear their real footprint (--window-controls-right) rather than sitting on the
        // native X. They stay on the physical right in RTL, so the end edge only needs it in LTR.
        <div
          className="pointer-events-auto absolute end-[var(--portal-space-tight)] sm:end-[max(var(--portal-space-tight),var(--window-controls-right,0px))] top-[var(--portal-space-tight)] z-20 flex items-center gap-1.5 [-webkit-app-region:no-drag] rtl:end-[var(--portal-space-tight)]"
          data-slot="overlay-chrome-end"
        >
          {titlebarActions}
          {!hideClose && (
            <Button
              aria-label={closeLabel}
              className="portal-chrome-button"
              onClick={onClose}
              size="icon-titlebar"
              type="button"
              variant="ghost"
            >
              <TitlebarIcon name="close" />
            </Button>
          )}
        </div>
      )}
      {edgeBadge && (
        <div className="absolute left-1/2 top-[var(--portal-space-tight)] z-20 -translate-x-1/2">{edgeBadge}</div>
      )}
    </>
  )
}

export function OverlayView({
  back = false,
  children,
  onClose,
  closeLabel = translateNow('common.close'),
  contentClassName,
  edgeBadge,
  headerContent,
  hideClose = false,
  onBack,
  rootClassName,
  titlebarActions
}: OverlayViewProps) {
  const page = usePortalShell()
  const inTile = useContext(RouteTileContext)
  const titlebarHeight = useTitlebarHeight()
  const surfaceRef = usePageOverlayFocus(page && !inTile)
  // The shell publishes the native caption buttons' footprint only to its own subtree, and an
  // overlay renders beside that subtree, not inside it — so a page that runs flush to the window's
  // end (below) would read 0 and put its close button on top of the native X on Windows/Linux.
  // Re-pin the real footprint here, exactly as --titlebar-height is re-pinned.
  const nativeControlsReserve = useNativeWindowControlsReserve()

  const closeOverlay = () => {
    triggerHaptic('close')
    onClose()
  }

  // Esc dismisses every full-viewport OverlayView-based overlay. Inside a split tile the user is
  // working beside chat, so bare Escape must not dismiss the tile.
  useEffect(() => {
    if (inTile) {
      return
    }

    const releaseLayer = pushEscapeLayer(ESCAPE_PRIORITY.overlay)

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented || !isTopEscapeLayer(ESCAPE_PRIORITY.overlay)) {
        return
      }

      event.preventDefault()
      triggerHaptic('close')
      onClose()
    }

    window.addEventListener('keydown', onKeyDown)

    return () => {
      window.removeEventListener('keydown', onKeyDown)
      releaseLayer()
    }
  }, [inTile, onClose])

  return (
    <div
      className={cn(
        inTile
          ? 'relative flex h-full min-h-0 w-full flex-col overflow-hidden bg-background outline-none'
          : [
              'fixed z-50',
              // The redesign's page card sits in the workspace frame: flush at the rail's edge and
              // 6px from the window's top, end and floor (portal-shell.css insets the surface). The
              // classic overlay keeps its floating card under the compact band.
              page
                ? 'bottom-0 start-(--global-nav-width) end-0 top-0 bg-background outline-none'
                : 'inset-0 bg-black/22 p-[calc(var(--titlebar-height)+0.625rem)] sm:p-[calc(var(--titlebar-height)+0.875rem)]'
            ]
      )}
      // Every OverlayView-based overlay (settings, command-center, agents, cron,
      // profiles, star map, …) covers the chat while the composer stays mounted
      // beneath it. This marker tells `composerFocusBlockedBySurface` to stand
      // the global type-to-focus / soft `/` / Enter down, so keystrokes don't
      // leak into the hidden composer (and the overlay's own bare-key shortcuts,
      // e.g. star map's Space, keep working).
      data-in-tile={inTile || undefined}
      data-overlay-surface=""
      data-page-surface={page || undefined}
      onClick={event => {
        if (!page && event.target === event.currentTarget) {
          closeOverlay()
        }
      }}
      ref={surfaceRef}
      role="presentation"
      // Window-level chrome: overlays always clear the real titlebar. The
      // contrib shell zeroes --titlebar-height for CONTENT areas (panes sit
      // below its in-flow title bar), and CSS vars inherit through the DOM —
      // so a fixed overlay mounted inside a zone would read 0 and bleed to
      // the edges. Re-pin the real height at the overlay root.
      // Classic's card insets from its compact band on every host, as on main.
      // --window-controls-right is the native caption buttons' footprint for the
      // redesign page, whose card runs flush to the window's end.
      style={
        inTile
          ? undefined
          : ({
              '--titlebar-height': `${page ? titlebarHeight : TITLEBAR_HEIGHT}px`,
              ...(page ? { '--window-controls-right': nativeControlsReserve } : null)
            } as CSSProperties)
      }
      // A redesign page's container is programmatically focused (usePageOverlayFocus) so Tab enters
      // the page; it is not a control, so it stays out of the tab order and draws no focus ring.
      tabIndex={page && !inTile ? -1 : undefined}
    >
      <div className="relative h-full min-h-0">
        <div
          className={cn(
            'relative flex h-full min-h-0 flex-col overflow-hidden bg-(--ui-chat-surface-background)',
            !page && !inTile && 'rounded-xl border border-(--ui-stroke-secondary) shadow-md',
            rootClassName
          )}
          // Marks the card as a RAISED surface for window glass: while the field
          // behind it thins to show the desktop, this card stays near-opaque
          // (see the [data-glass-raised] rules in styles.css). Inert otherwise.
          data-glass-raised=""
        >
          {!page && !inTile && (
            <ClassicOverlayTitlebar
              closeLabel={closeLabel}
              headerContent={headerContent}
              onClose={closeOverlay}
              titlebarActions={titlebarActions}
            />
          )}

          {/* No top padding here: the split-layout columns own their own
              titlebar clearance so their backgrounds run flush to the card top
              (otherwise the card surface shows as a gap above the sidebar). */}
          <div className={cn('min-h-0 flex flex-1 flex-col', contentClassName)}>{children}</div>
        </div>

        {/* Sibling of the card, not a child: the card clips its own overflow
            (rounded corners), and the badge deliberately straddles the top
            border — half above, half below. */}
        {!page && !inTile && edgeBadge && (
          // Straddles the card's top border, so it overlaps the drag band above.
          <div className="absolute left-1/2 top-0 z-20 -translate-x-1/2 -translate-y-1/2 [-webkit-app-region:no-drag]">
            {edgeBadge}
          </div>
        )}

        {/* The redesign page has no band: its own header scrolls with the content. A quiet close
            control floats at the card's top-end corner, clear of the scrolling page. */}
        {page && !inTile && (
          <PortalOverlayChrome
            back={back}
            closeLabel={closeLabel}
            edgeBadge={edgeBadge}
            hideClose={hideClose}
            onBack={onBack}
            onClose={closeOverlay}
            titlebarActions={titlebarActions}
          />
        )}
      </div>
    </div>
  )
}
