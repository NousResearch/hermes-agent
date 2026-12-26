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

import { $widthClass } from '@/app/redesign/breakpoints'
import { CompactNavRow } from '@/app/shell/compact-nav'
import { useNativeWindowControlsReserve } from '@/app/shell/hooks/use-window-controls-overlay-width'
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

  // Capture the opener and restore it in useLayoutEffect cleanup so restore runs
  // before CoveredRegion's useFocusReturn (route-cover.tsx) claims focus on body.
  useLayoutEffect(() => {
    const root = ref.current

    if (!page || !root) {
      return
    }

    const active = document.activeElement

    if (active instanceof HTMLElement && active !== document.body && !root.contains(active)) {
      restoreTo.current = active
    }

    return () => {
      const target = restoreTo.current
      restoreTo.current = null

      // Hand focus back unless the user has since moved it somewhere real. The overlay's own
      // container counts as ours to give up: browsers drop focus to `<body>` when the focused node is
      // removed, and jsdom may leave the (now detached) node named.
      const current = document.activeElement
      const ours = !current || !current.isConnected || current === document.body || root.contains(current)

      if (target?.isConnected && !target.closest('[inert]') && ours) {
        target.focus({ preventScroll: true })
      }
    }
  }, [page])

  // Keep the initial root.focus in a passive effect so it does not force a
  // synchronous style/layout flush immediately after inserting the overlay DOM.
  useEffect(() => {
    const root = ref.current

    if (!page || !root) {
      return
    }

    // A descendant that already autofocused itself owns focus; don't yank it back to the container.
    if (!root.contains(document.activeElement)) {
      root.focus({ preventScroll: true })
    }
  }, [page])

  return ref
}

interface OverlayViewProps {
  children: ReactNode
  onClose: () => void
  /** A detail page's Back arrow and Escape go to its parent. At the root (`null`) neither
   *  dismisses the page. Other overlays omit this and still close on Escape. */
  onBack?: (() => void) | null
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

function OverlayBackButton({ onBack }: { onBack: () => void }) {
  const { t } = useI18n()

  return (
    <Tip label={t.common.back} placement="toolbar">
      <Button
        aria-label={t.common.back}
        className="portal-chrome-button"
        data-slot="overlay-back"
        onClick={onBack}
        size="icon-titlebar"
        type="button"
        variant="ghost"
      >
        <TitlebarIcon className="rtl:-scale-x-100" name="arrow-left" />
      </Button>
    </Tip>
  )
}

/** The compact window's page-overlay titlebar: one 48px navigation row above the page, holding the
 *  menu before the title, a detail page's Back beside it, and the page's close at the end. Nothing
 *  floats over the page's first words at this width (HADESK-999). */
function CompactOverlayChrome({
  closeLabel,
  edgeBadge,
  hideClose = false,
  onBack,
  onClose,
  titlebarActions
}: {
  closeLabel: string
  edgeBadge?: ReactNode
  hideClose?: boolean
  onBack?: (() => void) | null
  onClose: () => void
  titlebarActions?: ReactNode
}) {
  return (
    <>
      <ShellSheetScrim />
      <div className="portal-compact-nav-header" data-slot="overlay-chrome-compact">
        {edgeBadge && (
          <div className="absolute left-1/2 top-1/2 z-20 -translate-x-1/2 -translate-y-1/2">{edgeBadge}</div>
        )}
        <CompactNavRow>
          {onBack && <OverlayBackButton onBack={onBack} />}
          <div className="ms-auto flex shrink-0 items-center gap-1.5" data-slot="overlay-chrome-end">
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
        </CompactNavRow>
      </div>
    </>
  )
}

/** The redesigned overlay's floating chrome at medium and wide widths: Back at the leading edge and
 *  the page's close at the window's end. Compact windows swap it for the in-flow navigation row. */
function PortalOverlayChrome({
  closeLabel,
  edgeBadge,
  hideClose = false,
  onBack,
  onClose,
  titlebarActions
}: {
  closeLabel: string
  edgeBadge?: ReactNode
  hideClose?: boolean
  onBack?: (() => void) | null
  onClose: () => void
  titlebarActions?: ReactNode
}) {
  return (
    <>
      <ShellSheetScrim />
      {onBack && (
        <div
          className="pointer-events-auto absolute start-[var(--portal-space-tight)] top-[var(--portal-space-tight)] z-20 flex items-center gap-1.5 [-webkit-app-region:no-drag] rtl:start-[max(var(--portal-space-tight),var(--window-controls-right,0px))]"
          data-slot="overlay-chrome-start"
        >
          <OverlayBackButton onBack={onBack} />
        </div>
      )}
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

interface OverlayChromeProps {
  closeLabel: string
  edgeBadge?: ReactNode
  headerContent?: ReactNode
  hideClose?: boolean
  onBack?: (() => void) | null
  onClose: () => void
  titlebarActions?: ReactNode
}

/** The chrome that lives at the top of the overlay card: classic's drag band, or the compact page's
 *  one navigation row. */
function OverlayCardChrome({
  page,
  compact,
  inTile,
  ...props
}: OverlayChromeProps & { compact: boolean; inTile: boolean; page: boolean }) {
  if (!page && !inTile) {
    return (
      <ClassicOverlayTitlebar
        closeLabel={props.closeLabel}
        headerContent={props.headerContent}
        onClose={props.onClose}
        titlebarActions={props.titlebarActions}
      />
    )
  }

  if (page && !inTile && compact) {
    return (
      <CompactOverlayChrome
        closeLabel={props.closeLabel}
        edgeBadge={props.edgeBadge}
        hideClose={props.hideClose}
        onBack={props.onBack}
        onClose={props.onClose}
        titlebarActions={props.titlebarActions}
      />
    )
  }

  return null
}

/** The chrome beside the card: classic's straddling badge, or a redesigned page's floating rail at
 *  medium and wide widths (compact uses the row inside the card). */
function OverlayFloatingChrome({
  page,
  compact,
  inTile,
  ...props
}: OverlayChromeProps & { compact: boolean; inTile: boolean; page: boolean }) {
  if (!page && !inTile) {
    return props.edgeBadge ? (
      <div className="absolute left-1/2 top-0 z-20 -translate-x-1/2 -translate-y-1/2 [-webkit-app-region:no-drag]">
        {props.edgeBadge}
      </div>
    ) : null
  }

  if (!inTile && !compact) {
    return (
      <PortalOverlayChrome
        closeLabel={props.closeLabel}
        edgeBadge={props.edgeBadge}
        hideClose={props.hideClose}
        onBack={props.onBack}
        onClose={props.onClose}
        titlebarActions={props.titlebarActions}
      />
    )
  }

  return null
}

export function OverlayView({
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
  const compact = useStore($widthClass) === 'compact'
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

  // A full-page overlay owns Escape even at its root. A split tile beside chat does not.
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
      if (onBack !== null) {
        triggerHaptic('close')
        const dismiss = onBack ?? onClose
        dismiss()
      }
    }

    window.addEventListener('keydown', onKeyDown)

    return () => {
      window.removeEventListener('keydown', onKeyDown)
      releaseLayer()
    }
  }, [inTile, onBack, onClose])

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
          <OverlayCardChrome
            closeLabel={closeLabel}
            compact={compact}
            edgeBadge={edgeBadge}
            headerContent={headerContent}
            hideClose={hideClose}
            inTile={inTile}
            onBack={onBack}
            onClose={closeOverlay}
            page={page}
            titlebarActions={titlebarActions}
          />

          {/* No top padding here: the split-layout columns own their own
              titlebar clearance so their backgrounds run flush to the card top
              (otherwise the card surface shows as a gap above the sidebar). */}
          <div className={cn('min-h-0 flex flex-1 flex-col', contentClassName)}>{children}</div>
        </div>

        {/* Sibling of the card, not a child: the card clips its own overflow (rounded corners),
            and classic's badge deliberately straddles the top border. */}
        <OverlayFloatingChrome
          closeLabel={closeLabel}
          compact={compact}
          edgeBadge={edgeBadge}
          hideClose={hideClose}
          inTile={inTile}
          onBack={onBack}
          onClose={closeOverlay}
          page={page}
          titlebarActions={titlebarActions}
        />
      </div>
    </div>
  )
}
