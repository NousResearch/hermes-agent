/**
 * Narrow-viewport edge overlays — the tree's take on the app's hover-reveal
 * collapse. Collapsible panes leave the grid below the sidebar-collapse
 * breakpoint; an edge strip (hover) or PANE_TOGGLE_REVEAL_EVENT (⌘B / ⌘G /
 * titlebar toggles route here on narrow) slides the pane OVER the layout
 * instead of squeezing it. Event reveals pin; hover reveals follow the mouse.
 */

import { useStore } from '@nanostores/react'
import {
  type CSSProperties,
  type MouseEventHandler,
  type ReactNode,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState
} from 'react'

import { useCloseOnBack } from '@/app/hooks/use-close-on-back'
import { useTitlebarHeight } from '@/app/shell/use-touch-titlebar'
import { PaneTab, PaneTabLabel, PaneTabStrip } from '@/components/ui/pane-tab'
import { usePaneTabKeyboard } from '@/components/ui/pane-tab-keyboard'
import { ContribBoundary, ContribRender } from '@/contrib/react/boundary'
import { useContributions } from '@/contrib/react/use-contributions'
import { contributionById, registry } from '@/contrib/registry'
import type { Contribution } from '@/contrib/types'
import { ESCAPE_PRIORITY, isTopEscapeLayer, pushEscapeLayer } from '@/lib/escape-layers'
import { hostHas } from '@/lib/host-capabilities'
import { $touchPointer } from '@/lib/touch-interaction'
import { cn } from '@/lib/utils'
import { $edgeHoverReveal } from '@/store/edge-hover-reveal'
import { $chatOnboardingSolo } from '@/store/onboarding-intro'
import { $paneStates } from '@/store/panes'
import { $userSessionOpenRevision, LAUNCH_USER_SESSION_OPEN } from '@/store/session-open-intent'
import { usePortalShell } from '@/store/shell-variant'

import { PANE_TOGGLE_REVEAL_EVENT } from '../..'
import { useWindowControlsOverlap, windowControlsDragOverlap } from '../../geometry'
import { $narrowOverlayPaneIds, $shownOverlayPane } from '../../narrow-overlay-state'
import { NO_PANE_GROUP } from '../../pane-visibility'
import { $expandedPane } from '../expanded-pane'
import { allPaneIds, findGroupOfPane, group, type GroupNode, type LayoutNode } from '../model'
import {
  $hiddenTreePanes,
  $layoutTree,
  $narrowViewport,
  activateTreePane,
  isCollapsePane,
  noteActiveTreeGroup
} from '../store'
import { $routeCollapsedPanes } from '../store-route-collapse'

import { KeepAlivePaneSlot, useStablePaneHosts } from './keep-alive-panes'
import { fixedTrackSize, paneChrome, type TrackContext } from './track-model'
import { useZoneHeader } from './zone-header-provider'

/** A zone as the overlay draws it: open, however it is folded in the docked layout. */
const opened = (zone: GroupNode): GroupNode => (zone.minimized ? { ...zone, minimized: undefined } : zone)

/** The width a revealed narrow overlay sizes itself to: the SAME resolution
 *  the pane's zone uses while docked — declared max() refined by the live
 *  widthOverride of the zone's shown panes (fixedTrackSize) — so the overlay
 *  and the docked zone can never disagree. Falls back to the pane's declared
 *  `data.width` (then 18rem) when no zone claims the pane. Pure, so the
 *  regression test asserts the resolution itself (jsdom's CSSOM drops the
 *  `min()` wrapper from style.width, hiding the rendered result). */
export function narrowOverlayWidth(ctx: TrackContext, tree: LayoutNode | null, revealed: Contribution): string {
  if (!tree) {
    return paneChrome(revealed).width ?? '18rem'
  }

  const zone = findGroupOfPane(tree, revealed.id)
  const track = zone ? fixedTrackSize(opened(zone), 'row', ctx) : null

  return track ?? paneChrome(revealed).width ?? '18rem'
}

interface OverlayStyleInput {
  /** The page in it fills the window (tree/expanded-pane.ts). */
  expanded?: boolean
  /** The revealed zone is the chat sidebar's (it holds the core `sessions` pane). */
  chatSidebar: boolean
  overlayWidth: string | null
  portal: boolean
  side: 'left' | 'right'
  titlebarHeight: number
  wcOverlap: { height: number; y: number } | null
}

/** Match the pane's docked width (sessions ~237px, files its rail width) instead of a fat fixed
 *  20rem — capped for tiny screens. The top inset keeps the tab strip below the band on the browser
 *  host and in the redesign, else below the native window controls (macOS traffic lights); the
 *  spacer the overlay draws keeps that band draggable, mirroring TreeGroup's reservation. The
 *  redesign's left overlay is a sheet (portal-shell.css places it past the rail): the chat sidebar
 *  takes the sheet token; any other pane (a plugin's) keeps the width it declared, within the room
 *  a sheet may take. */
export function overlayStyle({ expanded, ...input }: OverlayStyleInput): CSSProperties {
  return { ...sheetStyle(input), ...(expanded && { maxWidth: '100%', width: '100%' }) }
}

function sheetStyle({
  chatSidebar,
  overlayWidth,
  portal,
  side,
  titlebarHeight,
  wcOverlap
}: Omit<OverlayStyleInput, 'expanded'>): CSSProperties {
  const underBand = portal || hostHas('narrowOverlayChrome')
  const controlsTop = wcOverlap ? wcOverlap.y + wcOverlap.height : undefined

  if (portal && side === 'left') {
    return {
      paddingTop: titlebarHeight,
      width: chatSidebar
        ? 'var(--portal-sheet-panel-width)'
        : `min(${overlayWidth ?? '18rem'}, var(--portal-sheet-panel-max-width))`
    }
  }

  // The redesign's right sheet gets its top padding from CSS: the band inset normally, and the
  // 34px self-drawn window-control bar under [data-window-controls-end] (portal-shell.css). The
  // global/developer rails take space outside this overlay's layout root. Its viewport cap is in
  // screen px, so Webapp zoom > 100% divides it by the UI scale like the left sheet's.
  if (portal) {
    return {
      maxWidth: 'var(--portal-sheet-end-max-width, 100%)',
      width: `min(${overlayWidth ?? '18rem'}, calc(85vw / var(--browser-ui-scale, 1)))`
    }
  }

  return { paddingTop: underBand ? titlebarHeight : controlsTop, width: `min(${overlayWidth ?? '18rem'}, 85vw)` }
}

/** A touch screen has no hover to leave the overlay by, so the browser host closes it on a tap
 *  outside; the redesign's sheet does on every host. Native classic lets that click reach the app
 *  and keeps the overlay until Escape, the toggle or hover-out. */
const dismissesOnTapOutside = (portal: boolean) => portal || hostHas('tapOutsideDismiss')

/** A touch screen synthesizes mouse enters on every tap, so in the redesign, where the band's menu
 *  opens the sheet, a tap near the edge would re-open a sheet the user just closed. */
export const revealsOnHover = (portal: boolean, touch: boolean, edgeHoverReveal: boolean) =>
  edgeHoverReveal && !(portal && touch)

const sideOf = (pane: Contribution) => (paneChrome(pane).placement === 'left' ? 'left' : 'right')

/** The panes `active`'s overlay has tabs for, in layout order: its zone's. The redesign's right sheet is
 *  the whole side instead. A layout may keep each tool in a zone of its own, and the sheet is the only
 *  place they show; listing them here is what keeps the saved layout out of it. */
export function overlayPanes(
  tree: LayoutNode | null,
  collapsibles: readonly Contribution[],
  active: Contribution,
  portal: boolean
): Contribution[] {
  const zone = tree ? findGroupOfPane(tree, active.id) : null

  if (!tree || !zone) {
    return [active]
  }

  const chats = findGroupOfPane(tree, 'sessions')
  const wholeSide = portal && zone !== chats && sideOf(active) === 'right'

  const ids = wholeSide ? allPaneIds(tree).filter(id => !chats?.panes.includes(id)) : zone.panes

  return ids
    .map(id => collapsibles.find(pane => pane.id === id))
    .filter((pane): pane is Contribution => pane !== undefined && (!wholeSide || sideOf(pane) === 'right'))
}

const NO_ZONE = group([])

interface OverlayStripProps {
  activeId: string
  children: ReactNode
  /** The strip's own tools were pressed: a menu they open must not lose the overlay to a hover-out. */
  onUseTools: () => void
  shown: readonly string[]
  zone: GroupNode | null
}

/** The overlay's tab row, with the zone's own tools at its end: the redesign's side panel has its "+"
 *  there. A lone pane in a zone with no such tools keeps the stripless form. */
function OverlayStrip({ activeId, children, onUseTools, shown, zone }: OverlayStripProps) {
  const panes = useContributions('panes')

  const { stripTrailing } = useZoneHeader(zone ? opened(zone) : NO_ZONE, {
    active: activeId,
    isCollapsePane,
    paneFor: id => contributionById(panes, id),
    shown
  })

  if (shown.length <= 1 && !stripTrailing) {
    return null
  }

  return (
    <PaneTabStrip
      trailing={
        stripTrailing && (
          <div className="flex shrink-0 items-center" onPointerDownCapture={onUseTools}>
            {stripTrailing}
          </div>
        )
      }
    >
      {children}
    </PaneTabStrip>
  )
}

/** Hover-intent strips on each edge that has a collapsed pane. */
function EdgeStrips({ onEnter, sides }: { onEnter: (side: string) => void; sides: readonly string[] }) {
  return sides.map(side => (
    <div
      className={cn('absolute inset-y-0 z-30 w-1.5', side === 'left' ? 'left-0' : 'right-0')}
      data-narrow-overlay-edge={side}
      key={side}
      onMouseEnter={() => onEnter(side)}
    />
  ))
}

export function NarrowOverlays() {
  const titlebarHeight = useTitlebarHeight()
  // The redesign draws a revealed pane as a sheet on every host (app/shell/shell-sheet.ts): a visible
  // scrim that a tap dismisses, the panel starting under the band, sized by its sheet token.
  const portal = usePortalShell()
  const touchPointer = useStore($touchPointer)
  const edgeHoverReveal = useStore($edgeHoverReveal)
  const narrow = useStore($narrowViewport)
  const solo = useStore($chatOnboardingSolo)
  const tree = useStore($layoutTree)
  const panes = useContributions('panes')
  const paneStates = useStore($paneStates)
  const stableHosts = useStablePaneHosts()
  const hiddenPanes = useStore($hiddenTreePanes)
  const routeCollapsed = useStore($routeCollapsedPanes)
  const expandedPane = useStore($expandedPane)
  const [reveal, setReveal] = useState<{ id: string; pinned: boolean } | null>(null)

  // A chat opened from this drawer is an explicit open intent: dismiss the
  // Portal sheet so the transcript it revealed is actually visible. Keyed on the
  // intent revision, NOT on $activeSessionId — choosing a chat that is already
  // on screen (a tile, or main) moves focus without changing the active id,
  // and the sheet has to close in that case too. Listen rather than subscribe
  // so mounting or toggling into Portal after an earlier open never dismisses a
  // revealed drawer, and keep Classic pinned overlays untouched.
  useEffect(() => {
    if (!portal) {
      return
    }

    return $userSessionOpenRevision.listen(revision => {
      if (revision !== LAUNCH_USER_SESSION_OPEN) {
        setReveal(null)
      }
    })
  }, [portal])

  // The revealed overlay spans the full viewport height (inset-y-0 below), so
  // its tab strip starts at the top edge — under the native window controls
  // (macOS traffic lights) when the sidebar is on the left. Reserve their rect
  // the same way a docked zone does (TreeGroup's wcOverlap -> paddingTop plus
  // an absolute drag-region spacer so the band stays a window-drag target).
  const overlayRef = useRef<HTMLDivElement>(null)
  const outsidePress = useRef<{ id: number; x: number; y: number } | null>(null)
  const wcOverlap = useWindowControlsOverlap(overlayRef, reveal !== null)
  const wcDragOverlap = windowControlsDragOverlap(wcOverlap)

  const onMouseLeave = useCallback<MouseEventHandler<HTMLDivElement>>(event => {
    // The overlay's chrome and its stable guest are DOM siblings, but one
    // hover boundary. Crossing between them must not dismiss an unpinned pane.
    const next = event.relatedTarget

    if (next instanceof Element && next.closest('[data-narrow-overlay], [data-pane-overlay]')) {
      return
    }

    setReveal(current => (current?.pinned ? current : null))
  }, [])

  // Own an Escape layer only while something is revealed, so Escape closes the
  // overlay only when it's the top layer (never under a dialog / edit mode).
  const revealActive = reveal !== null
  useEffect(() => (revealActive ? pushEscapeLayer(ESCAPE_PRIORITY.narrowOverlay) : undefined), [revealActive])

  const inTree = useMemo(() => new Set(tree ? allPaneIds(tree) : []), [tree])

  const collapsibles = useMemo(
    // Solo adopts sidebar panes without their surrounding sidebar chrome.
    // Suppress every reveal path while those panes are intentionally hidden.
    () =>
      solo
        ? []
        : panes.filter(
            p => paneChrome(p).collapsible && inTree.has(p.id) && !hiddenPanes.has(p.id) && !routeCollapsed.has(p.id)
          ),
    [solo, panes, inTree, hiddenPanes, routeCollapsed]
  )

  useEffect(() => {
    const active = narrow && !solo && reveal ? collapsibles.find(p => p.id === reveal.id) : undefined
    const visible = active ? overlayPanes(tree, collapsibles, active, portal) : []
    // The REVEALED pane's ids lead, its zone mates and aliases behind (the set's readers name the
    // sheet on screen from its first entry: closeOpenSheet, the band's side buttons). Only the
    // revealed pane's own id closes the overlay on a native window, so the order is load-bearing.
    const ordered = active ? [active, ...visible.filter(p => p.id !== active.id)] : []
    const before = [...$narrowOverlayPaneIds.get()]
    $narrowOverlayPaneIds.set(new Set(ordered.flatMap(p => [p.id, ...(paneChrome(p).revealAliases ?? [])])))

    // The pane on show left (its tab closed): go on to a tab in front of its zone, else any, else close.
    // Left armed, the overlay would come back by itself with the pane. One asked for before React has
    // rendered it was not on show yet, and waits.
    if (reveal && !active && before.includes(reveal.id)) {
      const left = portal ? before.filter(id => collapsibles.some(p => p.id === id)) : []
      const id = left.find(mate => tree && findGroupOfPane(tree, mate)?.active === mate) ?? left[0]
      setReveal(id ? { ...reveal, id } : null)
    }
  }, [narrow, solo, reveal, collapsibles, tree, portal])

  useEffect(() => () => $narrowOverlayPaneIds.set(new Set()), [])

  // ⌘B / ⌘G's narrow branch dispatches the app's toggle-reveal event with the
  // REAL pane id — accept those via each contribution's revealAliases.
  useEffect(() => {
    if (!narrow || solo) {
      setReveal(null)

      return
    }

    const onToggle = (event: Event) => {
      const detail = (event as CustomEvent<{ id?: string; mode?: 'close' | 'open' | 'toggle' }>).detail
      const id = detail?.id

      if (!id) {
        return
      }

      // Open actions can unhide a pane and dispatch before React paints that change.
      const currentTree = $layoutTree.get()

      // The registry, not the last render's panes: "+" makes a Browser and shows it in one press.
      const match = registry
        .getArea('panes')
        .find(
          p =>
            paneChrome(p).collapsible &&
            !$hiddenTreePanes.get().has(p.id) &&
            !$routeCollapsedPanes.get().has(p.id) &&
            currentTree &&
            findGroupOfPane(currentTree, p.id) &&
            (p.id === id || paneChrome(p).revealAliases?.includes(id))
        )

      if (!match) {
        return
      }

      // `open`/`close` are explicit intents (programmatic reveal, titlebar show);
      // `toggle` (default) is the ⌘B/⌘G flip.
      const mode = detail?.mode ?? 'toggle'
      setReveal(current => {
        if (mode === 'open') {
          return { id: match.id, pinned: true }
        }

        if (mode === 'close') {
          // The browser host's titlebar Hide names the zone (its alias) while a
          // zone mate may be showing; native close names one pane, as on main.
          const currentTree = $layoutTree.get()

          const targetZone =
            currentTree && hostHas('narrowOverlayChrome') ? findGroupOfPane(currentTree, match.id) : null

          return current && (current.id === match.id || targetZone?.panes.includes(current.id)) ? null : current
        }

        return current?.id === match.id && current.pinned ? null : { id: match.id, pinned: true }
      })
    }

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== 'Escape' || event.defaultPrevented || !isTopEscapeLayer(ESCAPE_PRIORITY.narrowOverlay)) {
        return
      }

      // Nothing on show: the key is the chat's.
      if (!$shownOverlayPane.get()) {
        return
      }

      event.preventDefault()
      setReveal(null)
    }

    window.addEventListener(PANE_TOGGLE_REVEAL_EVENT, onToggle)
    window.addEventListener('keydown', onKeyDown)

    return () => {
      window.removeEventListener(PANE_TOGGLE_REVEAL_EVENT, onToggle)
      window.removeEventListener('keydown', onKeyDown)
    }
  }, [narrow, solo])

  const revealed = reveal ? collapsibles.find(p => p.id === reveal.id) : undefined
  const sides = [...new Set(collapsibles.map(sideOf))]
  const closeReveal = useCallback(() => setReveal(null), [])
  useCloseOnBack(revealed !== undefined, closeReveal)

  // Size the overlay the way the pane's zone is sized while docked: declared
  // width refined by the user's drag override (fixedTrackSize), so a pane the
  // user narrowed stays narrowed here too — reading only data.width would
  // reset the overlay to the declared size on every reveal.
  const overlayWidth = revealed
    ? narrowOverlayWidth(
        { paneFor: id => contributionById(panes, id), paneGone: () => false, overrides: paneStates },
        tree,
        revealed
      )
    : null

  // The revealed pane's ZONE-mates that also left the grid (the sessions zone
  // stacks SESSIONS | BOTS): the overlay mirrors the zone's tab strip so a
  // pane docked into a collapsed zone stays reachable on narrow viewports —
  // without this, only the zone's first pane ever surfaces again.
  const zonePanes = revealed ? overlayPanes(tree, collapsibles, revealed, portal) : []

  const pickTab = (id: string) => {
    setReveal(current => ({ id, pinned: current?.pinned ?? false }))
    const zone = portal && tree ? findGroupOfPane(tree, id) : null

    // The docked strip's own activation, so tab keys, close and the wide window follow the pick.
    if (zone) {
      noteActiveTreeGroup(zone.id)
      activateTreePane(zone.id, id)
    }
  }

  const tabKeyboardProps = usePaneTabKeyboard(
    zonePanes.map(pane => pane.id),
    revealed?.id ?? '',
    overlayRef
  )

  if (!narrow || solo || collapsibles.length === 0) {
    return null
  }

  return (
    <>
      {revealed && dismissesOnTapOutside(portal) && (
        <div
          aria-hidden="true"
          className="absolute inset-0 z-30"
          data-narrow-overlay-backdrop=""
          onPointerCancel={() => {
            outsidePress.current = null
          }}
          onPointerDown={event => {
            if (event.button === 0 && isTopEscapeLayer(ESCAPE_PRIORITY.narrowOverlay)) {
              // Dismissal must not focus the transcript or input underneath.
              event.preventDefault()
              outsidePress.current = { id: event.pointerId, x: event.clientX, y: event.clientY }
            }
          }}
          onPointerLeave={() => {
            outsidePress.current = null
          }}
          onPointerMove={event => {
            const press = outsidePress.current

            if (press && Math.hypot(event.clientX - press.x, event.clientY - press.y) > 8) {
              outsidePress.current = null
            }
          }}
          onPointerUp={event => {
            const press = outsidePress.current
            outsidePress.current = null

            if (press?.id === event.pointerId && isTopEscapeLayer(ESCAPE_PRIORITY.narrowOverlay)) {
              event.preventDefault()
              setReveal(null)
            }
          }}
        />
      )}
      {revealsOnHover(portal, touchPointer, edgeHoverReveal) && (
        <EdgeStrips
          onEnter={side => {
            const first = collapsibles.find(p => sideOf(p) === side)

            if (first) {
              setReveal(current => (current?.pinned ? current : { id: first.id, pinned: false }))
            }
          }}
          sides={sides}
        />
      )}

      {revealed && (
        <div
          className={cn(
            'absolute inset-y-0 z-40 flex flex-col overflow-hidden bg-(--ui-sidebar-surface-background) shadow-2xl',
            sideOf(revealed) === 'left'
              ? 'left-0 border-r border-(--ui-stroke-secondary)'
              : 'right-0 border-l border-(--ui-stroke-secondary)'
          )}
          // Floats OVER the layout, so under glass its surface must mask the
          // panes beneath it — a see-through overlay reads as text bleeding
          // through text. Contract: `[data-glass-opaque]` in styles.css.
          data-glass-opaque=""
          data-narrow-overlay={revealed.id}
          data-narrow-overlay-side={sideOf(revealed)}
          onMouseLeave={onMouseLeave}
          ref={overlayRef}
          style={overlayStyle({
            chatSidebar: zonePanes.some(pane => pane.id === 'sessions'),
            expanded: expandedPane === revealed.id,
            overlayWidth,
            portal,
            side: sideOf(revealed),
            titlebarHeight,
            wcOverlap
          })}
        >
          {wcDragOverlap && (
            <div
              aria-hidden="true"
              className="pointer-events-none absolute z-10 [-webkit-app-region:drag]"
              data-window-controls-drag=""
              style={{
                height: wcDragOverlap.height,
                left: wcDragOverlap.x,
                top: wcDragOverlap.y,
                width: wcDragOverlap.width
              }}
            />
          )}
          {/* Zone-mates share the overlay through the zone's own tab strip
              (SESSIONS | BOTS) — a lone pane keeps the stripless form. */}
          <OverlayStrip
            activeId={revealed.id}
            onUseTools={() => setReveal(current => current && { ...current, pinned: true })}
            shown={zonePanes.map(pane => pane.id)}
            zone={tree && findGroupOfPane(tree, revealed.id)}
          >
            {zonePanes.map(pane => (
              <PaneTab
                {...tabKeyboardProps(pane.id)}
                active={pane.id === revealed.id}
                aria-selected={pane.id === revealed.id}
                data-narrow-overlay-tab={pane.id}
                key={pane.id}
                onActivate={() => pickTab(pane.id)}
                onPointerDown={event => {
                  if (event.button === 0) {
                    event.preventDefault()
                    pickTab(pane.id)
                  }
                }}
                role="tab"
              >
                <PaneTabLabel>{pane.title ?? pane.id}</PaneTabLabel>
              </PaneTab>
            ))}
          </OverlayStrip>
          {stableHosts && paneChrome(revealed).lifecycleKeepAlive ? (
            <div className="relative min-h-0 min-w-0 flex-1">
              <KeepAlivePaneSlot
                groupId={(tree && findGroupOfPane(tree, revealed.id)?.id) || NO_PANE_GROUP}
                headerVisible={zonePanes.length > 1}
                onMouseLeave={onMouseLeave}
                overlay
                paneId={revealed.id}
                visible
              />
            </div>
          ) : (
            <ContribBoundary id={revealed.id}>
              {revealed.render && <ContribRender render={revealed.render} />}
            </ContribBoundary>
          )}
        </div>
      )}
    </>
  )
}
