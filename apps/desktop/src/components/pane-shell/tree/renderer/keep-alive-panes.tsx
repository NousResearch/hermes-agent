import { useStore } from '@nanostores/react'
import {
  createContext,
  type CSSProperties,
  memo,
  type MouseEventHandler,
  type ReactNode,
  useCallback,
  useContext,
  useId,
  useLayoutEffect,
  useRef,
  useState
} from 'react'

import { ContribBoundary, ContribRender } from '@/contrib/react/boundary'
import { useContributions } from '@/contrib/react/use-contributions'
import type { Contribution } from '@/contrib/types'
import { useResizeObserver } from '@/hooks/use-resize-observer'
import { cn } from '@/lib/utils'

import { $layoutEditMode } from '../../edit-mode'
import {
  hiddenPaneProps,
  PaneGroupContext,
  PaneLifecycleContext,
  PaneVisibleContext,
  usePaneVisible
} from '../../pane-visibility'
import { $expandedPane } from '../expanded-pane'
import { $offscreenStartPanes } from '../parked-panes'
import { $collapsedTreeSides, $treePaneEpochs, paneRootSide } from '../store'
import { $routeCollapsedPanes } from '../store-route-collapse'

import { paneChrome } from './track-model'

interface Placement {
  anchor: string
  groupId: string
  headerVisible: boolean
  visible: boolean
  overlay?: boolean
  /** Its zone fills the work area (expanded-zone.ts). */
  expanded?: boolean
  /** Another zone fills the work area, over this one: on screen for its body, out of reach for the user. */
  covered?: boolean
  onMouseLeave?: MouseEventHandler<HTMLDivElement>
  /** The slot fills a window-top zone at the window's inline start/end edge, so
   *  the host takes that panel's outer corner (redesigned shell). */
  windowStart?: boolean
  windowEnd?: boolean
  /** Started off screen (`$offscreenStartPanes`): there is no slot to take a
   *  size from yet, and a page laid out at 0px cannot be clicked. */
  unshown?: boolean
}

const OFFSCREEN_START: Placement = { anchor: 'none', groupId: '', headerVisible: false, unshown: true, visible: false }

type Placements = ReadonlyMap<string, Placement>
type PlacePane = (paneId: string, placement: Placement) => () => void
const PlacementContext = createContext<PlacePane | null>(null)

/** Own the live bodies outside the replaceable split/group tree. Neither React
 * remounts nor DOM moves are safe for a native guest: even moveBefore destroys
 * an Electron webview's guest. Only its CSS anchor and contexts may change. */
export function KeepAlivePanes({ children }: { children: ReactNode }) {
  const panes = useContributions('panes')
  const epochs = useStore($treePaneEpochs)
  const offscreenStarts = useStore($offscreenStartPanes)
  const [placements, setPlacements] = useState<Placements>(() => new Map())

  const place = useCallback<PlacePane>((id, placement) => {
    setPlacements(previous => {
      const current = previous.get(id)

      // Restored background tabs are lazy until first activation.
      if (!placement.visible && !current) {
        return previous
      }

      // A narrow window can keep the pane's docked zone in the grid (Terminal stays there), so the pane
      // has a hidden slot besides the sheet's. That one must not take it off the sheet.
      if (current?.overlay && current.visible && !placement.overlay && !placement.visible) {
        return previous
      }

      // A started body that lands behind another tab still has no slot size.
      const unshown = !placement.visible && current?.unshown

      return new Map(previous).set(id, unshown ? { ...placement, unshown } : placement)
    })

    return () => {
      setPlacements(previous => {
        // A retiring slot must not hide a newer placement of the same pane.
        if (previous.get(id) !== placement) {
          return previous
        }

        return new Map(previous).set(id, { ...placement, visible: false })
      })
    }
  }, [])

  useLayoutEffect(() => {
    setPlacements(previous => {
      // Contribution removal is destruction; placement removal is only Hide.
      const present = new Set(
        panes.filter(pane => pane.render && paneChrome(pane).lifecycleKeepAlive).map(pane => pane.id)
      )

      const retained = [...previous].filter(([id]) => present.has(id))
      const started = [...offscreenStarts].filter(id => present.has(id) && !previous.has(id))

      return retained.length === previous.size && started.length === 0
        ? previous
        : new Map([...retained, ...started.map(id => [id, OFFSCREEN_START] as const)])
    })
  }, [offscreenStarts, panes])

  return (
    <PlacementContext value={place}>
      {children}
      {/* Map insertion order never follows tree order: React must not move a
          surviving guest host when panes or groups are rearranged. */}
      {[...placements].map(([id, placement]) => {
        const pane = panes.find(candidate => candidate.id === id)

        if (!pane?.render || !paneChrome(pane).lifecycleKeepAlive) {
          return null
        }

        return <KeepAlivePaneHost epoch={epochs[id] ?? 0} key={id} pane={pane} placement={placement} />
      })}
    </PlacementContext>
  )
}

interface KeepAlivePaneHostProps {
  pane: Contribution
  placement: Placement
  epoch: number
}

const KeepAlivePaneHost = memo(function KeepAlivePaneHost({ pane, placement, epoch }: KeepAlivePaneHostProps) {
  const ref = useRef<HTMLDivElement>(null)
  const visible = usePaneVisible() && placement.visible
  const outOfReach = !placement.visible || Boolean(placement.covered)

  // Retain native guest coordinates while its placement is absent/minimized.
  // CSS follows the slot during resize; recording dimensions never re-renders
  // a guest or moves its connected host.
  const rememberSize = useCallback(
    (entries: readonly ResizeObserverEntry[]) => {
      const rect = entries[0]?.contentRect

      if (placement.visible && !placement.expanded && rect && rect.width > 0 && rect.height > 0 && ref.current) {
        ref.current.style.setProperty('--pane-kept-width', `${rect.width}px`)
        ref.current.style.setProperty('--pane-kept-height', `${rect.height}px`)
      }
    },
    [placement.expanded, placement.visible]
  )

  useResizeObserver(rememberSize, ref)

  // A host going hidden or covered gives up focus. `inert` alone leaves the focused
  // element (a webview guest) as activeElement, so keystrokes would keep
  // landing in a page the user can no longer see — a hidden session's kept
  // Browser. Blurring hands focus back to the document.
  useLayoutEffect(() => {
    const active = document.activeElement

    if (outOfReach && active instanceof HTMLElement && ref.current?.contains(active)) {
      active.blur()
    }
  }, [outOfReach])

  // Nor may it leave with the focus. A `<webview>` removed while it is focused leaves Chromium
  // believing a page still has it: a click in the next page then focuses nothing, and shortcuts
  // like Ctrl+F act on the chat.
  useLayoutEffect(() => {
    const host = ref.current

    return () => {
      const active = document.activeElement

      if (active instanceof HTMLElement && host?.contains(active)) {
        active.blur()
      }
    }
  }, [])

  return (
    <div
      {...hiddenPaneProps(!placement.visible)}
      aria-hidden={outOfReach || undefined}
      // Local stacking contains guest chrome below tree sashes/edit/drop veils.
      className={cn(
        'overflow-auto',
        // A fixed zone's slot can only anchor a fixed box.
        placement.expanded ? 'fixed' : 'absolute',
        placement.overlay || placement.expanded ? 'z-40' : 'z-0',
        !placement.visible && 'pointer-events-none invisible'
      )}
      data-pane-host={pane.id}
      data-pane-overlay={placement.overlay || undefined}
      data-tree-group={placement.groupId}
      data-window-end={placement.windowEnd || undefined}
      data-window-start={placement.windowStart || undefined}
      data-zone-header={placement.headerVisible || undefined}
      inert={outOfReach || undefined}
      onMouseLeave={placement.onMouseLeave}
      ref={ref}
      style={
        {
          positionAnchor: placement.anchor,
          // Above the frame's corner masks while grown, so it rounds its own bottom corners.
          ...(placement.expanded && {
            borderEndEndRadius: 'var(--portal-radius-frame, 0)',
            borderEndStartRadius: 'var(--portal-radius-frame, 0)'
          }),
          left: 'anchor(left)',
          top: 'anchor(top)',
          width: placement.visible
            ? 'anchor-size(width)'
            : `var(--pane-kept-width, ${placement.unshown ? '1280px' : '0px'})`,
          height: placement.visible
            ? 'anchor-size(height)'
            : `var(--pane-kept-height, ${placement.unshown ? '800px' : '0px'})`
        } as CSSProperties
      }
    >
      <PaneGroupContext value={placement.groupId}>
        <PaneLifecycleContext value={placement.visible ? 'visible' : 'hot-hidden'}>
          <PaneVisibleContext value={visible}>
            <ContribBoundary id={pane.id} key={epoch}>
              {pane.render && <ContribRender render={pane.render} />}
            </ContribBoundary>
          </PaneVisibleContext>
        </PaneLifecycleContext>
      </PaneGroupContext>
    </div>
  )
})

export const useStablePaneHosts = () => useContext(PlacementContext) !== null

interface KeepAlivePaneSlotProps extends Omit<Placement, 'anchor' | 'covered' | 'expanded'> {
  paneId: string
}

/** The tree owns placement, never the body. Slots may freely unmount or move. */
export function KeepAlivePaneSlot({
  paneId,
  groupId,
  headerVisible,
  visible,
  overlay,
  onMouseLeave,
  windowStart,
  windowEnd
}: KeepAlivePaneSlotProps) {
  const place = useContext(PlacementContext)
  const sides = useStore($collapsedTreeSides)
  const editing = useStore($layoutEditMode)
  const routeCollapsed = useStore($routeCollapsedPanes)
  const side = paneRootSide(paneId)

  // A route-collapsed zone is display:none while its slot stays mounted, so its anchor is gone: the
  // live body must hide here, or it falls back to the window's corner over the page.
  const shown =
    visible && !routeCollapsed.has(paneId) && (overlay || editing || side === null || !sides.has(side))

  const grown = useStore($expandedPane)
  const expanded = grown === paneId && !overlay
  const covered = grown !== null && grown !== paneId && !overlay
  const id = useId()
  const anchor = `--pane-${id.replace(/[^a-zA-Z0-9_-]/g, '-')}`

  useLayoutEffect(
    () =>
      place?.(paneId, {
        anchor,
        groupId,
        headerVisible,
        visible: shown,
        overlay,
        expanded,
        covered,
        onMouseLeave,
        windowStart,
        windowEnd
      }),
    [
      place,
      paneId,
      anchor,
      groupId,
      headerVisible,
      shown,
      overlay,
      expanded,
      covered,
      onMouseLeave,
      windowStart,
      windowEnd
    ]
  )

  return (
    <div aria-hidden className="pointer-events-none absolute inset-0" style={{ anchorName: anchor } as CSSProperties} />
  )
}
