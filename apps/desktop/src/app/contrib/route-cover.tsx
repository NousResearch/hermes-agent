/**
 * Pages cover the chat; they do not replace it. In the redesign a route overlay (Settings, Agents,
 * Schedules, …) is painted over the whole workspace and a workspace page (Capabilities, Library, …)
 * over the chat inside its pane, while the chat underneath stays mounted: hidden from paint, out of
 * the tab order and the accessibility tree, its transcript scroll, composer draft and focus intact.
 * Returning to the chat is then a visibility flip, not a remount of the transcript and the sidebar.
 * Beside a workspace page the chat sidebar is collapsed for the route, not unmounted
 * (pane-shell/tree/store-route-collapse.ts). Background sessions keep streaming into their stores.
 */
import { useStore } from '@nanostores/react'
import { memo, type ReactNode, useLayoutEffect, useRef, useState } from 'react'
import { type Location, Routes, useLocation } from 'react-router'

import { PaneVisibleContext, usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { $diskPluginsScanPending } from '@/contrib/plugin-discovery-state'
import { useContributions } from '@/contrib/react/use-contributions'
import { useRootAttribute } from '@/lib/root-attribute'
import { usePortalShell } from '@/store/shell-variant'

import { appViewForPath, isNewChatRoute, isOverlayView, ROUTES_AREA } from '../routes'

import { AtLocation, type RouterLocation, useRouterLocation } from './frozen-location'

/** Remembers the last focused element inside a covered region and gives focus back to it when the
 *  region is uncovered, unless the user has since put focus somewhere else. `inert` blurs it. */
function useFocusReturn(covered: boolean) {
  const ref = useRef<HTMLDivElement>(null)
  const lastFocused = useRef<HTMLElement | null>(null)

  useLayoutEffect(() => {
    const region = ref.current

    if (!region) {
      return
    }

    const remember = (event: FocusEvent) => {
      if (event.target instanceof HTMLElement) {
        lastFocused.current = event.target
      }
    }

    region.addEventListener('focusin', remember)

    return () => region.removeEventListener('focusin', remember)
  }, [])

  useLayoutEffect(() => {
    const target = lastFocused.current
    const focus = document.activeElement

    // A target still under a cover nested in this one (the kept chat when an overlay gives way to a
    // workspace page) cannot take focus, and asking it to would make Chromium bring that hidden
    // subtree's style up to date inside this commit, a 1,500-1,800 element recalc for a long chat.
    // That cover gives focus back itself when it uncovers.
    if (!covered && target?.isConnected && !target.closest('[inert]') && (!focus || focus === document.body)) {
      target.focus({ preventScroll: true })
    }
  }, [covered])

  return ref
}

interface CoveredRegionProps {
  children: ReactNode
  /** The box it takes: exactly the one its content had without it. */
  className: string
  covered: boolean
  slot?: string
}

/** A region that something else paints over: skipped by style, layout and paint while covered
 *  (`content-visibility: hidden` keeps its rendering state, so uncovering is a flip, not a rebuild),
 *  inert and hidden from assistive tech. */
function CoveredRegion({ children, className, covered, slot }: CoveredRegionProps) {
  const ref = useFocusReturn(covered)
  const visible = usePaneVisible() && !covered

  useRootAttribute('data-route-covered', covered)

  return (
    <div
      aria-hidden={covered || undefined}
      className={className}
      data-route-covered={covered || undefined}
      data-slot={slot}
      inert={covered || undefined}
      ref={ref}
    >
      <PaneVisibleContext.Provider value={visible}>{children}</PaneVisibleContext.Provider>
    </div>
  )
}

/** The layout tree, covered while a route overlay is open (the redesign; classic overlays float
 *  as cards over the shell they dim, so its tree stays as it is). */
export function LayoutTreeCover({ children }: { children: ReactNode }) {
  const { pathname } = useLocation()
  const covered = usePortalShell() && isOverlayView(appViewForPath(pathname))

  return (
    <CoveredRegion className="flex min-h-0 min-w-0 flex-1" covered={covered} slot="layout-cover">
      {children}
    </CoveredRegion>
  )
}

/** The same place: a fresh navigation key alone must not re-render the kept chat. */
function samePlace(a: Location, b: Location) {
  return a.pathname === b.pathname && a.search === b.search && a.hash === b.hash && a.state === b.state
}

interface ChatAtProps {
  chat: ReactNode
  location: RouterLocation
}

/** The chat's routes at a location of their own. Memoized on it, so while a page covers the chat no
 *  navigation (its own or between pages) re-renders the transcript or anything that reads the router. */
const ChatAt = memo(function ChatAt({ chat, location }: ChatAtProps) {
  return (
    <AtLocation location={location}>
      <Routes>{chat}</Routes>
    </AtLocation>
  )
})

interface KeptChatRoutesProps {
  /** Every route the router reads as a chat location (index, `:sessionId`, redirects). */
  chat: ReactNode
  /** Every other route (workspace pages, plugin pages, overlay paths), painted over the chat. */
  pages: ReactNode
  /** Painted over whichever of the two is showing, which it covers while set (a splash). */
  cover?: ReactNode
}

/** The workspace pane's routes with the chat kept alive under pages. Until the chat has been shown
 *  once (a deep link straight to a page) there is nothing to keep, so nothing renders under it. */
export function KeptChatRoutes({ chat, cover, pages }: KeptChatRoutesProps) {
  const current = useRouterLocation()
  const { pathname } = current.location
  const routes = useContributions(ROUTES_AREA)
  const diskPluginsScanPending = useStore($diskPluginsScanPending)
  const onChat = appViewForPath(pathname, routes) === 'chat'
  const canKeepChatLocation = onChat && (!diskPluginsScanPending || isNewChatRoute(pathname))
  const [kept, setKept] = useState<RouterLocation | null>(canKeepChatLocation ? current : null)
  const covered = Boolean(cover)

  if (canKeepChatLocation && (!kept || !samePlace(kept.location, current.location))) {
    setKept(current)
  }

  return (
    <>
      {kept && (
        <CoveredRegion className="absolute inset-0" covered={!canKeepChatLocation || covered}>
          <ChatAt chat={chat} location={kept} />
        </CoveredRegion>
      )}
      {!onChat && (
        <CoveredRegion className="absolute inset-0" covered={covered} slot="workspace-page-layer">
          <Routes>{pages}</Routes>
        </CoveredRegion>
      )}
      {cover}
    </>
  )
}
