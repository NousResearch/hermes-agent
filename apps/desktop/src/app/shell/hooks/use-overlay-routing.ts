import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useMemo, useRef } from 'react'
import { useLocation, useNavigate } from 'react-router'

import { type CommandCenterSection } from '@/app/command-center'
import {
  AGENTS_ROUTE,
  type AppView,
  appViewForPath,
  COMMAND_CENTER_ROUTE,
  isOverlayView,
  NEW_CHAT_ROUTE,
  routePathname,
  STARMAP_ROUTE
} from '@/app/routes'
import { commandCenterRedirectTarget } from '@/app/settings/command-center-redirect'
import { $activeConnectionId } from '@/store/connections'
import { $activeGatewayProfile } from '@/store/profile'
import { usePortalShell } from '@/store/shell-variant'

const SECTIONS = ['sessions', 'system', 'usage'] as const

interface ViewLocation {
  path: string
  view: AppView
}

interface OverlayReturn {
  from: ViewLocation
  route: ViewLocation
}

function routeKey(view: AppView, path: string): string {
  return view === 'extension' ? routePathname(path) : view
}

/** Keep the caller of each open overlay or contributed page. Revisiting an open page
 * drops back to its first visit so Back cannot loop between two pages. */
function enterRoute(stack: readonly OverlayReturn[], route: ViewLocation, from: ViewLocation): OverlayReturn[] {
  if (route.view !== 'extension' && !isOverlayView(route.view)) {
    return []
  }

  const key = routeKey(route.view, route.path)
  const open = stack.findIndex(entry => routeKey(entry.route.view, entry.route.path) === key)

  return open >= 0 ? stack.slice(0, open + 1) : [...stack, { from, route }]
}

export function useOverlayRouting() {
  const location = useLocation()
  const navigate = useNavigate()
  const portal = usePortalShell()
  const connectionId = useStore($activeConnectionId)
  const profile = useStore($activeGatewayProfile)
  const scope = `${connectionId ?? ''}\0${profile}`

  const currentView = appViewForPath(location.pathname)
  const path = `${location.pathname}${location.search}${location.hash}`
  const key = routeKey(currentView, path)
  const settingsOpen = currentView === 'settings'
  const commandCenterOpen = currentView === 'command-center'
  const agentsOpen = currentView === 'agents'
  const starmapOpen = currentView === 'starmap'
  const cronOpen = currentView === 'cron'
  const profilesOpen = currentView === 'profiles'
  const webhooksOpen = currentView === 'webhooks'
  const chatOpen = currentView === 'chat'

  // Closing records nothing, so the page it lands on keeps its own way back (HADESK-717).
  const returns = useRef({ scope, stack: [] as OverlayReturn[], last: null as null | ViewLocation, closing: false })

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    const route = { path, view: currentView }
    const history = returns.current

    if (history.scope !== scope) {
      returns.current = { scope, stack: [], last: route, closing: false }

      return
    }

    if (history.last && routeKey(history.last.view, history.last.path) !== key && !history.closing) {
      history.stack = enterRoute(history.stack, route, history.last)
    }

    history.closing = false
    history.last = route
  }, [currentView, key, path, scope])

  const commandCenterInitialSection = useMemo<CommandCenterSection | undefined>(
    () => SECTIONS.find(value => value === new URLSearchParams(location.search).get('section')),
    [location.search]
  )

  const openCommandCenterSection = useCallback(
    (section: CommandCenterSection) => {
      // The redesign has no Command Center: its panels live in Settings (and Sessions → Chats).
      if (portal) {
        void navigate(commandCenterRedirectTarget(`?section=${section}`))

        return
      }

      void navigate(`${COMMAND_CENTER_ROUTE}?section=${section}`)
    },
    [navigate, portal]
  )

  const resetOverlayReturnRoute = useCallback(() => {
    returns.current.stack = []
  }, [])

  const closeOverlayToPreviousRoute = useCallback(() => {
    const currentScope = `${$activeConnectionId.get() ?? ''}\0${$activeGatewayProfile.get()}`
    const history = returns.current
    const stack = history.scope === currentScope ? history.stack : []
    const open = stack.findIndex(entry => routeKey(entry.route.view, entry.route.path) === key)

    // An unloaded plugin's old pathname would be reinterpreted as a session ID.
    const previous = stack.findLastIndex(
      (entry, index) => index <= open && appViewForPath(entry.from.path) === entry.from.view
    )

    history.closing = true
    history.stack = previous >= 0 ? stack.slice(0, previous) : []

    return navigate(previous >= 0 ? stack[previous].from.path : NEW_CHAT_ROUTE, { replace: true })
  }, [key, navigate])

  const toggleCommandCenter = useCallback(() => {
    if (commandCenterOpen) {
      closeOverlayToPreviousRoute()
    } else {
      navigate(COMMAND_CENTER_ROUTE)
    }
  }, [closeOverlayToPreviousRoute, commandCenterOpen, navigate])

  const openAgents = useCallback(() => navigate(AGENTS_ROUTE), [navigate])
  const openStarmap = useCallback(() => navigate(STARMAP_ROUTE), [navigate])

  return {
    agentsOpen,
    chatOpen,
    closeContributedRoute: closeOverlayToPreviousRoute,
    closeOverlayToPreviousRoute,
    commandCenterInitialSection,
    commandCenterOpen,
    cronOpen,
    currentView,
    openAgents,
    openCommandCenterSection,
    openStarmap,
    profilesOpen,
    resetOverlayReturnRoute,
    settingsOpen,
    starmapOpen,
    toggleCommandCenter,
    webhooksOpen
  }
}
