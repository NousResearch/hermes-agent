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
  STARMAP_ROUTE
} from '@/app/routes'
import { commandCenterRedirectTarget } from '@/app/settings/command-center-redirect'
import { usePortalShell } from '@/store/shell-variant'

const SECTIONS = ['sessions', 'system', 'usage'] as const

export function useOverlayRouting() {
  const location = useLocation()
  const navigate = useNavigate()
  const portal = usePortalShell()

  const currentView = appViewForPath(location.pathname)
  const settingsOpen = currentView === 'settings'
  const commandCenterOpen = currentView === 'command-center'
  const agentsOpen = currentView === 'agents'
  const starmapOpen = currentView === 'starmap'
  const cronOpen = currentView === 'cron'
  const profilesOpen = currentView === 'profiles'
  const webhooksOpen = currentView === 'webhooks'
  const chatOpen = currentView === 'chat'

  // Each overlay route (settings/command-center/agents/…) stashes the route it was opened from, so
  // closing it returns there instead of bouncing to /: a chat, or another overlay page such as
  // Agents (HADESK-717). A close itself records nothing, so the page it lands on keeps its own way
  // back; a deep link with nothing before it falls back to a new chat.
  const returnPathsRef = useRef(new Map<AppView, string>())
  const lastRouteRef = useRef<null | { path: string; view: AppView }>(null)
  const closingRef = useRef(false)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    const last = lastRouteRef.current

    if (last && last.view !== currentView && isOverlayView(currentView) && !closingRef.current) {
      returnPathsRef.current.set(currentView, last.path)
    }

    closingRef.current = false
    lastRouteRef.current = { path: `${location.pathname}${location.search}${location.hash}`, view: currentView }
  }, [currentView, location.hash, location.pathname, location.search])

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
    returnPathsRef.current.clear()
  }, [])

  const closeOverlayToPreviousRoute = useCallback(() => {
    closingRef.current = true

    return navigate(returnPathsRef.current.get(currentView) || NEW_CHAT_ROUTE, { replace: true })
  }, [currentView, navigate])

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
