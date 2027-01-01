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
import { $agentRenamed, renameChatPath } from '@/store/profile-owner-rename'
import { usePortalShell } from '@/store/shell-variant'

const SECTIONS = ['sessions', 'system', 'usage'] as const

interface OverlayReturn {
  path: string
  view: AppView
}

/** The open overlay pages after navigating to `view` from `from`, oldest first, each with the route
 *  it was opened from. Revisiting a page already open drops back to its first visit (and closes the
 *  record of the pages opened over it), so Back never loops between two pages; leaving the overlays
 *  for a chat or a workspace page clears the stack. */
function enterRoute(stack: readonly OverlayReturn[], view: AppView, from: string): OverlayReturn[] {
  if (!isOverlayView(view)) {
    return []
  }

  const open = stack.findIndex(entry => entry.view === view)

  return open >= 0 ? stack.slice(0, open + 1) : [...stack, { path: from, view }]
}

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
  const openOverlaysRef = useRef<OverlayReturn[]>([])
  const lastRouteRef = useRef<null | OverlayReturn>(null)
  const closingRef = useRef(false)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    const last = lastRouteRef.current

    if (last && last.view !== currentView && !closingRef.current) {
      openOverlaysRef.current = enterRoute(openOverlaysRef.current, currentView, last.path)
    }

    closingRef.current = false
    lastRouteRef.current = { path: `${location.pathname}${location.search}${location.hash}`, view: currentView }
  }, [currentView, location.hash, location.pathname, location.search])

  // A renamed agent's chat keeps its address under the new name: the one on screen, and the one closing a page
  // returns to.
  useEffect(
    () =>
      $agentRenamed.listen(rename => {
        if (rename) {
          openOverlaysRef.current = openOverlaysRef.current.map(entry => ({
            ...entry,
            path: renameChatPath(entry.path, rename)
          }))

          const here = lastRouteRef.current?.path
          const renamed = here && renameChatPath(here, rename)

          if (renamed && renamed !== here) {
            void navigate(renamed, { replace: true })
          }
        }
      }),
    [navigate]
  )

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
    openOverlaysRef.current = []
  }, [])

  const closeOverlayToPreviousRoute = useCallback(() => {
    const stack = openOverlaysRef.current
    const open = stack.findIndex(entry => entry.view === currentView)
    closingRef.current = true
    openOverlaysRef.current = open >= 0 ? stack.slice(0, open) : stack

    return navigate(open >= 0 ? stack[open].path : NEW_CHAT_ROUTE, { replace: true })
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
