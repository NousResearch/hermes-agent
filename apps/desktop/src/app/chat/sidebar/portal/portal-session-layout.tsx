import { useStore } from '@nanostores/react'
import type { ReadableAtom } from 'nanostores'
import { type ComponentProps, type ReactNode, useMemo } from 'react'

import { ErrorBoundary } from '@/components/error-boundary'
import { $sessionTileDragging } from '@/components/pane-shell/tree/store'
import { useContributions } from '@/contrib/react/use-contributions'
import type { SessionInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { $portalPinnedSectionOpen, agentSidebarKey, canonicalSidebarOwner } from '@/store/agent-sidebar-preferences'
import { setPinnedSessionOrder } from '@/store/layout'
import { type $portalAgentProjects, agentPortalProjectsFor } from '@/store/portal-projects'
import { sessionPinId } from '@/store/session'

import { FocusedSessionList } from '../focused-session-list'
import { drawableProjectIcon } from '../projects/project-appearance'
import { $sessionListPinDragging } from '../reorderable-list'
import { SIDEBAR_SESSIONS_AREA, sidebarSessionOwner, type SidebarSessionView } from '../session-view'
import { SimplifiedPinnedSessions } from '../simplified-pinned-sessions'
import type { useAgentSidebar } from '../use-agent-sidebar'
import { agentOwner, sessionAgentLabeler } from '../use-simplified-agents'

import { PortalPinnedEmpty } from './portal-pinned-empty'
import { PortalSectionHeader } from './portal-section-header'
import { sortPortalSessions } from './portal-session-filter'

interface SessionViewBoundaryProps {
  children: (layout?: ReadableAtom<SidebarSessionView>) => ReactNode
}

export function SessionViewBoundary({ children }: SessionViewBoundaryProps) {
  const [layout] = useContributions(SIDEBAR_SESSIONS_AREA)
  if (!layout) {
    return children()
  }

  // A broken grouping function or renderer must never strand the user's sessions.
  return (
    <ErrorBoundary fallback={() => children()} key={layout.id} label={`contrib:${layout.id}`}>
      {children(layout.data as ReadableAtom<SidebarSessionView>)}
    </ErrorBoundary>
  )
}

/** An empty Pinned (HADESK-132): the section stands down, but its drop target stays mounted — out
 *  of flow, so it costs no space — and comes out only while a session drag is in flight, so a chat
 *  dragged from the sidebar, or a session's own tab, can still be dropped onto Pinned (HADESK-58).
 *  Its box stands the same size with and without the caption and hint, so the drop geometry the
 *  drag snapshots at lift never moves under it. */
function PortalPinnedShelf() {
  const { t } = useI18n()
  // A session dragged by its own tab, or a sidebar row dragged by dnd-kit (whose list keeps no
  // dragging state the shelf could read), both bring the drop target out (HADESK-58, HADESK-132).
  const tileDragging = useStore($sessionTileDragging)
  const listDragging = useStore($sessionListPinDragging)
  const dragging = tileDragging || listDragging

  return (
    <section
      className="portal-section portal-pinned-shelf"
      data-dragging={dragging ? '' : undefined}
      data-session-pin-drop=""
      data-slot="pinned-shelf"
    >
      {dragging && (
        <>
          <PortalSectionHeader label={t.sidebar.pinned} />
          <PortalPinnedEmpty />
        </>
      )}
    </section>
  )
}

function renderPins(
  { grouped, ordering, pinned, shared, resumePinned, statusOrArchivedFiltering, dotStates }: ReturnType<typeof useAgentSidebar>,
  searching: boolean,
  pinnedAgentLabel: ReturnType<typeof sessionAgentLabeler>,
  detail: ComponentProps<typeof SimplifiedPinnedSessions>['detail']
) {
  return pinned.length > 0 ? (
    <SimplifiedPinnedSessions
      {...shared}
      agentLabel={pinnedAgentLabel}
      customLayout={grouped}
      detail={detail}
      onReorder={
        ordering === 'updated' || ordering === 'manual'
          ? rows => setPinnedSessionOrder(rows.map(row => sessionPinId(row)))
          : undefined
      }
      onResumeSession={resumePinned}
      sessions={
        ordering === 'updated' || ordering === 'manual' ? pinned : sortPortalSessions(pinned, ordering, dotStates)
      }
    />
  ) : (
    !searching && !statusOrArchivedFiltering && <PortalPinnedShelf />
  )
}

export function usePortalSessionLayout(
  sidebar: ReturnType<typeof useAgentSidebar>,
  view: SidebarSessionView | undefined,
  allProjects: ReturnType<typeof $portalAgentProjects.get>,
  resolvedProjectsByAgent: ReadonlyMap<string, ReadonlyMap<string, string | null>>,
  settled: boolean
) {
  const {
    agents,
    roster,
    pinned,
    shared,
    ordering,
    dotStates,
    partition: { sections: buckets }
  } = sidebar
  const searching = Boolean(sidebar.query.trim())
  const pinnedAgentLabel = useMemo(() => sessionAgentLabeler(agents.agents, agents.owner), [agents])
  const owners = useMemo(
    () =>
      roster.agents.map(agent => ({
        ...canonicalSidebarOwner(agentOwner(agent)),
        label: agent.label,
        gateway: agent.gateway
      })),
    [roster.agents]
  )
  const detail = useMemo(() => {
    const Detail = view?.renderDetail
    if (!Detail) {
      return undefined
    }
    const byKey = new Map(owners.map(agent => [agentSidebarKey(agent), agent]))
    return (row: SessionInfo, section: string | null = null) => {
      const owner = sidebarSessionOwner(row, roster.owner)
      const key = agentSidebarKey(owner)
      const agent = byKey.get(key) ?? { ...owner, label: owner.profile, gateway: '' }
      const id = resolvedProjectsByAgent.get(key)?.get(row.id)
      const project = agentPortalProjectsFor(allProjects, owner).projects.find(p => p.id === id)
      return (
        <span data-slot="session-subline">
          <Detail
            agent={{ ...agent }}
            project={project ? { id: project.id, name: project.name, icon: drawableProjectIcon(project.icon), color: project.color } : null}
            section={section}
            sessionId={sessionPinId(row)}
          />
        </span>
      )
    }
  }, [resolvedProjectsByAgent, allProjects, owners, roster.owner, view?.renderDetail])
  const Layout = sidebar.grouped ? view?.render : undefined
  const pinsOpen = useStore($portalPinnedSectionOpen)
  const pins = renderPins(sidebar, searching, pinnedAgentLabel, detail)
  if (!Layout) {
    return { owners, custom: false, content: pins }
  }
  const content = (
    <Layout
      pinned={pins}
      pinnedCount={pinned.length}
      pinnedOpen={pinsOpen}
      sections={
        new Map(
          Array.from(buckets, ([key, { items, list }]) => [
            key,
            {
              items,
              rows: (
                <FocusedSessionList
                  {...shared}
                  detail={detail}
                  renderAction={view?.renderAction}
                  section={key}
                  sessions={sortPortalSessions(list, ordering, dotStates)}
                />
              )
            }
          ])
        )
      }
      settled={settled}
    />
  )
  return { owners, custom: true, content }
}
