import type { useSensors } from '@dnd-kit/core'
import { arrayMove } from '@dnd-kit/sortable'
import { useStore } from '@nanostores/react'
import type { ReactNode } from 'react'
import { useMemo, useState } from 'react'

import { type NewSessionSplitHandler, startNewSessionDrag } from '@/app/chat/new-session-drag'
import { type ProfileGroupHeaderContribution, SIDEBAR_PROFILE_GROUP_HEADER_AREA } from '@/app/routes'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { Input } from '@/components/ui/input'
import { ProfileGlyph } from '@/components/ui/profile-glyph'
import { useContributions } from '@/contrib'
import { ContribBoundary, ContribRender } from '@/contrib/react/boundary'
import type { SessionInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { useStoreSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { defaultAgentDisplayName, newSessionInAgent, newSessionInProfile } from '@/store/profile'
import { $sessionProfilesUsage } from '@/store/session'
import { $sidebarSessionRankIds } from '@/store/sidebar-sort'

import { SidebarGroupRow, SidebarRowGrab, SidebarRowLink, SidebarRowStack } from './chrome'
import { gatewayLabel, showsProfileTotals } from './gateway-group-model'
import {
  $gatewayGroupAliases,
  $gatewayGroupCollapsed,
  $gatewayGroupOrder,
  renameGatewayGroup,
  reorderGatewayGroups,
  toggleGatewayGroup
} from './gateway-group-preferences'
import { rankSessions } from './order'
import { SIDEBAR_GROUP_PAGE } from './projects/model'
import type { SidebarSessionGroup } from './projects/workspace-groups'
import { WorkspaceAddButton, WorkspaceShowMoreButton } from './projects/workspace-header'
import { ReorderableList, shellOwnsPress, useSortableBindings } from './reorderable-list'

interface GatewayProfileGroupsProps {
  groups: SidebarSessionGroup[]
  renderRows: (sessions: SessionInfo[]) => ReactNode
  sensors?: ReturnType<typeof useSensors>
  onNewSessionSplit?: NewSessionSplitHandler
  nested?: boolean
  // Inside another section (a messaging platform) that owns paging and has no
  // business starting desktop sessions: flat owner groups, headers only.
  embedded?: boolean
}

export function GatewayProfileGroups({
  groups,
  renderRows,
  sensors,
  onNewSessionSplit,
  nested = false,
  embedded = false
}: GatewayProfileGroupsProps) {
  const { t } = useI18n()
  const registry = useStore($connectionsRegistry)
  const order = useStore($gatewayGroupOrder)
  const gatewayProfiles = new Map<string, SidebarSessionGroup[]>()
  const sections: SidebarSessionGroup[] = []

  // Bare rows are the registry primary's pool (the owner routing resolves them to): their groups keep
  // their own unassigned id but sit in the primary's section, placed after the tagged groups so they
  // never reorder sections. No registry names no gateway.
  for (const group of [...groups.filter(group => group.connectionId), ...groups.filter(group => !group.connectionId)]) {
    const owner = group.connectionId || registry?.primary || null

    if (nested || embedded || !owner) {
      sections.push(group)

      continue
    }

    const id = JSON.stringify(['gateway', owner])
    const profiles = gatewayProfiles.get(id)

    if (profiles) {
      profiles.push(group)
    } else {
      gatewayProfiles.set(id, [group])
      sections.push({
        id,
        connectionId: owner,
        label: gatewayLabel(owner, registry, t.settings.gateway.webappHostTitle),
        mode: 'profile',
        path: null,
        sessions: []
      })
    }
  }

  const ordered = [...sections].sort((a, b) => {
    const left = order.indexOf(a.id)
    const right = order.indexOf(b.id)

    return (left < 0 ? Infinity : left) - (right < 0 ? Infinity : right) || 0
  })

  const ids = ordered.map(group => group.id)

  return (
    <ReorderableList ids={ids} onReorder={reorderGatewayGroups} sensors={sensors}>
      {ordered.map((group, index) => (
        <GatewayProfileGroup
          embedded={embedded}
          first={index === 0}
          group={group}
          key={group.id}
          last={index === ordered.length - 1}
          onMove={direction => reorderGatewayGroups(arrayMove(ids, index, index + direction))}
          onNewSessionSplit={onNewSessionSplit}
          renderRows={renderRows}
        >
          {gatewayProfiles.has(group.id) && (
            <div className="ml-3 border-l border-border/50 pl-1">
              <GatewayProfileGroups
                groups={oneGroupPerProfile(gatewayProfiles.get(group.id)!).map(profile => ({
                  ...profile,
                  label: defaultAgentDisplayName(profile.profile!, group.label)
                }))}
                nested
                onNewSessionSplit={onNewSessionSplit}
                renderRows={renderRows}
                sensors={sensors}
              />
            </div>
          )}
        </GatewayProfileGroup>
      ))}
    </ReorderableList>
  )
}

/** The primary's profile can arrive twice: its bare pool ([null, p]) and rows naming the primary
 *  ([primary, p], e.g. a new chat). Show it once, under the bare pool's id, holding both. */
function oneGroupPerProfile(groups: SidebarSessionGroup[]): SidebarSessionGroup[] {
  const byProfile = new Map<string, SidebarSessionGroup>()

  for (const group of groups) {
    const key = group.profile ?? group.id
    const seen = byProfile.get(key)

    if (!seen) {
      byProfile.set(key, group)

      continue
    }

    const [keep, other] = seen.connectionId ? [group, seen] : [seen, group]
    const sessions = [...keep.sessions, ...other.sessions].sort((a, b) => recency(b) - recency(a))

    byProfile.set(key, { ...keep, sessions })
  }

  return [...byProfile.values()]
}

const recency = (session: SidebarSessionGroup['sessions'][number]) => session.last_active || session.started_at || 0

interface GatewayProfileGroupProps {
  group: SidebarSessionGroup
  renderRows: (sessions: SessionInfo[]) => ReactNode
  onMove: (direction: 1 | -1) => void
  onNewSessionSplit?: NewSessionSplitHandler
  first: boolean
  last: boolean
  embedded: boolean
  children?: ReactNode
}

function GatewayProfileGroup({
  group,
  renderRows,
  onMove,
  first,
  last,
  embedded,
  onNewSessionSplit,
  children
}: GatewayProfileGroupProps) {
  const { t } = useI18n()
  const s = t.sidebar
  const copy = s.gatewayGroups
  const aliases = useStore($gatewayGroupAliases)
  const collapsed = useStore($gatewayGroupCollapsed)
  const rankIds = useStore($sidebarSessionRankIds)

  const usage = useStoreSelector($sessionProfilesUsage, all =>
    showsProfileTotals(group.connectionId, embedded) ? all[group.profile!] : undefined
  )

  const [renaming, setRenaming] = useState(false)
  const [draft, setDraft] = useState('')
  const [visibleCount, setVisibleCount] = useState(SIDEBAR_GROUP_PAGE)
  const sortable = useSortableBindings(group.id)
  const label = aliases[group.id] || group.label
  const open = !collapsed.includes(group.id)
  const sessions = rankSessions(group.sessions, rankIds)
  const hiddenCount = embedded ? 0 : Math.max(0, sessions.length - visibleCount)
  const route = group.connectionId ? { connectionId: group.connectionId, profile: group.profile! } : undefined

  const startSession = () => {
    if (!open) {
      toggleGatewayGroup(group.id)
    }

    const profile = group.profile!

    if (group.connectionId) {
      newSessionInAgent({ connectionId: group.connectionId, profile })
    } else {
      newSessionInProfile(profile)
    }
  }

  return (
    <SidebarRowStack
      className={cn(sortable.dragging && 'relative z-10')}
      data-gateway-group={group.profile ? group.id : undefined}
      data-gateway-section={!group.profile ? group.id : undefined}
      ref={sortable.ref}
      style={sortable.style}
    >
      <SidebarGroupRow
        // The whole header is grab surface, same as a project row: the lead
        // glyph only reveals its grabber on hover, so a press anywhere on the
        // row must start the reorder too. The ⋯/caret cluster and the handle
        // keep their own gestures; a sub-threshold press on the label is still
        // the click that folds the group. Pointer activator only (forwarded
        // below); the full handle stays on the grabber (see useSortableBindings).
        actions={
          <div className="flex items-center">
            {group.profile && !embedded && (
              <WorkspaceAddButton
                label={s.newSessionIn(label)}
                onClick={startSession}
                onPointerDown={
                  onNewSessionSplit
                    ? event =>
                        startNewSessionDrag(
                          placement => {
                            if (!open) {
                              toggleGatewayGroup(group.id)
                            }

                            onNewSessionSplit(placement.dir, {
                              anchor: placement.anchor,
                              before: placement.before,
                              profile: group.profile,
                              route
                            })
                          },
                          event,
                          { label: s.newSessionIn(label), profile: group.profile, route }
                        )
                    : undefined
                }
              />
            )}
            <DropdownMenu>
              <DropdownMenuTrigger asChild>
                <Button aria-label={`${copy.actions}: ${label}`} size="icon-xs" variant="ghost">
                  <Codicon name="ellipsis" />
                </Button>
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end">
                <DropdownMenuItem
                  onSelect={() => {
                    setDraft(aliases[group.id] || '')
                    setRenaming(true)
                  }}
                >
                  {copy.rename}
                </DropdownMenuItem>
                <DropdownMenuItem disabled={!aliases[group.id]} onSelect={() => renameGatewayGroup(group.id, '')}>
                  {copy.resetName}
                </DropdownMenuItem>
                <DropdownMenuItem disabled={first} onSelect={() => onMove(-1)}>
                  {copy.moveUp}
                </DropdownMenuItem>
                <DropdownMenuItem disabled={last} onSelect={() => onMove(1)}>
                  {copy.moveDown}
                </DropdownMenuItem>
              </DropdownMenuContent>
            </DropdownMenu>
          </div>
        }
        className={cn(sortable.dragging && 'cursor-grabbing bg-(--ui-sidebar-surface-background)')}
        data-glass-opaque={sortable.dragging ? '' : undefined}
        label={
          <SidebarRowLink aria-expanded={open} onClick={() => toggleGatewayGroup(group.id)}>
            {label}
          </SidebarRowLink>
        }
        lead={
          <SidebarRowGrab
            ariaLabel={`${copy.reorder}: ${label}`}
            dragging={sortable.dragging}
            dragHandleProps={sortable.dragHandleProps}
          >
            {group.profile ? (
              <ProfileGlyph
                className="size-full"
                color={group.color ?? null}
                isDefault={group.profile === 'default'}
                name={group.profile}
              />
            ) : (
              <Codicon name="remote" />
            )}
          </SidebarRowGrab>
        }
        onPointerDown={event => {
          // The group's ⋯ menu portals out of this row's React subtree: gate the
          // shell on a press that actually started inside it.
          if (!shellOwnsPress(event)) {
            return
          }

          if ((event.target as HTMLElement).closest('[data-reorder-handle], [data-row-actions]')) {
            return
          }

          sortable.dragHandleProps.onPointerDown?.(event)
        }}
        toggle={{ ariaLabel: s.projects.toggle(label, !open), onToggle: () => toggleGatewayGroup(group.id), open }}
        totals={usage ? { costUsd: usage.cost_usd, tokens: usage.tokens } : undefined}
      />
      {open && (
        <>
          {children}
          {group.profile && !embedded ? (
            <ProfileGroupHeaderSlot connectionId={group.connectionId ?? null} profile={group.profile} />
          ) : null}
          <ProfileGroupRows
            emptyLabel={s.noSessions}
            profile={group.profile}
            renderRows={renderRows}
            sessions={embedded ? sessions : sessions.slice(0, visibleCount)}
          />
          {hiddenCount > 0 && (
            <WorkspaceShowMoreButton
              count={Math.min(SIDEBAR_GROUP_PAGE, hiddenCount)}
              label={label}
              onClick={() => setVisibleCount(count => count + SIDEBAR_GROUP_PAGE)}
            />
          )}
        </>
      )}
      <Dialog onOpenChange={setRenaming} open={renaming}>
        <DialogContent>
          <form
            onSubmit={event => {
              event.preventDefault()
              renameGatewayGroup(group.id, draft)
              setRenaming(false)
            }}
          >
            <DialogHeader>
              <DialogTitle>{copy.rename}</DialogTitle>
              <DialogDescription>{copy.aliasHint}</DialogDescription>
            </DialogHeader>
            <Input
              aria-label={copy.aliasLabel}
              autoFocus
              maxLength={120}
              onChange={event => setDraft(event.target.value)}
              placeholder={group.label}
              value={draft}
            />
            <DialogFooter>
              <Button onClick={() => setRenaming(false)} type="button" variant="ghost">
                {t.common.cancel}
              </Button>
              <Button type="submit">{t.common.save}</Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>
    </SidebarRowStack>
  )
}

/** Plugin-contributed chrome at the top of one expanded gateway/profile group
 *  (`sidebar.profileGroup.header`): the Bots plugin mounts its Screen portal
 *  here so the profile's computer is one click away from its sessions. The
 *  redesign's agent cards mount the same slot under their heading, with their
 *  own inset (`className`). */
export function ProfileGroupHeaderSlot({
  className = 'flex flex-col gap-1 px-2 pb-1',
  connectionId,
  profile
}: {
  className?: string
  connectionId: null | string
  profile: string
}) {
  const items = useContributions(SIDEBAR_PROFILE_GROUP_HEADER_AREA)

  if (!items.length) {
    return null
  }

  return (
    <div className={className} data-slot="profile-group-header">
      {items.map(item => {
        const data = item.data as Partial<ProfileGroupHeaderContribution> | undefined

        if (typeof data?.render !== 'function') {
          return null
        }

        return (
          <ContribBoundary id={item.id} key={item.id} variant="chip">
            <ProfileGroupHeaderItem connectionId={connectionId} profile={profile} render={data.render} />
          </ContribBoundary>
        )
      })}
    </div>
  )
}

/** One stable render identity per (render, connection, profile): ContribRender mounts whatever
 *  function it is handed, so an inline closure would remount the contribution on every paint. */
function ProfileGroupHeaderItem({
  connectionId,
  profile,
  render
}: {
  connectionId: null | string
  profile: string
  render: ProfileGroupHeaderContribution['render']
}) {
  const Row = useMemo(() => () => render({ connectionId, profile }), [connectionId, profile, render])

  return <ContribRender render={Row} />
}

interface ProfileGroupRowsProps {
  profile?: string
  sessions: SessionInfo[]
  renderRows: (sessions: SessionInfo[]) => ReactNode
  emptyLabel: string
}

// A profile with no chats keeps its section: a muted line under the header says so. A gateway
// section holds its profiles as children, not rows, so it never shows the line.
function ProfileGroupRows({ profile, sessions, renderRows, emptyLabel }: ProfileGroupRowsProps) {
  if (!sessions.length && profile) {
    return (
      <div className="px-2 py-1 text-xs text-(--ui-text-tertiary)" data-gateway-group-empty>
        {emptyLabel}
      </div>
    )
  }

  return <>{renderRows(sessions)}</>
}
