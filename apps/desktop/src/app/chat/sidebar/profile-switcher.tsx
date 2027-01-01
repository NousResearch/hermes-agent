import {
  closestCenter,
  DndContext,
  type DragEndEvent,
  type DragOverEvent,
  type DragStartEvent,
  KeyboardSensor,
  type Modifier,
  PointerSensor,
  useSensor,
  useSensors
} from '@dnd-kit/core'
import {
  arrayMove,
  horizontalListSortingStrategy,
  SortableContext,
  sortableKeyboardCoordinates,
  useSortable
} from '@dnd-kit/sortable'
import { CSS } from '@dnd-kit/utilities'
import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { Fragment, lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router'

import type { ProfileScope } from '@/api/client'
import { type CodeEditorApi } from '@/components/chat/code-editor'
import { useDiscardQuestion } from '@/components/chat/discard-changes'
import { DiskChangedNotice } from '@/components/chat/disk-changed-notice'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { ColorSwatches } from '@/components/ui/color-swatches'
import { ContextMenu, ContextMenuContent, ContextMenuItem, ContextMenuTrigger } from '@/components/ui/context-menu'
import { Dialog, DialogContent, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { ErrorIcon } from '@/components/ui/error-state'
import { edgeMask, scrollEdges } from '@/components/ui/fade-scroll'
import { Popover, PopoverAnchor, PopoverContent } from '@/components/ui/popover'
import { ProfileGlyph } from '@/components/ui/profile-glyph'
import { Tip, Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/tooltip'
import { $pluginRecords } from '@/contrib/plugins-store'
import type { DesktopRegistryConnection } from '@/global'
import { getProfileSoul, updateProfileSoul } from '@/hermes'
import { useResizeObserver } from '@/hooks/use-resize-observer'
import { type Translations, useI18n } from '@/i18n'
import { sortConnectionsForDisplay } from '@/lib/connection-display'
import { triggerHaptic } from '@/lib/haptics'
import { hostHas } from '@/lib/host-capabilities'
import { Loader2 } from '@/lib/icons'
import { agentDisplayName, connectionMachineName, qualifiedAgentLabel } from '@/lib/machine-label'
import { PROFILE_SWATCHES, profileColorSoft, resolveProfileColor } from '@/lib/profile-color'
import { profileShortLabel } from '@/lib/profile-short-label'
import {
  REORDER_DRAG_TRANSITION_CSS,
  REORDER_RAIL_TRANSITION,
  reorderCommitHaptic,
  reorderStepHaptic
} from '@/lib/reorder'
import { saveProfileSoul } from '@/lib/save-profile-soul'
import { useStoreSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import { clearProfileBackend } from '@/sdk/profile-backend'
import {
  $activeConnectionId,
  $connectionsRegistry,
  $hasMultipleConnections,
  selectConnection
} from '@/store/connections'
import { $fleetRoster, refreshFleetRoster } from '@/store/fleet-roster'
import { useMachineRowFactsOf } from '@/store/machine-status'
import { notify, notifyError, readableError } from '@/store/notifications'
import {
  $activeGatewayProfile,
  $profileColors,
  $profileCreateRequest,
  $profileOrder,
  $profiles,
  $profileScope,
  ALL_PROFILES,
  normalizeProfileKey,
  prewarmProfilePick,
  profileLabel,
  refreshActiveProfile,
  selectProfile,
  setProfileColor,
  setProfileOrder,
  setShowAllProfiles,
  sortByProfileOrder
} from '@/store/profile'
import { $profileDotStateByScope, type ProfileDotSummary, profileDotSummaryFor } from '@/store/profile-dot-state'
import {
  $profileRemoteOverrides,
  openRemoteOverrideDialog,
  refreshProfileRemoteOverrides
} from '@/store/profile-remote-override'
import { runExportProfileFlow, runImportProfileFlow } from '@/store/profile-share'
import { $profileSwitchFailure, $profileSwitchPending } from '@/store/profile-switch-state'
import type { ProfileInfo } from '@/types/hermes'

import { CreateProfileDialog } from '../../profiles/create-profile-dialog'
import { DeleteProfileDialog } from '../../profiles/delete-profile-dialog'
import { RenameProfileDialog } from '../../profiles/rename-profile-dialog'
import { PROFILES_ROUTE, SETTINGS_ROUTE } from '../../routes'
import { sessionDotClassName } from '../session-status-dot'

import { ConnectionGlyph } from './connection-glyph'
import { FleetGatewayMenuGroup } from './fleet-gateway-menu-group'
import {
  buildRestGroups,
  countRestAgents,
  type FleetAgent,
  fleetAgentLabel,
  type FleetGroup,
  fleetRouteKey
} from './fleet-rail'
import { useLocalDeviceSwitch } from './local-device-switch'
import { ProfileLaunchContextMenu, ProfileLaunchMenuSection } from './profile-launch-menu'
import { ProfileRemoteOverrideDialog } from './profile-remote-override-dialog'
import { ProfileRowGlyph, UnservedProfileNote, useUnservedProfiles } from './unserved-profiles'
import { useFleetRoster } from './use-fleet-roster'
import { useProfilePrewarm } from './use-profile-prewarm'
import { useProfileRailRefreshOnActive } from './use-profile-rail-refresh-on-active'

const RAIL_GAP = 4 // px — matches gap-1 between squares.

// Past this many profiles the strip of colored squares stops scaling (tiny
// drag targets, endless horizontal scroll), so the rail collapses to a compact
// menu. Drag-reorder and long-press-recolor live only on the squares path.
const PROFILE_DROPDOWN_THRESHOLD = 13

// The Webapp always takes the dropdown: squares are a native-window gesture
// surface (drag, hold-to-recolor), and in a browser tab they read as chrome.
const ALWAYS_CONDENSED = !hostHas('profileRailSquares')

// The home pill's profile when the multi-profile rail shows one: the default profile. A gateway that
// does not serve default (one launched as another profile, in the Webapp) refuses the switch, so the
// pill is then the plain all toggle, as on a gateway without a default.
function servedHomeProfile(defaultProfile: ProfileInfo | undefined, unserved: ReadonlySet<string>) {
  return defaultProfile && !unserved.has(normalizeProfileKey(defaultProfile.name)) ? defaultProfile : undefined
}

// The active gateway's label, or null before the registry lists it: naming an untitled default
// agent after the machine without adding a branch per call site in the rail.
function connectionLabelOf(connection: DesktopRegistryConnection | null): null | string {
  return connection
    ? (connectionMachineName({ connectionId: connection.id, connections: [connection], isActiveConnection: true }) ??
        null)
    : null
}

// The threshold counts the whole fleet: fourteen squares are fourteen squares
// wherever they live.
function railCondensed(profileCount: number, restGroups: readonly FleetGroup[]): boolean {
  return ALWAYS_CONDENSED || profileCount + countRestAgents(restGroups) > PROFILE_DROPDOWN_THRESHOLD
}

// #91710: a profile that finished (or blocked, or is still working) while
// another was selected carries an indicator on its rail square and dropdown
// row. It paints the session status dot's own class for the same state, so a
// profile's loudest state reads the same as its sessions' dots below. The
// `profile-status-dot` slot lets tests (and tours) find it.
function ProfileStatusDot({ summary }: { summary: ProfileDotSummary }) {
  return <span aria-hidden="true" className={sessionDotClassName(summary.state)} data-slot="profile-status-dot" />
}

/** The a11y/tooltip text for one square's summary — every non-zero count,
 *  most urgent first ("1 session needs your answer, 2 unread sessions"). The
 *  counts ride the accessible name so the state is never color-only. */
function profileStatusLabel(p: Translations['profiles'], summary: ProfileDotSummary): string {
  const parts: string[] = []

  if (summary.needsInputCount > 0) {
    parts.push(p.status.needsInput(summary.needsInputCount))
  }

  if (summary.workingCount > 0) {
    parts.push(p.status.working(summary.workingCount))
  }

  if (summary.unreadCount > 0) {
    parts.push(p.status.unread(summary.unreadCount))
  }

  return parts.join(', ')
}

/** One profile square's rollup of its sessions' shared dot state, keyed by the
 *  (gateway, profile) the square names. `connectionId` is null for this
 *  machine's primary. The interned summaries keep the selector's bail-out
 *  intact: a square re-renders only when its own counts change. */
function useProfileStatus(profile: null | string, connectionId: null | string | undefined): ProfileDotSummary | null {
  return useStoreSelector($profileDotStateByScope, byScope =>
    profile ? (profileDotSummaryFor(byScope, connectionId, profile) ?? null) : null
  )
}

// Neighbors reflow on RAIL_TRANSITION; the dragged square glides between
// snapped cells on the snappier DRAG_TRANSITION. Both come from the SHARED
// reorder primitive (lib/reorder.ts) so every reorder strip feels identical.
const RAIL_TRANSITION = REORDER_RAIL_TRANSITION
const DRAG_TRANSITION = REORDER_DRAG_TRANSITION_CSS

// The rail is a single horizontal strip of fixed cells. Pin drags to the x-axis
// (no cross-axis scrollbar), snap to whole cells so a square steps slot-to-slot
// instead of gliding, and clamp to the occupied strip so it can't float past the
// last profile onto the "+".
const stepThroughCells: Modifier = ({ containerNodeRect, draggingNodeRect, transform }) => {
  if (!draggingNodeRect || !containerNodeRect) {
    return { ...transform, y: 0 }
  }

  const pitch = draggingNodeRect.width + RAIL_GAP
  const minX = containerNodeRect.left - draggingNodeRect.left
  const maxX = containerNodeRect.right - draggingNodeRect.right
  const snapped = Math.round(transform.x / pitch) * pitch

  return { ...transform, x: Math.min(maxX, Math.max(minX, snapped)), y: 0 }
}

// Arc-Spaces-style profile rail at the sidebar foot: a default↔all toggle pinned
// left, the colored named profiles scrolling between, and Manage pinned right.
// The active profile pops in its own color — the "where am I" cue.
//
// With one registered gateway this is the whole story. With several, the rail
// becomes the FLEET rail: the active gateway's profiles stay exactly as they
// are, and every other registered gateway follows on the same strip as its own
// group — a hairline, that gateway's kind glyph, its default home square and
// its named squares. Every gateway is connected all the time, so clicking one
// of those squares is a profile pick on that gateway, landing on that exact
// (gateway, profile) with no dial. Groups keep registry order regardless of
// which one is active, so a square never moves under the pointer that clicked it.
export function ProfileRail() {
  const { t, locale } = useI18n()
  const p = t.profiles
  const profiles = useStore($profiles)
  const scope = useStore($profileScope)
  const gatewayProfile = useStore($activeGatewayProfile)
  const order = useStore($profileOrder)
  const colors = useStore($profileColors)
  const remoteOverrides = useStore($profileRemoteOverrides)
  // A desktop plugin runs this profile's backend in a sandbox on this computer.
  const isSandboxed = (name: string) => Boolean(remoteOverrides[normalizeProfileKey(name)]?.launcher)
  const multipleConnections = useStore($hasMultipleConnections)
  const registry = useStore($connectionsRegistry)
  const activeConnectionId = useStore($activeConnectionId)
  const roster = useStore($fleetRoster)
  const navigate = useNavigate()
  const [createOpen, setCreateOpen] = useState(false)
  const [pendingRename, setPendingRename] = useState<null | ProfileInfo>(null)
  const [pendingDelete, setPendingDelete] = useState<null | ProfileInfo>(null)
  const [pendingSoul, setPendingSoul] = useState<null | string>(null)
  // Fleet-side counterparts: the at-rest square being acted on. Its route is
  // the dialog's scope, so the edit executes on the owning gateway.
  const [pendingRestRename, setPendingRestRename] = useState<null | FleetAgent>(null)
  const [pendingRestDelete, setPendingRestDelete] = useState<null | FleetAgent>(null)
  const [pendingRestSoul, setPendingRestSoul] = useState<null | FleetAgent>(null)
  // Route key of the at-rest square whose switch is dialing (spinner on that
  // square, not in the statusbar — the previous source stays painted).
  const [pendingRoute, setPendingRoute] = useState<null | string>(null)
  // A local named pick (selectProfile) rides the shared multiplexer, so its
  // pending/failed state lives with the action, not in this component.
  const switchPending = useStore($profileSwitchPending)
  const switchFailure = useStore($profileSwitchFailure)
  const scrollRef = useRef<HTMLDivElement>(null)
  const scrollContentRef = useRef<HTMLDivElement>(null)
  const [scrollMask, setScrollMask] = useState<string | undefined>()
  const [dragging, setDragging] = useState(false)
  const { request: requestLocalDevice } = useLocalDeviceSwitch()

  useFleetRoster(multipleConnections)
  const unserved = useUnservedProfiles(profiles)

  const connections = registry?.connections
  const rowFacts = useMachineRowFactsOf()

  const restGroups = useMemo(
    () =>
      multipleConnections
        ? buildRestGroups({ activeConnectionId, connections: connections ?? [], order, roster, rowFacts })
        : [],
    [activeConnectionId, connections, multipleConnections, order, roster, rowFacts]
  )

  // Fleet mode needs something to show beside the active gateway. Two
  // registrations of one backend collapse to a single roster source, which
  // keeps the rail on its single-gateway path.
  const fleet = restGroups.length > 0

  // Registry order for the whole strip: the active gateway keeps its slot on a switch.
  const activeConnection = connections?.find(connection => connection.id === activeConnectionId) ?? null
  const activeConnectionLabel = connectionLabelOf(activeConnection)
  // Named picks on This device retain the legacy profile door, which resolves
  // per-profile remote overrides. At-rest fleet actions keep their exact source.
  const namedProfileConnectionId = activeConnectionId === LOCAL_CONNECTION_ID ? null : activeConnectionId

  const fleetSequence = useMemo(() => {
    const byId = new Map(restGroups.map(group => [group.connectionId, group]))
    const ordered = sortConnectionsForDisplay(connections ?? [])
    const sequence: Array<{ kind: 'active' } | { group: FleetGroup; kind: 'rest' }> = []
    let activePlaced = false

    for (const connection of ordered) {
      if (connection.id === activeConnectionId) {
        sequence.push({ kind: 'active' })
        activePlaced = true
      } else {
        const group = byId.get(connection.id)

        if (group) {
          sequence.push({ group, kind: 'rest' })
        }
      }
    }

    // Legacy primary path publishes no connection id: the active gateway is
    // unknown to the registry, so it leads the strip.
    if (!activePlaced) {
      sequence.unshift({ kind: 'active' })
    }

    return sequence
  }, [activeConnectionId, connections, restGroups])

  // Too many profiles for the square strip → collapse to the select. Declared
  // ahead of the wheel effect, which re-binds when the strip mounts/unmounts.
  const condensed = railCondensed(profiles.length, restGroups)

  const measureScroll = useCallback(() => {
    const el = scrollRef.current

    if (condensed || !el) {
      setScrollMask(undefined)

      return
    }

    setScrollMask(
      edgeMask(
        scrollEdges({
          clientHeight: el.clientWidth,
          scrollHeight: el.scrollWidth,
          scrollTop:
            getComputedStyle(el).direction === 'rtl' ? el.scrollWidth - el.clientWidth + el.scrollLeft : el.scrollLeft
        }),
        'x'
      )
    )
  }, [condensed])

  // Observe both widths: adding/removing a profile need not resize the viewport.
  useResizeObserver(measureScroll, scrollRef, scrollContentRef)

  // The provider applies document direction in its effect; measure next frame.
  useEffect(() => {
    const frame = requestAnimationFrame(measureScroll)

    return () => cancelAnimationFrame(frame)
  }, [locale, measureScroll])

  const switchToRest = (agent: FleetAgent) => {
    const commitRestSwitch = (target: FleetAgent) => {
      const key = fleetRouteKey(target.connectionId, target.profile)
      triggerHaptic('selection')
      setPendingRoute(key)

      void selectConnection(target.connectionId, { profile: target.profile })
        .catch((error: unknown) => notifyError(error, p.switchConnectionFailed(target.connectionLabel)))
        .finally(() => setPendingRoute(current => (current === key ? null : current)))
    }

    if (agent.connectionKind !== 'local') {
      commitRestSwitch(agent)

      return
    }

    // Probe spinner only: This device prompts only when picking it would
    // start the installer.
    const key = fleetRouteKey(agent.connectionId, agent.profile)
    setPendingRoute(key)

    void requestLocalDevice({
      connectionId: agent.connectionId,
      label: agent.connectionLabel
    }).then(accepted => {
      setPendingRoute(current => (current === key ? null : current))

      if (accepted) {
        commitRestSwitch(agent)
      }
    })
  }

  const restScope = (agent: FleetAgent): ProfileScope => ({ connectionId: agent.connectionId, profile: agent.profile })

  // A plain mouse wheel only emits deltaY; map it to horizontal scroll so the
  // rail is navigable without a trackpad. Trackpad x-scroll (deltaX) passes
  // through. Native + non-passive so we can preventDefault and not bleed the
  // gesture into the sessions list above.
  useEffect(() => {
    const el = scrollRef.current

    if (!el) {
      return
    }

    const onWheel = (event: WheelEvent) => {
      if (el.scrollWidth <= el.clientWidth || Math.abs(event.deltaY) <= Math.abs(event.deltaX)) {
        return
      }

      el.scrollLeft += event.deltaY * (getComputedStyle(el).direction === 'rtl' ? -1 : 1)
      event.preventDefault()
    }

    el.addEventListener('wheel', onWheel, { passive: false })

    return () => el.removeEventListener('wheel', onWheel)
    // `condensed` swaps the strip out for the dropdown (ref goes null/back).
  }, [condensed])

  const isAll = scope === ALL_PROFILES
  const activeKey = normalizeProfileKey(gatewayProfile)
  const defaultProfile = profiles.find(profile => profile.is_default)
  const homeProfile = servedHomeProfile(defaultProfile, unserved)
  const onDefault = !isAll && activeKey === 'default'

  const named = sortByProfileOrder(
    profiles.filter(profile => !profile.is_default),
    order
  )

  const multiProfile = profiles.length > 1

  // distance constraint: a small drag reorders, a tap still selects the profile.
  const sensors = useSensors(
    useSensor(PointerSensor, { activationConstraint: { distance: 4 } }),
    useSensor(KeyboardSensor, { coordinateGetter: sortableKeyboardCoordinates })
  )

  // Tick a haptic each time the drag crosses into a new cell, and a satisfying
  // confirm on a committed reorder.
  const lastOverRef = useRef<string | null>(null)

  const handleDragStart = ({ active }: DragStartEvent) => {
    setDragging(true)
    lastOverRef.current = String(active.id)
  }

  const handleDragOver = ({ over }: DragOverEvent) => {
    const id = over ? String(over.id) : null

    if (id && id !== lastOverRef.current) {
      lastOverRef.current = id
      reorderStepHaptic()
    }
  }

  const handleDragEnd = ({ active, over }: DragEndEvent) => {
    setDragging(false)
    lastOverRef.current = null

    if (!over || active.id === over.id) {
      return
    }

    const ids = named.map(profile => profile.name)
    const from = ids.indexOf(String(active.id))
    const to = ids.indexOf(String(over.id))

    if (from >= 0 && to >= 0) {
      setProfileOrder(arrayMove(ids, from, to))
      reorderCommitHaptic()
    }
  }

  // Re-pull the running profile + list on mount, and again whenever the window
  // regains focus/visibility -- a profile created, deleted, or renamed by
  // another surface (Manage Profiles, another window, the CLI) leaves this
  // rail's cached $profiles stale until something re-fetches it. See
  // use-profile-rail-refresh-on-active.ts for the extracted (and tested)
  // wiring.
  useProfileRailRefreshOnActive()

  // Which profiles carry a per-profile remote override (connection.json
  // profiles.<name>) — refreshed whenever the profile list changes so the
  // rail's "remote" badge tracks create/rename/override edits.
  const profileNames = profiles.map(profile => profile.name)
  const profileNamesKey = profileNames.join('\u0000')

  useEffect(() => {
    const names = profileNamesKey ? profileNamesKey.split('\u0000') : []

    void refreshProfileRemoteOverrides(names)

    // A plugin (or Settings) can move a profile's backend without changing the list.
    return window.hermesDesktop?.onConnectionApplied?.(() => void refreshProfileRemoteOverrides(names))
  }, [profileNamesKey])

  // Open the create dialog when the `profile.create` hotkey fires (the dialog
  // state lives here, so the global keybind bumps a request atom we watch).
  const createRequest = useStore($profileCreateRequest)
  const lastCreateRef = useRef(createRequest)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    if (createRequest === lastCreateRef.current) {
      return
    }

    lastCreateRef.current = createRequest
    setCreateOpen(true)
  }, [createRequest])

  // The sortable strip of the active gateway's named profiles (unchanged
  // from the single-gateway rail; fleet mode only decides where it sits).
  const activeStrip = (
    <>
      {multiProfile && (
        <DndContext
          collisionDetection={closestCenter}
          modifiers={[stepThroughCells]}
          onDragCancel={() => setDragging(false)}
          onDragEnd={handleDragEnd}
          onDragOver={handleDragOver}
          onDragStart={handleDragStart}
          sensors={sensors}
        >
          <SortableContext items={named.map(profile => profile.name)} strategy={horizontalListSortingStrategy}>
            {/* relative → the strip is the dragged square's offsetParent, so the
              clamp modifier bounds drags to the occupied cells (not the +). */}
            <div className="relative flex items-center gap-1">
              {named.map(profile => (
                <ProfileSquare
                  active={!isAll && normalizeProfileKey(profile.name) === activeKey}
                  color={resolveProfileColor(profile.name, colors)}
                  connectionId={namedProfileConnectionId}
                  failed={switchFailure?.profile === normalizeProfileKey(profile.name)}
                  key={profile.name}
                  label={profileLabel(profile)}
                  name={profile.name}
                  onDelete={() => setPendingDelete(profile)}
                  onEditSoul={() => setPendingSoul(profile.name)}
                  onRecolor={color => setProfileColor(profile.name, color)}
                  onRename={() => setPendingRename(profile)}
                  onSelect={() => selectProfile(profile.name)}
                  pending={switchPending === normalizeProfileKey(profile.name)}
                  remoteHost={remoteOverrides[normalizeProfileKey(profile.name)]?.host ?? null}
                  sandboxed={isSandboxed(profile.name)}
                />
              ))}
            </div>
          </SortableContext>
        </DndContext>
      )}
    </>
  )

  return (
    // `data-tour` as well as `data-slot`: only the former is identity to the
    // tour collector and the tip catalog, and the rail's one other durable
    // handle is a TRANSLATED aria-label, which stops matching the moment the
    // app isn't in English.
    <div
      aria-label={p.title}
      className="flex min-w-0 items-center gap-0.5"
      data-slot="profile-rail"
      data-tip-region=""
      data-tour="profile-rail"
      role="group"
    >
      {/* Fleet: every gateway carries its own home square inside its group, so
          the pinned pill is purely the "all profiles on this gateway" toggle. */}
      {fleet && (
        <ProfilePill
          active={isAll}
          glyph="layers"
          label={p.fleet.allOnGateway}
          onSelect={() => setShowAllProfiles(true)}
        />
      )}

      {/* One button toggles default ↔ all: home face when scoped to a profile,
          layers face when showing everything. Pinned left like Manage is right.
          Hidden until a second profile exists. */}
      {!fleet &&
        multiProfile &&
        (homeProfile ? (
          // On default → toggle to all. Anywhere else (all view or a named
          // profile) → return to default. So leaving a profile never lands on all.
          <ProfilePill
            active={isAll || onDefault}
            connectionId={activeConnectionId ?? undefined}
            glyph={isAll ? 'layers' : 'home'}
            label={onDefault ? p.showAllProfiles : p.switchToProfile(profileLabel(homeProfile, activeConnectionLabel))}
            onSelect={() => (onDefault ? setShowAllProfiles(true) : selectProfile(homeProfile.name))}
            pending={switchPending === normalizeProfileKey(homeProfile.name)}
            profile={homeProfile.name}
          />
        ) : (
          <ProfilePill active={isAll} glyph="layers" label={p.allProfiles} onSelect={() => setShowAllProfiles(true)} />
        ))}

      {/* Single-profile: the active default's home icon next to the create +. */}
      {!fleet && !multiProfile && defaultProfile && (
        <ProfilePill
          active
          connectionId={activeConnectionId ?? undefined}
          glyph="home"
          label={profileLabel(defaultProfile, activeConnectionLabel)}
          onSelect={() => selectProfile(defaultProfile.name)}
          profile={defaultProfile.name}
        />
      )}

      {condensed ? (
        // Condensed path: one compact dropdown instead of N squares. No drag
        // reorder or long-press recolor; right-click rows keeps launch actions
        // available, while Manage covers rename/delete at this scale.
        <div className="flex min-w-0 flex-1 items-center gap-1">
          <ProfileDropdown
            activeKey={isAll ? null : activeKey}
            colors={colors}
            connectionId={namedProfileConnectionId}
            gatewayLabel={activeConnectionLabel}
            homeConnectionId={activeConnectionId}
            onCreate={() => setCreateOpen(true)}
            onImport={() => void runImportProfileFlow()}
            onSelect={selectProfile}
            onSelectRest={switchToRest}
            // Fleet drops the home pill, so the menu is the active default's
            // only door; every at-rest group already lists its own (#106017, #131632).
            profiles={fleet && defaultProfile ? [defaultProfile, ...named] : named}
            restGroups={restGroups}
            unserved={unserved}
          />
        </div>
      ) : (
        <>
          <div
            className="flex min-w-0 flex-1 items-center gap-1 overflow-x-auto [scrollbar-width:none] [&::-webkit-scrollbar]:hidden"
            onScroll={measureScroll}
            ref={scrollRef}
            style={{ maskImage: dragging ? undefined : scrollMask }}
          >
            <div className="flex shrink-0 items-center gap-1" ref={scrollContentRef}>
              {/* The active gateway's squares. In fleet mode they sit in the
              gateway's registry slot with a home square at their head, so the
              strip keeps one shape whichever gateway is active. */}
              {fleet
                ? fleetSequence.map((entry, index) =>
                    entry.kind === 'active' ? (
                      <Fragment key="active">
                        <FleetDivider
                          connection={activeConnection}
                          first={index === 0}
                          label={activeConnection ? p.fleet.gateway(activeConnection.label) : null}
                          reachable
                        />
                        <span
                          aria-label={activeConnection ? p.fleet.gateway(activeConnection.label) : undefined}
                          className="flex shrink-0 items-center gap-1"
                          data-active="true"
                          data-connection-id={activeConnection?.id}
                          data-slot="profile-rail-gateway"
                          role="group"
                        >
                          {defaultProfile && (
                            <ProfilePill
                              active={onDefault}
                              connectionId={activeConnectionId ?? undefined}
                              glyph="home"
                              label={profileLabel(defaultProfile, activeConnectionLabel)}
                              onSelect={() => selectProfile(defaultProfile.name)}
                              profile={defaultProfile.name}
                            />
                          )}
                          {activeStrip}
                        </span>
                      </Fragment>
                    ) : (
                      <FleetRestGroup
                        colors={colors}
                        first={index === 0}
                        group={entry.group}
                        key={entry.group.connectionId}
                        onDelete={setPendingRestDelete}
                        onEditSoul={setPendingRestSoul}
                        onRecolor={(agent, color) => setProfileColor(agent.profile, color)}
                        onRename={setPendingRestRename}
                        onSelect={switchToRest}
                        pendingRoute={pendingRoute}
                      />
                    )
                  )
                : activeStrip}
            </div>
          </div>
          <AddProfileButton label={p.newProfile} onClick={() => setCreateOpen(true)} />
          <ImportProfileButton label={p.importProfile} />
        </>
      )}

      {/* Always reachable, even with only the default profile: the manage
          overlay is the only place to edit a profile's SOUL.md, and a
          single-profile user must be able to edit the default's persona
          without first creating a throwaway second profile. */}
      <ProfilePill active={false} glyph="ellipsis" label={p.manageProfiles} onSelect={() => navigate(PROFILES_ROUTE)} />

      {/* Multi-gateway discoverability: before a second source exists, a plug
          pinned beside Manage deep-links to the unified Gateways page. Once
          there are several sources, the same action lives in their selector. */}
      {!multipleConnections && (
        <ProfilePill
          active={false}
          glyph="plug"
          label={p.connectGateway}
          onSelect={() => navigate(`${SETTINGS_ROUTE}?tab=gateway`)}
        />
      )}

      {/* Land in the new profile on a fresh chat (selectProfile triggers the
          new-session reset), not stuck on the session you were just in. */}
      <CreateProfileDialog
        onClose={() => setCreateOpen(false)}
        onCreated={async name => {
          await refreshActiveProfile()
          selectProfile(name)
        }}
        open={createOpen}
        profiles={profiles}
      />

      <RenameProfileDialog
        currentName={pendingRename?.name ?? ''}
        isDefault={pendingRename?.is_default ?? false}
        onClose={() => setPendingRename(null)}
        onRenamed={refreshActiveProfile}
        open={pendingRename !== null}
      />

      <DeleteProfileDialog
        onClose={() => setPendingDelete(null)}
        onDeleted={refreshActiveProfile}
        open={pendingDelete !== null}
        profile={pendingDelete}
      />

      <EditSoulDialog onClose={() => setPendingSoul(null)} profileName={pendingSoul} />

      {/* Fleet-side dialogs: scoped to the at-rest square's owning gateway, and
          they refresh the roster (not the active profile list) on success. */}
      <RenameProfileDialog
        currentName={pendingRestRename?.profile ?? ''}
        onClose={() => setPendingRestRename(null)}
        onRenamed={() => refreshFleetRoster({ force: true })}
        open={pendingRestRename !== null}
        scope={pendingRestRename ? restScope(pendingRestRename) : undefined}
      />

      <DeleteProfileDialog
        gatewayLabel={pendingRestDelete?.connectionLabel}
        onClose={() => setPendingRestDelete(null)}
        onDeleted={() => refreshFleetRoster({ force: true })}
        open={pendingRestDelete !== null}
        profile={pendingRestDelete ? { name: pendingRestDelete.profile, path: pendingRestDelete.handle } : null}
        scope={pendingRestDelete ? restScope(pendingRestDelete) : undefined}
      />

      <EditSoulDialog
        gatewayLabel={pendingRestSoul?.connectionLabel}
        onClose={() => setPendingRestSoul(null)}
        profileName={pendingRestSoul?.profile ?? null}
        scope={pendingRestSoul ? restScope(pendingRestSoul) : undefined}
      />

      <ProfileRemoteOverrideDialog profileNames={profileNames} />
    </div>
  )
}

// Right-click → Edit SOUL.md for a sidebar profile — the same in-app markdown
// editor as the memory-graph node edit, so a profile's persona is editable
// without opening the Manage overlay.
function EditSoulDialog({
  gatewayLabel,
  onClose,
  profileName,
  scope
}: {
  gatewayLabel?: string
  onClose: () => void
  profileName: null | string
  scope?: ProfileScope
}) {
  const { t } = useI18n()
  const p = t.profiles
  const [content, setContent] = useState('')
  const [original, setOriginal] = useState('')
  const [conflict, setConflict] = useState(false)
  const [reload, setReload] = useState(0)
  const [missing, setMissing] = useState(false)
  const [loading, setLoading] = useState(false)
  const [saving, setSaving] = useState(false)
  // A failed read must not leave an empty editor to save over the file.
  const [loadError, setLoadError] = useState<null | string>(null)
  const editorApi = useRef<CodeEditorApi | null>(null)

  const { question, requestClose } = useDiscardQuestion({
    active: profileName !== null,
    editorApi,
    isDirty: () => content !== original,
    label: 'SOUL.md',
    onDiscard: onClose
  })

  useEffect(() => {
    if (!profileName) {
      return
    }

    let cancelled = false
    setLoading(true)
    setLoadError(null)
    setContent('')
    setOriginal('')
    setConflict(false)
    setMissing(false)

    getProfileSoul(profileName, scope)
      .then(soul => {
        if (!cancelled) {
          setContent(soul.content)
          setOriginal(soul.content)
          setMissing(soul.exists === false)
        }
      })
      .catch(err => {
        if (!cancelled) {
          setLoadError(readableError(err, p.failedLoadSoul).message)
        }
      })
      .finally(() => !cancelled && setLoading(false))

    return () => void (cancelled = true)
  }, [p, profileName, reload, scope])

  const save = async (overwrite = false) => {
    if (!profileName) {
      return
    }

    setSaving(true)
    setConflict(false)

    try {
      if (overwrite) {
        await updateProfileSoul(profileName, content, scope)
      } else if ((await saveProfileSoul(profileName, content, original, scope)) === 'conflict') {
        setConflict(true)

        return
      }

      notify({ kind: 'success', title: p.soulSaved, message: profileName })
      onClose()
    } catch (err) {
      notifyError(err, p.failedSaveSoul, { durationMs: 0 })
    } finally {
      setSaving(false)
    }
  }

  return (
    <Dialog onOpenChange={open => !open && !saving && requestClose()} open={profileName !== null}>
      <DialogContent className="max-w-2xl">
        <DialogHeader>
          <DialogTitle>
            {gatewayLabel && profileName
              ? qualifiedAgentLabel(agentDisplayName(profileName, gatewayLabel), gatewayLabel)
              : profileName}{' '}
            · SOUL.md
          </DialogTitle>
        </DialogHeader>
        {missing && <p className="text-xs text-muted-foreground">{p.soulMissing}</p>}
        {conflict && (
          <DiskChangedNotice
            className="rounded"
            onDiscard={() => setReload(value => value + 1)}
            onOverwrite={() => void save(true)}
          />
        )}
        <div className="h-80">
          {loadError !== null && (
            <div className="flex items-start gap-2 text-xs text-destructive" role="alert">
              <span className="min-w-0 flex-1 wrap-anywhere">{loadError}</span>
              <Button onClick={() => setReload(value => value + 1)} size="xs" variant="ghost">
                {t.common.retry}
              </Button>
            </div>
          )}
          {!loading && loadError === null && profileName && (
            <Suspense fallback={null}>
              <LazyCodeEditor
                apiRef={editorApi}
                filePath="SOUL.md"
                framed
                initialValue={content}
                key={profileName}
                onCancel={() => !saving && requestClose()}
                onChange={setContent}
                onSave={() => void save()}
              />
            </Suspense>
          )}
        </div>
        <DialogFooter>
          <Button disabled={saving} onClick={requestClose} type="button" variant="ghost">
            {t.common.cancel}
          </Button>
          <Button disabled={saving || loading || loadError !== null} onClick={() => void save()}>
            {saving ? p.saving : p.saveSoul}
          </Button>
        </DialogFooter>
        {question}
      </DialogContent>
    </Dialog>
  )
}

const LazyCodeEditor = lazy(() => import('@/components/chat/code-editor').then(m => ({ default: m.CodeEditor })))

// The "+" create button, shared by both rail render paths.
function AddProfileButton({ label, onClick }: { label: string; onClick: () => void }) {
  return (
    <Tip label={label}>
      <button
        aria-label={label}
        className="grid size-5 shrink-0 place-items-center rounded-[3px] text-(--ui-text-tertiary) opacity-55 transition hover:bg-(--ui-control-hover-background) hover:text-foreground hover:opacity-100"
        onClick={onClick}
        type="button"
      >
        <Codicon name="add" size="0.75rem" />
      </button>
    </Tip>
  )
}

// Import-archive door beside the "+": adopt a shared profile bundle (theme,
// skills, layout) as a new profile. Same chrome as AddProfileButton; the whole
// flow (picker → import → apply overlay → switch) lives in the store.
function ImportProfileButton({ label }: { label: string }) {
  return (
    <Tip label={label}>
      <button
        aria-label={label}
        className="grid size-5 shrink-0 place-items-center rounded-[3px] text-(--ui-text-tertiary) opacity-55 transition hover:bg-(--ui-control-hover-background) hover:text-foreground hover:opacity-100"
        onClick={() => void runImportProfileFlow()}
        type="button"
      >
        <Codicon name="cloud-download" size="0.75rem" />
      </button>
    </Tip>
  )
}

// The condensed rail: the active gateway's profiles in one compact menu. The
// trigger shows the active profile (tinted initial, or home for the default);
// on all scope — or on a default the left toggle pill carries — it falls back
// to the placeholder.
function ProfileDropdown({
  activeKey,
  colors,
  connectionId,
  gatewayLabel,
  homeConnectionId,
  onCreate,
  onImport,
  onSelect,
  onSelectRest,
  profiles,
  restGroups,
  unserved
}: {
  activeKey: null | string
  colors: Record<string, string>
  connectionId: null | string
  /** The active gateway's label, naming an untitled default agent after the machine. */
  gatewayLabel: null | string
  /** The default row's route, like the home pill's: the active connection. */
  homeConnectionId: null | string
  onCreate: () => void
  onImport: () => void
  onSelect: (name: string) => void
  onSelectRest: (agent: FleetAgent) => void
  profiles: ProfileInfo[]
  // Fleet: the other gateways' agents, each under its own section header.
  restGroups: readonly FleetGroup[]
  /** Profiles the gateway lists but does not serve (the Webapp): shown, never picked. */
  unserved: ReadonlySet<string>
}) {
  const { t } = useI18n()
  const p = t.profiles

  const value = activeKey ? (profiles.find(profile => normalizeProfileKey(profile.name) === activeKey)?.name ?? '') : ''
  const activeProfile = profiles.find(profile => profile.name === value)

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          aria-label={p.title}
          className="min-w-0 flex-1 justify-between overflow-hidden px-1 text-(--ui-text-secondary) data-[state=open]:bg-(--ui-control-active-background) data-[state=open]:text-foreground"
          data-slot="profile-dropdown"
          size="xs"
          type="button"
          variant="ghost"
        >
          <span className="flex min-w-0 flex-1 items-center gap-1 overflow-hidden">
            {activeProfile ? (
              <>
                <ProfileGlyph
                  aria-hidden="true"
                  color={resolveProfileColor(activeProfile.name, colors)}
                  isDefault={activeProfile.is_default}
                  name={activeProfile.name}
                />
                <span className="truncate">{profileLabel(activeProfile, gatewayLabel)}</span>
              </>
            ) : (
              <span className="truncate">{p.title}</span>
            )}
          </span>
          <Codicon aria-hidden="true" className="shrink-0 opacity-60" name="chevron-down" size="0.875rem" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="start" className="min-w-48 max-w-72" collisionPadding={8} side="top">
        <DropdownMenuItem onSelect={onCreate}>
          <Codicon aria-hidden="true" name="add" size="0.875rem" />
          <span className="truncate">{p.newProfile}</span>
        </DropdownMenuItem>
        <DropdownMenuItem onSelect={onImport}>
          <Codicon aria-hidden="true" name="cloud-download" size="0.875rem" />
          <span className="truncate">{p.importProfile}</span>
        </DropdownMenuItem>
        <DropdownMenuSeparator />
        <DropdownMenuRadioGroup onValueChange={name => name && onSelect(name)} value={value}>
          {profiles.map(profile => (
            <ProfileDropdownItem
              color={resolveProfileColor(profile.name, colors)}
              connectionId={profile.is_default ? homeConnectionId : connectionId}
              hideStatus={profile.name === value}
              isDefault={profile.is_default}
              key={profile.name}
              label={profileLabel(profile, profile.is_default ? gatewayLabel : null)}
              name={profile.name}
              unserved={unserved.has(normalizeProfileKey(profile.name))}
            />
          ))}
        </DropdownMenuRadioGroup>
        {restGroups.map(group => (
          <FleetGatewayMenuGroup
            group={group}
            key={group.connectionId}
            onSelect={onSelectRest}
            slot="profile-dropdown-gateway"
            wrapRow={(row, agent, label) => (
              <ProfileLaunchContextMenu
                connectionId={agent.connectionId}
                key={agent.profile}
                label={label}
                profile={agent.profile}
              >
                {row}
              </ProfileLaunchContextMenu>
            )}
          />
        ))}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

// One dropdown row per profile — its own component so each row can own a
// hover-intent prewarm timer (see useProfilePrewarm).
function ProfileDropdownItem({
  color,
  connectionId,
  hideStatus,
  isDefault,
  label,
  name,
  unserved
}: {
  color: null | string
  connectionId: null | string
  /** The dropdown's own selected row: its sessions are on screen in the
   *  sidebar, so its rollup is suppressed like the active square (#91710). */
  hideStatus?: boolean
  isDefault: boolean
  label: string
  name: string
  unserved: boolean
}) {
  const { t } = useI18n()
  const p = t.profiles
  const { cancelPrewarm, notePointerMove, startPrewarm } = useProfilePrewarm(name, prewarmProfilePick)
  const summary = useProfileStatus(name, connectionId)
  const statusText = summary && !hideStatus ? profileStatusLabel(p, summary) : null

  return (
    <ProfileLaunchContextMenu connectionId={connectionId} label={label} profile={name}>
      <DropdownMenuRadioItem
        className="min-w-0"
        disabled={unserved}
        onPointerEnter={startPrewarm}
        onPointerLeave={cancelPrewarm}
        onPointerMove={notePointerMove}
        value={name}
      >
        <span className="flex min-w-0 items-center gap-1.5">
          <ProfileRowGlyph color={color} isDefault={isDefault} name={name} unserved={unserved} />
          <span className="truncate">{label}</span>
          {summary && !hideStatus && <ProfileStatusDot summary={summary} />}
        </span>
        {statusText && <span className="sr-only">{`, ${statusText}`}</span>}
        {unserved && <UnservedProfileNote />}
      </DropdownMenuRadioItem>
    </ProfileLaunchContextMenu>
  )
}

interface ProfilePillProps {
  active: boolean
  // home / All / Manage are glyph action buttons (navigation, not identity).
  glyph: string
  label: string
  onSelect: () => void
  // Another gateway's pill: the same unselected weight as the squares beside it.
  muted?: boolean
  pending?: boolean
  slot?: string
  connectionId?: string
  profile?: string
}

function ProfilePill({
  active,
  connectionId,
  glyph,
  label,
  muted = false,
  onSelect,
  pending = false,
  profile,
  slot
}: ProfilePillProps) {
  const { t } = useI18n()
  const p = t.profiles
  // The default profile's home face carries the same rollup as a named square
  // (its sessions can finish while another profile is selected too), again
  // suppressed while it is the active home (#91710).
  const summary = useProfileStatus(profile ?? null, connectionId)
  const statusText = !active && summary ? profileStatusLabel(p, summary) : null
  const accessibleLabel = statusText ? `${label}, ${statusText}` : label

  const button = (
    <Tip label={accessibleLabel}>
      <Button
        aria-busy={pending || undefined}
        aria-label={accessibleLabel}
        aria-pressed={active}
        className={cn(
          'bg-transparent text-(--ui-text-tertiary) hover:bg-(--ui-control-hover-background) hover:text-foreground',
          active && 'bg-(--ui-control-active-background) text-foreground',
          muted && 'opacity-55 hover:opacity-100',
          summary && !active && 'relative'
        )}
        data-connection-id={connectionId}
        data-slot={slot}
        onClick={onSelect}
        size="icon-xs"
        type="button"
        variant="ghost"
      >
        {pending ? <Loader2 className="animate-spin" /> : <Codicon name={glyph} size="0.875rem" />}
        {summary && !active && (
          <span className="absolute -right-0.5 -top-0.5">
            <ProfileStatusDot summary={summary} />
          </span>
        )}
      </Button>
    </Tip>
  )

  return profile ? (
    <ProfileLaunchContextMenu connectionId={connectionId ?? null} label={profile} profile={profile}>
      {button}
    </ProfileLaunchContextMenu>
  ) : (
    button
  )
}

// The gateway marker that heads every group on the fleet rail: its kind glyph
// (device / network / terminal / cloud — the same glyph the statusbar readout
// uses), an amber dot when the roster last found it unreachable, and a hairline
// separating it from the previous group. The first group gets no hairline.
function FleetDivider({
  connection,
  first,
  label,
  reachable
}: {
  connection: null | Pick<FleetGroup, 'connectionId' | 'kind'> | Pick<DesktopRegistryConnection, 'id' | 'kind'>
  first: boolean
  label: null | string
  reachable: boolean
}) {
  if (!connection) {
    return null
  }

  const connectionId = 'connectionId' in connection ? connection.connectionId : connection.id

  const marker = (
    <span
      aria-hidden="true"
      className={cn('flex h-5 shrink-0 items-center gap-0.5', first ? 'mr-0.5' : 'mx-0.5')}
      data-connection-id={connectionId}
      data-reachable={reachable}
      data-slot="profile-rail-divider"
    >
      {!first && <span className="h-3 w-px bg-(--ui-stroke-tertiary)" />}
      <ConnectionGlyph connection={connection} />
      {!reachable && <span className="size-1.5 rounded-full bg-ds-warning" data-slot="profile-rail-unreachable" />}
    </span>
  )

  return label ? <Tip label={label}>{marker}</Tip> : marker
}

// One at-rest gateway on the fleet rail: hairline + kind glyph (amber dot when
// the roster last found it unreachable — never hidden, a sleeping box is still
// yours), then its home square and named squares, dimmed. Clicking any of
// them re-homes onto that exact (gateway, profile).
function FleetRestGroup({
  colors,
  first,
  group,
  onDelete,
  onEditSoul,
  onRecolor,
  onRename,
  onSelect,
  pendingRoute
}: {
  colors: Record<string, string>
  first: boolean
  group: FleetGroup
  onDelete: (agent: FleetAgent) => void
  onEditSoul: (agent: FleetAgent) => void
  onRecolor: (agent: FleetAgent, color: null | string) => void
  onRename: (agent: FleetAgent) => void
  onSelect: (agent: FleetAgent) => void
  pendingRoute: null | string
}) {
  const { t } = useI18n()
  const p = t.profiles

  const dividerLabel = group.reachable
    ? p.fleet.gateway(group.label)
    : `${group.needsSignIn ? `${p.fleet.gateway(group.label)} · ${t.settings.toolsets.needsSignIn}` : p.fleet.gatewayUnreachable(group.label)}${group.error ? `\n${group.error}` : ''}`

  const defaultKey = fleetRouteKey(group.connectionId, group.defaultAgent.profile)
  // Off the active gateway, This device wears its device glyph, not Home. The
  // house glyph stays on the active gateway's default profile.
  const localDefault = group.kind === 'local'

  return (
    <>
      <FleetDivider connection={group} first={first} label={dividerLabel} reachable={group.reachable} />
      <span
        aria-label={p.fleet.gateway(group.label)}
        className="flex shrink-0 items-center gap-1"
        data-active="false"
        data-connection-id={group.connectionId}
        data-reachable={group.reachable}
        data-slot="profile-rail-gateway"
        role="group"
      >
        <ProfilePill
          active={false}
          connectionId={group.connectionId}
          glyph={localDefault ? 'device-desktop' : 'home'}
          label={localDefault ? p.fleet.localDevice : fleetAgentLabel(group.defaultAgent)}
          muted
          onSelect={() => onSelect(group.defaultAgent)}
          pending={pendingRoute === defaultKey}
          profile={group.defaultAgent.profile}
          slot={localDefault ? 'profile-rail-local-device' : 'profile-rail-rest-home'}
        />
        {group.named.map(agent => (
          <RestSquare
            agent={agent}
            color={resolveProfileColor(agent.profile, colors)}
            key={agent.profile}
            onDelete={() => onDelete(agent)}
            onEditSoul={() => onEditSoul(agent)}
            onRecolor={color => onRecolor(agent, color)}
            onRename={() => onRename(agent)}
            onSelect={() => onSelect(agent)}
            pending={pendingRoute === fleetRouteKey(agent.connectionId, agent.profile)}
          />
        ))}
      </span>
    </>
  )
}

// An at-rest square: the same tile as ProfileSquare, minus drag-reorder and
// hold-to-recolor (the strip it lives in is not sortable across machines).
// Tooltip and accessible name carry the gateway so two same-named profiles on
// different machines never read alike; the right-click actions run against
// the square's owning gateway.
function RestSquare({
  agent,
  color,
  onDelete,
  onEditSoul,
  onRecolor,
  onRename,
  onSelect,
  pending
}: {
  agent: FleetAgent
  color: null | string
  onDelete: () => void
  onEditSoul: () => void
  onRecolor: (color: null | string) => void
  onRename: () => void
  onSelect: () => void
  pending: boolean
}) {
  const { t } = useI18n()
  const p = t.profiles
  const hue = color ?? 'var(--ui-text-quaternary)'
  const [pickerOpen, setPickerOpen] = useState(false)
  const label = fleetAgentLabel(agent)

  // An at-rest gateway's square always carries its profiles' rollup — it is
  // never the active square, and its sessions are not on screen anywhere
  // else (#91710).
  const summary = useProfileStatus(agent.profile, agent.connectionId)
  const statusText = summary ? profileStatusLabel(p, summary) : null

  const pickColor = (next: null | string) => {
    onRecolor(next)
    setPickerOpen(false)
    triggerHaptic('selection')
  }

  return (
    <Popover onOpenChange={setPickerOpen} open={pickerOpen}>
      <ContextMenu>
        <TooltipProvider delayDuration={0}>
          <Tooltip>
            <PopoverAnchor asChild>
              <ContextMenuTrigger asChild>
                <TooltipTrigger asChild>
                  <button
                    aria-busy={pending || undefined}
                    aria-label={statusText ? `${label}, ${statusText}` : label}
                    className="relative grid size-5 shrink-0 select-none place-items-center rounded-[3px] text-[0.5625rem] font-semibold uppercase leading-none opacity-55 transition-opacity hover:opacity-100 aria-busy:opacity-100"
                    data-connection-id={agent.connectionId}
                    data-profile={agent.profile}
                    data-slot="profile-rail-rest-square"
                    onClick={onSelect}
                    style={{ backgroundColor: profileColorSoft(hue, 22), color: color ?? undefined }}
                    type="button"
                  >
                    {pending ? (
                      <Loader2 aria-hidden="true" className="size-3 animate-spin" />
                    ) : (
                      profileShortLabel(agent.profile)
                    )}
                    {summary && (
                      <span className="absolute -bottom-0.5 -right-0.5">
                        <ProfileStatusDot summary={summary} />
                      </span>
                    )}
                  </button>
                </TooltipTrigger>
              </ContextMenuTrigger>
            </PopoverAnchor>
            <TooltipContent>{statusText ? `${label} · ${statusText}` : label}</TooltipContent>
          </Tooltip>
        </TooltipProvider>

        <ContextMenuContent
          aria-label={p.actions}
          className="min-w-52"
          collisionPadding={{ bottom: 44, left: 8, right: 8, top: 8 }}
          onCloseAutoFocus={event => event.preventDefault()}
        >
          <ProfileLaunchMenuSection connectionId={agent.connectionId} label={label} profile={agent.profile} />
          <ContextMenuItem onSelect={onSelect}>
            <Codicon name="arrow-right" size="0.875rem" />
            <span className="truncate">{p.fleet.switchTo(agent.profile, agent.connectionLabel)}</span>
          </ContextMenuItem>
          <ContextMenuItem onSelect={() => setPickerOpen(true)}>
            <Codicon name="symbol-color" size="0.875rem" />
            <span>{p.color}</span>
          </ContextMenuItem>
          <ContextMenuItem onSelect={onRename}>
            <Codicon name="text-size" size="0.875rem" />
            <span>{p.renameMenu}</span>
          </ContextMenuItem>
          <ContextMenuItem onSelect={onEditSoul}>
            <Codicon name="edit" size="0.875rem" />
            <span>{p.editSoul}</span>
          </ContextMenuItem>
          <ContextMenuItem
            className="text-destructive focus:text-destructive"
            onSelect={onDelete}
            variant="destructive"
          >
            <Codicon name="trash" size="0.875rem" />
            <span>{t.common.delete}</span>
          </ContextMenuItem>
        </ContextMenuContent>
      </ContextMenu>

      <PopoverContent
        aria-label={p.colorFor}
        className="w-auto p-2"
        collisionPadding={{ bottom: 44, left: 8, right: 8, top: 8 }}
        side="top"
      >
        <ColorSwatches
          clearIcon="sync"
          clearLabel={p.autoColor}
          onChange={pickColor}
          swatches={PROFILE_SWATCHES}
          swatchLabel={p.setColor}
          value={color}
        />
      </PopoverContent>
    </Popover>
  )
}

interface ProfileSquareProps {
  active: boolean
  color: null | string
  connectionId: null | string
  // The last rail pick of this profile was rejected (#81094): marked until the
  // next switch or a dismiss, mirroring the chat's failure strip.
  failed: boolean
  label: string
  name: string
  onSelect: () => void
  onRecolor: (color: null | string) => void
  onRename: () => void
  onEditSoul: () => void
  onDelete: () => void
  // A rail pick of this profile is activating — same spinner as a rest square.
  pending: boolean
  // hostname[:port] of this profile's remote override, or null when the
  // profile runs locally. Drives the "remote" badge on the square.
  remoteHost: null | string
  // A desktop plugin runs this profile in a sandbox on this computer: badged
  // as sandboxed, not as a remote host.
  sandboxed?: boolean
}

// The menu entry that changes where a profile runs. A profile a plugin runs
// has none while that plugin is loaded: the plugin's own page is the way to
// switch. While the plugin is not loaded (removed, switched off, failed to
// load) the entry gives the profile back to this computer; the main process
// asks before it does. Any other profile gets the remote-host dialog.
function useProfileRouteEntry(
  p: Translations['profiles'],
  profile: string
): undefined | { label: string; run: () => void } {
  const override = useStore($profileRemoteOverrides)[normalizeProfileKey(profile)]
  const plugins = useStore($pluginRecords)
  const multipleConnections = useStore($hasMultipleConnections)
  const plugin = override?.launcher?.plugin
  const label = p.remoteOverride.runHere

  if (plugin) {
    const run = () => void clearProfileBackend({ plugin, profile }).catch((error: unknown) => notifyError(error, label))

    return plugins[plugin]?.status === 'loaded' ? undefined : { label, run }
  }

  // The legacy per-profile remote override predates the gateway registry:
  // it is offered on single-gateway setups only.
  if (multipleConnections) {
    return undefined
  }

  return {
    label: override?.host ? p.remoteOverride.badge(override.host) : p.remoteOverride.menuItem,
    run: () => openRemoteOverrideDialog(profile)
  }
}

// Where a profile runs when not on this computer's own backend, or null.
function profileRunsWhere(p: Translations['profiles'], remoteHost: null | string, sandboxed: boolean): null | string {
  if (sandboxed) {
    return p.remoteOverride.sandboxed
  }

  return remoteHost ? p.remoteOverride.badge(remoteHost) : null
}

// The corner badge of a profile that does not run on this computer's own
// backend, so which profiles run elsewhere is visible at a glance (#91349).
function RunsElsewhereBadge({ sandboxed }: { sandboxed: boolean }) {
  return (
    <span
      aria-hidden="true"
      className="absolute -right-0.5 -top-0.5 grid size-2 place-items-center rounded-full bg-(--ui-panel-background)"
      data-slot={sandboxed ? 'profile-sandboxed-badge' : 'profile-remote-badge'}
    >
      <Codicon name={sandboxed ? 'shield' : 'globe'} size="0.5rem" />
    </span>
  )
}

interface ProfileSquareContentProps extends Pick<ProfileSquareProps, 'active' | 'failed' | 'label' | 'pending'> {
  // The profile runs on a remote host or in a plugin's sandbox.
  runsElsewhere: boolean
  sandboxed: boolean
  summary: ProfileDotSummary | null
}

function ProfileSquareContent({
  active,
  failed,
  label,
  pending,
  runsElsewhere,
  sandboxed,
  summary
}: ProfileSquareContentProps) {
  return (
    <>
      {pending ? <Loader2 aria-hidden="true" className="size-3 animate-spin" /> : profileShortLabel(label)}
      {/* The globe or shield stays at the top, separate from switch/session status. */}
      {runsElsewhere && <RunsElsewhereBadge sandboxed={sandboxed} />}
      {/* Failed picks take precedence over the inactive profile's session rollup. */}
      {failed && (
        <span aria-hidden="true" className="absolute -bottom-0.5 -right-0.5 grid place-items-center">
          <ErrorIcon size="0.5rem" />
        </span>
      )}
      {!failed && !active && summary && (
        <span className="absolute -bottom-0.5 -right-0.5">
          <ProfileStatusDot summary={summary} />
        </span>
      )}
    </>
  )
}

// Hold this long without moving (a drag would have started first) to open the
// color picker — the "hard press" gesture, distinct from tap-to-select.
const LONG_PRESS_MS = 450

// A profile *is* its colored square — no icon-button chrome. Soft profile-tint
// fill + the initial in the full color; the active one pops to full opacity with
// a color ring. These pack tightly so the rail reads as a strip of profiles,
// drag-sort to reorder (a tap below the drag threshold still selects), and
// right-click to rename/delete. The button carries both the tooltip and
// context-menu triggers via nested asChild Slots, so a single element keeps the
// dnd listeners, hover tip, and right-click menu.
function ProfileSquare({
  active,
  color,
  connectionId,
  failed,
  label,
  name,
  onDelete,
  onEditSoul,
  onRecolor,
  onRename,
  onSelect,
  pending,
  remoteHost,
  sandboxed = false
}: ProfileSquareProps) {
  const { t } = useI18n()
  const p = t.profiles
  const runsWhere = profileRunsWhere(p, remoteHost, sandboxed)
  const routeEntry = useProfileRouteEntry(p, name)
  const hue = color ?? 'var(--ui-text-quaternary)'
  const [pickerOpen, setPickerOpen] = useState(false)
  const pressTimer = useRef<null | number>(null)
  const suppressClick = useRef(false)
  // Hovering a square telegraphs the switch — start that profile's backend
  // spawn now so a cold click doesn't pay the full boot.
  const { cancelPrewarm, notePointerMove, startPrewarm } = useProfilePrewarm(name, prewarmProfilePick)

  // The square carries its profile's session rollup — but never when active:
  // the workspace is homed there and the sidebar below already shows that
  // profile's own row dots (#91710).
  const summary = useProfileStatus(name, connectionId)
  const statusText = !active && summary ? profileStatusLabel(p, summary) : null
  const failedText = failed ? t.composer.switchProfileFailed(label) : null

  const { attributes, isDragging, listeners, setNodeRef, transform, transition } = useSortable({
    id: name,
    transition: RAIL_TRANSITION
  })

  const clearPress = () => {
    if (pressTimer.current != null) {
      clearTimeout(pressTimer.current)
      pressTimer.current = null
    }
  }

  // A real drag (movement past the dnd threshold) cancels the pending hold, so a
  // reorder never doubles as a color pick. Also tidy up on unmount.
  useEffect(() => {
    if (isDragging) {
      clearPress()
    }
  }, [isDragging])
  useEffect(() => clearPress, [])

  const base = CSS.Transform.toString(transform)
  const ring = active ? `inset 0 0 0 1.5px ${hue}` : ''
  const lift = isDragging ? '0 6px 16px -4px rgb(0 0 0 / 0.4)' : ''

  const pickColor = (next: null | string) => {
    onRecolor(next)
    setPickerOpen(false)
    triggerHaptic('selection')
  }

  return (
    <Popover onOpenChange={setPickerOpen} open={pickerOpen}>
      <ContextMenu>
        <TooltipProvider delayDuration={0}>
          <Tooltip>
            <PopoverAnchor asChild>
              <ContextMenuTrigger asChild>
                <TooltipTrigger asChild>
                  <button
                    aria-busy={pending || undefined}
                    className={cn(
                      'relative grid size-5 shrink-0 cursor-grab touch-none select-none place-items-center rounded-[3px] text-[0.5625rem] font-semibold uppercase leading-none transition-opacity hover:opacity-100 aria-busy:opacity-100',
                      active ? 'opacity-100' : 'opacity-55',
                      isDragging && 'z-10 cursor-grabbing opacity-100'
                    )}
                    data-switch-failed={failed ? '' : undefined}
                    ref={setNodeRef}
                    style={{
                      backgroundColor: profileColorSoft(hue, active ? 30 : 22),
                      boxShadow: [ring, lift].filter(Boolean).join(', ') || undefined,
                      color: color ?? undefined,
                      // Glide the dragged square between snapped cells with a little
                      // overshoot (no scale — the overflow-x strip would clip it).
                      transform: base,
                      transition: isDragging ? DRAG_TRANSITION : transition
                    }}
                    type="button"
                    {...attributes}
                    {...listeners}
                    aria-label={
                      [runsWhere ? `${label} — ${runsWhere}` : label, statusText, failedText]
                        .filter(Boolean)
                        .join(', ') || label
                    }
                    aria-pressed={active}
                    // Hold-to-recolor rides alongside the dnd pointer listener (call
                    // it first so drag tracking still arms), then a timer opens the
                    // picker and flags the trailing click so it doesn't also select.
                    onClick={() => {
                      if (suppressClick.current) {
                        suppressClick.current = false

                        return
                      }

                      onSelect()
                    }}
                    onPointerCancel={clearPress}
                    onPointerDown={event => {
                      listeners?.onPointerDown?.(event)

                      if (event.button !== 0) {
                        return
                      }

                      suppressClick.current = false
                      clearPress()
                      pressTimer.current = window.setTimeout(() => {
                        suppressClick.current = true
                        triggerHaptic('success')
                        setPickerOpen(true)
                      }, LONG_PRESS_MS)
                    }}
                    onPointerEnter={startPrewarm}
                    onPointerLeave={() => {
                      clearPress()
                      cancelPrewarm()
                    }}
                    onPointerMove={notePointerMove}
                    onPointerUp={clearPress}
                  >
                    <ProfileSquareContent
                      active={active}
                      failed={failed}
                      label={label}
                      pending={pending}
                      runsElsewhere={Boolean(runsWhere)}
                      sandboxed={sandboxed}
                      summary={summary}
                    />
                  </button>
                </TooltipTrigger>
              </ContextMenuTrigger>
            </PopoverAnchor>
            <TooltipContent>
              {[runsWhere ? `${label} · ${runsWhere}` : label, statusText, failedText].filter(Boolean).join(' · ')}
            </TooltipContent>
          </Tooltip>
        </TooltipProvider>

        {/* The rail sits at the very bottom, so pad off the chrome (esp. the
            statusbar) — Radix then flips the menu up instead of squishing it. */}
        <ContextMenuContent
          aria-label={p.actions}
          className="min-w-52"
          collisionPadding={{ bottom: 44, left: 8, right: 8, top: 8 }}
          // Menu close refocuses the trigger — which doubles as the popover
          // anchor — so the picker reads it as focus-outside and dies on open.
          // Suppress the refocus and the picker survives.
          onCloseAutoFocus={event => event.preventDefault()}
        >
          <ProfileLaunchMenuSection connectionId={connectionId} label={label} profile={name} />
          <ContextMenuItem onSelect={() => setPickerOpen(true)}>
            <Codicon name="symbol-color" size="0.875rem" />
            <span>{p.color}</span>
          </ContextMenuItem>
          <ContextMenuItem onSelect={onRename}>
            <Codicon name="text-size" size="0.875rem" />
            <span>{p.renameMenu}</span>
          </ContextMenuItem>
          <ContextMenuItem onSelect={onEditSoul}>
            <Codicon name="edit" size="0.875rem" />
            <span>{p.editSoul}</span>
          </ContextMenuItem>
          <ContextMenuItem onSelect={() => void runExportProfileFlow(name, { connectionId })}>
            <Codicon name="package" size="0.875rem" />
            <span>{p.exportMenu}</span>
          </ContextMenuItem>
          {routeEntry && (
            <ContextMenuItem onSelect={routeEntry.run}>
              <Codicon name="globe" size="0.875rem" />
              <span>{routeEntry.label}</span>
            </ContextMenuItem>
          )}
          <ContextMenuItem
            className="text-destructive focus:text-destructive"
            onSelect={onDelete}
            variant="destructive"
          >
            <Codicon name="trash" size="0.875rem" />
            <span>{t.common.delete}</span>
          </ContextMenuItem>
        </ContextMenuContent>
      </ContextMenu>

      <PopoverContent
        aria-label={p.colorFor}
        className="w-auto p-2"
        collisionPadding={{ bottom: 44, left: 8, right: 8, top: 8 }}
        side="top"
      >
        <ColorSwatches
          clearIcon="sync"
          clearLabel={p.autoColor}
          onChange={pickColor}
          swatches={PROFILE_SWATCHES}
          swatchLabel={p.setColor}
          value={color}
        />
      </PopoverContent>
    </Popover>
  )
}
