import { useStore } from '@nanostores/react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useEffect, useMemo, useState } from 'react'
import { useLocation } from 'react-router'

import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import type { DesktopRosterAgent } from '@/global'
import { getProfiles, type ProfileScope, profileScopeKey } from '@/hermes'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'
import { activeGatewayConnectionId } from '@/store/gateway'
import { $activeGatewayProfile, escapedIdTitle, normalizeProfileKey, profileLabel } from '@/store/profile'
import { usePortalShell } from '@/store/shell-variant'
import type { ProfileInfo } from '@/types/hermes'

import { useOnProfileSwitch } from '../hooks/use-on-profile-switch'

/** The profile roster the scope selector lists (warmed by ./prefetch). */
export const CAPABILITY_PROFILES_KEY = ['capabilities-profiles'] as const

interface ScopeOption {
  key: string
  label: string
  value: string
}

/** A name the user gave the agent; the host's own machine name is not one. */
const configuredName = (profile: ProfileInfo) =>
  Boolean(!profile.display_name_from_machine && profile.display_name?.trim())

export interface CapabilityScope {
  /** Which profile's Skills/Tools/MCP config every tab reads and writes — and
   *  on WHICH gateway. */
  profile: ProfileScope
  /** Cache-key form of `profile`: every scoped query key ends with it, and the
   *  tabs are keyed on it so a scope change is a fresh tab. */
  key: string
  /** Scoped to a DIFFERENT backend than the window's active gateway? The MCP
   *  tab's live-reload RPC rides the active gateway socket, which would reload
   *  the wrong machine — it is withheld for cross-backend scopes. */
  crossBackend: boolean
  /** Display name of the selected profile (the Plugins tab's Agent column). */
  label?: string
  options: ScopeOption[]
  /** The redesign: the selected agent's machine has not said yet which profile serves it, so
   *  nothing should be written for it. */
  resolving?: boolean
  value: string
  onChange: (value: string) => void
}

/**
 * The Capabilities scope: which profile's config the page is editing, and on
 * which gateway. A profile belongs to one gateway, so on a multi-connection
 * desktop the selector offers every (connection, profile) pair from the union
 * agent roster and an explicit pick routes every read/write to that machine's
 * backend. Defaults to the app-wide active profile. A `fixedProfile` (+
 * optional `fixedConnection`) pins the scope outright, selector hidden.
 */
export function useCapabilityScope({
  fixedConnection,
  fixedProfile
}: {
  fixedConnection?: string
  fixedProfile?: string
}): CapabilityScope {
  const redesign = usePortalShell()
  const activeProfile = useStore($activeGatewayProfile)
  const { search } = useLocation()

  const urlScope = useMemo(() => {
    if (fixedProfile) {
      return null
    }

    const params = new URLSearchParams(search)
    const profile = params.get('agentProfile')
    const connectionId = params.get('connection')

    return profile && connectionId && connectionId !== (activeGatewayConnectionId() ?? 'local')
      ? { connectionId, profile }
      : profile
  }, [fixedProfile, search])

  // An agent link opens this page on that agent, in either shell (the redesign's agent pages link
  // here for its Connectors; a live flip to classic must not fall back to the active profile).
  const [scopeOverride, setScopeOverride] = useState<null | string | { connectionId: string; profile: string }>(
    () => urlScope
  )

  const urlScopeKey = urlScope === null ? '' : profileScopeKey(urlScope)
  const [prevUrlScopeKey, setPrevUrlScopeKey] = useState(urlScopeKey)

  if (prevUrlScopeKey !== urlScopeKey) {
    setPrevUrlScopeKey(urlScopeKey)

    if (urlScope) {
      setScopeOverride(urlScope)
    }
  }

  // The picked row, as the selector names it.
  const selection: ProfileScope = useMemo(
    () =>
      fixedProfile
        ? fixedConnection
          ? { connectionId: fixedConnection, profile: fixedProfile }
          : fixedProfile
        : (scopeOverride ?? activeProfile ?? null),
    [activeProfile, fixedConnection, fixedProfile, scopeOverride]
  )

  const selectionKey = profileScopeKey(selection)

  // The registry connection an explicit override pins — null for the ambient
  // active-profile path and for fixed-profile pins without a connection.
  const scopeConnectionId = profileScopeConnectionId(selection)

  const { data: profilesData } = useQuery({
    queryKey: CAPABILITY_PROFILES_KEY,
    queryFn: () => getProfiles(),
    staleTime: 60_000,
    // Pinned scope never shows the selector, so don't fetch the roster for it.
    enabled: !fixedProfile
  })

  // v2 multi-connection registry: cheap local IPC to learn whether more than
  // one gateway is registered. Only then is the (heavier) union agent roster
  // fetched to feed the selector — single-connection setups keep the exact
  // legacy profiles list. Both feature-detected for older Electron mains.
  const registryBridge = window.hermesDesktop?.connections
  const rosterBridge = window.hermesDesktop?.getAgentRoster

  const registryEnabled = !fixedProfile && Boolean(registryBridge) && Boolean(rosterBridge)

  const { data: registryData, isPending: registryPending } = useQuery({
    queryKey: ['capabilities-connections-registry'],
    queryFn: () => registryBridge!.list(),
    staleTime: 60_000,
    enabled: registryEnabled
  })

  const multiConnection = (registryData?.connections.length ?? 0) > 1

  const { data: rosterData, isPending: rosterPending } = useQuery({
    queryKey: ['capabilities-agent-roster'],
    queryFn: () => rosterBridge!(),
    staleTime: 60_000,
    enabled: !fixedProfile && multiConnection
  })

  // The sidebar's agents follow this event too: an agent created on another machine is offered in both.
  const queryClient = useQueryClient()
  useEffect(
    () =>
      window.hermesDesktop?.onAgentRosterChanged?.(
        () => void queryClient.invalidateQueries({ queryKey: ['capabilities-agent-roster'] })
      ),
    [queryClient]
  )

  // The redesign reads and writes a roster alias on the profile it serves from; classic keeps
  // addressing the alias by its own name.
  const scopeProfile: ProfileScope = useMemo(
    () => (redesign ? servedProfile(selection, rosterData?.agents) : selection),
    [redesign, rosterData, selection]
  )

  const scopeKey = profileScopeKey(scopeProfile)

  // An app-wide profile switch drops any scope override — the user just
  // changed what "here" means, and a stale override pointing at the previous
  // selection would be surprising.
  useOnProfileSwitch(() => setScopeOverride(null))

  // Scope-selector rows. Multi-connection desktops list every reachable
  // (connection, profile) agent from the union roster — the selected profile
  // is configured ON ITS OWN GATEWAY. Otherwise the legacy per-profile list.
  const options: ScopeOption[] = useMemo(() => {
    if (multiConnection && rosterData?.agents?.length) {
      const activeId = activeGatewayConnectionId() ?? 'local'

      return rosterData.agents.map((agent: DesktopRosterAgent) => {
        const name = escapedIdTitle({ bot_title: agent.profileMetadata?.title, name: agent.profile }) || agent.profile

        return {
          key: `${agent.connectionId}::${agent.profile}`,
          label:
            agent.connectionId === activeId
              ? `${name} — ${agent.connectionLabel} (current)`
              : `${name} — ${agent.connectionLabel}`,
          value: `${agent.connectionId}::${agent.profile}`
        }
      })
    }

    return (profilesData?.profiles ?? []).map(p => ({
      key: p.name,
      label: p.is_default && !configuredName(p) ? 'Hermes (default)' : profileLabel(p),
      value: p.name
    }))
  }, [multiConnection, profilesData, rosterData])

  // The selector's current value must match one option's value exactly. On the
  // roster path an ambient (non-override) scope is the active gateway's
  // profile, which lives at `activeConnectionId::profile`.
  const value = useMemo(() => {
    if (selection && typeof selection === 'object') {
      return `${(selection.connectionId ?? '').trim() || 'local'}::${selection.profile ?? ''}`
    }

    if (multiConnection && rosterData?.agents?.length) {
      return `${activeGatewayConnectionId() ?? 'local'}::${normalizeProfileKey(selection)}`
    }

    return selection ?? ''
  }, [multiConnection, rosterData, selection])

  // Selector option values are `connectionId::profile` on multi-connection
  // desktops (the roster path) and bare profile names otherwise, so one
  // handler decodes both.
  const onChange = (picked: string) => {
    const sep = picked.indexOf('::')

    // Roster picks (`connectionId::profile`) stay objects — a `local::` pick
    // must PIN the local pool even while a remote gateway is active. Legacy
    // bare-name picks stay strings so cache keys and routing are unchanged.
    const next: ProfileScope =
      sep >= 0 ? { connectionId: picked.slice(0, sep), profile: picked.slice(sep + 2) } : picked

    if (profileScopeKey(next) === selectionKey) {
      return
    }

    setScopeOverride(next as string | { connectionId: string; profile: string })
  }

  return {
    crossBackend: scopeConnectionId !== null && scopeConnectionId !== (activeGatewayConnectionId() ?? 'local'),
    key: scopeKey,
    label: options.find(option => option.value === value)?.label,
    onChange,
    options,
    profile: scopeProfile,
    // An agent picked on another machine is addressed through that machine's roster (an alias
    // serves from another profile's home). Hold switches only while a cross-connection selection
    // actually awaits registry/roster resolution — local bare-string selections never wait, and a
    // single-connection or settled/errored query never locks controls forever.
    resolving:
      redesign &&
      !fixedProfile &&
      selection !== null &&
      typeof selection === 'object' &&
      ((registryEnabled && registryPending) || (multiConnection && rosterPending)),
    value
  }
}

/** The registry connection a scope pins: null for a bare profile name, which follows the active
 *  gateway. */
export function profileScopeConnectionId(scope: ProfileScope): null | string {
  return scope && typeof scope === 'object' ? (scope.connectionId ?? '').trim() || 'local' : null
}

/** A roster alias is listed under its own name but served from `targetProfile` on its backend. */
function servedProfile(selection: ProfileScope, agents: DesktopRosterAgent[] | undefined): ProfileScope {
  if (!selection || typeof selection !== 'object') {
    return selection
  }

  const connectionId = profileScopeConnectionId(selection)
  const agent = agents?.find(row => row.connectionId === connectionId && row.profile === selection.profile)

  return agent?.targetProfile && agent.targetProfile !== agent.profile
    ? { ...selection, profile: agent.targetProfile }
    : selection
}

/**
 * Scope selector, shown above EVERY Capabilities tab (Skills, Tools, MCP,
 * Plugins). Lets the user configure ANY profile's capabilities — on any
 * registered gateway — without switching the whole app. Only meaningful with
 * >1 option; hidden otherwise to avoid clutter.
 */
export function CapabilityScopeSelector({
  align,
  compact = false,
  quiet = false,
  scope
}: {
  /** The trigger lives in a right-aligned header cell: anchoring the menu to the trigger's inline
   *  start keeps it inside the content column once the header stacks (HADESK-624). */
  align?: 'center' | 'end' | 'start'
  /** In Plugins, the selector belongs only to the Agent column. */
  compact?: boolean
  /** In the redesigned header the trigger names the scope itself; its look is the header's. */
  quiet?: boolean
  scope: CapabilityScope
}) {
  const { t } = useI18n()

  if (scope.options.length <= 1) {
    return null
  }

  return (
    <div className={cn('flex min-w-0 items-center gap-2', compact && 'flex-1')}>
      {!compact && !quiet && (
        <span className="text-[0.7rem] font-medium text-(--ui-text-tertiary)">{t.skills.configuringProfile}</span>
      )}
      <Select onValueChange={scope.onChange} value={scope.value}>
        <SelectTrigger
          aria-label={quiet ? t.skills.configuringProfile : undefined}
          className={quiet ? undefined : cn('text-xs', compact ? 'h-6 min-w-0 w-full px-2 truncate' : 'h-7 w-56')}
        >
          {quiet && <span aria-hidden className="capability-scope-dot" />}
          {compact ? (
            <span className="min-w-0 truncate" data-slot="compact-select-value">
              <SelectValue />
            </span>
          ) : (
            <SelectValue />
          )}
        </SelectTrigger>
        <SelectContent align={align} className={compact ? 'max-w-(--radix-select-content-available-width)' : undefined}>
          {scope.options.map(option => (
            <SelectItem
              className={compact ? '[&>span:last-child]:min-w-0 [&>span:last-child]:truncate' : undefined}
              key={option.key}
              value={option.value}
            >
              {option.label}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </div>
  )
}
