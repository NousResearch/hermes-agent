import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { Button } from '@/components/ui/button'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { EmptyState } from '@/components/ui/empty-state'
import type { DesktopConnectionKind, DesktopRegistryConnection } from '@/global'
import { useI18n } from '@/i18n'
import { getRuntimeI18nLocale, isTurkishUiLocale } from '@/i18n/runtime'
import { sameBackendPeerLabel } from '@/lib/connection-display'
import { triggerHaptic } from '@/lib/haptics'
import { Check, Cloud, Globe, Loader2, Monitor, Pencil, RefreshCw, Terminal, Trash2 } from '@/lib/icons'
import { $cloudDialFailures } from '@/store/cloud-dial-failure'
import { $activeConnectionId } from '@/store/connections'
import { $fleetRoster, refreshFleetRoster } from '@/store/fleet-roster'
import { machineRowFacts } from '@/store/machine-status'
import { $gatewayState } from '@/store/session'
import { usePortalShell } from '@/store/shell-variant'

import { useCloudMachinesCopy } from './cloud-machines-copy'
import {
  accountTeamName,
  type CloudConnectionOrigin,
  machineStatusKind,
  machineStatusLabel,
  STATUS_TONE
} from './cloud-machines-state'
import { connectionAddress, connectionAgentCount, type ConnectionStatus, connectionStatus } from './connection-status'
import { ListRow, Pill } from './primitives'
import { useSettingsPagesCopy } from './settings-pages-copy'

const KIND_ICONS: Record<DesktopConnectionKind, typeof Globe> = {
  cloud: Cloud,
  local: Monitor,
  remote: Globe,
  ssh: Terminal
}

export type ConnectionKindMeta = Record<DesktopConnectionKind, { label: string; desc: string }>

/** The derived local-connection label arrives in English from the registry; show it in the UI language. */
function displayConnectionLabel(conn: DesktopRegistryConnection): string {
  return conn.kind === 'local' && conn.label === 'This device' && isTurkishUiLocale()
    ? 'Bu cihaz'
    : conn.label
}

/** An empty saved-connections list: the shared empty block (a flush row inside the redesign's card). */
export function ConnectionsEmpty({ title }: { title: string }) {
  return <EmptyState title={title} />
}

interface ConnectionActions {
  busy: boolean
  conn: DesktopRegistryConnection
  isPrimary: boolean
  testing: boolean
  onEdit: () => void
  onMakePrimary: () => void
  onRemove: () => void
  onTest: () => void
}

interface ConnectionRowProps extends ConnectionActions {
  /** The Hermes Cloud account and machine behind a connection Hermes saved automatically. */
  cloudOrigin?: CloudConnectionOrigin
  isCurrent: boolean
  kindMeta: ConnectionKindMeta
  /** Every saved connection, to name another entry that reaches the same backend. */
  peers: DesktopRegistryConnection[]
}

function connectionDescription(conn: DesktopRegistryConnection, kindMeta: ConnectionKindMeta): string {
  const kind = kindMeta[conn.kind].label

  if (conn.kind === 'ssh') {
    return `${kind} · ${conn.user ? `${conn.user}@` : ''}${conn.host}${conn.port ? `:${conn.port}` : ''}`
  }

  return conn.url ? `${kind} · ${conn.url}` : kindMeta[conn.kind].desc
}

/** One saved connection: kind icon, name and state pills, endpoint, and its actions. */
export function ConnectionRow({ cloudOrigin, isCurrent, kindMeta, peers, ...actions }: ConnectionRowProps) {
  const { t } = useI18n()
  const cloudCopy = useCloudMachinesCopy()
  const s = t.settings.connections
  const redesign = usePortalShell()
  const { conn, isPrimary } = actions
  const Icon = KIND_ICONS[conn.kind]
  // Display-only: this connection is a second address for a backend already registered under
  // another entry (same install_id).
  const sameBackendPeer = sameBackendPeerLabel(conn, peers)
  const peerHint = sameBackendPeer ? s.sameBackendHint(sameBackendPeer) : null

  if (redesign) {
    return (
      <PortalConnectionRow
        {...actions}
        cloudOrigin={cloudOrigin}
        isCurrent={isCurrent}
        kindMeta={kindMeta}
        peerHint={peerHint}
      />
    )
  }

  const description = cloudOrigin
    ? cloudCopy.rowTeam(accountTeamName(cloudOrigin.account))
    : connectionDescription(conn, kindMeta)

  return (
    <ListRow
      action={<ClassicConnectionActions {...actions} />}
      description={peerHint ? `${description} · ${peerHint}` : description}
      title={
        <span className="flex items-center gap-2">
          <Icon className="size-4 shrink-0 text-muted-foreground" />
          <span className="truncate">{displayConnectionLabel(conn)}</span>
          {cloudOrigin && <CloudMachinePill origin={cloudOrigin} />}
          {isCurrent && <Pill tone="primary">{s.currentPill}</Pill>}
          {isPrimary && <Pill>{s.primaryPill}</Pill>}
          {conn.kind === 'local' && <Pill>{s.managedPill}</Pill>}
        </span>
      }
    />
  )
}

/** The Hermes Cloud machine's own lifecycle (Running, Sleeping, …) beside the reachability badge. */
function CloudMachinePill({ origin }: { origin: CloudConnectionOrigin }) {
  const copy = useCloudMachinesCopy()

  return origin.machine.missing ? (
    <Pill tone="warn">{copy.missing}</Pill>
  ) : (
    <Pill tone={STATUS_TONE[machineStatusKind(origin.machine)]}>{machineStatusLabel(origin.machine, copy)}</Pill>
  )
}

interface PortalConnectionRowProps extends ConnectionActions {
  cloudOrigin?: CloudConnectionOrigin
  isCurrent: boolean
  kindMeta: ConnectionKindMeta
  peerHint: null | string
}

/** The redesign's row (18563:12574): name, its live status badge and state pills, then where it lives
 *  and how many agents it serves; every action behind Manage. */
function PortalConnectionRow({ cloudOrigin, isCurrent, kindMeta, peerHint, ...actions }: PortalConnectionRowProps) {
  const { t } = useI18n()
  const cloudCopy = useCloudMachinesCopy()
  const s = t.settings.connections
  const pages = useSettingsPagesCopy()
  const roster = useStore($fleetRoster)
  const gatewayState = useStore($gatewayState)
  const activeConnectionId = useStore($activeConnectionId)
  const failures = useStore($cloudDialFailures)
  const { conn, isPrimary } = actions
  const Icon = KIND_ICONS[conn.kind]
  const status = connectionStatus(conn.id, {
    activeConnectionId,
    gatewayState,
    roster,
    row: machineRowFacts(conn.id, { connections: [conn] }, failures)
  })
  const agents = connectionAgentCount(conn.id, roster)

  // The status is the fleet probe's; it runs on demand (not on a timer), and this page asks for it.
  useEffect(() => void refreshFleetRoster(), [])

  const description = [
    cloudOrigin
      ? cloudCopy.rowTeam(accountTeamName(cloudOrigin.account))
      : connectionAddress(conn) || kindMeta[conn.kind].desc,
    agents === null ? null : pages.gateway.agents(agents),
    peerHint
  ]
    .filter((part): part is string => Boolean(part))
    .map(part => part.replace(/\.$/, ''))
    .join(' · ')

  return (
    <ListRow
      action={<ConnectionManageMenu {...actions} />}
      description={description}
      title={
        // The pills wrap under a long name; the name keeps its icon and truncates.
        <span className="flex min-w-0 flex-wrap items-center gap-2" data-slot="connection-title">
          <span className="flex max-w-full min-w-0 items-center gap-2">
            <Icon aria-hidden className="size-4 shrink-0 text-muted-foreground" />
            <span className="truncate">{displayConnectionLabel(conn)}</span>
          </span>
          {status && <ConnectionStatusBadge status={status} />}
          {cloudOrigin && <CloudMachinePill origin={cloudOrigin} />}
          {isCurrent && <Pill tone="primary">{s.currentPill}</Pill>}
          {isPrimary && <Pill>{s.primaryPill}</Pill>}
          {conn.kind === 'local' && <Pill>{s.managedPill}</Pill>}
        </span>
      }
    />
  )
}

/** OFFLINE / CONNECTED (18563:12578): the status label on its fill, the sign-in screens' badge. */
function ConnectionStatusBadge({ status }: { status: ConnectionStatus }) {
  const copy = useI18n().t.shell.gatewayMenu
  const label = { offline: copy.offline, online: copy.connected, pending: copy.connecting }[status]

  return (
    <span className="gateway-status-badge" data-slot="connection-status" data-status={status}>
      {label}
    </span>
  )
}

function ClassicConnectionActions({
  busy,
  conn,
  isPrimary,
  testing,
  onEdit,
  onMakePrimary,
  onRemove,
  onTest
}: ConnectionActions) {
  const { t } = useI18n()
  const s = t.settings.connections

  return (
    <div className="flex items-center gap-2">
      <Button
        disabled={testing}
        onClick={() => {
          triggerHaptic('selection')
          onTest()
        }}
        size="sm"
        variant="outline"
      >
        {testing ? <Loader2 className="animate-spin" /> : s.testConnection}
      </Button>
      {!isPrimary && (
        <Button disabled={busy} onClick={onMakePrimary} size="sm" variant="outline">
          {s.makePrimary}
        </Button>
      )}
      {conn.kind !== 'local' && (
        <>
          <Button aria-label={s.editConnection} onClick={onEdit} size="icon-sm" variant="ghost">
            <Pencil className="size-3.5" />
          </Button>
          <Button aria-label={s.removeConnection} disabled={busy} onClick={onRemove} size="icon-sm" variant="ghost">
            {busy ? <Loader2 className="animate-spin" /> : <Trash2 />}
          </Button>
        </>
      )}
    </div>
  )
}

/** The redesign's single "Manage" control per saved connection (856:5142); it carries every action
 *  classic lays out as separate buttons. The app-managed local entry cannot be edited or removed. */
function ConnectionManageMenu({
  busy,
  conn,
  isPrimary,
  testing,
  onEdit,
  onMakePrimary,
  onRemove,
  onTest
}: ConnectionActions) {
  const { t } = useI18n()
  const s = t.settings.connections
  const pages = useSettingsPagesCopy()
  const editable = conn.kind !== 'local'

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button aria-label={`${pages.gateway.manage}: ${conn.label}`} disabled={busy} size="sm" variant="outline">
          {busy || testing ? <Loader2 className="animate-spin" /> : null}
          {pages.gateway.manage}
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end">
        <DropdownMenuItem
          disabled={testing}
          onSelect={() => {
            triggerHaptic('selection')
            onTest()
          }}
        >
          <RefreshCw />
          {s.testConnection}
        </DropdownMenuItem>
        {!isPrimary && (
          <DropdownMenuItem onSelect={onMakePrimary}>
            <Check />
            {s.makePrimary}
          </DropdownMenuItem>
        )}
        {editable && (
          <>
            <DropdownMenuItem onSelect={onEdit}>
              <Pencil />
              {s.editConnection}
            </DropdownMenuItem>
            <DropdownMenuSeparator />
            <DropdownMenuItem onSelect={onRemove} variant="destructive">
              <Trash2 />
              {s.removeConnection}
            </DropdownMenuItem>
          </>
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
