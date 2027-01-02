import { isAgentToolsOnlyConnection } from '@hermes/shared'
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
import { Tip } from '@/components/ui/tooltip'
import type { DesktopConnectionKind, DesktopRegistryConnection } from '@/global'
import { useI18n } from '@/i18n'
import { sameBackendPeerLabel } from '@/lib/connection-display'
import { triggerHaptic } from '@/lib/haptics'
import { Check, Cloud, Globe, Loader2, Monitor, MoreHorizontal, Pencil, RefreshCw, Terminal, Trash2 } from '@/lib/icons'
import { isLive, type MachineUpdateRun } from '@/lib/machine-update-rules'
import { $cloudDialFailures } from '@/store/cloud-dial-failure'
import { $connectionSockets } from '@/store/connection-sockets'
import { $activeConnectionId } from '@/store/connections'
import { $fleetRoster, refreshFleetRoster } from '@/store/fleet-roster'
import { machineRowFacts } from '@/store/machine-status'
import { $machineVersions, refreshMachineVersion } from '@/store/machine-versions'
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
import { useMachineUpdateCopy } from './machine-update-copy'
import { ConnectedMachineUpdateLine, useMachineUpdateRun } from './machine-update-line'
import { MachineUpdateAction, machineVersionLine } from './machine-version'
import { useMachineVersionCopy } from './machine-version-copy'
import { ListRow, Pill } from './primitives'
import { useSettingsPagesCopy } from './settings-pages-copy'
import { useSshAgentToolsCopy } from './ssh-agent-tools-copy'

const KIND_ICONS: Record<DesktopConnectionKind, typeof Globe> = {
  cloud: Cloud,
  local: Monitor,
  remote: Globe,
  ssh: Terminal
}

export type ConnectionKindMeta = Record<DesktopConnectionKind, { label: string; desc: string }>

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
  const agentToolsCopy = useSshAgentToolsCopy()
  const redesign = usePortalShell()
  const { conn, isPrimary } = actions
  const Icon = KIND_ICONS[conn.kind]
  // Display-only: this connection is a second address for a backend already registered under
  // another entry (same install_id).
  const sameBackendPeer = sameBackendPeerLabel(conn, peers)
  const peerHint = sameBackendPeer ? s.sameBackendHint(sameBackendPeer) : null
  const toolOnly = isAgentToolsOnlyConnection(conn)
  const updateRun = useMachineUpdateRun(conn.id)

  if (redesign) {
    return (
      <PortalConnectionRow
        {...actions}
        cloudOrigin={cloudOrigin}
        isCurrent={isCurrent}
        kindMeta={kindMeta}
        peerHint={peerHint}
        updateRun={updateRun}
      />
    )
  }

  const description = cloudOrigin
    ? cloudCopy.rowTeam(accountTeamName(cloudOrigin.account))
    : connectionDescription(conn, kindMeta)

  return (
    <ListRow
      action={
        <>
          {updateRun && <MachineUpdateAction row={conn} />}
          <ClassicConnectionActions {...actions} />
        </>
      }
      description={
        updateRun ? (
          <ConnectedMachineUpdateLine run={updateRun} />
        ) : peerHint ? (
          `${description} · ${peerHint}`
        ) : (
          description
        )
      }
      title={
        <span className="flex items-center gap-2">
          <Icon className="size-4 shrink-0 text-muted-foreground" />
          <span className="truncate">{conn.label}</span>
          {cloudOrigin && <CloudMachinePill origin={cloudOrigin} />}
          {isCurrent && <Pill tone="primary">{s.currentPill}</Pill>}
          {isPrimary && <Pill>{s.primaryPill}</Pill>}
          {conn.kind === 'local' && <Pill>{s.managedPill}</Pill>}
          {conn.kind === 'ssh' && conn.agentToolsOnly === true ? (
            <Pill>{agentToolsCopy.toolOnlyBadge}</Pill>
          ) : (
            conn.kind === 'ssh' && conn.agentExec && <Pill>{agentToolsCopy.rowBadge}</Pill>
          )}
        </span>
      }
    />
  )
}

interface PortalConnectionRowProps extends ConnectionActions {
  cloudOrigin?: CloudConnectionOrigin
  isCurrent: boolean
  kindMeta: ConnectionKindMeta
  peerHint: null | string
  updateRun?: MachineUpdateRun
}

/** The redesign's row (18563:12574): name and its one state tag, then where it lives, how many agents
 *  it serves and its role (Primary); its one status and every action sit at the row's end. */
function PortalConnectionRow({
  cloudOrigin,
  isCurrent,
  kindMeta,
  peerHint,
  updateRun,
  ...actions
}: PortalConnectionRowProps) {
  const { t } = useI18n()
  const cloudCopy = useCloudMachinesCopy()
  const s = t.settings.connections
  const agentToolsCopy = useSshAgentToolsCopy()
  const pages = useSettingsPagesCopy()
  const roster = useStore($fleetRoster)
  const gatewayState = useStore($gatewayState)
  const activeConnectionId = useStore($activeConnectionId)
  const failures = useStore($cloudDialFailures)
  const sockets = useStore($connectionSockets)
  const { conn, isPrimary } = actions
  const Icon = KIND_ICONS[conn.kind]
  const status = connectionStatus(conn.id, {
    activeConnectionId,
    gatewayState,
    roster,
    row: machineRowFacts(conn.id, { connections: [conn] }, failures, sockets)
  })
  const agents = connectionAgentCount(conn.id, roster)
  const versionCopy = useMachineVersionCopy()
  const version = useStore($machineVersions)[conn.id]
  const toolOnly = isAgentToolsOnlyConnection(conn)

  // The status is the fleet probe's; it runs on demand (not on a timer), and this page asks for it.
  useEffect(() => void refreshFleetRoster(), [])
  // Each machine's version is its own backend's answer, asked again whenever its row mounts.
  // An agent-tools-only host has no Hermes backend to ask.
  useEffect(() => {
    if (!toolOnly) {
      void refreshMachineVersion(conn)
    }
  }, [conn, toolOnly])

  const description = [
    cloudOrigin
      ? cloudCopy.rowTeam(accountTeamName(cloudOrigin.account))
      : connectionAddress(conn) || kindMeta[conn.kind].desc,
    toolOnly ? null : machineVersionLine(version, versionCopy),
    agents === null ? null : pages.gateway.agents(agents),
    toolOnly ? agentToolsCopy.toolOnlyBadge : conn.kind === 'ssh' && conn.agentExec ? agentToolsCopy.rowBadge : null,
    isPrimary ? s.primaryPill : null,
    peerHint
  ]
    .filter((part): part is string => Boolean(part))
    .map(part => part.replace(/\.$/, ''))
    .join(' · ')

  return (
    <ListRow
      action={
        // The row's one status sits right-aligned before the row's own menu.
        <>
          <MachineUpdateAction row={conn} />
          {!toolOnly && <ConnectionStatusIndicator cloudOrigin={cloudOrigin} status={status} updateRun={updateRun} />}
          <ConnectionManageMenu {...actions} />
        </>
      }
      description={updateRun ? <ConnectedMachineUpdateLine run={updateRun} /> : description}
      title={
        // The one state tag a row carries: the window it is on. Its role (Primary) reads in the
        // metadata line, so a name never wears a row of pills.
        <span className="flex min-w-0 items-center gap-2" data-slot="connection-title">
          <Icon aria-hidden className="size-4 shrink-0 text-muted-foreground" />
          <span className="truncate">{conn.label}</span>
          {isCurrent && <Pill tone="primary">{versionCopy.thisWindow}</Pill>}
        </span>
      }
    />
  )
}

function CloudMachinePill({ origin }: { origin: CloudConnectionOrigin }) {
  const copy = useCloudMachinesCopy()

  return origin.machine.missing ? (
    <Pill tone="warn">{copy.missing}</Pill>
  ) : (
    <Pill tone={STATUS_TONE[machineStatusKind(origin.machine)]}>{machineStatusLabel(origin.machine, copy)}</Pill>
  )
}

/** Reachability as the shared status grammar: online green, pending amber, unreachable the soft red
 *  that makes a machine Hermes cannot reach stand out. */
const REACHABILITY_TONE: Record<ConnectionStatus, ConnectionTone> = {
  offline: 'destructive',
  online: 'success',
  pending: 'warn'
}

type ConnectionTone = 'destructive' | 'muted' | 'success' | 'warn'

/** The one status a saved row shows (HADESK-627): a dot and its label, right-aligned before the
 *  row menu. A Hermes Cloud row speaks its machine's lifecycle (Running, Sleeping, …), which is
 *  what the sidebar and the machine's own page read; every other saved row speaks reachability. */
function ConnectionStatusIndicator({
  cloudOrigin,
  status: reached,
  updateRun
}: {
  cloudOrigin?: CloudConnectionOrigin
  status: ConnectionStatus | null
  updateRun?: MachineUpdateRun
}) {
  const copy = useI18n().t.shell.gatewayMenu
  const updateCopy = useMachineUpdateCopy()
  const cloudCopy = useCloudMachinesCopy()

  if (cloudOrigin) {
    return (
      <ConnectionStatusReadout
        label={cloudOrigin.machine.missing ? cloudCopy.missing : machineStatusLabel(cloudOrigin.machine, cloudCopy)}
        tone={cloudOrigin.machine.missing ? 'warn' : STATUS_TONE[machineStatusKind(cloudOrigin.machine)]}
      />
    )
  }

  if (!reached) {
    return null
  }

  // An update restarts the machine, so a gap in contact during one is expected, not a fault.
  const updating = updateRun !== undefined && isLive(updateRun)
  const status = updating && reached === 'offline' ? 'pending' : reached
  const pending = updating && updateRun.step === 5 ? updateCopy.restarting : copy.connecting

  return (
    <ConnectionStatusReadout
      label={{ offline: copy.offline, online: copy.connected, pending }[status]}
      tone={REACHABILITY_TONE[status]}
    />
  )
}

/** The dot wears the tone; a muted state (a sleeping Cloud machine) is a hollow ring, not a fill. */
function ConnectionStatusReadout({ label, tone }: { label: string; tone: ConnectionTone }) {
  return (
    <span className="gateway-connection-status" data-slot="connection-status" data-tone={tone}>
      <span aria-hidden className="gateway-connection-status-dot" />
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

/** The redesign's one control per saved connection (856:5142): a quiet ··· that carries every action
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
      {/* Radix marks the trigger `aria-expanded` through the tip's own trigger, so the open state
          reads on both attributes (the CSS keys on either). */}
      <Tip label={pages.gateway.manage}>
        <DropdownMenuTrigger asChild>
          <Button
            aria-label={`${pages.gateway.manage}: ${conn.label}`}
            className="gateway-connection-menu"
            disabled={busy}
            size="icon-sm"
            type="button"
            variant="ghost"
          >
            {busy || testing ? <Loader2 className="animate-spin" /> : <MoreHorizontal className="size-4" />}
          </Button>
        </DropdownMenuTrigger>
      </Tip>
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
