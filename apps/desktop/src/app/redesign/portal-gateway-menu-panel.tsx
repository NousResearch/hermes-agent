import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { type KeyboardEvent, type ReactNode, useCallback, useEffect, useRef, useState } from 'react'

import { CopyButton } from '@/components/ui/copy-button'
import { useI18n } from '@/i18n'
import {
  Activity,
  ChevronDown,
  ChevronUp,
  Monitor,
  Power,
  RefreshCw,
  Settings,
  SlidersHorizontal,
  X
} from '@/lib/icons'
import type { RuntimeReadinessResult } from '@/lib/runtime-readiness'
import { cn } from '@/lib/utils'
import { $activeConnectionId, $connectionsRegistry, selectConnection } from '@/store/connections'
import { $fleetRoster, refreshFleetRoster } from '@/store/fleet-roster'
import { requestGatewayForAgent } from '@/store/gateway'
import { reconnectGateway } from '@/store/gateway-reconnect'
import { recordIaAction } from '@/store/ia-metrics'
import { $showsAdvancedChrome } from '@/store/interface-mode'
import { type MachineState, useMachineState } from '@/store/machine-status'
import { notifyError } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { $gatewayState } from '@/store/session'
import { runGatewayRestart } from '@/store/system-actions'

import { SETTINGS_ROUTE } from '../routes'
import { useStatusSnapshot } from '../shell/hooks/use-status-snapshot'
import { useStableNavigate } from '../stable-navigate'

interface GatewayMenuPanelProps {
  /** The machine's name as the machine row shows it. */
  name: string
  gatewayState: string
  /** The machine's status every surface shows (`useMachineState`). */
  machineStatus?: MachineState
  inferenceStatus: RuntimeReadinessResult | null
  /** The inspected device's read-only address; Simple hides it. */
  address?: string
  onClose: () => void
  onOpenLogs?: () => void
  onOpenSystem: () => void
  /** Trailing ordering, preserved from the old right-click menu (HADESK-226). */
  moveDownDisabled?: boolean
  moveUpDisabled?: boolean
  onMove?: (delta: -1 | 1) => void
}

/** One device dropdown: identity, live details, then the actions the mode allows. */
export function PortalGatewayMenuPanel({
  name,
  gatewayState,
  machineStatus = gatewayState as MachineState,
  inferenceStatus,
  address,
  onClose,
  onOpenLogs,
  onOpenSystem,
  moveDownDisabled,
  moveUpDisabled,
  onMove
}: GatewayMenuPanelProps) {
  const { t } = useI18n()
  const copy = t.shell.gatewayMenu
  const advanced = useStore($showsAdvancedChrome)
  const openedState = useRef(gatewayState)
  const [reconnecting, setReconnecting] = useState(false)

  useEffect(() => {
    const state = openedState.current

    recordIaAction(
      state === 'open'
        ? 'ia.gateway.popover_open'
        : state === 'connecting'
          ? 'ia.gateway.popover_connecting'
          : 'ia.gateway.popover_offline',
      'state'
    )
  }, [])

  // Both jumps open the system panel, which owns the full view — so dismiss the dropdown on the way.
  const openSystem = () => {
    recordIaAction('ia.gateway.system')
    onClose()
    onOpenSystem()
  }

  const openLogs = () => {
    recordIaAction('ia.gateway.logs')
    onClose()
    ;(onOpenLogs ?? onOpenSystem)()
  }

  // A restart drops every running turn on the machine, so the shared helper asks first: one dialog
  // naming the machine (and every agent on a shared gateway). It never rejects and reports progress
  // in the gateway indicator.
  const restart = () => {
    onClose()
    void runGatewayRestart(undefined, { confirm: true })
  }

  const reconnect = () => {
    if (reconnecting) {
      return
    }

    recordIaAction('ia.gateway.reconnect')
    setReconnecting(true)
    void reconnectGateway()
      .catch(err => notifyError(err, copy.reconnectDevice))
      .finally(() => setReconnecting(false))
  }

  const gatewayOpen = gatewayState === 'open'
  const inferenceKnown = inferenceStatus && inferenceStatus.source !== 'fallback'
  const inferenceReady = gatewayOpen && inferenceStatus?.ready === true

  // The machine's status is the one every surface shows (`useMachineState`): a Cloud machine parked
  // on its Sign in again prompt is Connected here as in the sidebar; inference reads the socket.
  const machineOpen = machineStatus === 'open'
  const machineConnecting = machineStatus === 'connecting'
  const connectionLabel = machineOpen ? copy.connected : machineConnecting ? copy.connecting : copy.offline
  const inferenceLabel = !gatewayOpen
    ? copy.inferenceNotReady
    : !inferenceKnown
      ? copy.checkingInference
      : inferenceStatus.ready
        ? copy.inferenceReady
        : copy.inferenceNotReady

  return (
    <DeviceMenu name={name} onClose={onClose}>
      <div className="portal-device-details">
        {advanced && address && <DetailRow label={copy.address} mono value={address} />}
        <DetailRow
          dot
          label={copy.connectionLabel}
          tone={machineOpen ? 'online' : machineConnecting ? 'pending' : 'offline'}
          value={connectionLabel}
        />
        <DetailRow
          label={copy.inferenceLabel}
          tone={inferenceReady ? 'online' : inferenceKnown || !gatewayOpen ? 'offline' : 'pending'}
          value={inferenceLabel}
        />
      </div>
      {gatewayOpen && inferenceStatus?.reason && <DeviceNote>{inferenceStatus.reason}</DeviceNote>}
      <DeviceDivider />
      <DeviceGroup label={copy.openInSettings}>
        <ActionRow icon={<Activity />} label={copy.viewActivity} onClick={openLogs} />
        {advanced && <ActionRow icon={<SlidersHorizontal />} label={copy.openSystem} onClick={openSystem} />}
      </DeviceGroup>
      <DeviceDivider />
      <DeviceGroup label={copy.troubleshootConnection}>
        <ActionRow
          disabled={reconnecting}
          icon={<RefreshCw className={cn(reconnecting && 'animate-spin')} />}
          label={copy.reconnectDevice}
          onClick={reconnect}
        />
        {advanced && (
          <ActionRow danger icon={<Power />} label={t.commandCenter.restartGateway} onClick={() => void restart()} />
        )}
      </DeviceGroup>
      <DeviceOrdering moveDownDisabled={moveDownDisabled} moveUpDisabled={moveUpDisabled} onMove={onMove} />
    </DeviceMenu>
  )
}

/** The connected machine's dropdown for a surface that holds no status snapshot of its own (a machine
 *  row in the sidebar): reads the same live status the statusbar does, only while it is open. */
export function ActiveMachineStatusPanel({
  name,
  address,
  onClose,
  moveDownDisabled,
  moveUpDisabled,
  onMove
}: {
  name: string
  address?: string
  onClose: () => void
  moveDownDisabled?: boolean
  moveUpDisabled?: boolean
  onMove?: (delta: -1 | 1) => void
}) {
  const gatewayState = useStore($gatewayState)
  const connectionId = useStore($activeConnectionId)
  const profile = useStore($activeGatewayProfile)
  const navigate = useStableNavigate()

  const requestStatus = useCallback(
    <T,>(method: string, params?: Record<string, unknown>) =>
      requestGatewayForAgent<T>(connectionId, profile, method, params),
    [connectionId, profile]
  )

  const scopeKey = `${connectionId ?? ''}\0${profile}`
  const { inferenceStatus } = useStatusSnapshot(gatewayState, requestStatus, scopeKey)
  const machineStatus = useMachineState(connectionId)

  return (
    <PortalGatewayMenuPanel
      address={address}
      gatewayState={gatewayState}
      inferenceStatus={inferenceStatus}
      key={scopeKey}
      machineStatus={machineStatus}
      moveDownDisabled={moveDownDisabled}
      moveUpDisabled={moveUpDisabled}
      name={name}
      onClose={onClose}
      onMove={onMove}
      onOpenLogs={() => navigate(`${SETTINGS_ROUTE}?tab=system#logs`)}
      onOpenSystem={() => navigate(`${SETTINGS_ROUTE}?tab=system`)}
    />
  )
}

interface MachineStatusPanelProps {
  /** The registry connection this machine is, or null for this app's own machine. */
  connectionId: null | string
  label: string
  address?: string
  onClose: () => void
  moveDownDisabled?: boolean
  moveUpDisabled?: boolean
  onMove?: (delta: -1 | 1) => void
}

/** The dropdown of a machine this window is NOT connected to. Only what the app actually knows about
 *  it is shown: the fleet probe's reachability. Inference and logs are only readable over a
 *  connection, so they are omitted rather than guessed; the actions are the real ones for it. */
export function MachineStatusPanel({
  connectionId,
  label,
  address,
  onClose,
  moveDownDisabled,
  moveUpDisabled,
  onMove
}: MachineStatusPanelProps) {
  const { t } = useI18n()
  const copy = t.shell.gatewayMenu
  const advanced = useStore($showsAdvancedChrome)
  const navigate = useStableNavigate()
  const roster = useStore($fleetRoster)
  const registered = useStore($connectionsRegistry)?.connections.some(entry => entry.id === connectionId)
  const source = roster?.sources.find(entry => entry.connectionId === connectionId)
  const [checking, setChecking] = useState(false)
  const [switching, setSwitching] = useState(false)

  const check = () => {
    if (checking) {
      return
    }

    setChecking(true)
    void refreshFleetRoster({ force: true }).finally(() => setChecking(false))
  }

  const switchTo = () => {
    if (!connectionId || switching) {
      return
    }

    setSwitching(true)
    void selectConnection(connectionId)
      .then(onClose)
      .catch(err => notifyError(err, copy.switchToMachine))
      .finally(() => setSwitching(false))
  }

  // A null id here is "This device", never the window's own machine (useMachineState's null).
  const status = useMachineState(connectionId ?? LOCAL_CONNECTION_ID)
  const state = status === 'open' ? 'open' : status === 'closed' || status === 'error' ? 'closed' : 'connecting'

  return (
    <DeviceMenu name={label} onClose={onClose}>
      <div className="portal-device-details">
        {advanced && address && <DetailRow label={copy.address} mono value={address} />}
        <DetailRow
          dot
          label={copy.connectionLabel}
          tone={state === 'open' ? 'online' : state === 'closed' ? 'offline' : 'pending'}
          value={state === 'open' ? copy.connected : state === 'closed' ? copy.offline : copy.connecting}
        />
      </div>
      {state !== 'open' && source?.error && <DeviceNote>{source.error}</DeviceNote>}
      <DeviceDivider />
      <DeviceGroup label={copy.troubleshootConnection}>
        <ActionRow
          disabled={checking}
          icon={<RefreshCw className={cn(checking && 'animate-spin')} />}
          label={copy.checkAgain}
          onClick={check}
        />
        {registered && (
          <ActionRow disabled={switching} icon={<Monitor />} label={copy.switchToMachine} onClick={switchTo} />
        )}
        <ActionRow
          icon={<Settings />}
          label={copy.machineSettings}
          onClick={() => {
            onClose()
            void navigate(`${SETTINGS_ROUTE}?tab=gateway`)
          }}
        />
      </DeviceGroup>
      <DeviceOrdering moveDownDisabled={moveDownDisabled} moveUpDisabled={moveUpDisabled} onMove={onMove} />
    </DeviceMenu>
  )
}

type DeviceTone = 'offline' | 'online' | 'pending'

function DeviceMenu({ name, onClose, children }: { name: string; onClose: () => void; children: ReactNode }) {
  const { t } = useI18n()
  const menuRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    menuRef.current?.querySelector<HTMLElement>('[data-device-menu-action]:not([disabled])')?.focus()
  }, [])

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') {
      return
    }

    const rows = [
      ...event.currentTarget.querySelectorAll<HTMLButtonElement>('[data-device-menu-action]:not([disabled])')
    ]

    if (rows.length === 0) {
      return
    }

    event.preventDefault()
    const current = rows.indexOf(document.activeElement as HTMLButtonElement)
    const next =
      event.key === 'ArrowDown'
        ? current < 0
          ? 0
          : (current + 1) % rows.length
        : current <= 0
          ? rows.length - 1
          : current - 1

    rows[next]?.focus()
  }

  return (
    <div className="portal-device-menu" data-slot="device-menu" onKeyDown={onKeyDown} ref={menuRef}>
      <div className="portal-device-menu-head">
        <h2 className="portal-device-menu-title" title={name}>
          {name}
        </h2>
        <button aria-label={t.common.close} className="portal-device-menu-close" onClick={onClose} type="button">
          <X aria-hidden />
        </button>
      </div>
      {children}
    </div>
  )
}

function DetailRow({
  dot,
  label,
  mono,
  tone,
  value
}: {
  dot?: boolean
  label: string
  mono?: boolean
  tone?: DeviceTone
  value: string
}) {
  return (
    <div className="portal-device-detail">
      <span className="portal-device-detail-label">{label}</span>
      {mono ? (
        <CopyButton
          appearance="inline"
          className="portal-device-address"
          iconClassName="shrink-0"
          text={value}
          title={value}
        >
          <span className="truncate">{value}</span>
        </CopyButton>
      ) : (
        <span className="portal-device-detail-value" data-tone={tone}>
          {dot && <span aria-hidden className="portal-device-connection-dot" />}
          {value}
        </span>
      )}
    </div>
  )
}

function ActionRow({
  danger,
  disabled,
  icon,
  label,
  onClick
}: {
  danger?: boolean
  disabled?: boolean
  icon: ReactNode
  label: string
  onClick: () => void
}) {
  return (
    <button
      className="portal-device-action"
      data-danger={danger ? 'true' : undefined}
      data-device-menu-action=""
      disabled={disabled}
      onClick={onClick}
      type="button"
    >
      <span aria-hidden className="portal-device-action-icon">
        {icon}
      </span>
      <span className="portal-device-action-label">{label}</span>
    </button>
  )
}

function DeviceGroup({ children, label }: { children: ReactNode; label: string }) {
  return (
    <section aria-label={label} className="portal-device-group">
      <div className="portal-device-group-label">{label}</div>
      {children}
    </section>
  )
}

function DeviceDivider() {
  return <div aria-hidden className="portal-device-divider" />
}

function DeviceNote({ children }: { children: ReactNode }) {
  return <p className="portal-device-note">{children}</p>
}

function DeviceOrdering({
  moveDownDisabled,
  moveUpDisabled,
  onMove
}: {
  moveDownDisabled?: boolean
  moveUpDisabled?: boolean
  onMove?: (delta: -1 | 1) => void
}) {
  const { t } = useI18n()

  if (!onMove) {
    return null
  }

  return (
    <>
      <DeviceDivider />
      <DeviceGroup label={t.shell.gatewayMenu.ordering}>
        <ActionRow
          disabled={moveUpDisabled}
          icon={<ChevronUp />}
          label={t.sidebar.gatewayGroups.moveUp}
          onClick={() => onMove(-1)}
        />
        <ActionRow
          disabled={moveDownDisabled}
          icon={<ChevronDown />}
          label={t.sidebar.gatewayGroups.moveDown}
          onClick={() => onMove(1)}
        />
      </DeviceGroup>
    </>
  )
}
