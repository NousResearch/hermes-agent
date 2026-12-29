import { agentUserDeviceMode, type UserDeviceState } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { reachesOtherMachine } from '@/api/client'
import { Switch } from '@/components/ui/switch'
import type { HermesConnection } from '@/global'
import { useI18n } from '@/i18n'
import { AlertCircle } from '@/lib/icons'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { refreshConnectionsRegistry } from '@/store/connections'
import { $fleetRoster, agentBackendProfile, refreshFleetRoster } from '@/store/fleet-roster'
import { notifyError } from '@/store/notifications'
import { $connection } from '@/store/session'
import { usePortalShell } from '@/store/shell-variant'
import {
  $userDevice,
  loadUserDevice,
  setUserDeviceMayAsk,
  setUserDeviceMode,
  userDeviceBridge
} from '@/store/user-device'

import { DEVICE_TARGET_CHANGED, userDeviceTargetKey } from '../../../electron/user-device/target'
import { connectionAddress } from '../settings/connection-status'
import { ListRow } from '../settings/primitives'
import { SettingsCard, SettingsGroup } from '../settings/settings-card'

import type { AgentRouteOwner } from './data'
import { agentMachine } from './landing'
import { LightRipgrepSetting } from './light-ripgrep-setting'
import { LightToolsSetting } from './light-tools-setting'

/** A registry connection other than This device is another machine; so is a primary configured
 *  without a registry entry (an env-set remote URL), whose agents are spelled `local` too. */
function agentOnAnotherMachine(owner: AgentRouteOwner, primary: HermesConnection | null): boolean {
  if (agentMachine(owner.connectionId) !== 'local') {
    return true
  }

  return Boolean(primary && !primary.connectionId && reachesOtherMachine(primary))
}

const OS_LABEL: Record<UserDeviceState['descriptor']['os'], string> = {
  linux: 'Linux',
  macos: 'macOS',
  windows: 'Windows'
}

/** The shell's name, not its path: `C:\Program Files\Git\bin\bash.exe` reads as Git Bash. */
function shellName(state: UserDeviceState): string {
  const { os, shell } = state.descriptor

  return os === 'windows' ? 'Git Bash' : shell.split('/').pop() || shell
}

/** What this computer offers: OS + shell, the Git Bash fix when Windows has none, computer use.
 *  The redesign sets the environment line (OS, shell, computer use) in mono under the description,
 *  on the card's own footer line; classic keeps its caption text. */
function UserDeviceStatus({
  notAsked,
  offersTools,
  state
}: {
  notAsked: boolean
  /** The download row below already offers Git Bash. */
  offersTools: boolean
  state: UserDeviceState
}) {
  const { t } = useI18n()
  const copy = t.settings.gateway.userDevice
  const redesign = usePortalShell()
  const { descriptor } = state
  const missingShell = !descriptor.shell_available
  const shell = missingShell ? '—' : shellName(state)
  const asked = (className: string) =>
    notAsked && (
      <p className={className} data-slot="user-device-not-asked">
        {copy.notAsked}
      </p>
    )

  const warning = missingShell && !offersTools && (
    <p className="m-0 flex items-start gap-1.5 text-warning" data-slot="user-device-warning" role="alert">
      <AlertCircle className="mt-0.5 size-3.5 shrink-0" />
      {copy.noGitBash}
    </p>
  )

  if (redesign) {
    return (
      <div className="grid gap-1" data-slot="user-device-status">
        <p className="m-0 font-mono text-[length:var(--portal-type-ui-size)] text-(--portal-text-tertiary)">
          {copy.status(descriptor.os_version || OS_LABEL[descriptor.os], shell)}
          {' · '}
          {descriptor.computer_use ? copy.computerUseOn : copy.computerUseOff}
        </p>
        {asked('m-0 text-[length:var(--portal-type-ui-size)] text-(--portal-text-tertiary)')}
        {warning}
      </div>
    )
  }

  return (
    <div className="grid gap-1 text-[length:var(--conversation-caption-font-size)]" data-slot="user-device-status">
      <p className="m-0 text-(--ui-text-secondary)">
        {copy.status(descriptor.os_version || OS_LABEL[descriptor.os], shell)}
        {' · '}
        {descriptor.computer_use ? copy.computerUseOn : copy.computerUseOff}
      </p>
      {asked('m-0 text-(--ui-text-secondary)')}
      {warning}
    </div>
  )
}

/** One agent's "This computer" setting, or null where it does not apply: outside Electron, for an agent on
 *  this computer (it already acts here), and until main has reported the setting. */
export function useAgentUserDevice(owner: AgentRouteOwner) {
  const { t } = useI18n()
  const copy = t.settings.gateway.userDevice
  const state = useStore($userDevice)
  const primary = useStore($connection)
  const roster = useStore($fleetRoster)
  const registry = useStore($connectionsRegistry)
  const available = Boolean(userDeviceBridge()) && agentOnAnotherMachine(owner, primary)
  // Keyed by the profile the backend names on its requests, not the Desktop name an SSH alias routes by;
  // unknown (null) until the connection registry loads, and nothing is saved until then.
  const agent = { connectionId: owner.connectionId, profile: agentBackendProfile(owner, roster, registry) }

  useEffect(() => {
    if (available) {
      void loadUserDevice()
      void refreshFleetRoster()
    }
  }, [available])

  // An unregistered remote can change between launches without evicting a saved connection's grants.
  const savedRemote = registry?.connections.find(row => row.id === owner.connectionId && row.kind !== 'local')

  if (!available || !state || (state.defaultMode !== 'unset' && !savedRemote)) {
    return null
  }

  const mode = agentUserDeviceMode(state, agent)
  const gateway = state.defaultMode === 'unset' ? undefined : savedRemote
  const targetKey = gateway && userDeviceTargetKey(gateway)
  const targetName = gateway && [gateway.label, connectionAddress(gateway), agent.profile].filter(Boolean).join(' · ')
  const failed = (error: unknown) => {
    const refresh = {
      label: t.common.refresh,
      onClick: () => void refreshConnectionsRegistry().catch(reason => notifyError(reason, copy.failed))
    }

    notifyError(error, copy.failed, { action: String(error).endsWith(DEVICE_TARGET_CHANGED) ? refresh : undefined })
  }

  return {
    targetName,
    describe: (text: string) => (targetName ? `${targetName} · ${text}` : text),
    /** Not answered yet: reads Off (nothing runs here), and the agent's first reach asks. */
    notAsked: mode === 'unset' && agent.profile !== null,
    on: mode === 'on',
    pending: agent.profile === null,
    setMayAsk: (mayAsk: boolean) => void setUserDeviceMayAsk(mayAsk).catch(failed),
    setOn: (on: boolean) => void setUserDeviceMode(agent, on ? 'on' : 'off', on ? targetKey : undefined).catch(failed),
    state
  }
}

export function UserDeviceSwitch({
  device,
  label
}: {
  device: NonNullable<ReturnType<typeof useAgentUserDevice>>
  /** The title of the row it sits on: its accessible name. */
  label: string
}) {
  return (
    <Switch
      aria-description={device.targetName}
      aria-label={label}
      checked={device.on}
      data-slot="user-device-mode"
      disabled={device.pending}
      onCheckedChange={device.setOn}
    />
  )
}

/**
 * Agent settings ▸ Safety ▸ This computer: whether THIS agent, running on another machine (remote, SSH,
 * Hermes Cloud), may act on this computer. Desktop asks on first use; Light requires an explicit opt-in
 * here, and so does Desktop once the all-agents switch below it is off. Once On, the agent's own command
 * approvals still apply. Electron only, and only for an agent on another machine: one on this computer
 * already acts here, and the Webapp has no bridge.
 */
export function AgentUserDeviceSetting({ owner }: { owner: AgentRouteOwner }) {
  const { t } = useI18n()
  const copy = t.settings.gateway.userDevice
  const redesign = usePortalShell()
  const device = useAgentUserDevice(owner)

  if (!device) {
    return null
  }

  const offersTools = device.on && Boolean(userDeviceBridge()?.tools)

  return (
    <SettingsGroup title={copy.section}>
      <SettingsCard>
        <ListRow
          action={<UserDeviceSwitch device={device} label={copy.title} />}
          below={<UserDeviceStatus notAsked={device.notAsked} offersTools={offersTools} state={device.state} />}
          description={device.describe(copy.description)}
          title={copy.title}
          wide={redesign}
        />
        {device.state.defaultMode === 'unset' && (
          <ListRow
            action={
              <Switch
                aria-label={copy.mayAskTitle}
                checked={device.state.mayAsk !== false}
                data-slot="user-device-may-ask"
                onCheckedChange={device.setMayAsk}
              />
            }
            description={copy.mayAskDescription}
            title={copy.mayAskTitle}
            wide={redesign}
          />
        )}
        <LightToolsSetting offer={device.on} />
        <LightRipgrepSetting />
      </SettingsCard>
    </SettingsGroup>
  )
}
