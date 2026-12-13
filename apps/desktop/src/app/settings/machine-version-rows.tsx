import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import type { DesktopRegistryConnection } from '@/global'
import { useI18n } from '@/i18n'
import { sortConnectionsForDisplay } from '@/lib/connection-display'
import { type MachineState, useMachineState } from '@/store/machine-status'
import { $machineVersions, refreshMachineVersions } from '@/store/machine-versions'

import { MachineUpdateAction, machineVersionLine } from './machine-version'
import { useMachineVersionCopy } from './machine-version-copy'
import { ListRow } from './primitives'
import { SettingsCard, SettingsGroup } from './settings-card'

type StatusKey = 'connected' | 'connecting' | 'offline'

const STATUS_KEY: Record<MachineState, null | StatusKey> = {
  closed: 'offline',
  connecting: 'connecting',
  error: 'offline',
  idle: null,
  open: 'connected'
}

/** One saved machine on About & Updates: its name, the version its backend reports, whether it is
 *  current, its reachability, and its own Update action when one waits. */
function MachineVersionRow({ connection }: { connection: DesktopRegistryConnection }) {
  const copy = useMachineVersionCopy()
  const status = useI18n().t.shell.gatewayMenu
  const version = useStore($machineVersions)[connection.id]
  const reach = STATUS_KEY[useMachineState(connection.id)]
  const current =
    version?.state === 'known' && version.checked && !version.behind && !version.cloud ? copy.upToDate : null

  return (
    <ListRow
      action={<MachineUpdateAction row={connection} />}
      description={[machineVersionLine(version, copy), current, reach ? status[reach] : null]
        .filter((part): part is string => Boolean(part))
        .join(' · ')}
      title={connection.label}
    />
  )
}

/** Every saved machine's version, the same answers (and order) Settings ▸ Machines shows. */
export function MachineVersionsGroup({ connections }: { connections: readonly DesktopRegistryConnection[] }) {
  const copy = useMachineVersionCopy()

  useEffect(() => void refreshMachineVersions(), [])

  return (
    <SettingsGroup title={copy.machinesTitle}>
      <SettingsCard>
        {sortConnectionsForDisplay(connections).map(connection => (
          <MachineVersionRow connection={connection} key={connection.id} />
        ))}
      </SettingsCard>
    </SettingsGroup>
  )
}
