import { isAgentToolsOnlyConnection, LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useState } from 'react'

import { Button } from '@/components/ui/button'
import { useUpdateStatusView } from '@/components/update-status'
import type { DesktopRegistryConnection } from '@/global'
import { useI18n } from '@/i18n'
import { sortConnectionsForDisplay } from '@/lib/connection-display'
import { Loader2, RefreshCw } from '@/lib/icons'
import { $backendUpdateWait } from '@/store/backend-update-wait'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { type MachineState, useMachineState } from '@/store/machine-status'
import { clearSettledMachineUpdates } from '@/store/machine-update-progress'
import { $machineVersions, isCloudMachineRow, type MachineVersion, machineVersionFrom, refreshMachineVersions } from '@/store/machine-versions'
import {
  $backendUpdateStatus,
  $backendUpdateStatusScope,
  backendStatusScopeKey,
  checkBackendUpdates,
  checkUpdates,
  openUpdateOverlayFor,
  startActiveUpdate
} from '@/store/updates'

import { ConnectedMachineUpdateLine, MachineUpdateAnnouncer, useMachineUpdateRun } from './machine-update-line'
import {
  MachineUpdateAction,
  machineUpdateBadge,
  machineVersionLine,
  useUpdateAllMachines,
  useWindowMachineId
} from './machine-version'
import { type MachineVersionCopy, useMachineVersionCopy } from './machine-version-copy'
import { ListRow, Pill } from './primitives'
import { SettingsCard, SettingsGroup } from './settings-card'
import { useSettingsPagesCopy } from './settings-pages-copy'

type StatusKey = 'connected' | 'connecting' | 'offline'

const STATUS_KEY: Record<MachineState, null | StatusKey> = {
  closed: 'offline',
  connecting: 'connecting',
  error: 'offline',
  idle: null,
  open: 'connected'
}

const NO_CONNECTIONS: readonly DesktopRegistryConnection[] = []

interface MachineVersionRowProps {
  connection: DesktopRegistryConnection
  /** The window's own machine, whose update the updates window runs (with its pre-flight and its
   *  wait for active work): its Update and in-flight state follow that live update. */
  liveBackend: boolean
  thisWindow: boolean
}

/** The window's own remote machine: Update starts the update the updates window shows, and while it
 *  runs (or waits for active work) the row reopens it. */
function WindowBackendUpdateAction({ badge }: { badge: null | string }) {
  const { t } = useI18n()
  const copy = useMachineVersionCopy()
  const { view } = useUpdateStatusView('backend')
  const wait = useStore($backendUpdateWait)

  if (view.applying) {
    return (
      <Button onClick={() => openUpdateOverlayFor('backend')} size="sm" variant="secondary">
        {wait.waitingForIdle ? t.updates.wait.pillHint(wait.activeWork.length) : t.updates.stages.update}
      </Button>
    )
  }

  if (!view.updateAvailable) {
    return null
  }

  return (
    <span className="flex items-center gap-2" data-slot="machine-update">
      <Pill tone="warn">{badge ?? copy.updateAvailable}</Pill>
      <Button onClick={() => startActiveUpdate('backend')} size="sm" variant="outline">
        {copy.update}
      </Button>
    </span>
  )
}

/** What a row says about its machine when no update of it is running. */
function machineFacts(
  connection: DesktopRegistryConnection,
  version: MachineVersion | undefined,
  copy: MachineVersionCopy,
  reach: null | string
): string {
  const current =
    version?.state === 'known' && version.checked && !version.behind && !version.cloud ? copy.upToDate : null
  // Cloud's answer names itself when it gives one; a sleeping Cloud machine still says who updates it.
  const cloudNote =
    isCloudMachineRow(connection) && !(version?.state === 'known' && version.cloud) ? copy.cloudManaged : null

  return [machineVersionLine(version, copy), cloudNote, current, reach].filter(Boolean).join(' · ')
}

/** One saved machine on About & Updates: its name, the version it runs, whether it is current, its
 *  reachability, and its own Update when one waits. This device is the desktop app and its agent:
 *  its version and update are the app's, and it keeps the app's release notes (What's new). */
function MachineVersionRow({ connection, liveBackend, thisWindow }: MachineVersionRowProps) {
  const copy = useMachineVersionCopy()
  const pages = useSettingsPagesCopy()
  const status = useI18n().t.shell.gatewayMenu
  // The window's own remote machine reads its whole row (version, status, badge) from the live
  // check its Update button follows, so a channel switch can't leave the two disagreeing.
  // Only an answer for this machine (one from before a switch is the previous machine's), and a
  // failed check keeps the version number the saved answer knows.
  const backendStatus = useStore($backendUpdateStatus)
  const backendScope = useStore($backendUpdateStatusScope)
  const saved = useStore($machineVersions)[connection.id]
  const live =
    liveBackend && backendStatus?.supported && backendScope === backendStatusScopeKey()
      ? machineVersionFrom(backendStatus, isCloudMachineRow(connection))
      : null
  const version =
    live && saved?.state === 'known' ? { ...live, current: live.current ?? saved.current } : (live ?? saved)
  const reach = STATUS_KEY[useMachineState(connection.id)]
  const updateRun = useMachineUpdateRun(connection.id)

  return (
    <ListRow
      action={
        <span className="flex items-center gap-2">
          {liveBackend && !updateRun ? (
            <WindowBackendUpdateAction badge={machineUpdateBadge(version, copy)} />
          ) : (
            <MachineUpdateAction row={connection} />
          )}
          {connection.kind === 'local' && (
            <Button onClick={() => openUpdateOverlayFor('client')} size="sm" variant="outline">
              {pages.about.whatsNew}
            </Button>
          )}
        </span>
      }
      description={
        updateRun ? (
          <ConnectedMachineUpdateLine run={updateRun} />
        ) : (
          machineFacts(connection, version, copy, reach && status[reach])
        )
      }
      title={
        <span className="flex min-w-0 items-center gap-2" data-machine-id={connection.id} data-slot="machine-title">
          <span className="truncate">{connection.label}</span>
          {thisWindow && <Pill tone="primary">{copy.thisWindow}</Pill>}
        </span>
      }
    />
  )
}

interface MachineVersionListProps {
  id?: string
  /** The window is on a remote machine whose own update check also feeds the updates window. */
  checkWindowBackend: boolean
  /** The window is on a remote machine (with no saved row, nothing wears the tag). */
  remote: boolean
}

/**
 * Every saved machine, once each, in Settings ▸ Machines' order whichever machine the window is
 * on (the window's own one wears a tag, never moves): its version, its status and its own Update,
 * plus one Check for updates and one Update all for the list.
 */
export function MachineVersionList({ checkWindowBackend, id, remote }: MachineVersionListProps) {
  const { t } = useI18n()
  const copy = useMachineVersionCopy()
  const pages = useSettingsPagesCopy()
  const registry = useStore($connectionsRegistry)
  // A machine with no Hermes has no version and nothing to update.
  const connections = useMemo(
    () => (registry?.connections ?? NO_CONNECTIONS).filter(row => !isAgentToolsOnlyConnection(row)),
    [registry?.connections]
  )
  const sorted = useMemo(() => sortConnectionsForDisplay(connections), [connections])
  const windowMachine = useWindowMachineId() ?? (remote ? null : LOCAL_CONNECTION_ID)
  const updateAll = useUpdateAllMachines(connections)
  const [checking, setChecking] = useState(false)

  useEffect(() => void refreshMachineVersions(), [])

  const check = async () => {
    setChecking(true)
    // The new answers take the place of what the last updates said.
    clearSettledMachineUpdates()

    try {
      await Promise.all([
        checkUpdates({ force: true }),
        checkWindowBackend ? checkBackendUpdates({ force: true }) : null,
        refreshMachineVersions({ force: true, interactive: true })
      ])
    } finally {
      setChecking(false)
    }
  }

  const action = (
    <span className="flex items-center gap-2">
      <Button disabled={checking} onClick={() => void check()} size="sm" variant="outline">
        {checking ? <Loader2 className="animate-spin" /> : <RefreshCw />}
        {checking ? t.updates.checkingShort : pages.about.checkForUpdates}
      </Button>
      {updateAll.available && (
        <Button disabled={updateAll.busy} onClick={() => void updateAll.run()} size="sm">
          {updateAll.busy ? <Loader2 className="animate-spin" /> : null}
          {updateAll.busy ? copy.updating : copy.updateAll}
        </Button>
      )}
    </span>
  )

  return (
    <SettingsGroup action={action} id={id} title={copy.machinesTitle}>
      <MachineUpdateAnnouncer connections={sorted} />
      <SettingsCard>
        {sorted.map(connection => (
          <MachineVersionRow
            connection={connection}
            key={connection.id}
            liveBackend={checkWindowBackend && connection.id === windowMachine}
            thisWindow={connection.id === windowMachine}
          />
        ))}
      </SettingsCard>
    </SettingsGroup>
  )
}
