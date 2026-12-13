import { LOCAL_CONNECTION_ID } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { type ReactElement, useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import {
  UpdateStatusCard,
  type UpdateStatusView,
  useUpdateStatusView,
  VersionBundleNotice,
  VersionHero
} from '@/components/update-status'
import { hasVersionDetailRows, VersionDetails } from '@/components/version-details'
import type { DesktopVersionInfo } from '@/global'
import { useI18n } from '@/i18n'
import { Loader2, RefreshCw } from '@/lib/icons'
import { sameVersionLine, shortVersion } from '@/lib/version-label'
import { $backendUpdateWait } from '@/store/backend-update-wait'
import { $cloudOwnsUpdates } from '@/store/cloud-updates'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { notifyError } from '@/store/notifications'
import { $connection } from '@/store/session'
import { usePortalShell } from '@/store/shell-variant'
import {
  $backendUpdateStatus,
  $desktopVersion,
  $prestageUpdates,
  $updateStatus,
  checkBackendUpdates,
  openUpdateOverlayFor,
  refreshDesktopVersion,
  refreshPrestagePreference,
  setPrestagePreference,
  startActiveUpdate,
  type UpdateTarget
} from '@/store/updates'
import { packagedUpdateChannel, sourceUpdateChannel, sourceUpdateTrack } from '@/store/updates-channel'

import { useWindowMachineId } from './machine-version'
import { MachineVersionsGroup } from './machine-version-rows'
import { ListRow, SectionHeading, SettingsContent, ToggleRow } from './primitives'
import {
  SettingsCard,
  SettingsDisclosure,
  SettingsGroup,
  SettingsOverview,
  SettingsPageDescription
} from './settings-card'
import { SETTING_IDS, settingElementId } from './settings-manifest'
import { useSettingsPagesCopy } from './settings-pages-copy'
import { UninstallSection } from './uninstall-section'
import { UpdateChannelRow } from './update-channel-row'
import { useSettingDeepLink } from './use-setting-deep-link'

interface AboutSettingsProps {
  subpage?: string
}

export function AboutSettings({ subpage }: AboutSettingsProps = {}): ReactElement {
  // The redesign is one page (856:6778): uninstall follows the version card instead of its own subpage.
  const redesign = usePortalShell()
  useSettingDeepLink('about', page => subpage === undefined || page === subpage)

  if (subpage === 'uninstall') {
    return (
      <SettingsContent>
        <UninstallSection />
      </SettingsContent>
    )
  }

  return <AppUpdatesSettings includeUninstall={redesign || subpage === undefined} />
}

interface AppUpdatesSettingsProps {
  includeUninstall: boolean
}

function AppUpdatesSettings({ includeUninstall }: AppUpdatesSettingsProps): ReactElement {
  const { t } = useI18n()
  const redesign = usePortalShell()
  const version = useStore($desktopVersion)
  const clientStatus = useStore($updateStatus)
  const connection = useStore($connection)
  const remote = connection?.mode === 'remote'
  // Hermes Cloud updates its agents itself: no checker, channel or Update button for what it owns.
  const cloudOwned = useStore($cloudOwnsUpdates)
  const showBackend = remote && !cloudOwned.backend
  const hasClientChannel =
    !cloudOwned.client &&
    (sourceUpdateChannel(clientStatus, 'client') !== null || packagedUpdateChannel(clientStatus, version) !== null)
  const detailsTarget: UpdateTarget = showBackend && version?.platform === 'browser' ? 'backend' : 'client'

  // Refresh the running version when About opens or the active gateway changes.
  useEffect((): void => {
    void refreshDesktopVersion()
    void refreshPrestagePreference()

    if (showBackend) {
      void checkBackendUpdates()
    }
  }, [connection, showBackend])

  if (redesign) {
    return (
      <RedesignAbout
        clientOwned={cloudOwned.client}
        includeUninstall={includeUninstall}
        remote={remote}
        showBackend={showBackend}
        version={version}
      />
    )
  }

  return (
    <SettingsContent>
      <VersionHero version={version} />
      <div className="mx-auto mt-4 w-full max-w-2xl">
        {!cloudOwned.client && (
          <>
            <SectionHeading icon={RefreshCw} title={t.settings.about.updates} />
            <div className="grid gap-3" id={settingElementId(SETTING_IDS.about.updates)}>
              <UpdateStatusCard target="client" version={version} />
              <UpdateChannelRow />
              <PrestageUpdatesRow />
              {/* Client and remote backend updates are independent. Only the client has release notes. */}
              {showBackend && <UpdateStatusCard showReleaseNotes={false} target="backend" version={version} />}
              {showBackend && (
                <UpdateChannelRow
                  target="backend"
                  title={hasClientChannel ? t.settings.about.channel.backendTitle : undefined}
                />
              )}
            </div>
          </>
        )}
        {version && <VersionDetails target={detailsTarget} version={version} />}
        {includeUninstall && <UninstallSection />}
      </div>
    </SettingsContent>
  )
}

interface RedesignAboutProps {
  clientOwned: boolean
  includeUninstall: boolean
  remote: boolean
  showBackend: boolean
  version: DesktopVersionInfo | null
}

/** The saved machines About lists under Machines. The window's own machine keeps its live row (with
 *  its Check for updates) in the Version card and leaves this list, but only when a Version card row
 *  stands for it: a Cloud window's machine has none, so it keeps its row here. */
function useOtherMachines(remote: boolean, showBackend: boolean) {
  const registry = useStore($connectionsRegistry)
  const windowMachine = useWindowMachineId() ?? (remote ? null : LOCAL_CONNECTION_ID)
  const windowMachineShown = showBackend || !remote

  return registry?.connections.filter(connection => !windowMachineShown || connection.id !== windowMachine) ?? []
}

/** About & Updates (856:6778): one Version card naming this app, this computer's agent or the
 *  connected machine, and the update channel; build details under Advanced, then uninstall.
 *  Applying an update still runs in the updates overlay. */
function RedesignAbout({ clientOwned, includeUninstall, remote, showBackend, version }: RedesignAboutProps): ReactElement {
  const { t } = useI18n()
  const pages = useSettingsPagesCopy()
  const clientStatus = useStore($updateStatus)
  const backendStatus = useStore($backendUpdateStatus)
  const detailsTarget: UpdateTarget = showBackend && version?.platform === 'browser' ? 'backend' : 'client'
  const track = sourceUpdateTrack(detailsTarget === 'backend' ? backendStatus : clientStatus, detailsTarget)
  const hasClientChannel =
    !clientOwned &&
    (sourceUpdateChannel(clientStatus, 'client') !== null || packagedUpdateChannel(clientStatus, version) !== null)
  const showDetails = Boolean(
    version && hasVersionDetailRows(version, { channel: Boolean(track), showVersions: false })
  )
  const others = useOtherMachines(remote, showBackend)

  return (
    <SettingsContent>
      <SettingsPageDescription>{pages.intro.about}</SettingsPageDescription>
      <SettingsOverview>
        <VersionBundleNotice version={version} />
        <SettingsGroup id={settingElementId(SETTING_IDS.about.updates)} title={pages.version}>
          <SettingsCard>
            <AppVersionRow clientOwned={clientOwned} separateGateway={showBackend} version={version} />
            {showBackend && <GatewayVersionRow version={version} />}
            {!remote && <LocalAgentVersionRow version={version} />}
            {!clientOwned && <UpdateChannelRow />}
            {showBackend && (
              <UpdateChannelRow
                target="backend"
                title={hasClientChannel ? t.settings.about.channel.backendTitle : undefined}
              />
            )}
            {!clientOwned && <PrestageUpdatesRow />}
          </SettingsCard>
        </SettingsGroup>
        {others.length > 0 && <MachineVersionsGroup connections={others} />}
        {showDetails && version && (
          <SettingsDisclosure description={pages.about.detailsDesc} title={t.settings.sections.advanced}>
            <VersionDetails showVersions={false} target={detailsTarget} version={version} />
          </SettingsDisclosure>
        )}
        {includeUninstall && <UninstallSection />}
      </SettingsOverview>
    </SettingsContent>
  )
}

interface UpdateRowActionProps {
  target: UpdateTarget
  /** Offer a re-check; the app row leaves it to the gateway row when a remote gateway has its own. */
  canCheck: boolean
}

/** Update now when one is waiting, otherwise Check for updates while the target supports checking. */
function UpdateRowAction({ canCheck, target }: UpdateRowActionProps): ReactElement | null {
  const pages = useSettingsPagesCopy()
  const { t } = useI18n()
  const { checking, handleCheck, view } = useUpdateStatusView(target)
  const backendWait = useStore($backendUpdateWait)

  if (view.tone === 'unsupported') {
    return null
  }

  if (view.applying) {
    if (target !== 'backend') {
      return null
    }

    const label = backendWait.waitingForIdle
      ? t.updates.wait.pillHint(backendWait.activeWork.length)
      : t.updates.stages.update

    return (
      <Button onClick={() => openUpdateOverlayFor('backend')} size="sm" variant="secondary">
        {label}
      </Button>
    )
  }

  if (view.updateAvailable) {
    return (
      <Button onClick={() => startActiveUpdate(target)} size="sm">
        {view.readyToRestart ? t.updates.restartToUpdate : t.updates.updateNow}
      </Button>
    )
  }

  return canCheck ? (
    <Button disabled={checking} onClick={() => void handleCheck()} size="sm" variant="outline">
      {checking ? <Loader2 className="animate-spin" /> : null}
      {checking ? t.updates.checkingShort : pages.about.checkForUpdates}
    </Button>
  ) : null
}

/** "Version 1.2 · You're up to date · Last checked 5 min ago" — the status card folded into a row. */
function statusDescription(lead: string, view: UpdateStatusView, lastChecked: string): string {
  return [lead, view.line, view.tone === 'unsupported' ? null : lastChecked]
    .filter((part): part is string => Boolean(part))
    .map(part => part.replace(/\.$/, ''))
    .join(' · ')
}

interface AppVersionRowProps {
  clientOwned: boolean
  separateGateway: boolean
  version: DesktopVersionInfo | null
}

function AppVersionRow({ clientOwned, separateGateway, version }: AppVersionRowProps): ReactElement {
  const { t } = useI18n()
  const u = t.updates
  const pages = useSettingsPagesCopy()
  const { lastChecked, view } = useUpdateStatusView('client')
  const lead = version?.appVersion ? u.version(shortVersion(version.appVersion)) : u.versionUnavailable

  return (
    <ListRow
      action={
        <div className="flex items-center gap-2">
          {!clientOwned && <UpdateRowAction canCheck={!separateGateway} target="client" />}
          <Button onClick={() => openUpdateOverlayFor('client')} size="sm" variant="outline">
            {pages.about.whatsNew}
          </Button>
        </div>
      }
      description={clientOwned ? lead : statusDescription(lead, view, lastChecked)}
      title={pages.about.app}
    />
  )
}

/** This computer's Hermes agent, when it is a different build from the desktop app.
 *  Its update is the desktop app's update on a local connection, so this row is version-only. */
function LocalAgentVersionRow({ version }: { version: DesktopVersionInfo | null }): ReactElement | null {
  const { t } = useI18n()
  const pages = useSettingsPagesCopy()
  const agentVersion = [version?.backendVersion, version?.clientVersion].find(
    (value): value is string => !!value && value !== 'unknown'
  )

  if (!agentVersion || sameVersionLine(version?.appVersion, agentVersion)) {
    return null
  }

  return (
    <ListRow
      description={t.updates.version(shortVersion(agentVersion))}
      title={pages.about.agentThisComputer}
    />
  )
}

function GatewayVersionRow({ version }: { version: DesktopVersionInfo | null }): ReactElement {
  const pages = useSettingsPagesCopy()
  const { lastChecked, status, view } = useUpdateStatusView('backend')
  // The check owns the truth; a failed or older backend check still names the version it reported.
  const reported = [status?.currentVersion, version?.backendVersion].find(
    (value): value is string => !!value && value !== 'unknown'
  )
  const lead = reported ? `v${shortVersion(reported)}` : ''
  // Named like every machine row below it; a window with no saved row keeps the generic title.
  const machineId = useWindowMachineId()
  const label = useStore($connectionsRegistry)?.connections.find(row => row.id === machineId)?.label

  return (
    <ListRow
      action={<UpdateRowAction canCheck target="backend" />}
      description={statusDescription(lead, view, lastChecked)}
      title={label || pages.about.connectedMachine}
    />
  )
}

function PrestageUpdatesRow(): ReactElement | null {
  const { t } = useI18n()
  const pref = useStore($prestageUpdates)
  const [pending, setPending] = useState(false)

  if (!pref?.supported) {
    return null
  }

  const change = async (enabled: boolean): Promise<void> => {
    setPending(true)

    try {
      await setPrestagePreference(enabled)
    } catch (error) {
      notifyError(error, t.settings.about.prestageFailed)
      void refreshPrestagePreference()
    } finally {
      setPending(false)
    }
  }

  return (
    <ToggleRow
      checked={pref.enabled}
      description={t.settings.about.prestageDesc}
      disabled={pending}
      label={t.settings.about.prestageTitle}
      onChange={on => void change(on)}
    />
  )
}
