import { useStore } from '@nanostores/react'
import { type ReactElement, useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { UpdateStatusCard, VersionBundleNotice, VersionHero } from '@/components/update-status'
import { hasVersionDetailRows, VersionDetails } from '@/components/version-details'
import type { DesktopVersionInfo } from '@/global'
import { useI18n } from '@/i18n'
import { evaluateExperiments } from '@/lib/experiments'
import { RefreshCw } from '@/lib/icons'
import { isBrowserHostedDesktop } from '@/lib/platform'
import { $cloudOwnsUpdates } from '@/store/cloud-updates'
import { notifyError } from '@/store/notifications'
import { $connection } from '@/store/session'
import { usePortalShell } from '@/store/shell-variant'
import {
  $backendUpdateStatus,
  $desktopVersion,
  $prestageUpdates,
  $updateStatus,
  checkBackendUpdates,
  refreshDesktopVersion,
  refreshPrestagePreference,
  setPrestagePreference,
  type UpdateTarget
} from '@/store/updates'
import { packagedUpdateChannel, sourceUpdateChannel, sourceUpdateTrack } from '@/store/updates-channel'

import { MachineVersionList } from './machine-version-rows'
import { SectionHeading, SettingsContent, ToggleRow } from './primitives'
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

function DemoGreeting(): ReactElement | null {
  const [greeting, setGreeting] = useState<string | null>('')
  if (isBrowserHostedDesktop()) {
    return null
  }

  async function showGreeting(): Promise<void> {
    setGreeting(null)
    const key = 'agent-smoke-v1'
    const variants = await evaluateExperiments([key])
    setGreeting(variants[key] === 'b' ? 'Greetings from Mount Olympus' : 'Hello from Hermes')
  }

  return (
    <div className="flex flex-wrap items-center gap-3 py-2 text-sm">
      <Button loading={greeting === null} onClick={() => void showGreeting()} size="sm" type="button" variant="outline">
        Show demo greeting
      </Button>
      <output>{greeting}</output>
    </div>
  )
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
        <DemoGreeting />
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

/** About & Updates: every saved machine once, in Settings ▸ Machines' order, each with its version
 *  and its own Update (This device's is the app's, with What's new), plus Update all; then the
 *  update channel and background-prepare rows, build details under Advanced, then uninstall.
 *  Applying an update still runs in the updates overlay. */
function RedesignAbout({ clientOwned, includeUninstall, remote, showBackend, version }: RedesignAboutProps): ReactElement {
  const { t } = useI18n()
  const pages = useSettingsPagesCopy()
  const clientStatus = useStore($updateStatus)
  const backendStatus = useStore($backendUpdateStatus)
  const prestage = useStore($prestageUpdates)
  const detailsTarget: UpdateTarget = showBackend && version?.platform === 'browser' ? 'backend' : 'client'
  const track = sourceUpdateTrack(detailsTarget === 'backend' ? backendStatus : clientStatus, detailsTarget)
  const hasClientChannel =
    !clientOwned &&
    (sourceUpdateChannel(clientStatus, 'client') !== null || packagedUpdateChannel(clientStatus, version) !== null)
  const hasBackendChannel = showBackend && sourceUpdateChannel(backendStatus, 'backend') !== null
  const hasPrestage = !clientOwned && Boolean(prestage?.supported)
  const showDetails = Boolean(
    version && hasVersionDetailRows(version, { channel: Boolean(track), showVersions: false })
  )

  return (
    <SettingsContent>
      <SettingsPageDescription>{pages.intro.about}</SettingsPageDescription>
      <SettingsOverview>
        <DemoGreeting />
        <VersionBundleNotice version={version} />
        <MachineVersionList
          checkWindowBackend={showBackend}
          id={settingElementId(SETTING_IDS.about.updates)}
          remote={remote}
        />
        {(hasClientChannel || hasBackendChannel || hasPrestage) && (
          <SettingsGroup title={t.settings.about.updates}>
            <SettingsCard>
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
        )}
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
