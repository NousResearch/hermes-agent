import { useStore } from '@nanostores/react'
import { type ReactElement, useEffect } from 'react'

import { VersionHero } from '@/components/update-status'
// import { UpdateStatusCard } from '@/components/update-status'
// import { VersionDetails } from '@/components/version-details'
// import { useI18n } from '@/i18n'
// import { RefreshCw } from '@/lib/icons'
// import { $cloudOwnsUpdates } from '@/store/cloud-updates'
import { $connection } from '@/store/session'
import { $desktopVersion, refreshDesktopVersion } from '@/store/updates'
// import { checkBackendUpdates } from '@/store/updates'

import { SettingsContent } from './primitives'
// import { SectionHeading } from './primitives'
// import { SETTING_IDS, settingElementId } from './settings-manifest'
import { UninstallSection } from './uninstall-section'
// import { UpdateChannelRow } from './update-channel-row'
import { useSettingDeepLink } from './use-setting-deep-link'

interface AboutSettingsProps {
  subpage?: string
}

export function AboutSettings({ subpage }: AboutSettingsProps = {}): ReactElement {
  useSettingDeepLink('about', page => subpage === undefined || page === subpage)

  if (subpage === 'uninstall') {
    return (
      <SettingsContent>
        <UninstallSection />
      </SettingsContent>
    )
  }

  return <AppUpdatesSettings includeUninstall={subpage === undefined} />
}

interface AppUpdatesSettingsProps {
  includeUninstall: boolean
}

function AppUpdatesSettings({ includeUninstall }: AppUpdatesSettingsProps): ReactElement {
  const version = useStore($desktopVersion)
  const connection = useStore($connection)
  // const remote = connection?.mode === 'remote'
  // Unitalk Cloud updates its agents itself: no checker, channel or Update button for what it owns.
  // const cloudOwned = useStore($cloudOwnsUpdates)
  // const showBackend = remote && !cloudOwned.backend

  // Refresh the running version when About opens or the active gateway changes.
  useEffect((): void => {
    void refreshDesktopVersion()
  }, [connection])

  return (
    <SettingsContent>
      <VersionHero version={version} />
      <p className="mx-auto mt-4 max-w-2xl text-center text-sm text-muted-foreground">
        Your AI collaborator that works in your tools, under your rules, to get things done. It has its
        own identity and memory, can browse the web, execute code and build its own skills.
      </p>
      {/*
        Hidden for now — restore to bring updates / version details / uninstall back.

        <div className="mx-auto mt-4 w-full max-w-2xl">
          {!cloudOwned.client && (
            <>
              <SectionHeading icon={RefreshCw} title={t.settings.about.updates} />
              <div className="grid gap-3" id={settingElementId(SETTING_IDS.about.updates)}>
                <UpdateStatusCard target="client" version={version} />
                <UpdateChannelRow />
                {showBackend && <UpdateStatusCard showReleaseNotes={false} target="backend" version={version} />}
              </div>
            </>
          )}
          {version && <VersionDetails version={version} />}
          {includeUninstall && <UninstallSection />}
        </div>
      */}
    </SettingsContent>
  )
}
