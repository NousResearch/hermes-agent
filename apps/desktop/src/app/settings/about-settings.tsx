import { useStore } from '@nanostores/react'
import { type ReactElement, useEffect } from 'react'

import { VersionHero } from '@/components/update-status'
import { $connection } from '@/store/session'
import { $desktopVersion, refreshDesktopVersion } from '@/store/updates'

import { SettingsContent } from './primitives'
import { UninstallSection } from './uninstall-section'
import { useSettingDeepLink } from './use-setting-deep-link'

interface AboutSettingsProps {
  subpage?: string
}

export function AboutSettings({ subpage }: AboutSettingsProps = {}): ReactElement {
  useSettingDeepLink('about', page => subpage === undefined || page === subpage)
  const version = useStore($desktopVersion)
  const connection = useStore($connection)

  useEffect(() => {
    if (subpage !== 'uninstall') {
      void refreshDesktopVersion()
    }
  }, [connection, subpage])

  // Keep the existing explicit deep link, but do not reintroduce the update and
  // uninstall controls intentionally hidden from Unitalk's About overview.
  if (subpage === 'uninstall') {
    return (
      <SettingsContent>
        <UninstallSection />
      </SettingsContent>
    )
  }

  return (
    <SettingsContent>
      <VersionHero version={version} />
      <p className="mx-auto mt-4 max-w-2xl text-center text-sm text-muted-foreground">
        Your AI collaborator that works in your tools, under your rules, to get things done. It has its own identity and
        memory, can browse the web, execute code and build its own skills.
      </p>
    </SettingsContent>
  )
}
