import type { ReactNode } from 'react'

import type { IconComponent } from '@/lib/icons'
import { usePortalShell } from '@/store/shell-variant'

import { SettingsSection } from './primitives'
import { SettingsCard, SettingsGroup } from './settings-card'

interface LocalModelsSectionFrameProps {
  aside?: ReactNode
  children: ReactNode
  icon: IconComponent
  meta?: string
  title: string
}

/** Local models' titled block: classic's icon + heading, or the redesign's group over one card. */
export function LocalModelsSectionFrame({ aside, children, icon, meta, title }: LocalModelsSectionFrameProps) {
  if (!usePortalShell()) {
    return (
      <SettingsSection aside={aside} icon={icon} meta={meta} title={title}>
        {children}
      </SettingsSection>
    )
  }

  return (
    <SettingsGroup
      meta={
        aside ? (
          <span className="inline-flex items-center gap-2">
            {meta}
            {aside}
          </span>
        ) : (
          meta
        )
      }
      title={title}
    >
      <SettingsCard>{children}</SettingsCard>
    </SettingsGroup>
  )
}
