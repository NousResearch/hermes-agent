import { useStore } from '@nanostores/react'
import type * as React from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { $sidebarShowArchived } from '@/store/layout'
import { $projects, restoreProjectGroup } from '@/store/projects'

import {
  SIDEBAR_LEAD_ICON_SIZE,
  SidebarRowBody,
  SidebarRowLabel,
  SidebarRowLead,
  SidebarRowLeadGlyph,
  SidebarRowShell
} from '../chrome'

// Archived project groups, listed while the sidebar's Archived filter is on (the
// same place archived chats are revealed). Restoring brings back the project and
// the chats its archive took, in one action. Wraps the section body so the list
// sits above the archived chats; `enabled` limits it to the main sessions section.
export function ArchivedGroups({ children, enabled }: { children?: React.ReactNode; enabled: boolean }) {
  const { t } = useI18n()
  const p = t.sidebar.projects
  const showArchived = useStore($sidebarShowArchived)
  const projects = useStore($projects)
  const archived = projects.filter(project => project.archived)

  if (!enabled || !showArchived || archived.length === 0) {
    return <>{children}</>
  }

  return (
    <>
    <div aria-label={p.archivedGroups} className="flex shrink-0 flex-col gap-px pb-1" role="group">
      {archived.map(project => (
        <SidebarRowShell
          actions={
            <Tip label={p.menuRestoreGroup}>
              <Button
                aria-label={`${p.menuRestoreGroup}: ${project.name}`}
                onClick={() => void restoreProjectGroup(project.id).catch(() => undefined)}
                size="icon-xs"
                variant="ghost"
              >
                <Codicon name="discard" size="0.75rem" />
              </Button>
            </Tip>
          }
          key={project.id}
        >
          <SidebarRowBody className="cursor-default text-(--ui-text-tertiary)" tabIndex={-1}>
            <SidebarRowLead>
              <SidebarRowLeadGlyph>
                <Codicon name="archive" size={SIDEBAR_LEAD_ICON_SIZE} />
              </SidebarRowLeadGlyph>
            </SidebarRowLead>
            <SidebarRowLabel>{project.name}</SidebarRowLabel>
          </SidebarRowBody>
        </SidebarRowShell>
      ))}
    </div>
    {children}
    </>
  )
}
