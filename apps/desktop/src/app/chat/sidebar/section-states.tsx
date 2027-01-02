import { useStore } from '@nanostores/react'

import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Skeleton } from '@/components/ui/skeleton'
import { useI18n } from '@/i18n'
import { openExternalLink } from '@/lib/external-link'
import { AlertTriangle, ExternalLink } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { $sidebarActiveFilterKinds, clearSidebarFilters } from '@/store/layout'
import { $corruptSessionStores } from '@/store/session'
import { applySidebarHideMessagingChange } from '@/store/sidebar-messaging'

import { SidebarRowCluster, SidebarRowShell, SidebarRowStack } from './chrome'

// Stands in for session rows, so it borrows their chrome instead of copying
// the grid — a placeholder on a different edge than the rows it resolves into
// makes the list step sideways on load.
export function SidebarSessionSkeletons() {
  return (
    <SidebarRowStack aria-hidden="true">
      {['w-32', 'w-40', 'w-28', 'w-36', 'w-24'].map((width, i) => (
        <SidebarRowShell actions={<Skeleton className="size-3.5 rounded-sm opacity-60" />} key={`${width}-${i}`}>
          <SidebarRowCluster>
            <Skeleton className={cn('h-3 rounded-sm', width)} />
          </SidebarRowCluster>
        </SidebarRowShell>
      ))}
    </SidebarRowStack>
  )
}

interface SessionAreaCounts {
  cronJobs: number
  loading: boolean
  messaging: number
  profileGroups: number
  projects: number
  sessions: number
}

/** Whether the sidebar renders its session area instead of the blank state. Filtered down to
 *  nothing still renders it: the empty state is what tells you the filter, not an empty account,
 *  is why the list is bare. Messaging threads and cron jobs live inside this area too, so a profile
 *  whose only sessions are threads or scheduled jobs never collapses to the blank state (#63593).
 *  Every profile keeps a section, chats or not; a lone empty profile keeps the blank state. */
export function hasSessionArea(counts: SessionAreaCounts): boolean {
  const { cronJobs, loading, messaging, profileGroups, projects, sessions } = counts

  return loading || sessions > 0 || projects > 0 || messaging > 0 || cronJobs > 0 || profileGroups > 1
}

export function SidebarBlankState({ onNewProject }: { onNewProject: () => void }) {
  const { t } = useI18n()
  const s = t.sidebar

  return (
    <div className="grid min-h-0 flex-1 place-items-center px-4 text-center">
      <div className="flex flex-col items-center gap-2">
        <Codicon className="text-(--ui-text-quaternary)" name="root-folder" size="1.25rem" />
        <p className="text-xs text-(--ui-text-tertiary)">{s.noSessions}</p>
        <Button className="mt-0.5 text-(--ui-text-secondary)" onClick={onNewProject} size="sm" variant="ghost">
          <Codicon name="add" size="0.75rem" />
          {s.projects.newButton}
        </Button>
      </div>
    </div>
  )
}

export function SidebarFilterEmptyState({ hideMessaging }: { hideMessaging: boolean }) {
  const { t } = useI18n()
  const s = t.sidebar
  const kinds = useStore($sidebarActiveFilterKinds)
  const labels = kinds.map(kind => s.filter[kind === 'pr' ? 'pullRequest' : kind])

  if (hideMessaging) {
    labels.push(s.filter.hideMessagingChats)
  }

  const onClear = () => {
    applySidebarHideMessagingChange(false, 'click')
    clearSidebarFilters()
  }

  return (
    <div className="grid min-h-16 place-items-center rounded-lg px-2 text-center text-xs text-(--ui-text-tertiary)">
      <div className="flex flex-col items-center gap-1.5">
        <p>{s.noFilterMatches}</p>
        {labels.length > 0 ? <p className="text-(--ui-text-quaternary)">{s.activeFilters(labels.join(' · '))}</p> : null}
        <Button className="mt-0.5 text-(--ui-text-secondary)" onClick={onClear} size="sm" variant="ghost">
          {s.clearFilters}
        </Button>
      </div>
    </div>
  )
}

// Pinned resolves against the filtered list, so a filter can hide every pin.
// Say so, like the Sessions section does: the shift-click hint reads as "you
// have no pins" to someone whose pins are all still there (#146510).
// `filtered` is whether a filter actually narrows the list, not whether any
// selection is persisted: a stale project id narrows nothing. `archived` is the
// Archived view, which swaps the pool Pinned resolves from.
export function SidebarPinnedEmptyState({ archived, filtered }: { archived: boolean; filtered: boolean }) {
  const { t } = useI18n()

  return (
    <div className="flex min-h-7 items-center gap-1.5 rounded-lg pl-2 text-[0.75rem] text-(--ui-text-tertiary)">
      <span className="grid w-3.5 shrink-0 place-items-center text-(--ui-text-quaternary)">
        <Codicon name="pin" size="0.75rem" />
      </span>
      <span>{filtered || archived ? t.sidebar.noFilterMatches : t.sidebar.shiftClickHint}</span>
    </div>
  )
}

interface SidebarRecentsEmptyStateProps {
  filtersActive: boolean
  hasPins: boolean
  hideMessaging: boolean
  inProject: boolean
  onRetry: () => void
  projectLoadFailed: boolean
  projectLoading: boolean
  sessionsLoadError: boolean
  showSessionSkeletons: boolean
}

export function SidebarRecentsEmptyState({
  filtersActive,
  hasPins,
  hideMessaging,
  inProject,
  onRetry,
  projectLoadFailed,
  projectLoading,
  sessionsLoadError,
  showSessionSkeletons
}: SidebarRecentsEmptyStateProps) {
  const { t } = useI18n()
  const s = t.sidebar

  if (inProject && projectLoadFailed) {
    return null
  }

  if (showSessionSkeletons || (inProject && projectLoading)) {
    return <SidebarSessionSkeletons />
  }

  if (!inProject && sessionsLoadError) {
    return <SidebarLoadErrorState onRetry={onRetry} />
  }

  if (!inProject && filtersActive) {
    return <SidebarFilterEmptyState hideMessaging={hideMessaging} />
  }

  return (
    <div className="grid min-h-16 place-items-center rounded-lg px-2 text-center text-xs text-(--ui-text-tertiary)">
      {inProject ? s.projectEmpty : hasPins ? s.allPinned : s.noSessions}
    </div>
  )
}

// A failed drill-in load must not share the "no sessions yet" copy — that
// reads as data loss. Borrows the row chrome so it resolves into the rows it
// replaces without the list stepping sideways.
export function SidebarLoadErrorState({ onRetry }: { onRetry: () => void }) {
  const { t } = useI18n()

  return (
    <div className="grid min-h-16 place-items-center rounded-lg px-2 text-center">
      <div className="flex flex-col items-center gap-2">
        <Codicon className="text-(--ui-text-quaternary)" name="error" size="1rem" />
        <p className="text-xs text-(--ui-text-tertiary)">{t.sidebar.projectLoadFailed}</p>
        <Button className="mt-0.5 text-(--ui-text-secondary)" onClick={onRetry} size="sm" variant="ghost">
          <Codicon name="refresh" size="0.75rem" />
          {t.common.retry}
        </Button>
      </div>
    </div>
  )
}

const SESSION_STORAGE_RECOVERY_URL =
  'https://hermes-agent.nousresearch.com/docs/user-guide/session-storage-recovery#when-the-three-steps-do-not-work'

interface SidebarStorageCorruptNoticeProps {
  openRecoveryGuide?: (url: string) => void
}

// A structurally corrupt state.db empties (or thins out) the list below it,
// which reads as deleted history (#72046). Persistent while the backend
// reports the store corrupt; there is nothing to dismiss until it is recovered.
export function SidebarStorageCorruptNotice({
  openRecoveryGuide = openExternalLink
}: SidebarStorageCorruptNoticeProps) {
  const profiles = useStore($corruptSessionStores)
  const { t } = useI18n()
  const copy = t.sidebar.storageCorrupt

  if (profiles.length === 0) {
    return null
  }

  return (
    <div className="shrink-0 px-2 pb-1 pt-1">
      <Alert className="gap-x-2 px-3 py-2 text-xs" data-testid="storage-corrupt-notice" variant="destructive">
        <AlertTriangle />
        <AlertTitle className="line-clamp-none">{copy.title}</AlertTitle>
        <AlertDescription>
          <p>{copy.body(profiles.join(', '))}</p>
          <p>{copy.action}</p>
          <code className="break-all text-[0.7rem]">
            hermes sessions recover --source &lt;state.db&gt; --inspect-only
          </code>
          <Button
            className="-ml-1 mt-0.5 text-(--ui-text-secondary)"
            onClick={() => openRecoveryGuide(SESSION_STORAGE_RECOVERY_URL)}
            size="sm"
            variant="ghost"
          >
            <ExternalLink />
            {copy.guide}
          </Button>
        </AlertDescription>
      </Alert>
    </div>
  )
}
