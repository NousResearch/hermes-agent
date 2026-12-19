import { useQuery } from '@tanstack/react-query'
import { type ReactNode, useMemo, useState } from 'react'

import { CompactMarkdown } from '@/components/chat/compact-markdown'
import { PageLoader } from '@/components/page-loader'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { getSkillContent, getSkillHubUpdates, type ProfileScope, profileScopeKey, setSkillLocked } from '@/hermes'
import { useI18n } from '@/i18n'
import { Lock, LockOpen } from '@/lib/icons'
import { queryClient } from '@/lib/query-client'
import { useStoreSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import { confirm } from '@/store/confirm'
import { $hubActions, HUB_SOURCES_KEY, uninstallHubSkill, updateHubSkill } from '@/store/hub-actions'
import { notify, notifyError } from '@/store/notifications'
import { usePortalShell } from '@/store/shell-variant'
import type { SkillInfo } from '@/types/hermes'

import { parseFrontmatter } from './frontmatter'
import { isEditableProvenance, isHubProvenance } from './skill-provenance'
import { skillsQueryKey } from './skills-data'

export function SkillDetail({
  editing = false,
  editLoading = false,
  editor,
  onArchive,
  onEdit,
  profile,
  skill
}: {
  editing?: boolean
  editLoading?: boolean
  /** Inline editor surface (dialog views): replaces the read-only SKILL.md body right below the action row. */
  editor?: ReactNode
  onArchive: () => void
  onEdit: () => void
  profile?: ProfileScope
  skill: SkillInfo
}) {
  const { t } = useI18n()
  const redesign = usePortalShell()
  // Origin only, never mutability: external mounts stay editable in place —
  // see ./skill-provenance (commit 8c8fc6c1ec).
  const editable = isEditableProvenance(skill.provenance)

  // The FULL skill — frontmatter metadata + complete SKILL.md body — for any
  // provenance, scoped to the Capabilities profile selector. The row list only
  // carries name/description; the pane shows the whole thing.
  const contentQuery = useQuery({
    queryKey: ['skill-content', skill.name, profileScopeKey(profile)],
    queryFn: () => getSkillContent(skill.name, profile),
    staleTime: 60_000
  })

  // Lock is a user declaration against AGENT edits — offered for every provenance
  // (bundled/hub/external can be locked too) and never blocks the user's own edits.
  const locked = Boolean(skill.locked)
  const [lockPending, setLockPending] = useState(false)

  const setLocked = (name: string, next: boolean) =>
    queryClient.setQueryData<SkillInfo[]>(skillsQueryKey(profile), current =>
      current?.map(row => (row.name === name ? { ...row, locked: next } : row))
    )

  const toggleLock = async () => {
    if (lockPending) {
      return
    }

    const { name } = skill
    const next = !locked
    setLockPending(true)
    await queryClient.cancelQueries({ queryKey: skillsQueryKey(profile), exact: true })
    setLocked(name, next)

    try {
      await setSkillLocked(name, next, profile)
    } catch (err) {
      setLocked(name, !next)
      notifyError(err, t.skills.failedToUpdate(name))
    } finally {
      setLockPending(false)
      void queryClient.invalidateQueries({ queryKey: skillsQueryKey(profile), exact: true })
    }
  }

  // Hub skills carry their own lifecycle: Update when upstream moved, Remove (uninstall) always.
  // The check shares the catalog's cache entry, so opening a skill never refetches every source.
  const hub = isHubProvenance(skill.provenance)
  const h = t.skills.hub

  const { data: updatesData } = useQuery({
    queryKey: [...HUB_SOURCES_KEY, 'updates', profileScopeKey(profile)],
    queryFn: () => getSkillHubUpdates(profile),
    enabled: hub,
    staleTime: 15 * 60_000,
    retry: false
  })

  const updateAvailable = hub && Boolean(updatesData?.updates.some(row => row.name === skill.name))

  const hubBusy = useStoreSelector(
    $hubActions,
    actions => Boolean(actions[`update:${skill.name}`]?.running || actions[`uninstall:${skill.name}`]?.running)
  )

  const updateSkill = () => {
    notify({ kind: 'success', title: h.updateSkillStarted(skill.name), message: h.actionLog })

    // runHubAction refreshes HUB_SOURCES_KEY (incl. the update check) and the skills list when it settles.
    void updateHubSkill(skill.name, profile).catch(err => notifyError(err, h.actionFailed))
  }

  const removeSkill = async () => {
    const ok = await confirm({
      confirmLabel: h.uninstall,
      description: h.uninstallConfirmBody(skill.name),
      destructive: true,
      title: h.uninstallConfirmTitle(skill.name)
    })

    if (!ok) {
      return
    }

    notify({ kind: 'success', title: h.uninstallStarted(skill.name), message: h.actionLog })

    void uninstallHubSkill(`uninstall:${skill.name}`, skill.name, profile)
      .then(() => {
        // Converge now rather than waiting on the refetch: drop the row so a removed skill never
        // lingers with a re-enabled Remove button (mirrors Archive's optimistic removal).
        const { name } = skill

        void queryClient.cancelQueries({ queryKey: skillsQueryKey(profile), exact: true })
        queryClient.setQueryData<SkillInfo[]>(skillsQueryKey(profile), current =>
          current?.filter(row => row.name !== name)
        )
      })
      .catch(err => notifyError(err, h.actionFailed))
  }

  const parsed = useMemo(
    () => (contentQuery.data ? parseFrontmatter(contentQuery.data.content) : null),
    [contentQuery.data]
  )

  return (
    <>
      <div className="grid gap-1">
        <div className="flex items-center gap-2">
          {editable && (
            <>
              <Button
                aria-pressed={editing}
                className={cn(editing && 'text-foreground')}
                disabled={editLoading}
                onClick={onEdit}
                size="xs"
                variant="text"
              >
                {t.skills.edit}
              </Button>
              <Button className="text-destructive hover:text-destructive" onClick={onArchive} size="xs" variant="text">
                {t.skills.archive}
              </Button>
            </>
          )}
          {updateAvailable && (
            <Button
              aria-label={`${t.common.update}: ${skill.name}`}
              data-slot="skill-update"
              disabled={hubBusy}
              onClick={updateSkill}
              size="xs"
              variant="textStrong"
            >
              {t.common.update}
            </Button>
          )}
          {hub && (
            <Button
              aria-label={`${t.common.remove}: ${skill.name}`}
              className="text-destructive hover:text-destructive"
              data-slot="skill-remove"
              disabled={hubBusy}
              onClick={() => void removeSkill()}
              size="xs"
              variant="text"
            >
              {t.common.remove}
            </Button>
          )}
          <Button
            aria-pressed={locked}
            className={cn(locked && 'text-foreground')}
            data-slot="skill-lock-toggle"
            disabled={lockPending}
            onClick={() => void toggleLock()}
            size="xs"
            variant="text"
          >
            {locked ? <Lock /> : <LockOpen />}
            {locked ? t.skills.locked : t.skills.lock}
          </Button>
        </div>
        <p className="text-xs text-(--ui-text-tertiary)">{locked ? t.skills.lockHint : t.skills.unlockedHint}</p>
      </div>
      {editor ??
        (contentQuery.isLoading ? (
          redesign ? (
            <SkillBodySkeleton />
          ) : (
            <PageLoader className="h-40" label={t.skills.loading} />
          )
        ) : parsed && redesign ? (
          // SKILL.md is markdown: the redesign reads it as a document, in the dialog's own type scale.
          <div data-selectable-text="true">
            <CompactMarkdown className="capability-markdown" text={parsed.body.trim() || t.skills.noDescription} />
          </div>
        ) : parsed ? (
          <pre
            className="overflow-auto whitespace-pre-wrap wrap-break-word font-mono text-[0.68rem] leading-relaxed text-(--ui-text-secondary)"
            data-selectable-text="true"
          >
            {parsed.body.trim() || t.skills.noDescription}
          </pre>
        ) : null)}
    </>
  )
}

/** Lines a skill body reserves while it loads. */
const BODY_LINES = [90, 100, 96, 70, 100, 84]

function SkillBodySkeleton() {
  return (
    <div aria-busy="true" className="grid gap-2">
      {BODY_LINES.map((width, index) => (
        <Skeleton className="h-3.5" key={index} style={{ width: `${width}%` }} />
      ))}
    </div>
  )
}
