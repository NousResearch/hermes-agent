import { useQuery } from '@tanstack/react-query'
import { type ReactNode, useMemo, useState } from 'react'

import { CompactMarkdown } from '@/components/chat/compact-markdown'
import { PageLoader } from '@/components/page-loader'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { getSkillContent, type ProfileScope, profileScopeKey, setSkillLocked } from '@/hermes'
import { useI18n } from '@/i18n'
import { parseFrontmatter } from '@/lib/frontmatter'
import { Lock, LockOpen } from '@/lib/icons'
import { queryClient } from '@/lib/query-client'
import { useStoreSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import { confirm } from '@/store/confirm'
import { $hubActions, notifyHubActionFailed, uninstallHubSkill, updateHubSkill } from '@/store/hub-actions'
import { notify, notifyError } from '@/store/notifications'
import { usePortalShell } from '@/store/shell-variant'
import type { SkillInfo } from '@/types/hermes'

import type { HubInstall } from '../catalog/skill-catalog-data'

import { isEditableProvenance } from './skill-provenance'
import { skillsQueryKey } from './skills-data'

/** A hub skill's own lifecycle. The declared name is only shown; `install.name` is what gets acted on. */
function useHubSkillControls(skill: SkillInfo, profile: ProfileScope | undefined, install: HubInstall | undefined) {
  const { t } = useI18n()
  const h = t.skills.hub
  const { name } = skill

  const busy = useStoreSelector($hubActions, actions =>
    [install?.name, install?.updateIdentifier].some(key => key && actions[key]?.running)
  )

  const update = (identifier: string, hubName: string) => {
    notify({ kind: 'success', title: h.updateSkillStarted(name), message: h.actionLog })
    void updateHubSkill(identifier, hubName, profile)
      .then(() => queryClient.invalidateQueries({ queryKey: ['skill-content', name, profileScopeKey(profile)] }))
      .catch(err => notifyHubActionFailed(err, h.actionFailed, name))
  }

  const remove = async (hubName: string) => {
    const ok = await confirm({
      confirmLabel: t.common.remove,
      description: h.uninstallConfirmBody(name),
      destructive: true,
      title: h.uninstallConfirmTitle(name)
    })

    if (!ok) {
      return
    }

    notify({ kind: 'success', title: h.uninstallStarted(name), message: h.actionLog })

    try {
      await uninstallHubSkill(hubName, hubName, profile)
    } catch (err) {
      notifyError(err, h.actionFailed)
    }
  }

  return { busy, remove, update }
}

export function SkillDetail({
  editing = false,
  editLoading = false,
  editor,
  hub,
  onArchive,
  onEdit,
  profile,
  skill
}: {
  editing?: boolean
  editLoading?: boolean
  /** Inline editor surface (dialog views): replaces the read-only SKILL.md body right below the action row. */
  editor?: ReactNode
  /** Present for a hub install this gateway can act on. */
  hub?: HubInstall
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

  const controls = useHubSkillControls(skill, profile, hub)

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
          {hub?.updateIdentifier && !skill.revoked && (
            <Button
              aria-label={`${t.common.update}: ${skill.name}`}
              disabled={controls.busy}
              onClick={() => controls.update(hub.updateIdentifier!, hub.name)}
              size="xs"
              variant="secondary"
            >
              {t.common.update}
            </Button>
          )}
          {hub && (
            <Button
              aria-label={`${t.common.remove}: ${skill.name}`}
              className="text-destructive hover:text-destructive"
              disabled={controls.busy}
              onClick={() => void controls.remove(hub.name)}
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
