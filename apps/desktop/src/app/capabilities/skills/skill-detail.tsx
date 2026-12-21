import { useQuery } from '@tanstack/react-query'
import { type ReactNode, useMemo, useState } from 'react'

import { CompactMarkdown } from '@/components/chat/compact-markdown'
import { PageLoader } from '@/components/page-loader'
import { Button } from '@/components/ui/button'
import { Skeleton } from '@/components/ui/skeleton'
import { getSkillContent, type ProfileScope, profileScopeKey, setSkillLocked } from '@/hermes'
import { useI18n } from '@/i18n'
import { Lock, LockOpen } from '@/lib/icons'
import { queryClient } from '@/lib/query-client'
import { cn } from '@/lib/utils'
import { notifyError } from '@/store/notifications'
import { usePortalShell } from '@/store/shell-variant'
import type { SkillInfo } from '@/types/hermes'

import { parseFrontmatter } from './frontmatter'
import { isEditableProvenance } from './skill-provenance'
import { skillsQueryKey } from './skills-data'

export function SkillDetail({
  editing = false,
  editLoading = false,
  editor,
  onArchive,
  onEdit,
  onEditFile,
  openFile = null,
  profile,
  skill
}: {
  editing?: boolean
  editLoading?: boolean
  /** Inline editor surface (dialog views): replaces the read-only SKILL.md body right below the action row. */
  editor?: ReactNode
  onArchive: () => void
  onEdit: () => void
  /** Open one supporting file (`references/…`) in the editor; omitted = the file list is read-only. */
  onEditFile?: (file: string) => void
  /** The supporting file the editor has open, if any (marks its row). */
  openFile?: null | string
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
      <SkillFiles
        disabled={editLoading}
        files={contentQuery.data?.files ?? []}
        onOpen={editable ? onEditFile : undefined}
        openFile={openFile}
      />
    </>
  )
}

/** A skill's supporting files (references, templates, scripts, assets): each opens in the
 *  skill editor, so a single reference detail is fixed without rewriting SKILL.md.
 *  Inspired by ChatGPT's plugin editor (Dec 2026), which edits a skill's reference files in place. */
function SkillFiles({
  disabled,
  files,
  onOpen,
  openFile
}: {
  disabled: boolean
  files: string[]
  onOpen?: (file: string) => void
  openFile: null | string
}) {
  const { t } = useI18n()

  if (files.length === 0) {
    return null
  }

  return (
    <section aria-label={t.skills.files} className="grid gap-1" data-slot="skill-files">
      <h3 className="text-xs font-medium text-(--ui-text-tertiary)">{t.skills.files}</h3>
      <ul className="grid gap-0.5">
        {files.map(file => (
          <li key={file}>
            {onOpen ? (
              <Button
                aria-pressed={openFile === file}
                className={cn('h-auto justify-start px-0 font-mono text-xs', openFile === file && 'text-foreground')}
                disabled={disabled}
                onClick={() => onOpen(file)}
                size="xs"
                variant="text"
              >
                {file}
              </Button>
            ) : (
              <span className="font-mono text-xs text-(--ui-text-secondary)">{file}</span>
            )}
          </li>
        ))}
      </ul>
    </section>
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
