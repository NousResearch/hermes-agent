import type { ProjectInstructionFolder, ProjectInstructionSource, ProjectInstructionsResult } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Textarea } from '@/components/ui/textarea'
import { useI18n } from '@/i18n'
import type { ProjectInstructionsTranslations } from '@/i18n/types_project_instructions'
import { cn } from '@/lib/utils'
import { notifyError } from '@/store/notifications'
import {
  $projectInstructionsDialog,
  closeProjectInstructions,
  isStaleInstructionsError,
  loadProjectInstructions,
  type ProjectInstructionsOwner,
  saveProjectInstructions
} from '@/store/project-instructions'

const baseName = (path: string) => path.split(/[\\/]/).filter(Boolean).pop() ?? path

// Opened from a project's menu. Shows, per folder, the context files a new chat started there
// considers (loaded vs shadowed, in the prompt builder's order) and edits the folder's own
// .hermes.md. A save is revision-checked by the backend, so an outside edit is never overwritten,
// and it only reaches new chats: an open chat keeps the system prompt it started with.
export function ProjectInstructionsDialog() {
  const { t } = useI18n()
  const copy = t.sidebar.projects.instructions
  const state = useStore($projectInstructionsDialog)
  const [data, setData] = useState<null | ProjectInstructionsResult>(null)
  const [failed, setFailed] = useState(false)

  const reload = useCallback(async () => {
    if (!state) {
      return
    }

    setFailed(false)

    try {
      setData(await loadProjectInstructions(state.projectId, state.owner))
    } catch (err) {
      setFailed(true)
      notifyError(err, copy.loadFailed)
    }
  }, [state, copy.loadFailed])

  useEffect(() => {
    setData(null)
    void reload()
  }, [reload])

  return (
    <Dialog onOpenChange={open => !open && closeProjectInstructions()} open={state !== null}>
      <DialogContent className="max-h-[85vh] max-w-2xl overflow-y-auto" data-slot="project-instructions">
        <DialogHeader>
          <DialogTitle>
            {copy.title}
            {state ? ` · ${state.name}` : ''}
          </DialogTitle>
          <DialogDescription>{copy.description}</DialogDescription>
        </DialogHeader>
        {!data && (
          <span className="text-[0.75rem] text-(--ui-text-tertiary)">{failed ? copy.loadFailed : copy.loading}</span>
        )}
        {data?.read_only_reason && <Notice icon="lock" text={copy.managed} />}
        {data?.conflict && <Notice icon="warning" text={copy.conflict} tone="warn" />}
        {data && state && (
          <div className="flex flex-col gap-3">
            {data.folders.map(folder => (
              <FolderCard
                copy={copy}
                folder={folder}
                key={folder.path}
                onReload={reload}
                owner={state.owner}
                projectId={state.projectId}
              />
            ))}
          </div>
        )}
      </DialogContent>
    </Dialog>
  )
}

function Notice({ icon, text, tone }: { icon: string; text: string; tone?: 'warn' }) {
  return (
    <div
      className={cn(
        'flex items-start gap-2 rounded-md border px-2.5 py-2 text-[0.75rem]',
        tone === 'warn'
          ? 'border-ds-warning/40 bg-ds-warning/10 text-(--ui-text-primary)'
          : 'border-(--ui-stroke-tertiary) text-(--ui-text-secondary)'
      )}
      data-slot={tone === 'warn' ? 'instructions-conflict' : 'instructions-notice'}
    >
      <Codicon className="mt-px shrink-0" name={icon} size="0.875rem" />
      <span>{text}</span>
    </div>
  )
}

function SourceRow({ copy, source }: { copy: ProjectInstructionsTranslations; source: ProjectInstructionSource }) {
  return (
    <li
      className="flex items-center gap-2 text-[0.75rem]"
      data-instruction-source={source.path}
      data-instruction-status={source.status}
    >
      <Codicon
        className={source.loaded ? 'text-ds-success' : 'text-(--ui-text-quaternary)'}
        name={source.loaded ? 'pass-filled' : 'circle-slash'}
        size="0.75rem"
      />
      <span className={cn('min-w-0 truncate', !source.loaded && 'text-(--ui-text-tertiary)')} title={source.path}>
        {source.label}
      </span>
      <span className="shrink-0 text-(--ui-text-tertiary)">{copy.status[source.status]}</span>
      {source.loaded && (
        <span className="ml-auto shrink-0 text-(--ui-text-quaternary)">{copy.tokens(source.est_tokens)}</span>
      )}
    </li>
  )
}

interface FolderCardProps {
  copy: ProjectInstructionsTranslations
  folder: ProjectInstructionFolder
  projectId: string
  owner?: ProjectInstructionsOwner
  onReload: () => Promise<void>
}

function FolderCard({ copy, folder, projectId, owner, onReload }: FolderCardProps) {
  return (
    <section
      className="flex flex-col gap-2 rounded-lg border border-(--ui-stroke-tertiary) p-3"
      data-instruction-folder={folder.path}
    >
      <header className="flex items-center gap-2 text-[0.8125rem]">
        <Codicon className="shrink-0 text-(--ui-text-tertiary)" name="folder" size="0.875rem" />
        <span className="min-w-0 flex-1 truncate font-medium" title={folder.path}>
          {folder.path}
        </span>
        {folder.primary && (
          <span className="shrink-0 rounded-full bg-(--ui-control-hover-background) px-2 py-0.5 text-[0.625rem] text-(--ui-text-secondary)">
            {copy.primary}
          </span>
        )}
      </header>
      {!folder.exists && <span className="text-[0.75rem] text-(--ui-text-tertiary)">{copy.missingFolder}</span>}
      {folder.exists && folder.sources.length === 0 && folder.editable && (
        <span className="text-[0.75rem] text-(--ui-text-tertiary)">{copy.noRules}</span>
      )}
      {folder.sources.length > 0 && (
        <ul className="flex flex-col gap-1">
          {folder.sources.map(source => (
            <SourceRow copy={copy} key={source.path} source={source} />
          ))}
        </ul>
      )}
      {folder.editable && (
        <InstructionEditor copy={copy} folder={folder} onReload={onReload} owner={owner} projectId={projectId} />
      )}
    </section>
  )
}

type SaveOutcome = 'idle' | 'saved' | 'stale'

function InstructionEditor({ copy, folder, projectId, owner, onReload }: FolderCardProps) {
  const { t } = useI18n()
  const file = folder.editable!
  const [draft, setDraft] = useState(file.content)
  const [revision, setRevision] = useState(file.revision)
  const [outcome, setOutcome] = useState<SaveOutcome>('idle')
  const [saving, setSaving] = useState(false)

  useEffect(() => {
    setDraft(file.content)
    setRevision(file.revision)
  }, [file.content, file.revision])

  const save = async () => {
    setSaving(true)

    try {
      const saved = await saveProjectInstructions(projectId, folder.path, draft, revision, owner)
      setRevision(saved.revision)
      setOutcome('saved')
      await onReload()
    } catch (err) {
      if (isStaleInstructionsError(err)) {
        setOutcome('stale')
      } else {
        notifyError(err, copy.saveFailed)
      }
    } finally {
      setSaving(false)
    }
  }

  const reloadFromDisk = async () => {
    setOutcome('idle')
    await onReload()
  }

  return (
    <div className="flex flex-col gap-1.5" data-instruction-editor={file.path}>
      <span className="text-[0.6875rem] font-medium text-(--ui-text-tertiary)" title={file.path}>
        {copy.fileLabel(baseName(file.path))}
        {!file.exists && ` · ${copy.notCreated}`}
      </span>
      {file.symlink ? (
        <span className="text-[0.75rem] text-(--ui-text-tertiary)">{copy.linked}</span>
      ) : (
        <>
          <Textarea
            className="min-h-24 font-mono text-[0.75rem]"
            disabled={saving}
            onChange={event => {
              setDraft(event.target.value)
              setOutcome(prev => (prev === 'saved' ? 'idle' : prev))
            }}
            placeholder={copy.editPlaceholder}
            value={draft}
          />
          <span className="text-[0.6875rem] text-(--ui-text-quaternary)">{copy.editHint}</span>
          {outcome === 'stale' && (
            <div className="flex items-center gap-2" data-slot="instructions-stale">
              <Notice icon="warning" text={copy.stale} tone="warn" />
              <Button onClick={() => void reloadFromDisk()} size="sm" type="button" variant="ghost">
                {copy.reload}
              </Button>
            </div>
          )}
          <div className="flex items-center justify-end gap-2">
            {outcome === 'saved' && (
              <span className="text-[0.75rem] text-(--ui-text-secondary)" data-slot="instructions-saved">
                {copy.saved}
              </span>
            )}
            <Button
              disabled={saving || draft === file.content || outcome === 'stale'}
              onClick={() => void save()}
              size="sm"
              type="button"
            >
              {t.common.save}
            </Button>
          </div>
        </>
      )}
    </div>
  )
}
