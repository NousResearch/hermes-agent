import type { ProjectInstructionFolder, ProjectInstructionSource, ProjectInstructionsResult } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Textarea } from '@/components/ui/textarea'
import { useI18n } from '@/i18n'
import type { ProjectInstructionsTranslations } from '@/i18n/types_project_instructions'
import { cn } from '@/lib/utils'
import { notifyError } from '@/store/notifications'
import { ensureInstructionsRoute } from '@/store/profile-remote-override'
import {
  dropInstructionDraft,
  instructionDraftSlot,
  keepInstructionDraft,
  liveInstructionSlot,
  readInstructionDraft
} from '@/store/project-instruction-drafts'
import {
  $projectInstructionsDialog,
  closeProjectInstructions,
  isStaleInstructionsError,
  loadProjectInstructions,
  openProjectInstructions,
  type ProjectInstructionsOwner,
  projectInstructionsOwner,
  saveProjectInstructions
} from '@/store/project-instructions'

const baseName = (path: string) => path.split(/[\\/]/).filter(Boolean).pop() ?? path

// Opened from a project's menu. Shows, per folder, the context files a new chat started there
// considers (loaded vs shadowed, in the prompt builder's order) and edits the folder's own
// .hermes.md. A save is revision-checked by the backend, to detect outside edits,
// and it only reaches new chats: an open chat keeps the system prompt it started with.
export function ProjectInstructionsDialog() {
  const { t } = useI18n()
  const copy = t.sidebar.projects.instructions
  const state = useStore($projectInstructionsDialog)
  const [loaded, setLoaded] = useState<null | { state: typeof state; data: ProjectInstructionsResult }>(null)
  const data = loaded?.state === state ? loaded.data : null
  const [failed, setFailed] = useState(false)
  // Each load takes a ticket; only the newest may write. Closing or switching projects while a read
  // is in flight would otherwise let the old answer render under the new project's title and save target.
  const loadTicket = useRef(0)

  const reload = useCallback(async () => {
    // A save may finish after its editor closed. It must not even take a ticket from the new project.
    if (!state || $projectInstructionsDialog.get() !== state) {
      return false
    }
    const ticket = ++loadTicket.current
    const current = () => ticket === loadTicket.current && $projectInstructionsDialog.get() === state

    setFailed(false)

    try {
      const owner = state.owner

      if (owner?.connectionId === null && typeof window.hermesDesktop?.getConnectionConfig === 'function') {
        await ensureInstructionsRoute(owner.profile)
        if (!current()) {
          return false
        }
        const pinned = projectInstructionsOwner(owner.route, owner.profile)

        if (!pinned.connectionId) {
          throw new Error(copy.loadFailed)
        }
        // Replace the loading state before mounting an editor or subscribing to its draft slot.
        openProjectInstructions({ id: state.projectId, name: state.name }, { ...owner, ...pinned })
        return false
      }
      const result = await loadProjectInstructions(state.projectId, owner)

      if (current()) {
        setLoaded({ data: result, state })
        return true
      }
    } catch (err) {
      if (current()) {
        setFailed(true)
        notifyError(err, copy.loadFailed)
      }
    }
    return false
  }, [state, copy.loadFailed])

  useEffect(() => {
    setLoaded(null)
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
  onReload: () => Promise<boolean>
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
  // Unsaved work from an earlier editor for this exact owner, project and folder (closed with
  // Escape, switched away from, or remounted). It keeps the revision it was edited from. The slot is
  // pinned at mount: once its owner is forgotten (agent deleted or recreated, connection replaced)
  // nothing this editor does can keep text for the new owner of that name.
  const [draftKey] = useState(() => instructionDraftSlot(owner, projectId, folder.path))
  const [kept] = useState(() => readInstructionDraft(draftKey))
  const [draft, setDraft] = useState(kept?.content ?? file.content)
  // The disk text and revision the draft was edited from. A refresh (another folder's save, a reload)
  // only replaces a draft that still equals it; unsaved work is kept and its save stays checked
  // against the revision it was based on, so an outside change surfaces as the stale notice.
  const [base, setBase] = useState(kept?.base ?? { content: file.content, revision: file.revision })
  const [outcome, setOutcome] = useState<SaveOutcome>(kept && kept.base.revision !== file.revision ? 'stale' : 'idle')
  const [saving, setSaving] = useState(false)
  const [adoptRequest, setAdoptRequest] = useState(0)
  const [seen, setSeen] = useState({ adoptRequest, content: file.content, revision: file.revision })
  const dirty = draft !== base.content

  // A new read of this folder (or an explicit reload) arrived: adjust during render, React's
  // pattern for state derived from a changed prop.
  if (seen.content !== file.content || seen.revision !== file.revision || seen.adoptRequest !== adoptRequest) {
    setSeen({ adoptRequest, content: file.content, revision: file.revision })

    if (seen.adoptRequest !== adoptRequest || !dirty) {
      setDraft(file.content)
      setBase({ content: file.content, revision: file.revision })
    } else if (base.revision !== file.revision) {
      setOutcome('stale')
    }
  }

  const edit = (value: string) => {
    setDraft(value)
    setOutcome(prev => (prev === 'saved' ? 'idle' : prev))

    if (value === base.content) {
      dropInstructionDraft(draftKey, base.revision)
    } else {
      keepInstructionDraft(draftKey, { base, content: value })
    }
  }

  const save = async () => {
    if (draftKey && !liveInstructionSlot(draftKey)) {
      return
    }
    setSaving(true)

    try {
      const saved = await saveProjectInstructions(projectId, folder.path, draft, base.revision, owner)
      // Only the draft this save wrote is done; even if this editor already closed.
      dropInstructionDraft(draftKey, base.revision, draft)
      setDraft(saved.content)
      setBase({ content: saved.content, revision: saved.revision })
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

  // The user asked for the disk version: replace the draft even though it has unsaved edits.
  const reloadFromDisk = async () => {
    setSaving(true)
    if (await onReload()) {
      dropInstructionDraft(draftKey, base.revision, draft)
      setOutcome('idle')
      setAdoptRequest(n => n + 1)
    }
    setSaving(false)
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
            onChange={event => edit(event.target.value)}
            placeholder={copy.editPlaceholder}
            value={draft}
          />
          <span className="text-[0.6875rem] text-(--ui-text-quaternary)">{copy.editHint}</span>
          {outcome === 'stale' && (
            <div className="flex items-center gap-2" data-slot="instructions-stale">
              <Notice icon="warning" text={copy.stale} tone="warn" />
              <Button disabled={saving} onClick={() => void reloadFromDisk()} size="sm" type="button" variant="ghost">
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
              disabled={saving || !dirty || outcome === 'stale'}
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
