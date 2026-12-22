import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import type { NewSessionPlacement } from '@/app/chat/new-session-drag'
import { PROJECT_CONTEXT_MAX_CHARS } from '@/app/session/hooks/use-prompt-actions/project-context-injection'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle
} from '@/components/ui/dialog'
import { GenerateButton } from '@/components/ui/generate-button'
import { Input } from '@/components/ui/input'
import { Textarea } from '@/components/ui/textarea'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { isSubmitEnter } from '@/lib/ime'
import { type ProjectIdeaTemplate, randomIdeaTemplates } from '@/lib/project-idea-templates'
import { cn } from '@/lib/utils'
import { notifyError } from '@/store/notifications'
import {
  normalizeProjectLinkUrl,
  pickProjectSourceFiles,
  projectSourceLabel,
  projectSourcesFor,
  setProjectSources,
  type ProjectSource
} from '@/store/project-sources'
import {
  $newProjectDropPlacement,
  $projectDialog,
  addProjectFolders,
  clearNewProjectDropPlacement,
  closeProjectDialog,
  createProject,
  enterProject,
  generateProjectIdea,
  pickProjectFolders,
  renameProject,
  updateProject
} from '@/store/projects'

import { baseName } from './projects/workspace-groups'

// Single dialog mounted once in the sidebar; it renders create / rename /
// edit-context / add-folder flows driven by the $projectDialog atom. Folders are
// chosen via the native directory picker (reused from the default-project-dir setting).
export function ProjectDialog() {
  const { t } = useI18n()
  const p = t.sidebar.projects
  const state = useStore($projectDialog)
  const open = state !== null
  const mode = state?.mode ?? 'create'

  const [name, setName] = useState('')
  const [note, setNote] = useState('')
  const [sources, setSources] = useState<ProjectSource[]>([])
  const [linkDraft, setLinkDraft] = useState<string | null>(null)
  const [linkInvalid, setLinkInvalid] = useState(false)
  const [folders, setFolders] = useState<string[]>([])
  const [idea, setIdea] = useState('')
  const [templates, setTemplates] = useState<ProjectIdeaTemplate[]>([])
  const [generatingIdea, setGeneratingIdea] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const nameRef = useRef<HTMLInputElement>(null)
  const noteRef = useRef<HTMLTextAreaElement>(null)

  // A "New project" DRAG arms where the project should start (tab-strip slot /
  // pane edge / pane center) before the dialog opens. Snapshot it per open —
  // the submit forwards it as `dropPlacement`, and closing clears the store's
  // arm so a later plain-click create never inherits a stale placement.
  let dropPlacement: NewSessionPlacement | undefined

  if (open) {
    dropPlacement = $newProjectDropPlacement.get() ?? undefined
  }

  useEffect(() => {
    if (!open) {
      clearNewProjectDropPlacement()
    }
  }, [open])

  useEffect(() => {
    if (open) {
      setName(state?.name ?? '')
      setNote(state?.description ?? '')
      // The sources list is the project's committed record at open time; the
      // dialog edits a draft of it and commits on the same explicit save as
      // the note, so a cancel leaves the stored list untouched. Portal
      // projects commit under the opening owner's scope.
      setSources(
        mode === 'edit-context' && state?.projectId ? projectSourcesFor(state.projectId, state.owner) : []
      )
      setLinkDraft(null)
      setLinkInvalid(false)
      setFolders([])
      setIdea('')
      setTemplates(randomIdeaTemplates())
      setGeneratingIdea(false)
      setSubmitting(false)

      if (mode === 'edit-context') {
        window.setTimeout(() => noteRef.current?.focus(), 0)
      } else if (mode !== 'add-folder') {
        window.setTimeout(() => nameRef.current?.select(), 0)
      }
    }
  }, [open, mode, state?.name, state?.description, state?.projectId, state?.owner])

  const onOpenChange = (next: boolean) => {
    if (!next) {
      closeProjectDialog()
    }
  }

  // One submit beat for every flow: guard re-entry, run the write, close on
  // success, surface a toast on failure. Callers pass only the write, plus an
  // optional hook that runs exactly when the write SUCCEEDS (before the close)
  // — the New-project drop arm is consumed there, so a failed attempt keeps
  // its placement for the retry while a successful one can't leak it forward.
  const runSubmit = async (write: () => Promise<unknown>, onSuccess?: () => void) => {
    if (submitting) {
      return
    }

    setSubmitting(true)

    try {
      await write()
      onSuccess?.()
      closeProjectDialog()
    } catch (err) {
      notifyError(err, p.createFailed)
    } finally {
      setSubmitting(false)
    }
  }

  const pickFolder = async () => {
    try {
      // One pick can carry several folders (multi-select dialog, #68741):
      // add-folder mode submits them all in one beat; create mode extends
      // the accumulated list exactly as successive single picks would.
      const picked = (await pickProjectFolders()).filter(Boolean)

      if (!picked.length) {
        return
      }

      const projectId = state?.projectId

      if (mode === 'add-folder' && projectId) {
        await runSubmit(() => addProjectFolders(projectId, picked))

        return
      }

      setFolders(prev => [...prev, ...picked.filter(dir => !prev.includes(dir))])

      // Picking a folder with no name typed names the project after the folder
      // (the ⌘O "Open folder…" naming), so one pick + Create is enough. The name
      // lands in the input, never in a hidden fallback the user cannot see.
      if (mode === 'create') {
        const first = picked[0]

        setName(prev => prev.trim() || baseName(first) || prev)
      }
    } catch (err) {
      notifyError(err, p.createFailed)
    }
  }

  // Sources intake mirrors the folder pick: one multi-select dialog, absolute
  // paths, deduped against what the draft already holds.
  const pickSourceFiles = async () => {
    try {
      const picked = (await pickProjectSourceFiles()).filter(Boolean)

      if (!picked.length || $projectDialog.get() !== state) {
        return
      }

      setSources(prev => [
        ...prev,
        ...picked
          .filter(path => !prev.some(source => source.kind === 'file' && source.path === path))
          .map(path => ({ kind: 'file', path }) as ProjectSource)
      ])
    } catch (err) {
      notifyError(err, p.addFilesFailed)
    }
  }

  // Links validate at intake: ordinary http(s) URLs (GitHub, Drive, anything
  // reachable) pass; credentials-in-URL and other schemes are refused here, so
  // a source record can never carry them.
  const addLink = () => {
    const url = linkDraft === null ? null : normalizeProjectLinkUrl(linkDraft)

    if (!url) {
      setLinkInvalid(true)

      return
    }

    setSources(prev =>
      prev.some(source => source.kind === 'link' && source.url === url)
        ? prev
        : [...prev, { kind: 'link', url } as ProjectSource]
    )
    setLinkDraft(null)
    setLinkInvalid(false)
  }

  const submit = async () => {
    const trimmed = name.trim()
    const projectId = state?.projectId

    if (mode === 'rename' && projectId) {
      if (trimmed) {
        await runSubmit(() => renameProject(projectId, trimmed))
      }

      return
    }

    // The context note is user-authored: it is written ONLY here, on an explicit
    // save. Emptying it is a valid save (clears the note); the bound matches the
    // injection cap so the dialog can never store what the injector would cut.
    // The sources draft commits on the same beat, AFTER the note write succeeds:
    // a failed note save keeps the dialog open with both drafts intact.
    if (mode === 'edit-context' && projectId) {
      const description = note.trim()
      const saveContext = state?.saveContext
      const committedSources = sources
      await runSubmit(async () => {
        await (saveContext ? saveContext(description) : updateProject(projectId, { description }))
        setProjectSources(projectId, committedSources, state?.owner)
      })

      return
    }

    // A project owns sessions by folder (cwd-prefix), so creation requires at
    // least one — a folder-less project couldn't hold a session anyway.
    if (mode === 'create' && trimmed && folders.length) {
      // The arm is consumed exactly on SUCCESS (before the close): a failed
      // create leaves the dialog open for a retry that still lands where it
      // was dropped; the open-state effect discards it on cancel/teardown.
      await runSubmit(async () => {
        const created = await createProject({
          dropPlacement,
          folders,
          idea: idea.trim() || undefined,
          name: trimmed,
          use: true
        })

        if (created) {
          enterProject(created.id)
        }
      }, clearNewProjectDropPlacement)
    }
  }

  const generateIdea = async () => {
    if (generatingIdea) {
      return
    }

    setGeneratingIdea(true)

    try {
      const text = await generateProjectIdea(name)

      if (text) {
        setIdea(text)
      }
    } finally {
      setGeneratingIdea(false)
    }
  }

  const title =
    mode === 'rename'
      ? p.renameTitle
      : mode === 'edit-context'
        ? p.contextTitle
        : mode === 'add-folder'
          ? p.addFolderTitle
          : p.createTitle

  return (
    <Dialog onOpenChange={onOpenChange} open={open}>
      <DialogContent className="max-w-md" onInteractOutside={event => event.preventDefault()}>
        <DialogHeader>
          <DialogTitle>{title}</DialogTitle>
          {mode === 'create' && <DialogDescription>{p.createDesc}</DialogDescription>}
          {mode === 'edit-context' && <DialogDescription>{p.contextDesc}</DialogDescription>}
        </DialogHeader>

        {mode !== 'add-folder' && mode !== 'edit-context' && (
          <Input
            autoFocus
            disabled={submitting}
            onChange={event => setName(event.target.value)}
            onKeyDown={event => {
              if (isSubmitEnter(event)) {
                event.preventDefault()
                void submit()
              } else if (event.key === 'Escape') {
                onOpenChange(false)
              }
            }}
            placeholder={p.namePlaceholder}
            ref={nameRef}
            value={name}
          />
        )}

        {mode === 'edit-context' && (
          <Textarea
            aria-label={p.contextTitle}
            className="min-h-28 text-[0.8125rem]"
            disabled={submitting}
            maxLength={PROJECT_CONTEXT_MAX_CHARS}
            onChange={event => setNote(event.target.value)}
            placeholder={p.contextPlaceholder}
            ref={noteRef}
            value={note}
          />
        )}

        {mode === 'edit-context' && (
          <div className="flex flex-col gap-1.5">
            <span className="text-[0.6875rem] font-medium text-(--ui-text-tertiary)">{p.sourcesLabel}</span>
            <span className="text-[0.6875rem] text-(--ui-text-quaternary)">{p.sourcesHint}</span>
            {sources.length === 0 ? (
              <span className="text-[0.75rem] text-(--ui-text-quaternary)">{p.noSources}</span>
            ) : (
              <ul className="flex max-h-40 flex-col gap-1 overflow-y-auto">
                {sources.map((source, index) => (
                  <li
                    className="flex items-center gap-2 rounded-md bg-(--ui-control-hover-background) px-2 py-1 text-[0.75rem]"
                    key={`${source.kind}:${index}`}
                  >
                    <Codicon
                      className="shrink-0 text-(--ui-text-tertiary)"
                      name={source.kind === 'file' ? 'file' : 'link'}
                      size="0.75rem"
                    />
                    <span className="min-w-0 flex-1 truncate" title={source.kind === 'file' ? source.path : source.url}>
                      {projectSourceLabel(source)}
                    </span>
                    <Tip label={p.removeSource}>
                      <Button
                        aria-label={p.removeSource}
                        className="size-5 shrink-0 text-(--ui-text-quaternary) hover:text-foreground"
                        disabled={submitting}
                        onClick={() => setSources(prev => prev.filter((_, rowIndex) => rowIndex !== index))}
                        size="icon-xs"
                        type="button"
                        variant="ghost"
                      >
                        <Codicon name="close" size="0.75rem" />
                      </Button>
                    </Tip>
                  </li>
                ))}
              </ul>
            )}
            <div className="flex flex-wrap items-center gap-1">
              <Button
                className="self-start"
                disabled={submitting}
                onClick={() => void pickSourceFiles()}
                size="sm"
                type="button"
                variant="ghost"
              >
                <Codicon name="add" size="0.75rem" />
                {p.addFiles}
              </Button>
              <Button
                className="self-start"
                disabled={submitting}
                onClick={() => {
                  setLinkDraft(prev => (prev === null ? '' : null))
                  setLinkInvalid(false)
                }}
                size="sm"
                type="button"
                variant="ghost"
              >
                <Codicon name="add" size="0.75rem" />
                {p.addLink}
              </Button>
            </div>
            {linkDraft !== null && (
              <div className="flex flex-col gap-1">
                <div className="flex items-center gap-1.5">
                  <Input
                    aria-label={p.addLink}
                    autoFocus
                    className="h-7 flex-1 text-[0.75rem]"
                    disabled={submitting}
                    onChange={event => {
                      setLinkDraft(event.target.value)
                      setLinkInvalid(false)
                    }}
                    onKeyDown={event => {
                      if (isSubmitEnter(event)) {
                        event.preventDefault()
                        addLink()
                      }
                    }}
                    placeholder={p.linkPlaceholder}
                    value={linkDraft}
                  />
                  <Tip label={p.addLinkConfirm}>
                    <Button
                      aria-label={p.addLinkConfirm}
                      className="size-6 shrink-0"
                      disabled={submitting}
                      onClick={addLink}
                      size="icon-xs"
                      type="button"
                    >
                      <Codicon name="check" size="0.75rem" />
                    </Button>
                  </Tip>
                </div>
                {linkInvalid && (
                  <p className="text-[0.6875rem] text-destructive" role="alert">
                    {p.linkInvalid}
                  </p>
                )}
              </div>
            )}
          </div>
        )}

        {mode === 'create' && (
          <div className="flex flex-col gap-1.5">
            <span className="text-[0.6875rem] font-medium text-(--ui-text-tertiary)">{p.foldersLabel}</span>
            {folders.length === 0 ? (
              <span className="text-[0.75rem] text-(--ui-text-quaternary)">{p.noFolders}</span>
            ) : (
              <ul className="flex flex-col gap-1">
                {folders.map((folder, index) => (
                  <li
                    className={cn(
                      'flex items-center gap-2 rounded-md bg-(--ui-control-hover-background) px-2 py-1 text-[0.75rem]'
                    )}
                    key={folder}
                  >
                    <Codicon className="shrink-0 text-(--ui-text-tertiary)" name="folder" size="0.75rem" />
                    <span className="min-w-0 flex-1 truncate" title={folder}>
                      {folder}
                    </span>
                    {index === 0 && (
                      <span className="shrink-0 text-[0.625rem] uppercase text-(--ui-text-quaternary)">
                        {p.primaryBadge}
                      </span>
                    )}
                    <Tip label={p.removeFolder}>
                      <Button
                        aria-label={p.removeFolder}
                        className="size-5 shrink-0 text-(--ui-text-quaternary) hover:text-foreground"
                        onClick={() => setFolders(prev => prev.filter(f => f !== folder))}
                        size="icon-xs"
                        type="button"
                        variant="ghost"
                      >
                        <Codicon name="close" size="0.75rem" />
                      </Button>
                    </Tip>
                  </li>
                ))}
              </ul>
            )}
            <Button
              className="self-start"
              disabled={submitting}
              onClick={() => void pickFolder()}
              size="sm"
              type="button"
              variant="ghost"
            >
              <Codicon name="add" size="0.75rem" />
              {p.addFolder}
            </Button>
          </div>
        )}

        {mode === 'create' && (
          <div className="flex flex-col gap-1.5">
            <span className="text-[0.6875rem] font-medium text-(--ui-text-tertiary)">{p.ideaLabel}</span>
            <div className="relative">
              <Textarea
                className="min-h-20 pr-8 text-[0.8125rem]"
                disabled={submitting}
                onChange={event => setIdea(event.target.value)}
                placeholder={p.ideaPlaceholder}
                value={idea}
              />
              <GenerateButton
                className="absolute top-1 right-1"
                disabled={submitting}
                generating={generatingIdea}
                generatingLabel={p.ideaGenerating}
                label={p.ideaGenerate}
                onGenerate={() => void generateIdea()}
              />
            </div>
            <div className="flex flex-wrap items-center gap-1">
              {templates.map(template => (
                <button
                  className="flex items-center gap-1 rounded-full border border-(--ui-stroke-tertiary) px-2 py-0.5 text-[0.6875rem] text-(--ui-text-secondary) transition-colors hover:border-(--ui-stroke-secondary) hover:bg-(--ui-control-hover-background) hover:text-foreground disabled:opacity-50"
                  disabled={submitting}
                  key={template.label}
                  onClick={() => setIdea(template.idea)}
                  type="button"
                >
                  <span aria-hidden>{template.emoji}</span>
                  {template.label}
                </button>
              ))}
              <Tip label={p.ideaShuffle}>
                <Button
                  aria-label={p.ideaShuffle}
                  className="size-5 text-(--ui-text-quaternary) hover:text-foreground"
                  disabled={submitting}
                  onClick={() => setTemplates(randomIdeaTemplates())}
                  size="icon-xs"
                  type="button"
                  variant="ghost"
                >
                  <Codicon name="refresh" size="0.75rem" />
                </Button>
              </Tip>
            </div>
          </div>
        )}

        {mode === 'add-folder' && (
          <Button disabled={submitting} onClick={() => void pickFolder()} type="button">
            <Codicon name="folder-opened" size="0.875rem" />
            {p.addFolder}
          </Button>
        )}

        {mode !== 'add-folder' && (
          <DialogFooter>
            <Button disabled={submitting} onClick={() => onOpenChange(false)} type="button" variant="ghost">
              {t.common.cancel}
            </Button>
            <Button
              disabled={submitting || (mode !== 'edit-context' && !name.trim()) || (mode === 'create' && folders.length === 0)}
              onClick={() => void submit()}
              type="button"
            >
              {mode === 'rename' || mode === 'edit-context' ? t.common.save : p.create}
            </Button>
          </DialogFooter>
        )}
      </DialogContent>
    </Dialog>
  )
}
