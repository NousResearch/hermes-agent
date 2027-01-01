/**
 * Board switcher. On the full page it is projected through
 * `WORKSPACE_PAGE_HEADER_AREA` into the workspace panel's tab-header space; in
 * a split route tile it renders in the board's own header row. Placed by
 * `WorkspacePageHeaderControl` (board.tsx).
 */

import {
  Button,
  Codicon,
  ConfirmDialog,
  defaultAgentDisplayName,
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
  host,
  Input,
  isSubmitEnter,
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
  Tip,
  useI18n,
  useMutation,
  useQuery,
  useQueryClient,
  useValue
} from '@hermes/plugin-sdk'
import { type ReactNode, useEffect, useState } from 'react'

import {
  $boardSlug,
  $pinnedBoards,
  type BoardProjectChoice,
  boardsKey,
  createBoard,
  deleteBoard,
  fetchAgentProjects,
  fetchAllBoards,
  fetchBoards,
  pluginOs,
  projectFields,
  projectsKey,
  setBoardPinned,
  updateBoard,
  useKanbanScope
} from './api'
import { PinnedBoardTabs } from './pinned-board-tabs'
import { runExportBoardFlow, runImportBoardFlow } from './transfer'
import type { BoardMeta, KanbanAgentProject } from './types'
import { errText, FIELD_LABEL, useKanban } from './ui'

const NO_PROJECT = '__none__'
const NO_CHOICE: BoardProjectChoice = { id: '', profile: '' }

// Select values are strings: `<agent>/<project id>` (profile names never contain '/').
const choiceValue = (choice: BoardProjectChoice) => (choice.id ? `${choice.profile}/${choice.id}` : NO_PROJECT)

function choiceFromValue(value: string): BoardProjectChoice {
  const cut = value.indexOf('/')

  return value === NO_PROJECT || cut < 0 ? NO_CHOICE : { id: value.slice(cut + 1), profile: value.slice(0, cut) }
}

/** Projects grouped under their agent, in the backend's agent order (default first). */
function byAgent(projects: readonly KanbanAgentProject[]): [string, KanbanAgentProject[]][] {
  const groups = new Map<string, KanbanAgentProject[]>()

  for (const project of projects) {
    groups.set(project.profile, [...(groups.get(project.profile) ?? []), project])
  }

  return [...groups]
}

/** A board's stored project as a picker choice. Boards made before the owner was recorded
 *  match by id (project ids are unique random tokens across stores). */
function boardChoice(board: BoardMeta, projects: readonly KanbanAgentProject[]): BoardProjectChoice {
  if (!board.project_id) {
    return NO_CHOICE
  }

  const profile = board.project_profile ?? projects.find(project => project.id === board.project_id)?.profile

  return profile === undefined ? NO_CHOICE : { id: board.project_id, profile }
}
/** Mirrors `kanban_db.DEFAULT_BOARD` — the board that always exists. */
const DEFAULT_BOARD = 'default'

const NO_PROJECTS: KanbanAgentProject[] = []

/** The slug a new board gets: its name in `[a-z0-9-]`, or `board` when nothing of the name survives
 *  (`Задачи`), then the first free `<slug>-N`. Creating a board at a taken slug renames the board
 *  already there. Same rule as the importer's `_available_slug` (hermes_cli/kanban_transfer.py). */
function newBoardSlug(name: string, boards: readonly BoardMeta[]): string {
  const taken = new Set(boards.map(board => board.slug))

  const preferred =
    name
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .slice(0, 64)
      .replace(/^-+|-+$/g, '') || 'board'

  if (!taken.has(preferred)) {
    return preferred
  }

  // Leave headroom for the suffix inside the 64-char slug limit.
  const stem = preferred.slice(0, 58).replace(/-+$/, '')
  let n = 2

  while (taken.has(`${stem}-${n}`)) {
    n += 1
  }

  return `${stem}-${n}`
}

function useAgentProjects(): KanbanAgentProject[] {
  const scope = useKanbanScope()
  // Refetched whenever a picker opens: a project just made on any agent must be offered at once.
  const { data } = useQuery({
    queryKey: projectsKey(scope),
    queryFn: fetchAgentProjects,
    refetchOnMount: 'always',
    staleTime: 30_000
  })

  // A stable empty list: the settings dialog re-derives its choice when this changes.
  return data?.projects ?? NO_PROJECTS
}

/** Board scope = a first-class Hermes project, from ANY agent (boards are shared by every
 *  agent; each agent keeps its own projects). Its primary repo becomes the board's default
 *  workspace root; new tasks inherit it as a worktree with a deterministic branch, resolved in
 *  the owning agent whichever agent adds them. "No project" falls back to scratch sandboxes. */
function ProjectPicker({ onChange, value }: { onChange: (choice: BoardProjectChoice) => void; value: BoardProjectChoice }) {
  const k = useKanban()
  const projects = useAgentProjects()

  return (
    <label className="flex flex-col gap-1">
      <span className={FIELD_LABEL}>{k.project}</span>
      <Select onValueChange={next => onChange(choiceFromValue(next))} value={choiceValue(value)}>
        <SelectTrigger>
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value={NO_PROJECT}>{k.noProject}</SelectItem>
          {byAgent(projects).map(([profile, items]) => (
            <SelectGroup key={profile}>
              {/* '' = an older gateway's untagged list: the requesting agent's, no heading. */}
              {profile && <SelectLabel>{defaultAgentDisplayName(profile)}</SelectLabel>}
              {items.map(project => (
                <SelectItem key={choiceValue(project)} value={choiceValue(project)}>
                  {project.name}
                </SelectItem>
              ))}
            </SelectGroup>
          ))}
        </SelectContent>
      </Select>
      <span className="text-[0.6875rem] leading-relaxed text-(--ui-text-quaternary)">
        {k.projectHintPre}
        <span className="font-mono">{k.projectHintCmd}</span>.
      </span>
    </label>
  )
}

/** Every board write ends the same way: refresh the switcher's list and let
 *  the caller finish, or surface the error and leave the dialog open. */
function useBoardWrite<T>(mutationFn: () => Promise<T>, onDone: (result: T) => void) {
  const qc = useQueryClient()
  const scope = useKanbanScope()

  return useMutation({
    mutationFn,
    onError: err => host.notify({ kind: 'error', message: errText(err) }),
    onSuccess: result => {
      void qc.invalidateQueries({ queryKey: boardsKey(scope) })
      onDone(result)
    }
  })
}

/** Shared chrome for the board dialogs — same width, same Cancel/confirm pair. */
function BoardDialog({
  children,
  confirmLabel,
  disabled,
  onClose,
  onConfirm,
  open,
  title
}: {
  children: ReactNode
  confirmLabel: string
  disabled: boolean
  onClose: () => void
  onConfirm: () => void
  open: boolean
  title: string
}) {
  const k = useKanban()

  return (
    <Dialog onOpenChange={o => !o && onClose()} open={open}>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>{title}</DialogTitle>
        </DialogHeader>
        <div className="flex flex-col gap-3">{children}</div>
        <DialogFooter>
          <Button onClick={onClose} variant="text">
            {k.cancel}
          </Button>
          <Button disabled={disabled} onClick={onConfirm}>
            {confirmLabel}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}

/** Display name, with the slug it maps to shown underneath. */
function BoardNameField({
  onChange,
  onEnter,
  slug,
  value
}: {
  onChange: (name: string) => void
  onEnter: () => void
  slug: string
  value: string
}) {
  const k = useKanban()

  return (
    <label className="flex flex-col gap-1">
      <span className={FIELD_LABEL}>{k.name}</span>
      <Input
        autoFocus
        onChange={event => onChange(event.target.value)}
        onKeyDown={event => isSubmitEnter(event) && onEnter()}
        placeholder={k.boardNamePlaceholder}
        value={value}
      />
      {slug && <span className="text-[0.6875rem] text-(--ui-text-quaternary)">{k.slug(slug)}</span>}
    </label>
  )
}

function NewBoardDialog({ onClose, open }: { onClose: () => void; open: boolean }) {
  const k = useKanban()
  const scope = useKanbanScope()
  const [name, setName] = useState('')
  const [project, setProject] = useState<BoardProjectChoice>(NO_CHOICE)

  const { data: all } = useQuery({
    enabled: open,
    queryFn: fetchAllBoards,
    queryKey: [...boardsKey(scope), 'all'],
    staleTime: 0
  })

  // '' (Create disabled) until there is a name and the taken slugs are known.
  const slug = all && name.trim() ? newBoardSlug(name, all.boards) : ''

  useEffect(() => {
    if (open) {
      setName('')
      setProject(NO_CHOICE)
    }
  }, [open])

  const create = useBoardWrite(
    () => createBoard(slug, name.trim(), project.id ? project : undefined),
    result => {
      $boardSlug.set(result.board.slug)
      onClose()
    }
  )

  return (
    <BoardDialog
      confirmLabel={k.createBoard}
      disabled={!slug || create.isPending}
      onClose={onClose}
      onConfirm={() => create.mutate()}
      open={open}
      title={k.newBoard}
    >
      {/* Enter submits only while the scope is untouched — once a project is
          picked the choice is worth a deliberate click. */}
      <BoardNameField onChange={setName} onEnter={() => slug && !project.id && create.mutate()} slug={slug} value={name} />
      <ProjectPicker onChange={setProject} value={project} />
    </BoardDialog>
  )
}

/** Name-only edit, matching how projects rename (a dedicated dialog, separate
 *  from the settings surface that owns scope). The slug is immutable — it is
 *  the board's directory name — so this touches the display name alone. */
function RenameBoardDialog({ board, onClose }: { board: BoardMeta | null; onClose: () => void }) {
  const k = useKanban()
  const [name, setName] = useState('')
  // The dialog stays mounted while closed, so `board` is null most of the
  // time. Resolve the slug here rather than inside the mutation: the React
  // Compiler lifts a callback's property reads into its render-time
  // dependency check, which would deref that null on every closed render.
  const slug = board?.slug ?? ''

  useEffect(() => {
    if (board) {
      setName(board.name || board.slug)
    }
  }, [board])

  const save = useBoardWrite(() => updateBoard(slug, { name: name.trim() }), onClose)
  const disabled = !name.trim() || save.isPending

  return (
    <BoardDialog
      confirmLabel={k.save}
      disabled={disabled}
      onClose={onClose}
      onConfirm={() => save.mutate()}
      open={Boolean(board)}
      title={k.renameBoardTitle}
    >
      <BoardNameField onChange={setName} onEnter={() => !disabled && save.mutate()} slug={slug} value={name} />
    </BoardDialog>
  )
}

function BoardSettingsDialog({ board, onClose }: { board: BoardMeta | null; onClose: () => void }) {
  const k = useKanban()
  const projects = useAgentProjects()
  const [project, setProject] = useState<BoardProjectChoice>(NO_CHOICE)
  // Set once the user picks: a later project-list refresh must not overwrite their choice.
  const [edited, setEdited] = useState(false)
  // Null while closed — see RenameBoardDialog on why this can't live inside
  // the mutation callback.
  const slug = board?.slug ?? ''

  useEffect(() => {
    setEdited(false)
  }, [board])

  useEffect(() => {
    if (board && !edited) {
      setProject(boardChoice(board, projects))
    }
  }, [board, edited, projects])

  // The name lives in the rename dialog; '' clears the scope, which also
  // drops the mirrored default_workdir on the backend.
  const save = useBoardWrite(
    () => updateBoard(slug, projectFields(project)),
    onClose
  )

  return (
    <BoardDialog
      confirmLabel={k.save}
      disabled={save.isPending}
      onClose={onClose}
      onConfirm={() => save.mutate()}
      open={Boolean(board)}
      title={board ? k.boardSettingsFor(board.name || board.slug) : k.settingsDots}
    >
      {board?.project_owner_missing && board.project_profile && (
        <p className="text-[0.6875rem] leading-relaxed text-ds-warning" role="status">
          {k.projectOwnerMissing(board.project_profile)}
        </p>
      )}
      <ProjectPicker
        onChange={choice => {
          setEdited(true)
          setProject(choice)
        }}
        value={project}
      />
    </BoardDialog>
  )
}

export function BoardSwitcher() {
  const k = useKanban()
  // Delete reuses the app-wide label, the way sessions and profiles do.
  const { t } = useI18n()
  const qc = useQueryClient()
  const scope = useKanbanScope()
  const slug = useValue($boardSlug)
  const pinned = useValue($pinnedBoards)
  const { data: boards } = useQuery({ queryFn: fetchBoards, queryKey: boardsKey(scope), staleTime: 30_000 })
  const [adding, setAdding] = useState(false)
  const [settingsFor, setSettingsFor] = useState<BoardMeta | null>(null)
  const [renameFor, setRenameFor] = useState<BoardMeta | null>(null)
  const [deleteFor, setDeleteFor] = useState<BoardMeta | null>(null)

  // Archive rather than erase, so a mis-click stays recoverable. The backend
  // reverts the active board to default; drop our override to follow it.
  const confirmDelete = async (target: BoardMeta) => {
    const { result } = await deleteBoard(target.slug)

    $boardSlug.set('')
    void qc.invalidateQueries({ queryKey: boardsKey(scope) })
    host.notify({ kind: 'success', message: k.boardArchived(result.new_path) })
  }

  const runExport = async (target: string) => {
    const os = pluginOs()

    if (!os) {
      return
    }

    await runExportBoardFlow(os, k, target)
  }

  const runImport = async () => {
    const os = pluginOs()

    if (!os) {
      return
    }

    const imported = await runImportBoardFlow(os, k)

    if (imported) {
      $boardSlug.set(imported)
      void qc.invalidateQueries({ queryKey: boardsKey(scope) })
    }
  }

  if (!boards) {
    return null
  }

  const currentSlug = slug || boards.current
  const current = boards.boards.find(meta => meta.slug === currentSlug)
  const label = current?.name || current?.slug || k.board
  const isPinned = !!current && pinned.includes(current.slug)

  return (
    <div className="flex min-w-0 max-w-full items-center gap-1">
      <DropdownMenu>
        <Tip label={k.switchBoard}>
          <DropdownMenuTrigger asChild>
            <Button
              aria-label={`${k.board}: ${label}`}
              // The pinned tabs beside it scroll, so they give up width first and the current board
              // keeps its name, up to 16rem: a longer name truncates there, so the pins keep a share
              // of the row. max-w-full still truncates in a row narrower than that.
              className="h-full min-w-0 max-w-full shrink-0 gap-1.5 px-2"
              size="sm"
              variant="ghost"
            >
              <Codicon className="shrink-0 text-(--ui-text-tertiary)" name="project" size="0.8125rem" />
              <span className="shrink-0 text-[0.6875rem] font-medium text-(--ui-text-tertiary)">{k.board}</span>
              <span className="min-w-0 max-w-[16rem] flex-1 truncate text-[0.75rem] font-medium leading-none">{label}</span>
              {typeof current?.total === 'number' && (
                <span className="text-[0.6875rem] tabular-nums text-(--ui-text-quaternary)">{current.total}</span>
              )}
              <Codicon className="shrink-0 text-(--ui-text-tertiary)" name="chevron-down" size="0.8125rem" />
            </Button>
          </DropdownMenuTrigger>
        </Tip>
        <DropdownMenuContent align="center">
          {boards.boards.map(meta => (
            <DropdownMenuItem
              key={meta.slug}
              onSelect={() => $boardSlug.set(meta.slug === boards.current ? '' : meta.slug)}
            >
              {meta.name || meta.slug}
              {typeof meta.total === 'number' && (
                <span className="text-[0.625rem] tabular-nums text-(--ui-text-quaternary)">{meta.total}</span>
              )}
              {meta.slug === currentSlug && <Codicon className="ml-auto" name="check" size="0.8rem" />}
            </DropdownMenuItem>
          ))}
          <DropdownMenuSeparator />
          {current && (
            <>
              <DropdownMenuItem onSelect={() => setRenameFor(current)}>
                <Codicon name="edit" size="0.8rem" />
                {k.renameDots}
              </DropdownMenuItem>
              <DropdownMenuItem onSelect={() => setSettingsFor(current)}>
                <Codicon name="settings-gear" size="0.8rem" />
                {k.settingsDots}
              </DropdownMenuItem>
              <DropdownMenuItem onSelect={() => setBoardPinned(current.slug, !isPinned)}>
                <Codicon name={isPinned ? 'pinned' : 'pin'} size="0.8rem" />
                {isPinned ? k.unpinBoard : k.pinBoard}
              </DropdownMenuItem>
            </>
          )}
          <DropdownMenuItem onSelect={() => setAdding(true)}>
            <Codicon name="add" size="0.8rem" />
            {k.newBoardDots}
          </DropdownMenuItem>
          <DropdownMenuSeparator />
          {current && (
            <DropdownMenuItem onSelect={() => void runExport(current.slug)}>
              <Codicon name="package" size="0.8rem" />
              {k.exportDots}
            </DropdownMenuItem>
          )}
          <DropdownMenuItem onSelect={() => void runImport()}>
            <Codicon name="cloud-download" size="0.8rem" />
            {k.importDots}
          </DropdownMenuItem>
          {/* `default` is the fallback every board reverts to — the backend
              refuses to remove it, so it never offers the action. */}
          {current && current.slug !== DEFAULT_BOARD && (
            <>
              <DropdownMenuSeparator />
              <DropdownMenuItem onSelect={() => setDeleteFor(current)} variant="destructive">
                <Codicon name="trash" size="0.8rem" />
                {t.common.delete}
              </DropdownMenuItem>
            </>
          )}
        </DropdownMenuContent>
      </DropdownMenu>
      <PinnedBoardTabs boards={boards.boards} currentSlug={currentSlug} serverCurrent={boards.current} />
      <NewBoardDialog onClose={() => setAdding(false)} open={adding} />
      <RenameBoardDialog board={renameFor} onClose={() => setRenameFor(null)} />
      <BoardSettingsDialog board={settingsFor} onClose={() => setSettingsFor(null)} />
      <ConfirmDialog
        confirmLabel={t.common.delete}
        description={k.deleteBoardConfirm}
        destructive
        onClose={() => setDeleteFor(null)}
        onConfirm={() => confirmDelete(deleteFor!)}
        open={Boolean(deleteFor)}
        title={deleteFor ? k.deleteBoardTitle(deleteFor.name || deleteFor.slug) : t.common.delete}
      />
    </div>
  )
}
