import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { approvalOwnerOf, useActiveRouteConnectionId, useApprovalOwnerRequester } from '@/app/shell/approval-owner'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { releaseTypingFocus } from '@/components/ui/keyboard-first'
import { HOVERABLE_TIP_DELAY_MS, Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { selectDesktopPaths } from '@/lib/desktop-fs'
import { displayPath, pathLeaf } from '@/lib/display-path'
import { AlertTriangle, Check, ChevronDown, FolderOpen, Pencil, Plus, Shield, ShieldOff } from '@/lib/icons'
import { isSamePath } from '@/lib/path-compare'
import { cn } from '@/lib/utils'
import {
  $approvalModes,
  type ApprovalMode,
  approvalModeIn,
  approvalModeRead,
  type ApprovalOwner,
  setApprovalModeForOwner
} from '@/store/approval-mode'
import { copyFilePath } from '@/store/file-actions'
import { revealFileInTree } from '@/store/layout'
import { $activeGatewayProfile } from '@/store/profile'
import {
  $projectTree,
  openProjectAddFolder,
  openProjectCreate,
  openProjectRename,
  projectIdForCwd,
  projectNameForCwd,
  projectRootCwd,
  refreshProjectTree,
  requestStartHomeSession,
  scanAndRecordRepos,
  setActiveProject
} from '@/store/projects'
import { $currentCwd, $gatewayState } from '@/store/session'

import { useComposerScope } from './scope'

const PILL = cn(
  'h-(--composer-control-size) min-w-0 shrink gap-1 rounded-md px-2 text-xs font-normal',
  'text-(--ui-text-tertiary) hover:bg-(--chrome-action-hover) hover:text-foreground'
)

interface ProjectLabelEntry {
  cwd: string
  id: string
  label: string
}

const pathSegments = (path: string) => path.split(/[\\/]+/).filter(Boolean)

const lastSegments = (segments: string[], count: number) => segments.slice(-count).join('/').toLowerCase()

function parentFolderCountToTellApart(sameNamePaths: string[][]): number {
  const deepestParentCount = Math.max(...sameNamePaths.map(segments => segments.length - 1))
  let parentCount = 1

  while (parentCount < deepestParentCount) {
    const suffixes = sameNamePaths.map(segments => lastSegments(segments, parentCount + 1))

    if (new Set(suffixes).size === suffixes.length) {
      break
    }

    parentCount += 1
  }

  return parentCount
}

function nameWithFarthestParent(segments: string[], parentCount: number): null | string {
  const usableParentCount = Math.min(parentCount, segments.length - 1)

  if (usableParentCount <= 0) {
    return null
  }

  const name = segments[segments.length - 1]
  const farthestParent = segments[segments.length - 1 - usableParentCount]

  return usableParentCount === 1 ? `${farthestParent}/${name}` : `${farthestParent}/.../${name}`
}

export function prefixDuplicateProjectNamesWithParentFolders(
  entries: readonly ProjectLabelEntry[]
): Map<string, string> {
  const labelById = new Map<string, string>()
  const entriesByName = new Map<string, ProjectLabelEntry[]>()

  for (const entry of entries) {
    entriesByName.set(entry.label, [...(entriesByName.get(entry.label) ?? []), entry])
  }

  for (const sameName of entriesByName.values()) {
    if (sameName.length < 2) {
      continue
    }

    const sameNamePaths = sameName.map(entry => pathSegments(entry.cwd))
    const parentCount = parentFolderCountToTellApart(sameNamePaths)

    sameName.forEach((entry, index) => {
      const label = nameWithFarthestParent(sameNamePaths[index], parentCount)

      if (label) {
        labelById.set(entry.id, label)
      }
    })
  }

  return labelById
}

export interface ComposerWorkspaceControlsProps {
  busy: boolean
  cwd?: null | string
  disabled: boolean
  onChangeCwd?: (cwd: string, sessionId?: string) => Promise<void>
  profile?: null | string
  sessionId?: null | string
}

/** Project / working directory picker + Approval mode selector in the redesigned composer top row. */
export function ComposerWorkspaceControls({
  busy,
  cwd: cwdProp,
  disabled,
  onChangeCwd,
  profile,
  sessionId
}: ComposerWorkspaceControlsProps) {
  return (
    <div className="flex min-w-0 items-center gap-1" data-slot="composer-workspace-controls">
      <ComposerProjectPill
        busy={busy}
        cwd={cwdProp}
        disabled={disabled}
        onChangeCwd={onChangeCwd}
        sessionId={sessionId}
      />
      <ComposerApprovalPill disabled={disabled} profile={profile} />
    </div>
  )
}

export function ComposerProjectPill({
  busy,
  cwd: cwdProp,
  disabled,
  onChangeCwd,
  sessionId
}: {
  busy: boolean
  cwd?: null | string
  disabled: boolean
  onChangeCwd?: (cwd: string, sessionId?: string) => Promise<void>
  sessionId?: null | string
}) {
  const { t } = useI18n()
  const view = useSessionView()
  const viewCwd = useStore(view.$cwd)
  const globalCwd = useStore($currentCwd)
  const projects = useStore($projectTree)
  const [open, setOpen] = useState(false)

  useEffect(() => {
    if (disabled) {
      setOpen(false)
    }
  }, [disabled])

  const effectiveCwd = (cwdProp || viewCwd || globalCwd || '').trim()

  const isHome = !effectiveCwd
  const projectName = isHome ? '' : projectNameForCwd(effectiveCwd)
  const activeProjectId = projectIdForCwd(effectiveCwd)
  const activeProject = activeProjectId ? projects.find(project => project.id === activeProjectId) : undefined
  const label = isHome ? t.sidebar.projects.home : projectName || pathLeaf(effectiveCwd)
  const fullPath = isHome ? t.sidebar.projects.home : displayPath(effectiveCwd)

  const pickableProjects = projects
    .filter(project => !project.isNoProject)
    .map(project => ({ cwd: projectRootCwd(project), project }))
    .filter(entry => Boolean(entry.cwd))

  const menuLabels = prefixDuplicateProjectNamesWithParentFolders(
    pickableProjects.slice(0, 8).map(({ cwd: projectCwd, project }) => ({
      cwd: projectCwd,
      id: project.id,
      label: project.label
    }))
  )

  const setMenuOpen = (next: boolean) => {
    setOpen(next)

    if (next && projects.length === 0) {
      void refreshProjectTree().finally(() => void scanAndRecordRepos())
    }

    if (!next) {
      releaseTypingFocus()
    }
  }

  const pickDirectory = async () => {
    if (!onChangeCwd) {
      return
    }

    const [dir] = await selectDesktopPaths({
      defaultPath: effectiveCwd || undefined,
      directories: true,
      multiple: false,
      title: t.rightSidebar.changeCwdTitle
    })

    if (dir) {
      await onChangeCwd(dir, sessionId ?? undefined)
    }
  }

  return (
    <DropdownMenu onOpenChange={setMenuOpen} open={open}>
      <Tip delayDuration={HOVERABLE_TIP_DELAY_MS} hoverable label={fullPath} side="top">
        <DropdownMenuTrigger asChild>
          <Button
            aria-label={`${t.shell.statusbar.toggleWorkspace}: ${label}`}
            className={PILL}
            data-testid="composer-project-pill"
            disabled={disabled}
            type="button"
            variant="ghost"
          >
            {isHome ? (
              <Codicon className="shrink-0 opacity-70" name="home" size="0.75rem" />
            ) : (
              <FolderOpen className="size-3 shrink-0 opacity-70" />
            )}
            <span className="truncate">{label}</span>
            <ChevronDown className="size-2.5 shrink-0 opacity-50" />
          </Button>
        </DropdownMenuTrigger>
      </Tip>
      <DropdownMenuContent align="start" className="w-64 p-1" side="top" sideOffset={8}>
        <DropdownMenuLabel className="truncate font-mono text-[0.6875rem] font-normal text-(--ui-text-tertiary)">
          {fullPath}
        </DropdownMenuLabel>
        <DropdownMenuSeparator />
        <DropdownMenuItem
          disabled={busy}
          onSelect={() => {
            if (!isHome) {
              requestStartHomeSession({ openTab: true })
            }
          }}
        >
          <Codicon className="shrink-0 opacity-70" name="home" size="0.875rem" />
          <span className="min-w-0 flex-1 truncate">{t.sidebar.projects.home}</span>
          {isHome && <Check className="size-3.5 shrink-0 opacity-80" />}
        </DropdownMenuItem>
        {onChangeCwd && pickableProjects.length > 0 && (
          <>
            {pickableProjects.slice(0, 8).map(({ cwd: projectCwd, project }) => {
              const isCurrent = !isHome && project.id === activeProjectId
              // A worktree or subfolder chat belongs to the project without
              // sitting at its root, so picking the project still moves it.
              const atProjectRoot = !isHome && isSamePath(projectCwd, effectiveCwd)

              return (
                <DropdownMenuItem
                  disabled={busy}
                  key={project.id}
                  onSelect={() => {
                    if (atProjectRoot) {
                      return
                    }

                    if (!project.isAuto) {
                      void setActiveProject(project.id).catch(() => undefined)
                    }

                    void onChangeCwd(projectCwd, sessionId ?? undefined)
                  }}
                >
                  <FolderOpen className="size-3.5 shrink-0 opacity-70" />
                  <span className="min-w-0 flex-1 truncate">{menuLabels.get(project.id) ?? project.label}</span>
                  {isCurrent && <Check className="size-3.5 shrink-0 opacity-80" />}
                </DropdownMenuItem>
              )
            })}
            <DropdownMenuSeparator />
          </>
        )}
        {onChangeCwd && (
          <DropdownMenuItem disabled={busy} onSelect={() => void pickDirectory()}>
            <FolderOpen className="size-3.5 shrink-0 opacity-70" />
            <span>{t.rightSidebar.changeCwdTitle}</span>
          </DropdownMenuItem>
        )}
        <DropdownMenuItem onSelect={() => openProjectCreate()}>
          <Plus className="size-3.5 shrink-0 opacity-70" />
          <span>{t.sidebar.projects.newButton}</span>
        </DropdownMenuItem>
        {activeProject && !activeProject.isAuto && (
          <>
            <DropdownMenuItem
              onSelect={() => openProjectRename({ id: activeProject.id, name: activeProject.label })}
            >
              <Pencil className="size-3.5 shrink-0 opacity-70" />
              <span>{t.sidebar.projects.menuRename}</span>
            </DropdownMenuItem>
            <DropdownMenuItem
              onSelect={() => openProjectAddFolder({ id: activeProject.id, name: activeProject.label })}
            >
              <FolderOpen className="size-3.5 shrink-0 opacity-70" />
              <span>{t.sidebar.projects.menuAddFolder}</span>
            </DropdownMenuItem>
          </>
        )}
        <DropdownMenuSeparator />
        <DropdownMenuItem disabled={isHome} onSelect={() => void copyFilePath(effectiveCwd)}>
          <span>{t.fileMenu.copyPath}</span>
        </DropdownMenuItem>
        <DropdownMenuItem disabled={isHome} onSelect={() => revealFileInTree(effectiveCwd)}>
          <span>{t.fileMenu.revealInSidebar}</span>
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

/** The agent a composer's approval pill describes and writes: the composer scope's owner (a
 *  tile's agent, or the main chat's owner when it is not the window's active agent), else
 *  `profile` on the active connection. A bare profile name would read whichever gateway's
 *  same-named agent was cached (#166589). */
export function useComposerApprovalOwner(profile?: null | string): ApprovalOwner {
  const scope = useComposerScope()
  const activeConnectionId = useActiveRouteConnectionId()
  const activeProfile = useStore($activeGatewayProfile)

  return scope.profile
    ? approvalOwnerOf(scope.connectionId, scope.profile, activeConnectionId, activeProfile)
    : approvalOwnerOf(null, profile, activeConnectionId, activeProfile)
}

/** The composer's read of its agent's approval mode, or null while unread: never read yet, or
 *  dropped because that agent's gateway went away. A safety indicator never shows a mode it has
 *  not read, so callers label null as Unknown rather than as Smart. */
export function useComposerApprovalMode(profile?: null | string): { mode: ApprovalMode | null; owner: ApprovalOwner } {
  const owner = useComposerApprovalOwner(profile)
  const modes = useStore($approvalModes)

  return { mode: approvalModeRead(modes, owner) ? approvalModeIn(modes, owner) : null, owner }
}

export function ComposerApprovalPill({
  disabled,
  profile,
  triggerLabel,
  warning = false
}: {
  disabled: boolean
  profile?: null | string
  triggerLabel?: string
  warning?: boolean
}) {
  const { t } = useI18n()
  const copy = t.shell.approvalMode
  const gatewayState = useStore($gatewayState)
  const { mode, owner } = useComposerApprovalMode(profile)
  const requestGateway = useApprovalOwnerRequester(owner)
  const [open, setOpen] = useState(false)

  useEffect(() => {
    if (disabled) {
      setOpen(false)
    }
  }, [disabled])

  const labels = useMemo<Record<ApprovalMode, string>>(
    () => ({ manual: copy.manual, smart: copy.smart, off: copy.off }),
    [copy.manual, copy.off, copy.smart]
  )

  const descriptions = useMemo<Record<ApprovalMode, string>>(
    () => ({
      manual: copy.manualDescription,
      smart: copy.smartDescription,
      off: copy.offDescription
    }),
    [copy.manualDescription, copy.offDescription, copy.smartDescription]
  )

  const setMenuOpen = (next: boolean) => {
    setOpen(next)

    if (!next) {
      releaseTypingFocus()
    }
  }

  const label = mode ? labels[mode] : copy.unread
  const title = `${copy.title}: ${label}`
  const shownLabel = triggerLabel ?? label

  return (
    <DropdownMenu onOpenChange={setMenuOpen} open={open}>
      <Tip delayDuration={HOVERABLE_TIP_DELAY_MS} hoverable label={title} side="top">
        <DropdownMenuTrigger asChild>
          <Button
            aria-label={warning ? shownLabel : title}
            className={cn(PILL, 'shrink-0', mode === 'off' && 'text-foreground', warning && 'portal-approvals-off')}
            data-testid="composer-approval-pill"
            data-warning={warning ? '' : undefined}
            disabled={disabled || gatewayState !== 'open'}
            type="button"
            variant="ghost"
          >
            {warning ? (
              <AlertTriangle className="size-3 shrink-0" />
            ) : mode === 'off' ? (
              <ShieldOff className="size-3 shrink-0" />
            ) : (
              <Shield className={cn('size-3 shrink-0', mode ? 'opacity-70' : 'opacity-40')} />
            )}
            <span>{shownLabel}</span>
            <ChevronDown className="size-2.5 shrink-0 opacity-50" />
          </Button>
        </DropdownMenuTrigger>
      </Tip>
      <DropdownMenuContent align="start" className="w-72 p-1" side="top" sideOffset={8}>
        <DropdownMenuLabel>{copy.title}</DropdownMenuLabel>
        {!mode && (
          <DropdownMenuLabel className="whitespace-normal font-normal text-(--ui-text-tertiary)">
            {copy.unreadDescription}
          </DropdownMenuLabel>
        )}
        <DropdownMenuSeparator />
        <DropdownMenuRadioGroup
          onValueChange={value => {
            void setApprovalModeForOwner(requestGateway, owner, value as ApprovalMode).catch(() => undefined)
          }}
          value={mode ?? ''}
        >
          {(['manual', 'smart', 'off'] as const).map(value => (
            <DropdownMenuRadioItem className="items-start gap-2" key={value} value={value}>
              <div className="min-w-0">
                <div className="font-medium text-foreground">{labels[value]}</div>
                <div className="text-[0.6875rem] leading-snug text-(--ui-text-tertiary)">{descriptions[value]}</div>
              </div>
            </DropdownMenuRadioItem>
          ))}
        </DropdownMenuRadioGroup>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
