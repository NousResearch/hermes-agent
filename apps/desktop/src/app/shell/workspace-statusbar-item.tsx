import { useStore } from '@nanostores/react'
import { useCallback, useMemo } from 'react'

import { useChangeWorkspaceItem } from '@/app/shell/hooks/use-change-workspace'
import { useWorktreeHandoffItem } from '@/app/shell/hooks/use-worktree-handoff-item'
import type { StatusbarItem, StatusbarMenuItem } from '@/app/shell/statusbar-controls'
import { Codicon } from '@/components/ui/codicon'
import { useI18n } from '@/i18n'
import { displayPath, pathLeaf } from '@/lib/display-path'
import { FolderOpen } from '@/lib/icons'
import { isSamePath } from '@/lib/path-compare'
import { copyFilePath, revealFile } from '@/store/file-actions'
import { revealFileInTree } from '@/store/layout'
import {
  $projectTree,
  projectIdForCwd,
  projectNameForCwd,
  projectRootCwd,
  refreshProjectTree,
  requestStartHomeSession,
  scanAndRecordRepos,
  setActiveProject
} from '@/store/projects'
import { $gatewayState } from '@/store/session'

// Projects listed in the menu itself, in tree order; the rest sit under More projects.
const MAX_LISTED_PROJECTS = 8

interface WorkspaceStatusbarItemOptions {
  busy: boolean
  changeSessionCwd: (cwd: string, sessionId?: string) => Promise<void>
  currentCwd: string
  focusedOnOtherGateway: boolean
  focusedRuntimeId: null | string
  focusedWorkspaceRemote: boolean
  offerLocalReveal: boolean
  primaryFocused: boolean
}

function markSectionStart(items: readonly StatusbarMenuItem[]): StatusbarMenuItem[] {
  let marked = false

  return items.map(item => {
    if (!marked && !item.hidden) {
      marked = true

      return { ...item, separatorBefore: true }
    }

    return item
  })
}

/**
 * The live workspace/folder chip in Classic's status bar, Portal's bottom status
 * bar, and Portal's System popover. Stays visible as Home when the focused chat
 * has no folder so users can always pick a project/folder or start a detached
 * Home session from one menu.
 */
export function useWorkspaceStatusbarItem({
  busy,
  changeSessionCwd,
  currentCwd,
  focusedOnOtherGateway,
  focusedRuntimeId,
  focusedWorkspaceRemote,
  offerLocalReveal,
  primaryFocused
}: WorkspaceStatusbarItemOptions): StatusbarItem {
  const { t } = useI18n()
  const copy = t.shell.statusbar
  const fileMenu = t.fileMenu
  const homeLabel = t.sidebar.projects.home
  const projectTree = useStore($projectTree)

  const isHome = !currentCwd
  const projectName = isHome ? '' : projectNameForCwd(currentCwd)
  const activeProjectId = isHome ? null : projectIdForCwd(currentCwd)

  const targetId = primaryFocused ? undefined : focusedRuntimeId || null
  const canChangeWorkspace = targetId !== null && !focusedOnOtherGateway

  const changeWorkspaceItem = useChangeWorkspaceItem(changeSessionCwd, currentCwd, busy, {
    focusedOnOtherGateway,
    focusedRuntimeId,
    primaryFocused
  })

  const handoff = useWorktreeHandoffItem({
    busy,
    currentCwd,
    targetId,
    unavailable: focusedOnOtherGateway || focusedWorkspaceRemote
  })

  const refreshHandoff = handoff.refresh

  const pickableProjects = useMemo(
    () =>
      projectTree
        .filter(project => !project.isNoProject)
        .map(project => ({ cwd: projectRootCwd(project), project }))
        .filter(entry => Boolean(entry.cwd)),
    [projectTree]
  )

  const handleMenuOpenChange = useCallback(
    (open: boolean) => {
      if (open) {
        refreshHandoff()
      }

      if (open && $gatewayState.get() === 'open' && $projectTree.get().length === 0) {
        void refreshProjectTree().finally(() => void scanAndRecordRepos())
      }
    },
    [refreshHandoff]
  )

  return useMemo<StatusbarItem>(() => {
    const homeItem: StatusbarMenuItem = {
      checked: isHome,
      disabled: busy,
      icon: <Codicon name="home" size="0.875rem" />,
      id: 'workspace-home',
      label: homeLabel,
      onSelect: isHome ? undefined : () => requestStartHomeSession({ openTab: true })
    }

    const projectItem = ({ cwd: projectCwd, project }: (typeof pickableProjects)[number]): StatusbarMenuItem => {
      const isCurrent = !isHome && project.id === activeProjectId
      // A worktree or subfolder chat belongs to the project without
      // sitting at its root, so picking the project still moves it.
      const atProjectRoot = !isHome && isSamePath(projectCwd, currentCwd)

      return {
        checked: isCurrent,
        disabled: busy,
        icon: <FolderOpen className="size-3.5" />,
        id: `workspace-project:${project.id}`,
        label: project.label,
        onSelect: atProjectRoot
          ? undefined
          : () => {
              if (!project.isAuto) {
                void setActiveProject(project.id).catch(() => undefined)
              }

              void changeSessionCwd(projectCwd, targetId ?? undefined)
            },
        title: displayPath(projectCwd)
      }
    }

    // The chat's own project is always listed, with its checkmark, even past the first eight.
    const listed = pickableProjects.filter(
      ({ project }, index) => index < MAX_LISTED_PROJECTS || (!isHome && project.id === activeProjectId)
    )

    const more = pickableProjects.filter(entry => !listed.includes(entry))

    const projectItems: StatusbarMenuItem[] = canChangeWorkspace
      ? [
          ...listed.map(projectItem),
          ...(more.length
            ? [
                {
                  disabled: busy,
                  icon: <FolderOpen className="size-3.5" />,
                  id: 'workspace-more-projects',
                  label: copy.moreProjects,
                  submenu: more.map(projectItem)
                }
              ]
            : [])
        ]
      : []

    const pathActions: StatusbarMenuItem[] = isHome
      ? [changeWorkspaceItem]
      : [
          changeWorkspaceItem,
          handoff.item,
          {
            id: 'copy-workspace-path',
            label: fileMenu.copyPath,
            onSelect: () => void copyFilePath(currentCwd),
            title: displayPath(currentCwd)
          },
          // The OS file manager needs the local filesystem; a remote backend's
          // workspace is not on this computer, and a row tagged with another
          // gateway is never local either.
          ...(focusedWorkspaceRemote || !offerLocalReveal
            ? []
            : [
                {
                  id: 'reveal-workspace-finder',
                  label: fileMenu.revealFileManager,
                  onSelect: () => void revealFile(currentCwd),
                  title: displayPath(currentCwd)
                }
              ]),
          {
            id: 'reveal-workspace-sidebar',
            label: fileMenu.revealInSidebar,
            onSelect: () => revealFileInTree(currentCwd),
            title: displayPath(currentCwd)
          }
        ]

    return {
      icon: isHome ? <Codicon name="home" size="0.75rem" /> : <FolderOpen className="size-3" />,
      id: 'workspace-cwd',
      // Prefer the named project; fall back to the cwd leaf, or Home when folderless.
      label: isHome ? homeLabel : projectName || pathLeaf(currentCwd),
      menuItems: [homeItem, ...projectItems, ...markSectionStart(pathActions)],
      onMenuOpenChange: handleMenuOpenChange,
      title: isHome ? homeLabel : displayPath(currentCwd),
      toggleLabel: copy.toggleWorkspace,
      variant: 'menu'
    }
  }, [
    activeProjectId,
    busy,
    canChangeWorkspace,
    changeSessionCwd,
    changeWorkspaceItem,
    copy.moreProjects,
    copy.toggleWorkspace,
    currentCwd,
    fileMenu.copyPath,
    fileMenu.revealFileManager,
    fileMenu.revealInSidebar,
    focusedWorkspaceRemote,
    handleMenuOpenChange,
    handoff.item,
    homeLabel,
    isHome,
    offerLocalReveal,
    pickableProjects,
    projectName,
    targetId
  ])
}
