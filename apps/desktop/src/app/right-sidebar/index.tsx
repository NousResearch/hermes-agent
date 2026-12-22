import { useStore } from '@nanostores/react'
import { type ComponentProps, useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { TreeSkeleton } from '@/components/chat/skeletons'
import { ErrorBoundary } from '@/components/error-boundary'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useDelayedTrue } from '@/hooks/use-delayed-true'
import { useResizeObserver } from '@/hooks/use-resize-observer'
import { useI18n } from '@/i18n'
import type { DesktopFsSessionScope } from '@/lib/desktop-fs'
import { displayPath } from '@/lib/display-path'
import { normalizeOrLocalPreviewTarget } from '@/lib/local-preview'
import { middleEllipsis } from '@/lib/middle-ellipsis'
import { useStoresSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import { refreshRepoStatus, registerRepoStatusCwd } from '@/store/coding-status'
import { $focusedAgentOwner } from '@/store/focused-agent'
import { $panesFlipped } from '@/store/layout'
import { notifyError } from '@/store/notifications'
import { openPreview } from '@/store/preview'
import { $projectTree, allProjectTreeSessions } from '@/store/project-tree'
import { openFolderAsProject } from '@/store/projects'
import {
  $cronSessions,
  $messagingSessions,
  $sessionOwnerHintsVersion,
  $sessions,
  $unlistedSessionOwnerRows,
  getSessionOwnerHints,
  ownerLookupSessionRows,
  sessionMatchesStoredId
} from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $focusedWorkspaceCwd } from '@/store/session-states'
import { usePortalShell } from '@/store/shell-variant'

import { SidebarPanelLabel } from '../shell/sidebar-label'

import { ProjectTree } from './files/tree'
import { useProjectTree } from './files/use-project-tree'

interface RightSidebarPaneProps {
  onActivateFile: (path: string) => void
  onActivateFolder: (path: string) => void
}

/** Whose filesystem the pane shows: the focused chat's owner, as one frozen scope for the tree,
 *  the preview and the row menu. A chat its window's backend lists without a connection tag (the
 *  primary pool) has no connection-qualified owner: it is that backend's, so its scope names only
 *  the session. Anything else unresolved (an owner hint still on its way, an ambiguous id) is null,
 *  and the pane waits instead of reading this window's disk in the owner's place. */
function useFilesPaneScope(): DesktopFsSessionScope | null {
  const owner = useStore($focusedAgentOwner)
  const sessionId = useStore($focusedStoredSessionId)

  const primaryPool = useStoresSelector(
    [$sessions, $cronSessions, $messagingSessions, $unlistedSessionOwnerRows, $projectTree, $sessionOwnerHintsVersion],
    () => !owner && Boolean(sessionId) && listedOnlyByPrimaryPool(sessionId ?? '')
  )

  const connectionId = owner?.connectionId
  const profile = owner?.profile

  return useMemo(() => {
    if (connectionId !== undefined && profile !== undefined) {
      return Object.freeze({ owner: { connectionId, profile }, sessionId })
    }

    return primaryPool ? Object.freeze({ sessionId }) : null
  }, [connectionId, primaryPool, profile, sessionId])
}

function listedOnlyByPrimaryPool(sessionId: string): boolean {
  // The same rows `$focusedWorkspaceCwd` resolves the folder from, project-tree rows included.
  const rows = [...ownerLookupSessionRows(), ...allProjectTreeSessions()].filter(row =>
    sessionMatchesStoredId(row, sessionId)
  )

  return (
    getSessionOwnerHints(sessionId).length === 0 && rows.length > 0 && rows.every(row => !row.connection_id?.trim())
  )
}

export function RightSidebarPane({ onActivateFile, onActivateFolder }: RightSidebarPaneProps) {
  const { t } = useI18n()
  const r = t.rightSidebar
  const panesFlipped = useStore($panesFlipped)
  const targetCwd = useStore($focusedWorkspaceCwd)
  const hasWorkspace = Boolean(targetCwd)
  const scope = useFilesPaneScope()

  const {
    collapseAll,
    collapseNonce,
    data,
    effectiveCwd,
    loadChildren,
    openState,
    refreshRoot,
    rootError,
    rootLoading,
    setNodeOpen,
    setShowIgnored,
    showIgnored
  } = useProjectTree(hasWorkspace ? targetCwd : '', scope)

  useEffect(() => {
    const activeCwd = effectiveCwd || (hasWorkspace ? targetCwd : '')

    if (!activeCwd) {
      return
    }

    return registerRepoStatusCwd(activeCwd)
  }, [effectiveCwd, hasWorkspace, targetCwd])

  const handleRefresh = useCallback(() => {
    void refreshRoot()
    const activeCwd = effectiveCwd || (hasWorkspace ? targetCwd : '')

    if (activeCwd) {
      void refreshRepoStatus(activeCwd)
    }
  }, [effectiveCwd, hasWorkspace, refreshRoot, targetCwd])

  const cwdName =
    effectiveCwd
      .split(/[\\/]+/)
      .filter(Boolean)
      .pop() ?? effectiveCwd

  const canCollapse = Object.values(openState).some(Boolean)

  const previewFile = async (path: string) => {
    try {
      const preview = scope && (await normalizeOrLocalPreviewTarget(path, effectiveCwd || undefined, scope))

      if (!preview) {
        throw new Error(r.couldNotPreview(path))
      }

      openPreview(preview)
    } catch (error) {
      notifyError(error, r.previewUnavailable)
    }
  }

  return (
    <aside
      aria-label={r.aria}
      className={cn(
        'before:pointer-events-none relative flex h-full w-full min-w-0 flex-col overflow-hidden border-(--ui-stroke-secondary) bg-(--ui-sidebar-surface-background) pt-(--titlebar-height) text-(--ui-text-tertiary)',
        panesFlipped
          ? 'border-r shadow-[inset_-0.0625rem_0_0_color-mix(in_srgb,white_18%,transparent)]'
          : 'border-l shadow-[inset_0.0625rem_0_0_color-mix(in_srgb,white_18%,transparent)]'
      )}
      data-slot="files-pane"
    >
      <FilesystemTab
        canCollapse={canCollapse}
        collapseNonce={collapseNonce}
        cwd={effectiveCwd}
        cwdName={cwdName}
        data={data}
        error={rootError}
        hasWorkspace={hasWorkspace}
        loading={rootLoading}
        onActivateFile={onActivateFile}
        onActivateFolder={onActivateFolder}
        onCollapseAll={collapseAll}
        onLoadChildren={loadChildren}
        onNodeOpenChange={setNodeOpen}
        onPreviewFile={previewFile}
        onRefresh={handleRefresh}
        onToggleShowIgnored={() => setShowIgnored(!showIgnored)}
        openState={openState}
        scope={scope}
        showIgnored={showIgnored}
      />
    </aside>
  )
}

interface FilesystemTabProps extends FileTreeBodyProps {
  canCollapse: boolean
  cwdName: string
  hasWorkspace: boolean
  onCollapseAll: () => void
  onRefresh: () => void
  onToggleShowIgnored: () => void
  showIgnored: boolean
}

// Sidebar palette + hover-reveal: header actions stay reachable while moving
// from the project label to the action buttons.
const HEADER_ACTION_CLASS =
  'text-sidebar-foreground/70 hover:bg-sidebar-accent! hover:text-sidebar-accent-foreground! focus-visible:bg-sidebar-accent! focus-visible:text-sidebar-accent-foreground! focus-visible:ring-sidebar-ring'

const HEADER_ACTION_LABEL_REVEAL = `${HEADER_ACTION_CLASS} pointer-events-none opacity-0 transition-opacity focus-visible:pointer-events-auto focus-visible:opacity-100 group-focus-within/project-header:pointer-events-auto group-focus-within/project-header:opacity-100 group-hover/project-header:pointer-events-auto group-hover/project-header:opacity-100`

function FilesystemTab({
  canCollapse,
  collapseNonce,
  cwd,
  cwdName,
  data,
  error,
  hasWorkspace,
  loading,
  onActivateFile,
  onActivateFolder,
  onCollapseAll,
  onLoadChildren,
  onNodeOpenChange,
  onPreviewFile,
  onRefresh,
  onToggleShowIgnored,
  openState,
  scope,
  showIgnored
}: FilesystemTabProps) {
  const { t } = useI18n()
  const r = t.rightSidebar
  const portal = usePortalShell()

  // No working directory (a bare/detached chat) → no tree, but keep a way back
  // into a folder (#53004): the projects paradigm removed the old folder picker,
  // which stranded global sessions on a dead-end "No project open" pane. The
  // affordance is the project-shaped one — ⌘O's open-folder-as-project flow,
  // which upserts/enters the project and anchors a fresh session at the picked
  // folder — entirely decoupled from $currentCwd.
  if (!hasWorkspace) {
    return (
      <div className="flex min-h-0 flex-1 flex-col items-center justify-center gap-2 px-4 text-center">
        <SidebarPanelLabel className="pl-0 text-(--ui-text-quaternary)">{r.noProjectOpen}</SidebarPanelLabel>
        <Button className="h-7 gap-1.5 text-xs" onClick={() => void openFolderAsProject()} size="sm" variant="outline">
          <Codicon name="folder-opened" size="0.8125rem" />
          {r.openFolder}
        </Button>
      </div>
    )
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <RightSidebarSectionHeader>
        <div className="flex min-w-0 flex-1 flex-col" data-slot="pane-title">
          <SidebarPanelLabel title={cwd}>{cwdName}</SidebarPanelLabel>
          {portal && <PanePath path={cwd} />}
        </div>
        <Tip label={showIgnored ? r.hideIgnored : r.showIgnored}>
          <Button
            aria-label={showIgnored ? r.hideIgnored : r.showIgnored}
            aria-pressed={showIgnored}
            // Stays visible while active: the tree is showing more than the
            // repo does, and that has to be legible without hovering.
            className={showIgnored ? HEADER_ACTION_CLASS : HEADER_ACTION_LABEL_REVEAL}
            onClick={onToggleShowIgnored}
            size="icon-xs"
            variant="ghost"
          >
            <Codicon name={showIgnored ? 'eye' : 'eye-closed'} size="0.8125rem" />
          </Button>
        </Tip>
        <Tip label={r.refreshTree}>
          <Button
            aria-label={r.refreshTree}
            className={HEADER_ACTION_LABEL_REVEAL}
            disabled={loading}
            onClick={onRefresh}
            size="icon-xs"
            variant="ghost"
          >
            <Codicon name="refresh" size="0.8125rem" spinning={loading} />
          </Button>
        </Tip>
        <Tip label={r.collapseAll}>
          <Button
            aria-label={r.collapseAll}
            className={cn(HEADER_ACTION_CLASS, !canCollapse && 'pointer-events-none opacity-0')}
            disabled={!canCollapse}
            onClick={onCollapseAll}
            size="icon-xs"
            variant="ghost"
          >
            {/* #55358: `collapse-all` draws two offset rounded squares — at
                13px its top edge reads as an asymmetric hamburger line.
                `three-bars` is the symmetric three-line glyph from the same
                codicon vocabulary, matching the eye/refresh siblings. */}
            <Codicon name="three-bars" size="0.8125rem" />
          </Button>
        </Tip>
      </RightSidebarSectionHeader>
      <FileTreeBody
        collapseNonce={collapseNonce}
        cwd={cwd}
        data={data}
        error={error}
        loading={loading}
        onActivateFile={onActivateFile}
        onActivateFolder={onActivateFolder}
        onLoadChildren={onLoadChildren}
        onNodeOpenChange={onNodeOpenChange}
        onPreviewFile={onPreviewFile}
        onRetry={onRefresh}
        openState={openState}
        scope={scope}
      />
    </div>
  )
}

/** The pane's full path under its title, home collapsed to `~`: one line that gives way in the
 *  middle, so the leaf (the folder you are in) stays readable and nothing gaps between the ends. */
function PanePath({ path }: { path: string }) {
  const shown = displayPath(path)
  const ref = useRef<HTMLSpanElement>(null)
  const [text, setText] = useState(shown)

  const fit = useCallback(
    (entries: readonly ResizeObserverEntry[]) => {
      const element = ref.current
      const width = entries[0]?.contentRect.width ?? element?.clientWidth ?? 0

      if (!element || !width) {
        return
      }

      const style = getComputedStyle(element)
      const context = textMeasure()
      context.font = style.font
      context.letterSpacing = style.letterSpacing
      setText(middleEllipsis(shown, width, value => context.measureText(value).width))
    },
    [shown]
  )

  useResizeObserver(fit, ref)

  return (
    <span className="block min-w-0 overflow-hidden whitespace-nowrap" data-slot="pane-subtitle" ref={ref} title={path}>
      {text}
    </span>
  )
}

let measureContext: CanvasRenderingContext2D | null = null

const textMeasure = () => (measureContext ??= document.createElement('canvas').getContext('2d')!)

export function RightSidebarSectionHeader({ children, className, ...props }: ComponentProps<'div'>) {
  return (
    <div
      className={cn('group/project-header flex h-7 shrink-0 items-center px-2.5', className)}
      data-slot="pane-section-header"
      {...props}
    >
      {children}
    </div>
  )
}

interface FileTreeBodyProps {
  collapseNonce: number
  cwd: string
  data: ReturnType<typeof useProjectTree>['data']
  error: string | null
  loading: boolean
  onActivateFile: (path: string) => void
  onActivateFolder: (path: string) => void
  onLoadChildren: (id: string) => void | Promise<void>
  onNodeOpenChange: (id: string, open: boolean) => void
  onPreviewFile?: (path: string) => void
  /** Force-reload the root. The hook also auto-retries while errored, so this
   *  is the impatient-user path. */
  onRetry?: () => void
  openState: ReturnType<typeof useProjectTree>['openState']
  /** Whose filesystem the rows are on; null while unresolved. */
  scope: DesktopFsSessionScope | null
}

function FileTreeBody({
  collapseNonce,
  cwd,
  data,
  error,
  loading,
  onActivateFile,
  onActivateFolder,
  onLoadChildren,
  onNodeOpenChange,
  onPreviewFile,
  onRetry,
  openState,
  scope
}: FileTreeBodyProps) {
  const { t } = useI18n()
  const r = t.rightSidebar
  // Stay blank for a beat, then skeleton — so a fast project switch doesn't
  // flash a jarring loading state.
  const showSkeleton = useDelayedTrue(loading && data.length === 0)

  if (!cwd) {
    return <EmptyState body={r.noProjectBody} title={r.noProjectTitle} />
  }

  if (error) {
    return (
      <div className="flex min-h-0 flex-1 flex-col items-center justify-center gap-2 px-4 text-center">
        <EmptyState body={r.unreadableBody(error)} title={r.unreadableTitle} />
        {onRetry && (
          <button
            className="text-[0.68rem] font-medium text-muted-foreground transition hover:text-foreground"
            onClick={onRetry}
            type="button"
          >
            {r.tryAgain}
          </button>
        )}
      </div>
    )
  }

  if ((loading && data.length === 0) || !scope) {
    return showSkeleton ? <FileTreeLoadingState /> : <div className="min-h-0 flex-1" />
  }

  if (data.length === 0) {
    return <EmptyState body={r.emptyBody} title={r.emptyTitle} />
  }

  return (
    <ErrorBoundary
      fallback={({ reset }) => (
        <div className="flex min-h-0 flex-1 flex-col items-center justify-center gap-2 px-4 text-center">
          <EmptyState body={r.treeErrorBody} title={r.treeErrorTitle} />
          <button
            className="text-[0.68rem] font-medium text-muted-foreground transition hover:text-foreground"
            onClick={reset}
            type="button"
          >
            {r.tryAgain}
          </button>
        </div>
      )}
      key={cwd}
      label="file-tree"
    >
      <ProjectTree
        collapseNonce={collapseNonce}
        cwd={cwd}
        data={data}
        onActivateFile={onActivateFile}
        onActivateFolder={onActivateFolder}
        onLoadChildren={onLoadChildren}
        onNodeOpenChange={onNodeOpenChange}
        onPreviewFile={onPreviewFile}
        openState={openState}
        scope={scope}
      />
    </ErrorBoundary>
  )
}

function FileTreeLoadingState() {
  const { t } = useI18n()

  return (
    <div aria-label={t.rightSidebar.loadingTree} className="min-h-0 flex-1" role="status">
      <TreeSkeleton />
    </div>
  )
}

// Terse pane empty state ("No files" / "No diffs"): the panel label itself —
// same uppercase/tracking + dither dot — just muted instead of theme-primary,
// centered. Shared by the file tree and review panes so both read identically.
export function PaneEmptyState({ label }: { label: string }) {
  return (
    <div className="flex min-h-0 flex-1 items-center justify-center px-4">
      <SidebarPanelLabel className="pl-0 text-(--ui-text-quaternary)">{label}</SidebarPanelLabel>
    </div>
  )
}

// Richer empty/error state (title + body) for the file tree's read failures.
export function EmptyState({ body, title }: { body: string; title?: string }) {
  return (
    <div className="flex min-h-0 flex-1 flex-col items-center justify-center gap-1 px-4 text-center">
      {title && (
        <div className="text-[0.7rem] font-semibold uppercase tracking-[0.07em] text-muted-foreground/75">{title}</div>
      )}
      <div className="text-[0.68rem] leading-relaxed text-muted-foreground/65">{body}</div>
    </div>
  )
}
