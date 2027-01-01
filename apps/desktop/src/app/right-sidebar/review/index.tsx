import { useStore } from '@nanostores/react'

import { FileDiffPanel } from '@/components/chat/diff-lines'
import { DiffSkeleton, TreeSkeleton } from '@/components/chat/skeletons'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import { DiffCount } from '@/components/ui/diff-count'
import { Tip } from '@/components/ui/tooltip'
import type { HermesReviewFile } from '@/global'
import { useDelayedTrue } from '@/hooks/use-delayed-true'
import { useI18n } from '@/i18n'
import { sessionTitle } from '@/lib/chat-runtime'
import { displayPath } from '@/lib/display-path'
import { cn } from '@/lib/utils'
import { $panesFlipped } from '@/store/layout'
import { notifyError } from '@/store/notifications'
import { $projectTree } from '@/store/project-tree'
import {
  $reviewDiff,
  $reviewDiffFromTurn,
  $reviewDiffLoading,
  $reviewDiffProblem,
  $reviewDiffStaged,
  $reviewFallbackMode,
  $reviewFiles,
  $reviewIsRepo,
  $reviewLoading,
  $reviewNewFolders,
  $reviewPinnedChatId,
  $reviewRevertTarget,
  $reviewScope,
  $reviewSelectedPath,
  $reviewTotal,
  $reviewTreeMode,
  cancelRevert,
  clearReviewSelection,
  closeReview,
  confirmRevert,
  refreshReview,
  requestRevert,
  selectReviewFile,
  stageReviewFile,
  toggleReviewTreeMode,
  unstageReviewFile
} from '@/store/review'
import { $cronSessions, $messagingSessions, $sessions, $unlistedSessionOwnerRows } from '@/store/session'
import { loadedSessionRow } from '@/store/session-states'
import { usePortalShell } from '@/store/shell-variant'

import { SidebarPanelLabel } from '../../shell/sidebar-label'
import { PaneEmptyState, RightSidebarSectionHeader } from '../index'

import { ReviewFileTree } from './file-tree'
import { hunkActionsFor } from './hunk-actions'
import { ReviewRepoBar } from './repo-bar'
import { ReviewScopeRow } from './scope-row'
import { ReviewShipBar } from './ship-bar'

// Compact header/diff action buttons — micro hit targets packed tight, matching
// the rest of the app's icon-action rows.
const ACTION_BTN = 'size-5'

/** Classic gives the selected diff a fixed share under the tree (its windowed rows have no height of
 *  their own, so a cap alone collapses it); the redesign's tool panel gives it the larger share. */
function useReviewDiffSize(): string {
  return usePortalShell() ? 'min-h-0 flex-[2]' : 'h-[55%] shrink-0'
}

function ReviewPaneHeader({
  canMutate,
  hasFiles,
  loading,
  showGitChrome
}: {
  canMutate: boolean
  hasFiles: boolean
  loading: boolean
  showGitChrome: boolean
}) {
  const { t } = useI18n()
  const c = t.statusStack.coding
  const treeMode = useStore($reviewTreeMode)

  return (
    <RightSidebarSectionHeader data-suppress-pane-reveal-side="">
      <div className="flex min-w-0 flex-1">
        {/* Pure self-naming label — redundant under a zone tab that already
            says "review", so the zone header hides it (styles.css). */}
        <SidebarPanelLabel data-pane-self-label="">{c.review}</SidebarPanelLabel>
      </div>
      <Tip label={treeMode === 'tree' ? c.viewAsList : c.viewAsTree}>
        <Button
          aria-label={treeMode === 'tree' ? c.viewAsList : c.viewAsTree}
          className={ACTION_BTN}
          disabled={!hasFiles}
          onClick={toggleReviewTreeMode}
          size="icon-xs"
          variant="ghost"
        >
          <Codicon name={treeMode === 'tree' ? 'list-flat' : 'list-tree'} size="0.8125rem" />
        </Button>
      </Tip>
      {showGitChrome && (
        <>
          <Tip label={c.stageAll}>
            <Button
              aria-label={c.stageAll}
              className={ACTION_BTN}
              disabled={!hasFiles || !canMutate}
              onClick={() => void stageReviewFile(null).catch(err => notifyError(err, c.stageAll))}
              size="icon-xs"
              variant="ghost"
            >
              <Codicon name="add" size="0.8125rem" />
            </Button>
          </Tip>
          <Tip label={c.revertAll}>
            <Button
              aria-label={c.revertAll}
              className={ACTION_BTN}
              disabled={!hasFiles || !canMutate}
              onClick={() => requestRevert(null)}
              size="icon-xs"
              variant="ghost"
            >
              <Codicon name="discard" size="0.8125rem" />
            </Button>
          </Tip>
          <Tip label={t.rightSidebar.refreshTree}>
            <Button
              aria-label={t.rightSidebar.refreshTree}
              className={ACTION_BTN}
              onClick={() => void refreshReview()}
              size="icon-xs"
              variant="ghost"
            >
              <Codicon name="refresh" size="0.8125rem" spinning={loading} />
            </Button>
          </Tip>
        </>
      )}
      <Button aria-label={c.close} className={ACTION_BTN} onClick={closeReview} size="icon-xs" variant="ghost">
        <Codicon name="close" size="0.8125rem" />
      </Button>
    </RightSidebarSectionHeader>
  )
}

function ReviewPaneBody({
  hasFiles,
  loading,
  showHeader,
  showTreeSkeleton
}: {
  hasFiles: boolean
  loading: boolean
  showHeader: boolean
  showTreeSkeleton: boolean
}) {
  const { t } = useI18n()
  const c = t.statusStack.coding

  if (!showHeader) {
    // Not a git repository and no turn-diff fallback → terse empty state without git tabs.
    return <PaneEmptyState label={c.notRepo} />
  }

  if (hasFiles) {
    return <ReviewFileTree />
  }

  if (showTreeSkeleton) {
    return <TreeSkeleton />
  }

  if (loading) {
    return <div className="min-h-0 flex-1" />
  }

  return <PaneEmptyState label={t.rightSidebar.noDiffs} />
}

function ReviewSelectedDiff({
  canMutate,
  diff,
  diffLoading,
  diffSize,
  selectedFile,
  showDiffSkeleton,
  showTurnDiffBadge
}: {
  canMutate: boolean
  diff: null | string
  diffLoading: boolean
  diffSize: string
  selectedFile: HermesReviewFile
  showDiffSkeleton: boolean
  showTurnDiffBadge: boolean
}) {
  const { t } = useI18n()
  const c = t.statusStack.coding
  const problem = useStore($reviewDiffProblem)
  const stagedSide = useStore($reviewDiffStaged)
  const showStaged = selectedFile.staged && (!selectedFile.unstaged || stagedSide)

  return (
    <div className={cn('flex flex-col border-t border-(--ui-stroke-secondary)', diffSize)} data-slot="review-diff">
      <div className="flex items-center gap-1 px-2.5 py-1.5" data-suppress-pane-reveal-side="">
        <span
          className="min-w-0 flex-1 truncate font-mono text-[0.66rem] text-(--ui-text-secondary)"
          title={displayPath(selectedFile.path)}
        >
          {displayPath(selectedFile.path)}
        </span>
        {showTurnDiffBadge && (
          <span
            className="shrink-0 rounded bg-(--ui-surface-muted) px-1.5 py-0.5 text-[0.6rem] text-(--ui-text-secondary)"
            data-slot="review-turn-diff-badge"
          >
            {c.turnDiffLabel}
          </span>
        )}
        {canMutate && selectedFile.staged && selectedFile.unstaged && (
          <Button
            aria-pressed={showStaged}
            className={cn(showStaged && 'bg-accent text-foreground')}
            onClick={() => void selectReviewFile(selectedFile, showStaged ? 'unstaged' : 'staged')}
            size="xs"
            variant="ghost"
          >
            {c.staged}
          </Button>
        )}
        <DiffCount added={selectedFile.added} className="text-[0.64rem] leading-4" removed={selectedFile.removed} />
        {canMutate && (
          <Tip label={showStaged ? c.unstage : c.stage}>
            <Button
              aria-label={showStaged ? c.unstage : c.stage}
              className={ACTION_BTN}
              onClick={() =>
                void (
                  showStaged ? unstageReviewFile(selectedFile.path) : stageReviewFile(selectedFile.path)
                ).catch(err => notifyError(err, c.stage))
              }
              size="icon-xs"
              variant="ghost"
            >
              <Codicon name={showStaged ? 'remove' : 'add'} size="0.8rem" />
            </Button>
          </Tip>
        )}
        <Button
          aria-label={c.close}
          className={ACTION_BTN}
          onClick={clearReviewSelection}
          size="icon-xs"
          variant="ghost"
        >
          <Codicon name="close" size="0.8rem" />
        </Button>
      </div>
      <div className="min-h-0 flex-1 overflow-auto px-1 pb-1">
        {diffLoading ? (
          showDiffSkeleton ? (
            <DiffSkeleton />
          ) : null
        ) : diff ? (
          <FileDiffPanel
            className="mx-0 mb-0 h-full max-h-none"
            diff={diff}
            path={selectedFile.path}
            renderHunkActions={hunkActionsFor(selectedFile, canMutate && !showTurnDiffBadge, showStaged)}
            virtualized
          />
        ) : problem ? (
          <div className="px-3 py-6 text-center text-[0.7rem] text-(--ui-text-secondary)" role="alert">
            <p className="font-medium">{t.rightSidebar.previewUnavailable}</p>
            <p className="mt-1 wrap-anywhere">{c.noDiffBecause[problem]}</p>
          </div>
        ) : (
          <div className="py-6 text-center text-[0.66rem] text-muted-foreground/60">{c.noDiff}</div>
        )}
      </div>
    </div>
  )
}

export function ReviewPane() {
  const { t } = useI18n()
  const c = t.statusStack.coding
  const panesFlipped = useStore($panesFlipped)
  const files = useStore($reviewFiles)
  const loading = useStore($reviewLoading)
  const isRepo = useStore($reviewIsRepo)
  const fallbackMode = useStore($reviewFallbackMode)
  const diffFromTurn = useStore($reviewDiffFromTurn)
  const selectedPath = useStore($reviewSelectedPath)
  const diff = useStore($reviewDiff)
  const diffLoading = useStore($reviewDiffLoading)
  const scope = useStore($reviewScope)
  const canMutate = isRepo && !fallbackMode && scope === 'uncommitted'

  const diffSize = useReviewDiffSize()
  const selectedFile = files.find(file => file.path === selectedPath)
  const hasFiles = files.length > 0
  const showGitChrome = loading || isRepo
  const showHeader = showGitChrome || fallbackMode
  const showTreeSkeleton = useDelayedTrue(loading && !hasFiles)
  const showDiffSkeleton = useDelayedTrue(diffLoading)

  return (
    <aside
      aria-label={c.review}
      className={cn(
        'before:pointer-events-none relative flex h-full w-full min-w-0 flex-col overflow-hidden border-(--ui-stroke-secondary) bg-(--ui-sidebar-surface-background) pt-(--titlebar-height) text-(--ui-text-tertiary)',
        panesFlipped
          ? 'border-r shadow-[inset_-0.0625rem_0_0_color-mix(in_srgb,white_18%,transparent)]'
          : 'border-l shadow-[inset_0.0625rem_0_0_color-mix(in_srgb,white_18%,transparent)]'
      )}
      data-slot="review-pane"
    >
      {showHeader && (
        <ReviewPaneHeader
          canMutate={canMutate}
          hasFiles={hasFiles}
          loading={loading}
          showGitChrome={showGitChrome}
        />
      )}

      {showHeader && <ReviewPinnedChat />}
      {showHeader && <ReviewRepoBar />}
      {showGitChrome && <ReviewScopeRow />}
      {canMutate && <ReviewTruncated />}

      <ReviewPaneBody
        hasFiles={hasFiles}
        loading={loading}
        showHeader={showHeader}
        showTreeSkeleton={showTreeSkeleton}
      />

      {selectedFile && (
        <ReviewSelectedDiff
          canMutate={canMutate}
          diff={diff}
          diffLoading={diffLoading}
          diffSize={diffSize}
          selectedFile={selectedFile}
          showDiffSkeleton={showDiffSkeleton}
          showTurnDiffBadge={diffFromTurn}
        />
      )}

      <ReviewShipBar />

      <ReviewRevertDialog />
    </aside>
  )
}

/** Says so when the list stops at the backend's cap: the bulk actions reach the rest too. */
function ReviewTruncated() {
  const { t } = useI18n()
  const shown = useStore($reviewFiles).length
  const total = useStore($reviewTotal)

  if (shown === 0 || total <= shown) {
    return null
  }

  return (
    <div className="px-3 pb-1.5 text-[0.7rem] text-(--ui-text-secondary)" data-slot="review-truncated">
      {t.statusStack.coding.listTruncated(shown, total)}
    </div>
  )
}

function ReviewRevertDialog() {
  const { t } = useI18n()
  const c = t.statusStack.coding
  const total = useStore($reviewTotal)
  const newFolders = useStore($reviewNewFolders)
  const revertTarget = useStore($reviewRevertTarget)
  // `{ path: null }` → revert all; `{ path: '…' }` → revert one file, or with `hunk` one change of it.
  const revertingAll = revertTarget?.path == null
  // git reports a wholly new folder as one row, with a trailing slash.
  const revertOneConfirm = revertTarget?.hunk
    ? c.revertHunkConfirm
    : revertTarget?.path?.endsWith('/')
      ? c.revertFolderConfirm
      : c.revertConfirm

  const label = revertingAll ? c.revertAll : revertTarget?.hunk ? c.revertHunk : c.revert

  return (
    <ConfirmDialog
      confirmLabel={label}
      description={
        <>
          {revertingAll ? c.revertAllConfirm : revertOneConfirm}
          {revertingAll && (
            <span className="mt-2 block text-(--ui-text-secondary)">{c.revertAllCount(total, newFolders)}</span>
          )}
          {!revertingAll && revertTarget?.path && (
            <span
              className="mt-2 block truncate font-mono text-[0.7rem] text-(--ui-text-secondary)"
              title={displayPath(revertTarget.path)}
            >
              {displayPath(revertTarget.path)}
            </span>
          )}
        </>
      }
      destructive
      // confirmRevert closes the dialog itself, then reverts in the
      // background — so the failure lands in a toast, not inline.
      dismissOnConfirm
      onClose={cancelRevert}
      onConfirm={() => confirmRevert().catch(err => void notifyError(err, c.revert))}
      open={revertTarget !== undefined}
      title={label}
    />
  )
}

/** Names the chat this Review belongs to while another chat is focused: the pane keeps its chat's
 *  repo (it never jumps to the focused one), so the label says whose diff is on screen. */
function ReviewPinnedChat() {
  const { t } = useI18n()
  const pinned = useStore($reviewPinnedChatId)
  const title = useLoadedSessionTitle(pinned)

  if (!pinned) {
    return null
  }

  const label = title ? t.statusStack.coding.pinnedTo(title) : t.statusStack.coding.pinnedToOtherChat

  return (
    <div
      className="flex min-w-0 items-center gap-1.5 px-3 pb-1.5 text-[0.7rem] text-(--ui-text-tertiary)"
      data-slot="review-pinned-chat"
      data-suppress-pane-reveal-side=""
    >
      <Codicon aria-hidden name="pinned" size="0.75rem" />
      <span className="min-w-0 truncate" title={label}>
        {label}
      </span>
    </div>
  )
}

/** A chat's title from every slice the sidebar has loaded (recents, cron, messaging, unlisted rows,
 *  and the project tree, where an older tile's row often lives), re-read when any of them lands. */
function useLoadedSessionTitle(storedSessionId: null | string): null | string {
  useStore($sessions)
  useStore($cronSessions)
  useStore($messagingSessions)
  useStore($unlistedSessionOwnerRows)
  useStore($projectTree)

  const row = storedSessionId ? loadedSessionRow(storedSessionId) : undefined

  return row ? sessionTitle(row) : null
}