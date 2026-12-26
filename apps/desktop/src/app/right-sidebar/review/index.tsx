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
  $reviewDiffFailed,
  $reviewDiffLoading,
  $reviewDiffWhitespaceHidden,
  $reviewFiles,
  $reviewIgnoreWhitespace,
  $reviewIsRepo,
  $reviewLoading,
  $reviewPinnedChatId,
  $reviewRevertTarget,
  $reviewScope,
  $reviewSelectedPath,
  $reviewTreeMode,
  $reviewWhitespaceRevealed,
  cancelRevert,
  clearReviewSelection,
  closeReview,
  confirmRevert,
  refreshReview,
  requestRevert,
  setReviewWhitespaceRevealed,
  stageReviewFile,
  toggleReviewIgnoreWhitespace,
  toggleReviewTreeMode,
  unstageReviewFile
} from '@/store/review'
import { $cronSessions, $messagingSessions, $sessions, $unlistedSessionOwnerRows } from '@/store/session'
import { loadedSessionRow } from '@/store/session-states'
import { usePortalShell } from '@/store/shell-variant'

import { SidebarPanelLabel } from '../../shell/sidebar-label'
import { PaneEmptyState, RightSidebarSectionHeader } from '../index'

import { ReviewFileTree } from './file-tree'
import { ReviewScopeRow } from './scope-row'
import { ReviewShipBar } from './ship-bar'

// Compact header/diff action buttons — micro hit targets packed tight, matching
// the rest of the app's icon-action rows.
const ACTION_BTN = 'size-5'

/** Classic caps the selected diff under the tree, as on main; the redesign's tool panel gives it
 *  the larger share. */
function useReviewDiffSize(): string {
  return usePortalShell() ? 'min-h-0 flex-[2]' : 'max-h-[55%] shrink-0'
}

export function ReviewPane() {
  const { t } = useI18n()
  const c = t.statusStack.coding
  const panesFlipped = useStore($panesFlipped)
  const files = useStore($reviewFiles)
  const loading = useStore($reviewLoading)
  const isRepo = useStore($reviewIsRepo)
  const selectedPath = useStore($reviewSelectedPath)
  const revertTarget = useStore($reviewRevertTarget)
  const treeMode = useStore($reviewTreeMode)
  const ignoreWhitespace = useStore($reviewIgnoreWhitespace)
  const scope = useStore($reviewScope)
  // Stage / unstage / revert and the ship bar act on the working tree, so they
  // only apply to the uncommitted scope; branch / last-turn are read-only.
  const isUncommitted = scope === 'uncommitted'

  const selectedFile = files.find(file => file.path === selectedPath)
  const hasFiles = files.length > 0
  // A repo (or a load that may reveal one) gets the header + scope chrome.
  const showChrome = loading || isRepo
  // `{ path: null }` → revert all; `{ path: '…' }` → revert one file.
  const revertingAll = revertTarget?.path == null
  // Delay the skeletons so fast loads (most project switches) just blank → content
  // instead of flashing a jarring loading state.
  const showTreeSkeleton = useDelayedTrue(loading && !hasFiles)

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
      {showChrome && (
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
          <Tip label={ignoreWhitespace ? c.showWhitespace : c.hideWhitespace}>
            <Button
              aria-label={ignoreWhitespace ? c.showWhitespace : c.hideWhitespace}
              aria-pressed={ignoreWhitespace}
              className={cn(
                ACTION_BTN,
                ignoreWhitespace && 'bg-(--ui-control-active-background) text-(--ui-text-primary)'
              )}
              data-slot="review-ignore-whitespace"
              onClick={toggleReviewIgnoreWhitespace}
              size="icon-xs"
              variant="ghost"
            >
              <Codicon name="whitespace" size="0.8125rem" />
            </Button>
          </Tip>
          <Tip label={c.stageAll}>
            <Button
              aria-label={c.stageAll}
              className={ACTION_BTN}
              disabled={!hasFiles || !isUncommitted}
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
              disabled={!hasFiles || !isUncommitted}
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
          <Button aria-label={c.close} className={ACTION_BTN} onClick={closeReview} size="icon-xs" variant="ghost">
            <Codicon name="close" size="0.8125rem" />
          </Button>
        </RightSidebarSectionHeader>
      )}

      {showChrome && (
        <>
          <ReviewPinnedChat />
          <ReviewScopeRow />
        </>
      )}

      {showChrome ? (
        hasFiles ? (
          <ReviewFileTree />
        ) : showTreeSkeleton ? (
          <TreeSkeleton />
        ) : loading ? (
          <div className="min-h-0 flex-1" />
        ) : (
          <PaneEmptyState label={t.rightSidebar.noDiffs} />
        )
      ) : (
        // No repo at all → same terse empty state, just without the chrome.
        <PaneEmptyState label={t.rightSidebar.noDiffs} />
      )}

      {/* Selected file's diff — reuses the shiki-highlighted FileDiffPanel. */}
      {selectedFile && <ReviewFileDiff file={selectedFile} isUncommitted={isUncommitted} />}

      <ReviewShipBar />

      <ConfirmDialog
        confirmLabel={revertingAll ? c.revertAll : c.revert}
        description={
          <>
            {revertingAll ? c.revertAllConfirm : c.revertConfirm}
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
        title={revertingAll ? c.revertAll : c.revert}
      />
    </aside>
  )
}

/** The selected file's diff under the tree: header (path, whitespace mode, raw counts, stage) and
 *  the highlighted diff body. */
function ReviewFileDiff({ file, isUncommitted }: { file: HermesReviewFile; isUncommitted: boolean }) {
  const { t } = useI18n()
  const c = t.statusStack.coding
  const diff = useStore($reviewDiff)
  const diffLoading = useStore($reviewDiffLoading)
  const diffFailed = useStore($reviewDiffFailed)
  const ignoreWhitespace = useStore($reviewIgnoreWhitespace)
  const diffWhitespaceHidden = useStore($reviewDiffWhitespaceHidden)
  const diffSize = useReviewDiffSize()
  const showDiffSkeleton = useDelayedTrue(diffLoading)

  return (
    <div className={cn('flex flex-col border-t border-(--ui-stroke-secondary)', diffSize)} data-slot="review-diff">
      <div className="flex items-center gap-1 px-2.5 py-1.5" data-suppress-pane-reveal-side="">
        <span
          className="min-w-0 flex-1 truncate font-mono text-[0.66rem] text-(--ui-text-secondary)"
          title={displayPath(file.path)}
        >
          {displayPath(file.path)}
        </span>
        <DiffCount added={file.added} className="text-[0.64rem] leading-4" removed={file.removed} />
        {isUncommitted && (
          <Tip label={file.staged ? c.unstage : c.stage}>
            <Button
              aria-label={file.staged ? c.unstage : c.stage}
              className={ACTION_BTN}
              onClick={() =>
                void (file.staged ? unstageReviewFile(file.path) : stageReviewFile(file.path)).catch(err =>
                  notifyError(err, c.stage)
                )
              }
              size="icon-xs"
              variant="ghost"
            >
              <Codicon name={file.staged ? 'remove' : 'add'} size="0.8rem" />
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
      {ignoreWhitespace && !diffFailed && (
        <div className="flex min-w-0 px-2.5 pb-1">
          <ReviewWhitespaceChip path={file.path} />
        </div>
      )}
      <div className="min-h-0 flex-1 overflow-auto px-1 pb-1">
        {diffLoading ? (
          showDiffSkeleton ? (
            <DiffSkeleton />
          ) : null
        ) : diffFailed ? (
          <div className="px-2 py-6 text-center text-xs" role="alert">
            {c.diffLoadFailed}
          </div>
        ) : diff ? (
          <FileDiffPanel className="mx-0 mb-0 h-full max-h-none" diff={diff} path={file.path} virtualized />
        ) : (
          <div className="py-6 text-center text-[0.66rem] text-muted-foreground/60" data-slot="review-diff-empty">
            {diffWhitespaceHidden ? c.onlyWhitespace : c.noDiff}
          </div>
        )}
      </div>
    </div>
  )
}

/** While whitespace is hidden pane-wide: says which mode the selected file's diff is in, and is the
 *  per-file switch (show this file raw / hide its whitespace again). The +/- counts above it are
 *  always the raw ones. */
function ReviewWhitespaceChip({ path }: { path: string }) {
  const pending = useStore($reviewDiffLoading)
  const { t } = useI18n()
  const c = t.statusStack.coding
  const revealed = useStore($reviewWhitespaceRevealed).has(path)
  const label = revealed ? c.concealWhitespace : c.revealWhitespace

  return (
    <Tip label={label}>
      <button
        aria-busy={pending}
        aria-disabled={pending}
        aria-label={label}
        className="min-w-0 truncate rounded-sm border border-(--ui-stroke-secondary) px-1 text-[0.6rem] leading-4 text-(--ui-text-tertiary) hover:text-(--ui-text-secondary)"
        data-slot="review-whitespace-chip"
        data-state={revealed ? 'shown' : 'hidden'}
        onClick={() => {
          if (!pending) {
            setReviewWhitespaceRevealed(path, !revealed)
          }
        }}
        type="button"
      >
        {revealed ? c.whitespaceShown : c.whitespaceHidden}
      </button>
    </Tip>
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
