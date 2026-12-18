import { useAuiState } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import { type FC, useMemo } from 'react'

import { useComposerScope } from '@/app/chat/composer/scope'
import { useSessionView } from '@/app/chat/session-view'
import { deriveChangedFiles } from '@/components/assistant-ui/thread/changed-files'
import { WIDGET_SHELL_CLASS } from '@/components/chat/widget-shell'
import { DiffCount } from '@/components/ui/diff-count'
import { FadeScroll } from '@/components/ui/fade-scroll'
import { FileTypeIcon } from '@/components/ui/file-type-icon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { displayPath } from '@/lib/display-path'
import { cn } from '@/lib/utils'
import { openReviewForPath, pinReviewRange, revealCurrentChanges, revealReview } from '@/store/review'
import { $reviewTurnRecords, recordedTurnForMessage, runtimeGitOwner, turnPin } from '@/store/review-range'
import { $runtimeSessionOwnersVersion } from '@/store/session-runtime-owners'

/** Leave just a link on earlier replies, not another expanded list of files. The reply is found by the
 *  durable rows its turn recorded, in this chat on this machine, so the link survives the live reply
 *  becoming its stored rows, a remount, and a turn that settled while another chat was on screen. */
export const PastTurnReview: FC<{ messageId: string }> = ({ messageId }) => {
  const view = useSessionView()
  const target = useComposerScope().target
  const { t } = useI18n()
  const runtimeId = useStore(view.$runtimeId)
  const conversation = useStore(view.$transcriptStoredId)
  const cwd = useStore(view.$cwd)?.trim() || null
  const records = useStore($reviewTurnRecords)
  useStore($runtimeSessionOwnersVersion)
  const scope = { conversation, cwd, owner: runtimeGitOwner(runtimeId), runtimeId }
  // A primitive per transcript change: the streaming tail never re-renders the links above it.
  const turnId = useAuiState(
    s => recordedTurnForMessage(records, scope, s.thread.messages, messageId)?.turnId ?? null
  )
  const record = turnId ? records.find(candidate => candidate.id === turnId) : undefined
  const pin = record ? turnPin(record, records) : null

  if (!pin) {
    return null
  }

  return (
    <button
      className="mt-1.5 cursor-pointer text-xs text-(--ui-text-secondary) hover:text-(--ui-text-primary) hover:underline"
      data-slot="review-past-turn"
      onClick={() => {
        revealReview(view.kind === 'primary' ? null : cwd, target)
        pinReviewRange(pin)
      }}
      type="button"
    >
      {t.assistant.thread.reviewChanges}
    </button>
  )
}

// ~5 rows. A turn that rewrites twenty files should still read as one card in
// the transcript, not a wall the user has to scroll past to reach the composer.
const MAX_ROWS_HEIGHT = '9.375rem'

/**
 * Cursor-style "N files changed" summary closing out the newest assistant turn:
 * one row per file it edited with that file's +/-, and a Review action opening
 * the diff pane (⌘G). A row click opens that file's diff directly.
 *
 * Wears the shared `WIDGET_SHELL_CLASS` so it reads as the same panel as the
 * transcript's other inline widgets rather than inventing its own chrome.
 */
export const ChangedFilesCard: FC<{ parts: readonly unknown[] }> = ({ parts }) => {
  const { t } = useI18n()
  const copy = t.assistant.thread
  const files = useMemo(() => deriveChangedFiles(parts), [parts])
  // Review THIS surface's repo: a tile transcript pins the pane to the tile's
  // worktree; the primary passes null (follow the active session, as before).
  const view = useSessionView()
  const viewCwd = useStore(view.$cwd)
  const scopeCwd = view.kind === 'primary' ? null : viewCwd || null
  const composerScope = useComposerScope()

  if (files.length === 0) {
    return null
  }

  return (
    <div
      className={cn(WIDGET_SHELL_CLASS, 'mt-1.5 text-[length:var(--conversation-tool-font-size)]')}
      data-slot="aui_changed-files"
    >
      <div className="flex items-center gap-2">
        <span className="min-w-0 flex-1 truncate text-(--ui-text-primary)">{copy.filesChanged(files.length)}</span>
        <button
          className="shrink-0 cursor-pointer text-(--ui-text-tertiary) transition-colors hover:text-(--ui-text-primary)"
          onClick={() => revealCurrentChanges(scopeCwd, composerScope.target)}
          type="button"
        >
          {copy.reviewChanges}
        </button>
      </div>
      <FadeScroll className="-mx-1.5 mt-1.5 flex flex-col overscroll-y-auto px-1.5" maxHeight={MAX_ROWS_HEIGHT}>
        {files.map(file => (
          <Tip key={file.path} label={displayPath(file.path)}>
            <button
              className="row-hover flex shrink-0 items-center gap-2 rounded-md px-1.5 py-1 text-left"
              onClick={() => void openReviewForPath(file.path, scopeCwd, composerScope.target)}
              type="button"
            >
              <FileTypeIcon className="shrink-0 text-(--ui-text-tertiary)" path={file.path} size="0.875rem" />
              <span className="min-w-0 flex-1 truncate text-(--ui-text-secondary)">{file.name}</span>
              <DiffCount added={file.added} removed={file.removed} />
            </button>
          </Tip>
        ))}
      </FadeScroll>
    </div>
  )
}
