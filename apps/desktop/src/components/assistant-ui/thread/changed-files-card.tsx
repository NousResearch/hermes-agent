import { useStore } from '@nanostores/react'
import { type FC, useMemo } from 'react'

import { useComposerScope } from '@/app/chat/composer/scope'
import { useSessionView } from '@/app/chat/session-view'
import { deriveChangedFiles } from '@/components/assistant-ui/thread/changed-files'
import { ShowInFolder } from '@/components/chat/show-in-folder'
import { WIDGET_SHELL_CLASS } from '@/components/chat/widget-shell'
import { DiffCount } from '@/components/ui/diff-count'
import { FadeScroll } from '@/components/ui/fade-scroll'
import { FileTypeIcon } from '@/components/ui/file-type-icon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { displayPath } from '@/lib/display-path'
import { cn } from '@/lib/utils'
import { useReplyAwaitingContinuation } from '@/store/paused-replies'
import { openReviewForPath, revealReview } from '@/store/review'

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
  // An interim message can settle while this session is still working.
  // Match the activity indicator, including in a background tile.
  const busy = useStore(view.$busy)
  // A reply paused for an automatic continuation is idle but not done: it reads
  // "Continuing…" (StoppedNotice), and the continuation may edit more files.
  const paused = useReplyAwaitingContinuation(useStore(view.$storedId), useStore(view.$runtimeId))
  const viewCwd = useStore(view.$cwd)
  const scopeCwd = view.kind === 'primary' ? null : viewCwd || null
  const composerScope = useComposerScope()
  const turnOptions = { baseCwd: viewCwd || null, turnFiles: files }

  if (busy || paused || files.length === 0) {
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
          onClick={() => revealReview(scopeCwd, composerScope.target, turnOptions)}
          type="button"
        >
          {copy.reviewChanges}
        </button>
      </div>
      <FadeScroll className="-mx-1.5 mt-1.5 flex flex-col overscroll-y-auto px-1.5" maxHeight={MAX_ROWS_HEIGHT}>
        {files.map(file => (
          <div className="row-hover flex shrink-0 items-center rounded-md pe-1.5" key={file.path}>
            <Tip label={displayPath(file.path)}>
              <button
                className="flex min-w-0 flex-1 items-center gap-2 px-1.5 py-1 text-left"
                onClick={() => void openReviewForPath(file.diskPath, scopeCwd, composerScope.target, turnOptions)}
                type="button"
              >
                <FileTypeIcon className="shrink-0 text-(--ui-text-tertiary)" path={file.path} size="0.875rem" />
                <span className="min-w-0 flex-1 truncate text-(--ui-text-secondary)">{file.name}</span>
                <DiffCount added={file.added} removed={file.removed} />
              </button>
            </Tip>
            <ShowInFolder className="size-5" path={file.diskPath} />
          </div>
        ))}
      </FadeScroll>
    </div>
  )
}