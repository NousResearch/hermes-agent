import { useStore } from '@nanostores/react'
import { type FC, useMemo } from 'react'

import { useComposerScope } from '@/app/chat/composer/scope'
import { useSessionView } from '@/app/chat/session-view'
import { type ChangedFile, deriveChangedFiles } from '@/components/assistant-ui/thread/changed-files'
import { ShowInFolder } from '@/components/chat/show-in-folder'
import { WIDGET_SHELL_CLASS } from '@/components/chat/widget-shell'
import { DiffCount } from '@/components/ui/diff-count'
import { FadeScroll } from '@/components/ui/fade-scroll'
import { FileTypeIcon } from '@/components/ui/file-type-icon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { displayPath } from '@/lib/display-path'
import { Clock, Eye } from '@/lib/icons'
import { localPreviewTarget, normalizeOrLocalPreviewTarget } from '@/lib/local-preview'
import { cn } from '@/lib/utils'
import { absoluteFilePath, openFileHistory } from '@/store/file-history'
import { notifyError } from '@/store/notifications'
import { useReplyAwaitingContinuation } from '@/store/paused-replies'
import { openPreview } from '@/store/preview'
import { openReviewForPath, revealReview } from '@/store/review'
import { isSessionRemote } from '@/store/session-states'

// ~5 rows. A turn that rewrites twenty files should still read as one card in
// the transcript, not a wall the user has to scroll past to reach the composer.
const MAX_ROWS_HEIGHT = '9.375rem'

const ROW_ACTION_CLASS =
  'grid size-5 shrink-0 cursor-pointer place-items-center rounded-md text-muted-foreground transition-colors hover:bg-accent/55 hover:text-foreground focus-visible:outline-2 focus-visible:outline-ring'

/** Preview and version history of one changed file, read where this transcript's chat runs. */
function ChangedFileActions({ file }: { file: ChangedFile }) {
  const { t } = useI18n()
  const view = useSessionView()

  // The transcript's own chat: the selection moves first while switching.
  const chat = () => ({
    cwd: view.$cwd.get(),
    runtimeId: view.$runtimeId.get(),
    storedId: view.$transcriptStoredId.get() ?? view.$storedId.get()
  })

  const preview = async () => {
    const { cwd, runtimeId, storedId } = chat()
    const path = absoluteFilePath(file.diskPath, cwd)
    const sessionId = storedId ?? runtimeId

    try {
      // Another machine's path is not looked up on this disk, where it can name a different file.
      const target = isSessionRemote(sessionId)
        ? localPreviewTarget(path)
        : await normalizeOrLocalPreviewTarget(path, undefined, { sessionId })

      if (!target) {
        throw new Error(t.rightSidebar.couldNotPreview(file.name))
      }

      openPreview(target, storedId ?? undefined)
    } catch (error) {
      notifyError(error, t.rightSidebar.previewUnavailable)
    }
  }

  const { previewFile, title } = t.preview.versionHistory

  return (
    <>
      <Tip label={previewFile}>
        <button
          aria-label={previewFile}
          className={ROW_ACTION_CLASS}
          data-testid="changed-file-preview"
          onClick={() => void preview()}
          type="button"
        >
          <Eye className="size-3.5" />
        </button>
      </Tip>
      <Tip label={title}>
        <button
          aria-label={title}
          className={ROW_ACTION_CLASS}
          data-testid="changed-file-history"
          onClick={() => openFileHistory({ ...chat(), path: file.diskPath })}
          type="button"
        >
          <Clock className="size-3.5" />
        </button>
      </Tip>
    </>
  )
}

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
            {!file.elsewhere && <ChangedFileActions file={file} />}
            <ShowInFolder className="size-5" path={file.diskPath} />
          </div>
        ))}
      </FadeScroll>
    </div>
  )
}
