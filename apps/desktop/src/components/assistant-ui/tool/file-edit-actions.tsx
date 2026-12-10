import { useEffect, useState } from 'react'

import { useComposerScope } from '@/app/chat/composer/scope'
import { useSessionView } from '@/app/chat/session-view'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { cn } from '@/lib/utils'
import { openReviewForPath } from '@/store/review'

interface UseFileEditDiffActionsOptions {
  disclosureOpen: boolean
  hideCodeDiffs: boolean
  inlineDiff?: string
  isFileEdit: boolean
  isPending: boolean
  status: string
  subtitle?: string
}

export function useFileEditDiffActions({
  disclosureOpen,
  hideCodeDiffs,
  inlineDiff,
  isFileEdit,
  isPending,
  status,
  subtitle
}: UseFileEditDiffActionsOptions) {
  const { $cwd: $sessionCwd, kind: sessionViewKind } = useSessionView()
  const composerScope = useComposerScope()
  const [inlineDiffPeek, setInlineDiffPeek] = useState(false)

  useEffect(() => {
    setInlineDiffPeek(false)
  }, [hideCodeDiffs])

  const summaryOnly = hideCodeDiffs && isFileEdit && status !== 'error'
  const hasInlineDiff = Boolean(inlineDiff)
  const open = (disclosureOpen && !summaryOnly) || (summaryOnly && inlineDiffPeek && hasInlineDiff)
  const showInlineDiff = hasInlineDiff && (!hideCodeDiffs || inlineDiffPeek)
  const fileEditPath = isFileEdit && !isPending ? subtitle : undefined
  const openFileInDiffPane = fileEditPath
    ? () => {
        const scopeCwd = sessionViewKind === 'primary' ? null : $sessionCwd.get() || null
        void openReviewForPath(fileEditPath, scopeCwd, composerScope.target)
      }
    : undefined

  const toggleInlineDiffPeek = () => setInlineDiffPeek(prev => !prev)
  const activateFileEditRow = summaryOnly
    ? hasInlineDiff
      ? toggleInlineDiffPeek
      : openFileInDiffPane
    : openFileInDiffPane

  return {
    activateFileEditRow,
    canOpenDiffPane: Boolean(openFileInDiffPane),
    canPeekInlineDiff: summaryOnly && hasInlineDiff,
    inlineDiffPeek,
    open,
    openFileInDiffPane,
    showInlineDiff,
    summaryOnly,
    toggleInlineDiffPeek
  }
}

type FileEditDiffActions = ReturnType<typeof useFileEditDiffActions>

interface ToolEntryRowActionsProps {
  canDismiss: boolean
  diffActions: FileEditDiffActions
  dismissLabel: string
  onDismiss: () => void
}

export function ToolEntryRowActions({ canDismiss, diffActions, dismissLabel, onDismiss }: ToolEntryRowActionsProps) {
  const { canOpenDiffPane, canPeekInlineDiff, inlineDiffPeek, open, openFileInDiffPane, toggleInlineDiffPeek } =
    diffActions

  if (!canPeekInlineDiff && !canOpenDiffPane && !canDismiss) {
    return null
  }

  return (
    <span className="flex items-center gap-0.5">
      {canPeekInlineDiff && (
        <Button
          aria-label={inlineDiffPeek ? 'Hide inline diff' : 'Preview inline diff'}
          aria-pressed={inlineDiffPeek}
          className={cn(
            'size-5 rounded-md text-(--ui-text-tertiary) transition-opacity hover:text-(--ui-text-primary) hover:opacity-100',
            inlineDiffPeek
              ? 'text-(--ui-text-primary) opacity-90'
              : 'opacity-55 group-hover/disclosure-row:opacity-90 group-focus-within/disclosure-row:opacity-90'
          )}
          data-slot="tool-inline-diff-peek"
          onClick={event => {
            event.stopPropagation()
            toggleInlineDiffPeek()
          }}
          size="icon-xs"
          type="button"
          variant="ghost"
        >
          <Codicon name={inlineDiffPeek ? 'chevron-up' : 'diff'} size="0.75rem" />
        </Button>
      )}
      {canOpenDiffPane && (
        <Button
          aria-label="Open in diff pane"
          className={cn(
            'size-5 rounded-md text-(--ui-text-tertiary) transition-opacity hover:text-(--ui-text-primary) hover:opacity-100',
            open
              ? 'opacity-80'
              : 'opacity-0 group-hover/disclosure-row:opacity-80 group-focus-within/disclosure-row:opacity-80'
          )}
          data-slot="tool-open-diff-pane"
          onClick={event => {
            event.stopPropagation()
            openFileInDiffPane?.()
          }}
          size="icon-xs"
          type="button"
          variant="ghost"
        >
          <Codicon name="go-to-file" size="0.75rem" />
        </Button>
      )}
      {canDismiss && (
        <Button
          aria-label={dismissLabel}
          className={cn(
            'size-5 rounded-md text-(--ui-text-tertiary) transition-opacity hover:text-(--ui-text-primary) hover:opacity-100',
            open
              ? 'opacity-80'
              : 'opacity-0 group-hover/disclosure-row:opacity-80 group-focus-within/disclosure-row:opacity-80'
          )}
          onClick={event => {
            event.stopPropagation()
            onDismiss()
          }}
          size="icon-xs"
          type="button"
          variant="ghost"
        >
          <Codicon name="close" size="0.75rem" />
        </Button>
      )}
    </span>
  )
}
