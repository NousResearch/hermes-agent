'use client'

import { useStore } from '@nanostores/react'
import { useMemo } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { Button } from '@/components/ui/button'
import { toolResultRecord } from '@/lib/tool-result-metadata'
import { useStoreSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import {
  $toolOutputExpansion,
  formatToolOutputBytes,
  loadFullToolOutput,
  resolveToolOutputScope,
  toolOutputExpansionKey
} from '@/store/tool-output-expansion'

import { buildToolView, inlineDiffFromResult, toolCopyPayload, type ToolPart } from './fallback-model'

/** Generous paint cap for one tool row the user explicitly expanded via "Show all". */
export const EXPANDED_TOOL_RENDER_CHARS = 512_000

export interface ToolOutputPreviewCopy {
  loadFullOutputFailed: string
  loadingFullOutput: string
  previewSummary: (size: string) => string
  previewSummaryUnknown: string
  retryLoadFullOutput: string
  showAllOutput: string
}

export interface ToolOutputPreviewState {
  effectiveResult: unknown
  isTruncatedPreview: boolean
  maxRenderChars?: number
  onShowAll?: () => void
  previewError?: string
  previewLoading: boolean
  resolveCopyText: (stablePart: ToolPart, fallbackText: string) => string | (() => Promise<string>)
}

/**
 * Subscribe one tool row to its on-demand full-output expansion entry without
 * re-rendering sibling rows. Non-truncated rows allocate no store entries.
 */
export function useToolOutputPreview(
  part: Pick<ToolPart, 'result' | 'resultRowId' | 'resultTruncated'>
): ToolOutputPreviewState {
  const { result, resultRowId, resultTruncated } = part
  const { $storedId, $transcriptStoredId } = useSessionView()
  const transcriptStoredId = useStoreSelector($transcriptStoredId ?? $storedId, id => id)
  const selectedStoredId = useStoreSelector($storedId, id => id)
  const storedSessionId = transcriptStoredId ?? selectedStoredId

  const previewScope = useMemo(
    () => (resultTruncated && storedSessionId ? resolveToolOutputScope(storedSessionId) : undefined),
    [resultTruncated, storedSessionId]
  )

  const expansionKey =
    resultTruncated && resultRowId !== undefined && storedSessionId
      ? toolOutputExpansionKey(storedSessionId, resultRowId, previewScope)
      : null

  const expansionAtom = useMemo(() => $toolOutputExpansion(expansionKey), [expansionKey])
  const expansion = useStore(expansionAtom)

  const expandedFull = expansion?.status === 'loaded'
  const effectiveResult = expandedFull ? expansion.result : result
  const isTruncatedPreview = Boolean(resultTruncated && resultRowId !== undefined && !expandedFull)
  const canFetch = isTruncatedPreview && Boolean(storedSessionId) && resultRowId !== undefined

  const onShowAll = canFetch
    ? () => {
        void loadFullToolOutput(storedSessionId!, resultRowId!, previewScope).catch(() => undefined)
      }
    : undefined

  const resolveCopyText = (stablePart: ToolPart, fallbackText: string): string | (() => Promise<string>) => {
    if (!canFetch) {
      return fallbackText
    }

    // A failed fetch rejects into CopyButton's "Copy failed" state; copying the
    // clipped preview instead would report success for incomplete output.
    return async () => {
      const fullResult = await loadFullToolOutput(storedSessionId!, resultRowId!, previewScope)
      const fullPart: ToolPart = { ...stablePart, result: fullResult, resultTruncated: undefined }
      const fullView = buildToolView(fullPart, inlineDiffFromResult(toolResultRecord(fullPart)))

      return toolCopyPayload(fullPart, fullView).text || fallbackText
    }
  }

  return {
    effectiveResult,
    isTruncatedPreview,
    maxRenderChars: expandedFull ? EXPANDED_TOOL_RENDER_CHARS : undefined,
    onShowAll,
    previewError: expansion?.status === 'error' ? expansion.error : undefined,
    previewLoading: expansion?.status === 'loading',
    resolveCopyText
  }
}

interface ToolOutputPreviewBarProps {
  bytes?: number
  copy: ToolOutputPreviewCopy
  error?: string
  loading: boolean
  onShowAll?: () => void
}

export function ToolOutputPreviewBar({ bytes, copy, error, loading, onShowAll }: ToolOutputPreviewBarProps) {
  const formattedSize = formatToolOutputBytes(bytes)
  const summary = error
    ? copy.loadFullOutputFailed
    : formattedSize
      ? copy.previewSummary(formattedSize)
      : copy.previewSummaryUnknown

  return (
    <div
      className="flex flex-wrap items-center justify-between gap-2 border-t border-(--ui-stroke-tertiary) pt-1.5 text-[0.7rem] text-(--ui-text-tertiary)"
      data-slot="tool-output-preview-bar"
    >
      <span className={cn('min-w-0 truncate', error && 'text-destructive')} title={error}>
        {summary}
      </span>
      {onShowAll && (
        <Button
          className="h-6 px-2 text-[0.7rem]"
          disabled={loading}
          onClick={event => {
            event.stopPropagation()
            onShowAll()
          }}
          size="xs"
          type="button"
          variant="ghost"
        >
          {loading ? copy.loadingFullOutput : error ? copy.retryLoadFullOutput : copy.showAllOutput}
        </Button>
      )}
    </div>
  )
}
