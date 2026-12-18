import { useAuiState } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import { type FC, useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import type { RecallSources } from '@/lib/chat-messages'
import { ChevronDown, ChevronRight } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { $gateway } from '@/store/gateway'
import { requestForOwnedSession } from '@/store/session-states'

interface OpenResult {
  state: 'open' | 'unavailable'
  text?: null | string
}

type RowState = { kind: 'failed' } | { kind: 'loading' } | { kind: 'open'; text: string } | { kind: 'unavailable' }

/** Reopen one supplied record through the session's owner. The request names only the stored reply and the
 *  item's position: the backend reads the ref from that row and the provider re-checks access now. */
async function openRecallSource(sessionId: string, rowId: number, index: number): Promise<RowState> {
  const gateway = $gateway.get()

  if (!gateway) {
    return { kind: 'failed' }
  }

  try {
    const result = await requestForOwnedSession<OpenResult>(
      sessionId,
      gateway.request.bind(gateway),
      'message.recall_source.open',
      { session_id: sessionId, row_id: rowId, index }
    )

    return result?.state === 'open' && result.text ? { kind: 'open', text: result.text } : { kind: 'unavailable' }
  } catch {
    return { kind: 'failed' }
  }
}

/**
 * The private "sources supplied" footer under a reply: what memory recall handed the model for this answer
 * (supplied, not proof it was used). Lives outside the reply text, so Copy, share and export never carry it.
 */
export const RecallSourcesFooter: FC = () => {
  const { t } = useI18n()
  const copy = t.assistant.thread.recallSources

  const sources = useAuiState(s => (s.message.metadata?.custom as { recallSources?: RecallSources } | undefined)?.recallSources)
  const rowId = useAuiState(s => (s.message.metadata?.custom as { rowId?: number } | undefined)?.rowId)
  const sessionView = useSessionView()
  const runtimeSessionId = useStore(sessionView.$runtimeId)
  const storedSessionId = useStore(sessionView.$storedId)
  const sessionId = runtimeSessionId ?? storedSessionId
  const [expanded, setExpanded] = useState(false)
  const [rows, setRows] = useState<Record<number, RowState>>({})

  if (!sources) {
    return null
  }

  const opaqueTotal = sources.opaque.reduce((sum, row) => sum + row.count, 0)
  const total = sources.items.length + opaqueTotal

  const open = async (index: number) => {
    if (!sessionId || rowId === undefined) {
      setRows(prev => ({ ...prev, [index]: { kind: 'failed' } }))

      return
    }

    setRows(prev => ({ ...prev, [index]: { kind: 'loading' } }))
    const next = await openRecallSource(sessionId, rowId, index)
    setRows(prev => ({ ...prev, [index]: next }))
  }

  return (
    <div
      className="w-full self-stretch text-xs text-muted-foreground"
      data-slot="aui_msg-recall-sources"
    >
      <button
        aria-expanded={expanded}
        className="inline-flex items-center gap-1 rounded-md px-1 py-0.5 hover:bg-accent hover:text-foreground"
        data-slot="recall-sources-toggle"
        onClick={() => setExpanded(value => !value)}
        type="button"
      >
        {expanded ? <ChevronDown className="size-3" /> : <ChevronRight className="size-3" />}
        <span>
          {copy.title} · {copy.supplied(total)}
        </span>
      </button>
      {expanded && (
        <div className="mt-1 flex flex-col gap-1.5 border-l border-(--ui-stroke-tertiary) pl-3" data-slot="recall-sources-list">
          <p className="text-[0.6875rem] text-(--ui-text-tertiary)">{copy.hint}</p>
          {sources.items.map((item, index) => {
            const state = rows[index]

            return (
              <div className="flex flex-col gap-1" data-slot="recall-source-row" key={`${item.provider}-${index}`}>
                <div className="flex items-center gap-2">
                  <span className="font-medium text-foreground">{item.source}</span>
                  <span className="tabular-nums">{item.recordedAt ?? copy.undated}</span>
                  <Button
                    className="ml-auto h-6 px-2 text-xs"
                    data-slot="recall-source-open"
                    disabled={state?.kind === 'loading'}
                    onClick={() => void open(index)}
                    size="sm"
                    variant="ghost"
                  >
                    {state?.kind === 'loading' ? copy.opening : copy.open}
                  </Button>
                </div>
                {state && state.kind !== 'loading' && (
                  <div
                    className={cn(
                      'rounded-md px-2 py-1.5 whitespace-pre-wrap',
                      state.kind === 'open' ? 'bg-(--ui-bg-elevated) text-foreground' : 'text-(--ui-text-tertiary) italic'
                    )}
                    data-state={state.kind}
                  >
                    {state.kind === 'open' ? state.text : state.kind === 'unavailable' ? copy.unavailable : copy.failed}
                  </div>
                )}
              </div>
            )
          })}
          {sources.opaque.map(row => (
            <div data-slot="recall-source-opaque" key={`opaque-${row.provider}`}>
              {row.provider ? copy.opaque(row.count, row.provider) : copy.opaqueAny(row.count)}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
