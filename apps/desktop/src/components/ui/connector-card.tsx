import './connector-card.css'

import { memo, type ReactNode } from 'react'

import { SCAFFOLD_META_CLASS, ScaffoldRow, WORK_STATUS_SUCCESS_CLASS } from '@/components/chat/scaffold-row'
import { WIDGET_SHELL_CLASS } from '@/components/chat/widget-shell'
import { Button } from '@/components/ui/button'
import { ConnectorLogo, type ConnectorLogoSubject } from '@/components/ui/connector-logo'
import { PixelIcon } from '@/components/ui/pixel-icon'
import { AlertCircle, Loader2 } from '@/lib/icons'
import { cn } from '@/lib/utils'

/**
 * Presentation leaf: callers own connector semantics and localized copy.
 *
 * The card offers; the transcript explains. One shell, one heading, one row per app. A row carries a
 * mark, a name, at most one cue and at most one verb; it never says why. The verb lives in a lane
 * with a minimum width, right-aligned, so every row's control shares the same edge and a long label
 * (Open in browser, or its translations) widens the control instead of being clipped.
 */
export type ConnectorRowMark = 'connected' | 'failed' | 'none' | 'waiting'

export interface ConnectorRowAction {
  busy?: boolean
  disabled?: boolean
  label: string
  onClick: () => void
}

export interface ConnectorRowProps {
  /** Absent once the row is resolved: there is nothing left to offer. */
  action?: ConnectorRowAction
  /** Optional secondary detail line kept inside the row so sibling dividers and padding stay intact. */
  children?: ReactNode
  connector: ConnectorLogoSubject
  /** The one quiet line after the name; the waiting row's "in your browser" cue. */
  cue?: string
  mark: ConnectorRowMark
  /** What a screen reader gets for the mark. */
  markLabel: string
}

const SHELL_CLASS = `${WIDGET_SHELL_CLASS} text-[length:var(--conversation-text-font-size)] text-(--ui-text-primary)`

/** Inline indicator for in-progress or failed rows; unanswered rows have no mark. */
function InlineStateGlyph({ mark }: { mark: ConnectorRowMark }) {
  if (mark === 'failed') {
    return <AlertCircle aria-hidden className="size-3.5 shrink-0 text-ds-danger" />
  }

  if (mark === 'waiting') {
    // The spin is the only motion in the card; a reduced-motion reader keeps the mark, without it.
    return <Loader2 aria-hidden className="size-3.5 shrink-0 animate-spin text-primary motion-reduce:animate-none" />
  }

  return null
}

export function ConnectorCard({ children, title }: { children: ReactNode; title: string }) {
  return (
    <div className={cn(SHELL_CLASS, 'connector-card my-1.5 grid gap-0.5')} data-slot="connector-card">
      <p className="pb-1.5 font-medium leading-(--conversation-line-height)" data-connector-card-title>
        {title}
      </p>
      {children}
    </div>
  )
}

export function ConnectorRow({ action, children, connector, cue, mark, markLabel }: ConnectorRowProps) {
  // The mark and the cue are one live region, so a row that flips is announced instead of only seen.
  // The cue often repeats the mark's own word; then it is said once.
  const announcement = cue && cue !== markLabel ? `${markLabel}. ${cue}` : markLabel
  const confirmed = mark === 'connected' && !action

  return (
    <div className="grid gap-1" data-connector-row={connector.name} data-slot="connector-row" tabIndex={-1}>
      <div className="flex min-h-8 flex-wrap items-center justify-between gap-x-2.5 gap-y-1.5">
        <div className="flex min-w-0 flex-1 items-center gap-2.5">
          <ConnectorLogo className="size-6 shrink-0 rounded-md text-[0.6875rem]" connector={connector} />
          <div className="flex min-w-0 flex-1 flex-wrap items-baseline gap-x-2 gap-y-0.5">
            <span className="min-w-0 break-words leading-(--conversation-line-height)">
              {connector.title || connector.name}
            </span>
            {cue || mark === 'failed' || mark === 'waiting' ? (
              <span
                aria-hidden
                className={cn(
                  'inline-flex min-w-0 items-center gap-1 break-words text-[0.6875rem]',
                  mark === 'failed' ? 'text-ds-danger' : 'text-(--ui-text-tertiary)'
                )}
              >
                <InlineStateGlyph mark={mark} />
                {cue ? <span>{cue}</span> : null}
              </span>
            ) : null}
          </div>
        </div>
        <span className="flex min-w-22 shrink-0 items-center justify-end">
          <span aria-live="polite" className={confirmed ? 'inline-flex items-center gap-1 text-xs font-medium text-ds-success' : 'sr-only'} role="status">
            {confirmed ? (
              <>
                <PixelIcon className="size-4 shrink-0 text-ds-success" name="check" />
                <span>{markLabel}</span>
                {cue && cue !== markLabel ? <span className="sr-only">. {cue}</span> : null}
              </>
            ) : (
              announcement
            )}
          </span>
          {action ? (
            <span className="inline-flex h-6 min-w-22 items-stretch overflow-hidden rounded-md border border-primary/25 bg-primary/10 text-primary">
              <Button
                className="h-full w-full rounded-none px-2.5 text-xs font-medium text-primary hover:bg-primary/15 hover:text-primary"
                disabled={action.disabled}
                loading={action.busy}
                onClick={action.onClick}
                size="xs"
                variant="ghost"
              >
                {action.label}
              </Button>
            </span>
          ) : null}
        </span>
      </div>
      {children}
    </div>
  )
}

export const ConnectorSummary = memo(function ConnectorSummary({
  connector,
  detail,
  status,
  tone
}: {
  connector: ConnectorLogoSubject
  /** Optional words after the status, e.g. a tool count. Never colored. */
  detail?: string
  /** The one status word the row says, e.g. `Connected`. */
  status?: string
  tone?: 'ok'
}) {
  // Apply opacity to rows, not a shared container: it would create a stacking context for every sibling.
  return (
    <div data-conversation-scaffold="" data-slot="connector-card">
      <ScaffoldRow>
        <ConnectorLogo className="size-4 rounded-[0.25rem]" connector={connector} />
        <span className="truncate text-[length:var(--conversation-tool-font-size)] text-(--ui-text-primary)">
          {connector.title || connector.name}
        </span>
        {status ? (
          <>
            <span className={SCAFFOLD_META_CLASS}> · </span>
            <span className={cn(SCAFFOLD_META_CLASS, tone === 'ok' && WORK_STATUS_SUCCESS_CLASS)}>{status}</span>
          </>
        ) : null}
        {detail ? (
          <>
            <span className={SCAFFOLD_META_CLASS}> · </span>
            <span className={SCAFFOLD_META_CLASS}>{detail}</span>
          </>
        ) : null}
      </ScaffoldRow>
    </div>
  )
})
