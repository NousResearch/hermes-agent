import { Fragment, memo, type ReactNode } from 'react'

import { openAgentTerminal } from '@/app/right-sidebar/terminal/terminals'
import { StatusPendingIcon } from '@/components/chat/status-pending-icon'
import { StatusRow } from '@/components/chat/status-row'
import { Codicon } from '@/components/ui/codicon'
import { GlyphSpinner } from '@/components/ui/glyph-spinner'
import { OverflowTip } from '@/components/ui/tooltip'
import { type Translations, useI18n } from '@/i18n'
import { isTerminalAvailable } from '@/lib/terminal-availability'
import { capitalize } from '@/lib/text'
import type { TodoStatus } from '@/lib/todos'
import { cn } from '@/lib/utils'
import type { ComposerStatusItem } from '@/store/composer-status'

const toolLabel = (name: string) => name.split('_').filter(Boolean).map(capitalize).join(' ') || name

// Todo rows speak checkbox, not spinner-and-dot: a dashed ring while the item
// is still open (pending), codicons once it resolves, a live spinner only on
// the in-progress item.
const TODO_GLYPHS: Record<Exclude<TodoStatus, 'in_progress' | 'pending'>, { icon: string; tone: string }> = {
  cancelled: { icon: 'circle-slash', tone: 'text-muted-foreground/45' },
  completed: { icon: 'pass-filled', tone: 'text-emerald-500/80' }
}

// Left slot: braille spinner while running, otherwise a small status dot
// (green = done, red = failed) so the slot is always filled and rows align.
function leadingGlyph(item: ComposerStatusItem, s: Translations['statusStack'], historical = false): ReactNode {
  if (item.type === 'goal') {
    if (item.goalStatus === 'paused') {
      return <Codicon className="text-muted-foreground/60" name="debug-pause" size="0.8rem" />
    }

    if (item.goalStatus === 'done') {
      return <Codicon className="text-emerald-500/80" name="pass-filled" size="0.8rem" />
    }

    return (
      <GlyphSpinner
        ariaLabel={s.running}
        className="text-[0.85rem] leading-none text-emerald-500/80"
        spinner="braille"
      />
    )
  }

  if (item.todoStatus === 'pending' || (historical && item.todoStatus === 'in_progress')) {
    return <StatusPendingIcon />
  }

  if (item.todoStatus && item.todoStatus !== 'in_progress') {
    const glyph = TODO_GLYPHS[item.todoStatus]

    return <Codicon className={glyph.tone} name={glyph.icon} size="0.8rem" />
  }

  if (item.state === 'running') {
    return (
      <GlyphSpinner
        ariaLabel={s.running}
        className="text-[0.85rem] leading-none text-muted-foreground/80"
        spinner="braille"
      />
    )
  }

  return (
    <span
      aria-hidden
      className={cn('size-1.5 rounded-full', item.state === 'failed' ? 'bg-destructive/80' : 'bg-emerald-500/70')}
    />
  )
}

interface StatusItemRowProps {
  item: ComposerStatusItem
  /** Render a retained, non-running task snapshot. */
  historical?: boolean
  /** False while the runtime belongs to another chat: no RPC-bearing action
   *  (Stop/Dismiss/terminal/subagent open) may fire with a stale id. */
  interactive?: boolean
  /** Clear a finished background task from the stack. */
  onDismiss?: (id: string) => void
  /** Open the subagent's own session window, livestreamed by the gateway's
   *  child-session mirror (Agents view fallback for older gateways). */
  onOpen?: () => void
  /** Cancel a running background task. */
  onStop?: (id: string) => void
}

interface RowAffordances {
  action: null | { label: string; onClick: () => void }
  canOpen: boolean
  onActivate: (() => void) | undefined
}

/** Placeholders have a synthetic id and no live runtime row: Stop/Dismiss/
 *  terminal/open actions would fire RPCs with that fake id. */
function rowAffordances(
  item: ComposerStatusItem,
  s: Translations['statusStack'],
  handlers: { onDismiss?: (id: string) => void; onOpen?: () => void; onStop?: (id: string) => void },
  interactive: boolean
): RowAffordances {
  if (!interactive || item.placeholder) {
    return { action: null, canOpen: false, onActivate: undefined }
  }

  if (item.type === 'background') {
    const action =
      item.state === 'running'
        ? handlers.onStop && { label: s.stop, onClick: () => handlers.onStop?.(item.id) }
        : handlers.onDismiss && { label: s.dismiss, onClick: () => handlers.onDismiss?.(item.id) }

    return {
      action: action ?? null,
      canOpen: false,
      onActivate: isTerminalAvailable() ? () => openAgentTerminal(item.id, item.title) : undefined
    }
  }

  const canOpen = item.type === 'subagent' && Boolean(handlers.onOpen)

  return { action: null, canOpen, onActivate: canOpen ? handlers.onOpen : undefined }
}

/**
 * Renders one {@link ComposerStatusItem} into the shared {@link StatusRow}.
 * Memoised + keyed by id so parent re-renders never remount it (the spinner
 * keeps ticking instead of resetting).
 */
export const StatusItemRow = memo(function StatusItemRow({
  historical = false,
  interactive = true,
  item,
  onDismiss,
  onOpen,
  onStop
}: StatusItemRowProps) {
  const { t } = useI18n()
  const s = t.statusStack
  const failed = item.state === 'failed'
  const { action, canOpen, onActivate } = rowAffordances(item, s, { onDismiss, onOpen, onStop }, interactive)
  const label = item.title || (item.type === 'background' ? s.backgroundTask : s.subagent)

  return (
    <Fragment>
      <StatusRow
        depth={Math.min(item.depth ?? 0, 4)}
        dismiss={action ? { label: action.label, onDismiss: action.onClick } : undefined}
        leading={leadingGlyph(item, s, historical)}
        onActivate={onActivate}
        trailing={
          canOpen ? (
            <Codicon aria-hidden className="text-muted-foreground/55" name="link-external" size="0.85rem" />
          ) : undefined
        }
      >
        <OverflowTip label={label}>
          <span
            className={cn(
              'min-w-0 flex-1 truncate text-[0.73rem] leading-4',
              failed
                ? 'text-destructive/90'
                : item.todoStatus && item.todoStatus !== 'in_progress'
                  ? 'text-muted-foreground/75'
                  : 'text-foreground/92'
            )}
          >
            {label}
          </span>
        </OverflowTip>
        {item.type === 'subagent' && item.currentTool && (
          <span className="shrink-0 truncate text-[0.62rem] leading-4 text-muted-foreground/70">
            {toolLabel(item.currentTool)}
          </span>
        )}
        {item.type === 'goal' && item.currentTool && (
          <span className="shrink-0 truncate text-[0.62rem] leading-4 text-muted-foreground/70">
            {item.currentTool}
          </span>
        )}
        {failed && typeof item.exitCode === 'number' && item.exitCode !== 0 && (
          <span className="shrink-0 rounded bg-destructive/15 px-1 text-[0.58rem] font-semibold text-destructive tabular-nums">
            {s.exit(item.exitCode)}
          </span>
        )}
      </StatusRow>
    </Fragment>
  )
})
