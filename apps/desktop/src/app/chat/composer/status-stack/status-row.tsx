import { Fragment, memo, type MouseEvent as ReactMouseEvent, type ReactNode } from 'react'

import { openAgentTerminal } from '@/app/right-sidebar/terminal/terminals'
import { StatusPendingIcon } from '@/components/chat/status-pending-icon'
import { StatusRow } from '@/components/chat/status-row'
import { Codicon } from '@/components/ui/codicon'
import { GlyphSpinner } from '@/components/ui/glyph-spinner'
import { OverflowTip, Tip } from '@/components/ui/tooltip'
import { type Translations, useI18n } from '@/i18n'
import { hostHas } from '@/lib/host-capabilities'
import { localPreviewTarget, openPreviewTargetInBrowser } from '@/lib/local-preview'
import { capitalize } from '@/lib/text'
import type { TodoStatus } from '@/lib/todos'
import { cn } from '@/lib/utils'
import type { ComposerStatusItem } from '@/store/composer-status'
import { notifyError } from '@/store/notifications'
import { openPreview } from '@/store/preview'
import { isSessionRemote } from '@/store/session-states'

const toolLabel = (name: string) => name.split('_').filter(Boolean).map(capitalize).join(' ') || name

// Todo rows speak checkbox, not spinner-and-dot: a dashed ring while the item
// is still open (pending), codicons once it resolves, a live spinner only on
// the in-progress item.
const TODO_GLYPHS: Record<Exclude<TodoStatus, 'in_progress' | 'pending'>, { icon: string; tone: string }> = {
  cancelled: { icon: 'circle-slash', tone: 'text-muted-foreground/45' },
  completed: { icon: 'pass-filled', tone: 'text-ds-success' }
}

// Left slot: braille spinner while running, otherwise a small status dot
// (green = done, red = failed) so the slot is always filled and rows align.
function leadingGlyph(item: ComposerStatusItem, s: Translations['statusStack'], historical = false): ReactNode {
  if (item.type === 'goal') {
    if (item.goalStatus === 'paused') {
      return <Codicon className="text-muted-foreground/60" name="debug-pause" size="0.8rem" />
    }

    if (item.goalStatus === 'done') {
      return <Codicon className="text-ds-success" name="pass-filled" size="0.8rem" />
    }

    return (
      <GlyphSpinner ariaLabel={s.running} className="text-[0.85rem] leading-none text-ds-success" spinner="braille" />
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
      className={cn('size-1.5 rounded-full', item.state === 'failed' ? 'bg-destructive/80' : 'bg-ds-success')}
    />
  )
}

const PORT_CHIP_CLASS = 'shrink-0 rounded bg-muted/70 px-1 text-[0.6rem] leading-4 text-muted-foreground tabular-nums'

/** A port the background process listens on. Locally it opens http://localhost:<port>
 *  (⌘/Ctrl-click: the in-app preview pane, like a detected preview link). A process owned
 *  by another machine's gateway, or read from a browser, has a localhost that is not this
 *  one, so there the port is only shown. */
function PortChip({ port, s, sessionId }: { port: number; s: Translations['statusStack']; sessionId?: null | string }) {
  const { t } = useI18n()

  if (isSessionRemote(sessionId) || !hostHas('nativeHostFiles')) {
    return <span className={PORT_CHIP_CLASS}>{s.port(port)}</span>
  }

  const url = `http://localhost:${port}`

  const open = (event: ReactMouseEvent) => {
    event.stopPropagation()
    const target = localPreviewTarget(url)

    if (!target) {
      return
    }

    if (event.metaKey || event.ctrlKey) {
      openPreview(target)

      return
    }

    openPreviewTargetInBrowser(target).catch(error => notifyError(error, t.preview.unavailable))
  }

  return (
    <Tip label={s.openPort(url)}>
      <button
        aria-label={s.openPort(url)}
        className={cn(PORT_CHIP_CLASS, 'cursor-pointer hover:bg-muted hover:text-foreground')}
        onClick={open}
        onKeyDown={event => event.stopPropagation()}
        type="button"
      >
        {s.port(port)}
      </button>
    </Tip>
  )
}

/** Right-hand badges: the subagent's / goal's current tool, a background process's
 *  listening ports, a failed exit code. */
function RowBadges({
  item,
  s,
  sessionId
}: {
  item: ComposerStatusItem
  s: Translations['statusStack']
  sessionId?: null | string
}) {
  const tool =
    item.currentTool &&
    (item.type === 'subagent' ? toolLabel(item.currentTool) : item.type === 'goal' ? item.currentTool : '')

  const failedExit = item.state === 'failed' && typeof item.exitCode === 'number' && item.exitCode !== 0
  const ports = item.type === 'background' && item.state === 'running' ? (item.ports ?? []) : []

  return (
    <>
      {tool && <span className="shrink-0 truncate text-[0.62rem] leading-4 text-muted-foreground/70">{tool}</span>}
      {ports.map(port => (
        <PortChip key={port} port={port} s={s} sessionId={sessionId} />
      ))}
      {failedExit && (
        <span className="shrink-0 rounded bg-destructive/15 px-1 text-[0.58rem] font-semibold text-destructive tabular-nums">
          {s.exit(item.exitCode!)}
        </span>
      )}
    </>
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
  /** The chat this row belongs to: its owner decides whether localhost is this machine. */
  sessionId?: null | string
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
      onActivate: () => openAgentTerminal(item.id, item.title)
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
  onStop,
  sessionId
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
        <RowBadges item={item} s={s} sessionId={sessionId} />
      </StatusRow>
    </Fragment>
  )
})
