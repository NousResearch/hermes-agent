import type { ReactNode, Ref } from 'react'

import { DisclosureRow } from '@/components/chat/disclosure-row'

/**
 * Transcript scaffolding: the quiet lines around the reply that say what the
 * agent did rather than what it said — a thinking header, a settled tool run,
 * the live activity ticker.
 *
 * They all render through here so they cannot drift apart. They used to each
 * pick their own grey — a thinking header painted `--ui-text-secondary`, a tool
 * summary `--ui-text-tertiary`, both under the same opacity — which read as two
 * different kinds of line for what is one kind of thing.
 *
 * The resting fade is the other half and lives in CSS, on the *block* that
 * holds the row rather than on the row: mark it `data-conversation-scaffold`.
 * A surface that skips the mark reads a shade brighter than its neighbours.
 */
export const SCAFFOLD_LABEL_CLASS =
  'text-[length:var(--conversation-tool-font-size)] leading-(--conversation-line-height) text-(--conversation-scaffold-text)'

/** Durations, counts and diff stats trailing a scaffold label; in the redesigned transcript they
 *  grow with the chat text beside the label (`--conversation-meta-scale`, 1 elsewhere). */
export const SCAFFOLD_META_CLASS =
  'shrink-0 text-[length:calc(0.625rem*var(--conversation-meta-scale,1))] tabular-nums text-(--conversation-scaffold-meta)'

/** The fixed cell a scaffold line's leading glyph sits in — status dot, tool
 *  icon, spinner. Same box on every line, so the labels share a left edge. */
export const SCAFFOLD_GLYPH_CLASS = 'grid size-3.5 shrink-0 place-items-center'

/** The muted success ink a settled task's `Complete` and a connection's `Connected` share. */
export const WORK_STATUS_SUCCESS_CLASS = 'text-ds-success'

/**
 * One scaffold line. `children` is the label and whatever trails it in flow
 * (meta, diff counts); `trailing` reserves a right-side slot for a live timer.
 */
export function ScaffoldRow({
  action,
  caretDurationMs,
  caretEase,
  children,
  instantMotion,
  onToggle,
  open = false,
  toggleRef,
  trailing
}: {
  action?: ReactNode
  caretDurationMs?: number
  caretEase?: string
  children: ReactNode
  instantMotion?: boolean
  onToggle?: () => void
  open?: boolean
  toggleRef?: Ref<HTMLButtonElement>
  trailing?: ReactNode
}) {
  return (
    <DisclosureRow
      action={action}
      caretDurationMs={caretDurationMs}
      caretEase={caretEase}
      instantMotion={instantMotion}
      onToggle={onToggle}
      open={open}
      toggleRef={toggleRef}
      trailing={trailing}
    >
      <span className="flex min-w-0 items-center gap-1.5">{children}</span>
    </DisclosureRow>
  )
}
